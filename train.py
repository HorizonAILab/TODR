import argparse
import copy
import os
import random
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from dataset import load_splits
from metrics import (
    METRICS,
    compute_average_precision,
    do_metric,
    macro_f1,
    search_threshold,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import (
    SemanticSeparation,
    TaskGaussianHead,
    TODRNet,
    fit_semantic_statistics,
    fit_training_statistics,
)
from myloss import Loss

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


class EMA:
    def __init__(self, model):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(0.99, (1 + self.steps) / (10 + self.steps))
        source = model.state_dict()
        for name, value in self.model.state_dict().items():
            if name.startswith("semantic_projection.") or not value.is_floating_point():
                value.copy_(source[name])
            else:
                value.mul_(decay).add_(source[name], alpha=1 - decay)


@torch.no_grad()
def semantic_relay(teacher, views, labels, view_mask, known_mask, epoch, args):
    shape = (len(labels), len(views), labels.shape[1])
    if epoch <= args.relay_start:
        return labels.new_zeros(shape), labels.new_zeros(shape)
    teacher.eval()
    teacher.set_semantic_strength(args.eval_semantic_strength)
    prediction = teacher(views, mask=view_mask)
    posterior = prediction["weighted_pred"]
    known = known_mask.bool()
    residual = torch.where(
        known, labels.to(posterior.dtype) - posterior, torch.zeros_like(posterior)
    )
    correction = residual @ teacher.semantic_graph.to(posterior).T
    probability = (prediction["semantic_refined_logits"] + correction).sigmoid()
    allowed = (~known) & (probability >= args.relay_min_prob)
    ranked = probability.masked_fill(~allowed, -torch.inf)
    top = ranked.topk(min(args.relay_topk, probability.shape[1]), dim=1).indices
    selected = torch.zeros_like(allowed).scatter_(1, top, True) & allowed
    confidence = probability * selected
    positives = torch.where(known, labels, torch.zeros_like(labels)).sum(1)
    budget = args.relay_budget * positives.clamp_min(1)
    weights = confidence / confidence.sum(1, keepdim=True).clamp_min(1e-12) * budget[:, None]
    weights = weights[:, None, :].expand(shape) * view_mask[:, :, None]
    targets = probability[:, None, :].expand(shape)
    return targets.detach(), weights.detach()


def train(loader, model, loss_fn, optimizer, ema, epoch, args, device):
    model.train()
    model.set_semantic_strength(args.semantic_strength * min(1, epoch / 5))
    losses = []
    for views, labels, view_mask, label_mask in loader:
        views = [view.to(device) for view in views]
        labels, view_mask, label_mask = (
            value.to(device) for value in (labels, view_mask, label_mask)
        )
        if args.relay_weight:
            targets, weights = semantic_relay(
                ema.model, views, labels, view_mask, label_mask, epoch, args
            )
        output = model(views, mask=view_mask)
        loss_epoch = epoch
        if args.relay_weight:
            output["relay_target"], output["relay_weight"] = targets, weights
            loss_epoch = max(0, epoch - args.relay_start)

        loss, _ = loss_fn(output, views, labels, view_mask, label_mask, epoch=loss_epoch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, dataset, device, batch_size=128, workers=0):
    model.eval()
    predictions = []
    for views, _, view_mask, _ in DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers
    ):
        prediction = model(
            [view.to(device) for view in views], mask=view_mask.to(device), return_dict=False
        )
        predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions)


@torch.no_grad()
def features(model, dataset, device, batch_size=128, workers=0):
    model.eval()
    vectors, logits = [], []
    for views, _, view_mask, _ in DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers
    ):
        output = model.encode_experts(
            [view.to(device) for view in views], mask=view_mask.to(device)
        )
        vectors.append(F.normalize(torch.stack(output["p_mu_list"], 1), dim=-1, eps=1e-8).cpu())
        logits.append(torch.stack(output["private_logits"], 1).cpu())
    return torch.cat(vectors), torch.cat(logits)


def fit_reference(parts, args, device):
    set_seed(args.seed)
    training, validation = parts["train"], parts["val"]
    model = TODRNet(
        d_list=[x.shape[1] for x in training.views],
        num_classes=training.labels.shape[1],
        z_dim=args.z_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        feature_dropout=args.feature_dropout,
        encoder_norm=args.encoder_norm,
        prior_mode=args.prior_mode,
        semantic_refinement_strength=args.semantic_strength,
        allocation_mode="prototype",
    ).to(device)
    statistics = fit_training_statistics(training.labels, training.known)
    model.initialize_label_priors(statistics["prior"])
    model.set_semantic_statistics(statistics["graphs"]["signed"], statistics["prior"])
    loss_fn = Loss(
        private_aux_weight=args.private_aux_weight,
        relay_weight=args.relay_weight,
        relay_warmup_epochs=args.relay_warmup_epochs,
    )
    decay, other = [], []
    for name, parameter in model.named_parameters():
        target = (
            other if parameter.ndim <= 1 or name.endswith(".bias") or "prior" in name else decay
        )
        target.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=5, factor=0.5, min_lr=args.lr * 0.02
    )
    ema = EMA(model)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        training,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        generator=generator,
    )

    best_ap = -float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        if epoch <= 3:
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (0.2 + 0.8 * ((epoch - 1) / 2))
        loss = train(loader, model, loss_fn, optimizer, ema, epoch, args, device)
        scores = []
        for source, net in (("raw", model), ("ema", ema.model)):
            net.set_semantic_strength(args.eval_semantic_strength)
            prob = predict(net, validation, device, args.batch_size, args.workers)
            ap = compute_average_precision(prob, validation.labels)
            scores.append(ap)
            if ap > best_ap:
                best_ap, best_epoch, best_source = ap, epoch, source
                best_state = cpu_state(net)
        if epoch > 3:
            scheduler.step(max(scores))
        print(
            f"Epoch {epoch:02d}  loss {loss:.6f}  val AP {scores[0]:.6f}  EMA {scores[1]:.6f}",
            flush=True,
        )
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    model.set_semantic_strength(args.eval_semantic_strength)
    print(f"Best epoch {best_epoch} ({best_source})  val AP {best_ap:.6f}")
    return model.eval()


@torch.no_grad()
def head_predict(head, adapter, vectors, logits, view_mask, batch_size=128, *, precomputed=None):
    if precomputed is None:
        adapted = adapter(vectors, logits, view_mask)[0]
        variance = (
            adapter.task_variance(vectors, logits, view_mask, head.variance_scale)
            if head.variance_mix > 0
            else None
        )
    else:
        adapted, variance = precomputed
    return np.concatenate(
        [
            head(
                vectors[start : start + batch_size],
                adapted[start : start + batch_size],
                view_mask[start : start + batch_size],
                external_variance=None
                if variance is None
                else variance[start : start + batch_size],
            )["weighted_pred"].numpy()
            for start in range(0, len(vectors), batch_size)
        ]
    )


@torch.no_grad()
def fit_head(model, parts, args, device):
    training, validation = parts["train"], parts["val"]
    vectors, logits = features(model, training, device, args.batch_size, args.workers)
    val_vectors, val_logits = features(model, validation, device, args.batch_size, args.workers)
    statistics = fit_semantic_statistics(
        vectors.numpy(),
        logits.numpy(),
        training.view_mask,
        training.labels,
        training.known,
        model.label_prototypes.detach().cpu().numpy(),
        shared_fraction=args.shared_fraction,
        geometry=args.semantic_geometry,
        metric_ridge=args.metric_ridge,
        shrink=10.0,
        ridge=0.25,
    )
    adapter = SemanticSeparation(vectors.shape[1], vectors.shape[-1], logits.shape[-1])
    readout = model.label_prototypes.detach().cpu()
    if model.classifier_mode == "cosine":
        readout = F.normalize(readout, dim=-1, eps=1e-8)
    scale = (1 + 29 * torch.sigmoid(model.classifier_scale_logit)).detach().cpu()
    adapter.set_statistics(statistics, classifier_weights=scale * readout)

    mask = torch.from_numpy(validation.view_mask)
    best = -float("inf")
    for private, shared in product(args.gaussian_blends, args.shared_blends):
        adapter.private_blend = adapter.anchor_blend = private
        adapter.shared_blend = shared
        adapted = adapter(val_vectors, val_logits, mask)[0]
        variance = adapter.task_variance(val_vectors, val_logits, mask)
        for strength, mix in product(args.head_semantic_strengths, args.shared_mixes):
            head = TaskGaussianHead(
                readout,
                model.semantic_graph.detach().cpu(),
                model.semantic_prior.detach().cpu(),
                vectors.shape[1],
                shared_mix=mix,
                semantic_strength=strength,
                innovation_prior_ratio=10.0,
                variance_mix=args.variance_mix,
            )
            prob = head_predict(
                head,
                adapter,
                val_vectors,
                val_logits,
                mask,
                args.batch_size,
                precomputed=(adapted, variance),
            )
            ap = compute_average_precision(prob, validation.labels)
            if ap > best:
                best, best_head, best_prob = ap, head, prob
                best_private, best_shared = private, shared
    adapter.private_blend = adapter.anchor_blend = best_private
    adapter.shared_blend = best_shared
    threshold, _ = search_threshold(best_prob, validation.labels)
    print(f"Head val AP {best:.6f}  shared {best_shared}  private {best_private}")
    return adapter.eval(), best_head.eval(), threshold


@torch.no_grad()
def test(dataset, model, adapter, head, args, device, threshold):
    vectors, logits = features(model, dataset, device, args.batch_size, args.workers)
    probabilities = head_predict(
        head, adapter, vectors, logits, torch.from_numpy(dataset.view_mask), args.batch_size
    )
    results = do_metric(probabilities, dataset.labels)
    results[6] = macro_f1(probabilities, dataset.labels, threshold)
    return results, probabilities


def run_split(args, device, index_path):
    parts = load_splits(args.root_dir / f"{args.dataset}.mat", index_path, args.normalization)
    model = fit_reference(parts, args, device)
    adapter, head, threshold = fit_head(model, parts, args, device)
    return test(parts["test"], model, adapter, head, args, device, threshold)


def index_paths(args):
    if args.index:
        return [args.index]
    prefix = f"{args.dataset}_label_missing_rate_{args.lmr:g}_feature_missing_rate_{args.per:g}"
    folder = args.index_dir / args.dataset
    if not folder.is_dir():
        folder = args.index_dir
    return [folder / f"{prefix}_seed_{i}.mat" for i in range(1, args.folds_num + 1)]


def main(args):
    torch.set_num_threads(args.threads)
    target = args.device
    if target == "auto":
        target = "cuda" if torch.cuda.is_available() else "cpu"
    elif target.isdigit():
        target = f"cuda:{target}"
    device = torch.device(target)
    paths = index_paths(args)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f"{args.dataset}  {device}  seed {args.seed}")
    rows = []
    for path in paths:
        print(path.name, flush=True)
        metrics, _ = run_split(args, device, path)
        rows.append(metrics)
        print("  ".join(f"{name} {value:.6f}" for name, value in zip(METRICS, metrics)), flush=True)
    scores = np.stack(rows)
    lines = ["Split  " + "  ".join(f"{name:>8s}" for name in METRICS)]
    for label, row in [*enumerate(scores, 1), ("Mean", scores.mean(0)), ("SD", scores.std(0))]:
        lines.append(f"{label!s:5s}  " + "  ".join(f"{v:.6f}" for v in row))
    report = "\n".join(lines)
    print(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = args.index.stem if args.index else f"{args.dataset}_lm_{args.lmr:g}_fm_{args.per:g}"
    (args.output_dir / f"{name}.txt").write_text(report + "\n", encoding="utf-8")


def build_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="corel5k_six_view")
    parser.add_argument("--root-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "Index")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("test_results"))
    parser.add_argument("--folds-num", type=int, default=3)
    parser.add_argument("--lmr", type=float, default=0.5)
    parser.add_argument("--per", type=float, default=0.5)
    parser.add_argument("--device", "--gpu", default="auto")
    parser.add_argument(
        "--normalization", choices=["hellinger", "standard", "none"], default="hellinger"
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)

    parser.add_argument("--min-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=18)

    parser.add_argument("--z-dim", "--z_dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--feature-dropout", type=float, default=0.1)
    parser.add_argument("--encoder-norm", choices=["layer", "batch"], default="batch")
    parser.add_argument("--prior-mode", choices=["observed", "loss_link"], default="observed")
    parser.add_argument("--private-aux-weight", type=float, default=1.0)
    parser.add_argument(
        "--train-semantic-strength",
        "--semantic-strength",
        dest="semantic_strength",
        type=float,
        default=1.0,
    )
    parser.add_argument("--eval-semantic-strength", type=float, default=1.0)

    parser.add_argument("--relay-weight", type=float, default=2.0)
    parser.add_argument("--relay-start", type=int, default=10)
    parser.add_argument("--relay-topk", type=int, default=5)
    parser.add_argument("--relay-min-prob", type=float, default=0.2)
    parser.add_argument("--relay-budget", type=float, default=0.5)
    parser.add_argument("--relay-warmup-epochs", type=int, default=5)
    parser.add_argument("--gaussian-blends", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    parser.add_argument("--shared-blends", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--shared-fraction", type=float, default=0.25)
    parser.add_argument(
        "--semantic-geometry", choices=["semantic", "euclidean"], default="semantic"
    )
    parser.add_argument("--metric-ridge", type=float, default=0.05)
    parser.add_argument("--variance-mix", type=float, default=0.5)
    parser.add_argument(
        "--head-semantic-strengths", nargs="+", type=float, default=[0.0, 1.0, 1.5, 2.0]
    )
    parser.add_argument("--shared-mixes", nargs="+", type=float, default=[0.1, 0.25])

    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.threads, args.folds_num) < 1:
        parser.error("Epochs, batch size, threads and fold count must be positive")
    return args


if __name__ == "__main__":
    main(build_args())
