from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from myloss import posterior_to_raw_logit, raw_to_posterior_logit


def _topk_symmetric(matrix, topk=8):
    result = np.zeros_like(matrix)
    for row in range(matrix.shape[0]):
        candidates = np.flatnonzero(matrix[row] != 0.0)
        if candidates.size:
            order = np.argsort(-np.abs(matrix[row, candidates]), kind="stable")[:topk]
            indices = candidates[order]
            result[row, indices] = matrix[row, indices]
    result = np.where((result != 0.0) | (result.T != 0.0), matrix, 0.0)
    np.fill_diagonal(result, 0.0)
    return result


def fit_training_statistics(labels, known_mask):
    known = np.asarray(known_mask, dtype=bool)
    labels = np.asarray(labels)
    if not known.any():
        raise ValueError("No observed training labels")
    positive = (known & (labels > 0)).astype(np.float64)
    negative = (known & (labels <= 0)).astype(np.float64)
    n11, n10 = positive.T @ positive, positive.T @ negative
    n01, n00 = negative.T @ positive, negative.T @ negative
    support = n11 / (n11 + 5.0)
    eligible = n11 >= 2.0
    np.fill_diagonal(eligible, False)
    odds = np.log((n11 + 0.5) * (n00 + 0.5) / ((n10 + 0.5) * (n01 + 0.5)))
    signed = np.where(eligible, support * np.clip(odds, -3.0, 3.0), 0.0)
    signed = (signed + signed.T) * 0.5
    counts, positives = known.sum(axis=0), positive.sum(axis=0)
    prior = (positives + 0.5) / (counts + 1.0)
    return {"graphs": {"signed": _topk_symmetric(signed)}, "prior": prior}


class SemanticProjection(nn.Module):
    def __init__(self, num_classes, strength):
        super().__init__()
        self.strength = float(strength)
        self.register_buffer(
            "relation_graph", torch.zeros(num_classes, num_classes, dtype=torch.float64)
        )
        self.register_buffer("prior", torch.full((num_classes,), 0.5, dtype=torch.float64))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def set_statistics(self, graph, prior):
        graph = torch.as_tensor(graph, device=self.relation_graph.device, dtype=torch.float64)
        prior = torch.as_tensor(prior, device=self.prior.device, dtype=torch.float64)
        self.relation_graph.copy_(graph)
        self.prior.copy_(prior)
        self.initialized.fill_(True)

    def forward(self, unary):
        posterior = unary.sigmoid()
        message = (posterior - self.prior.unsqueeze(0)) @ self.relation_graph.t()
        return unary + self.strength * message


def _logit(value: float) -> float:
    return math.log(value / (1.0 - value))


def _validated_view_mask(x_list, d_list, mask):
    first = x_list[0]
    batch_size = first.shape[0]
    if mask is None:
        observed = torch.ones((batch_size, len(d_list)), device=first.device, dtype=torch.bool)
    else:
        observed = torch.as_tensor(mask, device=first.device)
        if tuple(observed.shape) != (batch_size, len(d_list)):
            raise ValueError("View mask must have shape (batch, number_of_views).")
        if not bool(((observed == 0) | (observed == 1)).all().item()):
            raise ValueError("View mask must be binary.")
        observed = observed.bool()
    if not bool(observed.any(dim=1).all().item()):
        raise ValueError("Every sample must retain at least one observed view.")
    return observed


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.output_norm = nn.LayerNorm(width)
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, x):
        return self.output_norm(x + self.block(x))


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                False,
                self.momentum,
                self.eps,
            )
        return super().forward(x)


class ViewEncoder(nn.Module):
    def __init__(
        self, input_dim, z_dim, hidden_dim, dropout, feature_dropout, encoder_norm="layer"
    ):
        super().__init__()
        norm = SafeBatchNorm1d if encoder_norm == "batch" else nn.LayerNorm
        self.feature_dropout = nn.Dropout(feature_dropout)
        self.main = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim),
        )
        self.skip = nn.Linear(input_dim, z_dim, bias=False)
        self.output_norm = norm(z_dim)

    def forward(self, x):
        x = self.feature_dropout(x)
        return self.output_norm(self.main(x) + self.skip(x))


class ViewExpert(nn.Module):
    def __init__(self, z_dim, dropout):
        super().__init__()
        self.refine = ResidualBlock(z_dim, dropout)
        self.mean_delta = nn.Linear(z_dim, z_dim)
        nn.init.normal_(self.mean_delta.weight, std=1e-3)
        nn.init.zeros_(self.mean_delta.bias)

    def forward(self, x):
        h = self.refine(x)
        return h + self.mean_delta(h)


class PrototypeRouting(nn.Module):
    def __init__(self, z_dim, context_scale):
        super().__init__()
        self.context_scale = float(context_scale)
        self.gate = nn.Sequential(
            nn.Linear(2 * z_dim, min(z_dim, 64)),
            nn.GELU(),
            nn.Linear(min(z_dim, 64), z_dim),
        )
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features, prototypes):
        direction = F.normalize(features, dim=-1, eps=1e-8)
        attention = F.softmax(self.context_scale * (direction @ prototypes.t()), dim=-1)
        context = attention @ prototypes
        context = F.normalize(context, dim=-1, eps=1e-8) * features.norm(dim=-1, keepdim=True)
        allocation = 0.1 + 0.8 * torch.sigmoid(self.gate(torch.cat((features, context), dim=-1)))
        return (1.0 - allocation) * features


class TODRNet(nn.Module):
    def __init__(
        self,
        d_list: Sequence[int],
        num_classes: int,
        z_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        feature_dropout: float = 0.05,
        context_scale: float = 8.0,
        classifier_scale: float = 10.0,
        classifier_mode: str = "dot",
        encoder_norm: str = "layer",
        allocation_mode: str = "prototype",
        prior_mode: str = "observed",
        semantic_refinement_strength: float = 1.0,
    ):
        super().__init__()
        if allocation_mode != "prototype":
            raise ValueError("Expected prototype routing")
        self.d_list = list(d_list)
        self.num_classes = num_classes
        self.num_views = len(d_list)
        self.z_dim = z_dim
        self.classifier_mode = classifier_mode
        self.prior_mode = prior_mode
        self.view_encoders = nn.ModuleList(
            [
                ViewEncoder(d, z_dim, hidden_dim, dropout, feature_dropout, encoder_norm)
                for d in d_list
            ]
        )
        self.allocation = PrototypeRouting(z_dim, context_scale)
        self.private_heads = nn.ModuleList([ViewExpert(z_dim, dropout) for _ in d_list])
        self.label_prototypes = nn.Parameter(torch.empty(num_classes, z_dim))
        nn.init.normal_(self.label_prototypes, std=z_dim**-0.5)
        self.label_bias = nn.Parameter(torch.zeros(num_classes))
        self.classifier_scale_logit = nn.Parameter(
            torch.tensor(_logit((classifier_scale - 1.0) / 29.0))
        )
        self.semantic_projection = SemanticProjection(num_classes, semantic_refinement_strength)

    @property
    def semantic_graph(self):
        return self.semantic_projection.relation_graph

    @property
    def semantic_prior(self):
        return self.semantic_projection.prior

    def set_semantic_strength(self, strength):
        self.semantic_projection.strength = float(strength)

    @torch.no_grad()
    def set_semantic_statistics(self, graph, prior):
        self.semantic_projection.set_statistics(graph, prior)

    @torch.no_grad()
    def initialize_label_priors(self, prior):
        prior = torch.as_tensor(prior, device=self.label_bias.device, dtype=self.label_bias.dtype)
        prior = prior.clamp(1e-4, 1.0 - 1e-4)
        target = torch.log(prior) - torch.log1p(-prior)
        if self.prior_mode == "loss_link":
            target = posterior_to_raw_logit(target)
        self.label_bias.copy_(target)

    def _classify(self, mu, prototypes):
        direction = F.normalize(mu, dim=-1, eps=1e-8)
        scale = 1.0 + 29.0 * torch.sigmoid(self.classifier_scale_logit)
        readout = self.label_prototypes if self.classifier_mode == "dot" else prototypes
        return scale * (direction @ readout.t()) + self.label_bias

    def encode_experts(self, x_list, mask=None):
        observed = _validated_view_mask(x_list, self.d_list, mask)
        prototypes = F.normalize(self.label_prototypes, dim=-1, eps=1e-8)
        batch_size = x_list[0].shape[0]
        private_logits, private_means = [], []
        for v, x in enumerate(x_list):
            rows = observed[:, v].nonzero(as_tuple=True)[0]
            logits = x.new_zeros((batch_size, self.num_classes))
            means = x.new_zeros((batch_size, self.z_dim))
            if rows.numel():
                features = self.view_encoders[v](x.index_select(0, rows))
                expert_input = self.allocation(features, prototypes)
                mu = self.private_heads[v](expert_input)
                values = self._classify(mu, prototypes)
                logits = logits.index_copy(0, rows, values)
                means = means.index_copy(0, rows, mu)
            private_logits.append(logits)
            private_means.append(means)
        return dict(private_logits=private_logits, p_mu_list=private_means, view_mask=observed)

    def forward(self, x_list, mask=None, return_dict=True):
        experts = self.encode_experts(x_list, mask=mask)
        observed = experts["view_mask"]
        private_logits = experts["private_logits"]
        stacked_logits = torch.stack(private_logits, dim=1).to(torch.float64)
        count = observed.sum(dim=1, keepdim=True).to(stacked_logits.dtype)
        log_weights = -count.log().unsqueeze(-1).expand(-1, self.num_views, self.num_classes)
        log_weights = log_weights.masked_fill(~observed.unsqueeze(-1), float("-inf"))
        log_p = torch.logsumexp(log_weights + F.logsigmoid(stacked_logits), dim=1)
        log_q = torch.logsumexp(log_weights + F.logsigmoid(-stacked_logits), dim=1)
        logits = self.semantic_projection(3.0 * log_p - log_q)
        if not return_dict:
            return logits.sigmoid()
        return dict(
            pp_logits_list=private_logits,
            semantic_refined_logits=logits,
            weighted_pred=logits.sigmoid(),
        )


def fit_gaussians(features, raw_logits, view_mask, labels, known_mask, *, shrink=10.0, ridge=0.25):
    f = np.asarray(features, dtype=np.float64)
    ell = np.asarray(raw_logits, dtype=np.float64)
    m = np.asarray(view_mask, dtype=bool)
    known = np.asarray(known_mask, dtype=bool)
    labels = np.asarray(labels)
    safe = np.zeros_like(labels, dtype=float)
    safe[known] = labels[known]
    if shrink <= 0 or not 0 < ridge <= 1 or not np.isin(safe[known], [0, 1]).all():
        raise ValueError("Invalid known Gaussian fitting inputs")
    y = safe > 0
    prior = (safe.sum(0) + 0.5) / (known.sum(0) + 1.0)
    coefficient = []
    bias = []
    midpoint = []
    precision = []
    variance_factor = []
    positive_means = []
    negative_means = []
    semantic_directions = []
    for v in range(f.shape[1]):
        x = f[m[:, v], v]
        average = x.mean(0)
        xc = x - average
        cov = xc.T @ xc / max(len(x) - 1, 1)
        cov = (
            (1 - ridge) * cov
            + ridge * np.trace(cov) / len(average) * np.eye(len(average))
            + 1e-6 * np.eye(len(average))
        )
        inverse = np.linalg.inv(cov)
        pos = (m[:, v, None] & known & y).astype(float)
        neg = (m[:, v, None] & known & ~y).astype(float)
        np_ = pos.sum(0)
        nn = neg.sum(0)
        mp = pos.T @ f[:, v] / np.maximum(np_[:, None], 1)
        mn = neg.T @ f[:, v] / np.maximum(nn[:, None], 1)
        mn = np.where((nn > 0)[:, None], mn, average)
        reference = np.linalg.lstsq(
            np.column_stack((x, np.ones(len(x)))), ell[m[:, v], v], rcond=1e-5
        )[0][:-1].T
        local = ell[m[:, v], v]
        sigmoid_negative = np.exp(-np.logaddexp(0, local))
        slope = (1 + 2 * sigmoid_negative).mean(0)
        semantic = slope[:, None] * reference
        prior_positive = mn + semantic @ cov
        mp = (np_[:, None] * mp + shrink * prior_positive) / (np_[:, None] + shrink)
        direction = (mp - mn) @ inverse
        mid = (mp + mn) / 2
        coefficient.append(direction)
        bias.append(np.log(prior / (1 - prior)) - np.sum(mid * direction, axis=1))
        midpoint.append(mid)
        precision.append(inverse)
        variance_factor.append(1 / (np_ + shrink) + 1 / np.maximum(nn, 1))
        positive_means.append(mp)
        negative_means.append(mn)
        semantic_directions.append(semantic)
    result = {
        k: np.stack(v).astype(np.float32)
        for k, v in dict(
            coefficient=coefficient,
            bias=bias,
            midpoint=midpoint,
            precision=precision,
            variance_factor=variance_factor,
            positive_mean=positive_means,
            negative_mean=negative_means,
            semantic_direction=semantic_directions,
        ).items()
    }

    result["prior"] = prior.astype(np.float32)
    return result


def _symmetric(value):
    return (value + value.T) / 2


def fit_semantic_statistics(
    features,
    raw_logits,
    view_mask,
    labels,
    known_mask,
    prototypes,
    *,
    shared_fraction=0.25,
    ridge=0.25,
    shrink=10.0,
    geometry="semantic",
    metric_ridge=0.05,
    min_joint=4,
):
    f = np.asarray(features, dtype=np.float64)
    ell = np.asarray(raw_logits, dtype=np.float64)
    mask = np.asarray(view_mask)
    known = np.asarray(known_mask)
    labels = np.asarray(labels)
    prototypes = np.asarray(prototypes, dtype=np.float64)
    _, views, width = f.shape
    classes = ell.shape[-1]
    mask, known = mask.astype(bool), known.astype(bool)
    if np.any(mask.sum(0) < 2) or not np.isin(labels[known], [0, 1]).all():
        raise ValueError("Each view needs two TRAIN observations and binary known labels")
    if geometry not in ("semantic", "euclidean"):
        raise ValueError("geometry must be semantic or euclidean")
    f = np.where(mask[..., None], f, 0.0)
    ell = np.where(mask[..., None], ell, 0.0)
    safe_labels = np.zeros_like(labels, dtype=np.float64)
    safe_labels[known] = labels[known]
    base = fit_gaussians(f, ell, mask, safe_labels, known, shrink=shrink, ridge=ridge)
    unit = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
    contrast = unit - unit.mean(0, keepdims=True)
    rank = np.linalg.matrix_rank(contrast)
    shared_dim = int(np.clip(round(shared_fraction * (rank or width)), 1, width - 1))
    gram = contrast.T @ contrast / max(classes, 1)
    scale = np.trace(gram) / width
    if geometry == "euclidean" or scale <= 1e-14:
        metric = np.eye(width)
    else:
        metric = (1 - metric_ridge) * gram + metric_ridge * scale * np.eye(width)
    metric_values, metric_vectors = np.linalg.eigh(_symmetric(metric))
    metric_root = (metric_vectors * np.sqrt(metric_values)) @ metric_vectors.T
    means = np.stack([f[mask[:, v], v].mean(0) for v in range(views)])
    agreement = np.zeros((width, width), dtype=np.float64)
    pairs = 0
    for v in range(views):
        for w in range(v + 1, views):
            jointly_seen = mask[:, v] & mask[:, w]
            if jointly_seen.sum() >= min_joint:
                xv = f[jointly_seen, v] - means[v]
                xw = f[jointly_seen, w] - means[w]
                agreement += _symmetric(xv.T @ xw / len(xv))
                pairs += 1
    agreement /= max(pairs, 1)
    _, q = np.linalg.eigh(_symmetric(metric_root @ agreement @ metric_root))
    q = q[:, ::-1]
    transform = metric_root @ q
    shared_map, private_map = transform[:, :shared_dim], transform[:, shared_dim:]
    prior = np.asarray(base["prior"], dtype=np.float64)
    prior_logit = np.log(prior) - np.log1p(-prior)
    per_view = []
    for v in range(views):
        precision = np.asarray(base["precision"][v], dtype=np.float64)
        covariance = _symmetric(np.linalg.inv(precision))
        covariance_s = _symmetric(shared_map.T @ covariance @ shared_map)
        covariance_ps = private_map.T @ covariance @ shared_map
        regression = np.linalg.solve(covariance_s, covariance_ps.T).T
        residual_map = private_map - shared_map @ regression.T
        covariance_r = _symmetric(residual_map.T @ covariance @ residual_map)
        precision_s = shared_map @ np.linalg.solve(covariance_s, shared_map.T)
        precision_r = residual_map @ np.linalg.solve(covariance_r, residual_map.T)
        mu_p = np.asarray(base["positive_mean"][v], dtype=np.float64)
        mu_n = np.asarray(base["negative_mean"][v], dtype=np.float64)
        semantic = np.asarray(base["semantic_direction"][v], dtype=np.float64)
        mu_0 = mu_n + semantic @ covariance
        delta, midpoint = mu_p - mu_n, (mu_p + mu_n) / 2
        delta_0, midpoint_0 = mu_0 - mu_n, (mu_0 + mu_n) / 2
        ds, dr = delta @ precision_s, delta @ precision_r
        d0s, d0r = delta_0 @ precision_s, delta_0 @ precision_r
        values = dict(
            coordinate_map=np.column_stack((shared_map, residual_map)),
            shared_precision=precision_s,
            private_precision=precision_r,
            shared_coefficient=ds,
            private_coefficient=dr,
            shared_bias=-np.sum(midpoint * ds, axis=1),
            private_bias=-np.sum(midpoint * dr, axis=1),
            reference_coefficient_full=d0s + d0r,
            reference_bias=prior_logit - np.sum(midpoint_0 * (d0s + d0r), axis=1),
            shared_reference_coefficient=d0s,
            private_reference_coefficient=d0r,
            shared_reference_bias=-np.sum(midpoint_0 * d0s, axis=1),
            private_reference_bias=-np.sum(midpoint_0 * d0r, axis=1),
        )
        per_view.append(values)
    result = {k: np.stack([v[k] for v in per_view]).astype(np.float32) for k in per_view[0]}
    for key in ("coefficient", "bias", "midpoint", "variance_factor"):
        result[key] = base[key]
    result["shared_dim"] = np.array(shared_dim)
    return result


class SemanticSeparation(nn.Module):
    def __init__(
        self,
        num_views,
        width,
        num_classes,
        *,
        shared_blend=0.1,
        private_blend=0.05,
        anchor_blend=None,
        variance_floor=0.01,
    ):
        super().__init__()
        self.shared_blend = float(shared_blend)
        self.private_blend = float(private_blend)
        self.anchor_blend = float(private_blend if anchor_blend is None else anchor_blend)
        self.variance_floor = float(variance_floor)
        for name in (
            "coefficient",
            "shared_coefficient",
            "private_coefficient",
            "shared_reference_coefficient",
            "private_reference_coefficient",
            "reference_coefficient_full",
            "midpoint",
        ):
            self.register_buffer(name, torch.zeros(num_views, num_classes, width))
        for name in (
            "bias",
            "shared_bias",
            "private_bias",
            "shared_reference_bias",
            "private_reference_bias",
            "reference_bias",
            "variance_factor",
        ):
            self.register_buffer(name, torch.zeros(num_views, num_classes))
        for name in ("coordinate_map", "shared_precision", "private_precision"):
            self.register_buffer(name, torch.zeros(num_views, width, width))
        self.register_buffer("shared_dim", torch.tensor(0))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("classifier_weights", torch.zeros(num_views, num_classes, width))
        self.register_buffer("classifier_ready", torch.tensor(False))

    @torch.no_grad()
    def set_statistics(self, statistics, classifier_weights=None):
        for name, target in self.named_buffers():
            if name in ("initialized", "classifier_weights", "classifier_ready"):
                continue
            value = torch.as_tensor(statistics[name], dtype=target.dtype, device=target.device)
            if value.shape != target.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid semantic statistic: " + name)
            target.copy_(value)
        self.classifier_ready.fill_(False)
        if classifier_weights is not None:
            weights = torch.as_tensor(
                classifier_weights,
                dtype=self.classifier_weights.dtype,
                device=self.classifier_weights.device,
            )
            if weights.shape == self.classifier_weights.shape[1:]:
                weights = weights.unsqueeze(0).expand_as(self.classifier_weights)
            if weights.shape != self.classifier_weights.shape or not torch.isfinite(weights).all():
                raise ValueError("Invalid classifier readout weights")
            self.classifier_weights.copy_(weights)
            self.classifier_ready.fill_(True)
        self.initialized.fill_(True)
        return self

    def task_variance(self, features, raw_logits, mask, variance_scale=0.01):
        if not bool(self.initialized) or not bool(self.classifier_ready):
            raise RuntimeError("Fit semantic statistics and supply the learned classifier readout")
        observed = mask.bool().unsqueeze(-1)
        f = torch.where(observed, features, 0.0)
        raw = torch.where(observed, raw_logits, 0.0)
        f2 = F.normalize(f, dim=-1).square()
        w0 = self.classifier_weights
        correction = (
            self.anchor_blend * self.coefficient
            + (self.shared_blend - self.anchor_blend)
            * (self.shared_coefficient - self.shared_reference_coefficient)
            + (self.private_blend - self.anchor_blend)
            * (self.private_coefficient - self.private_reference_coefficient)
        )
        slope = (1 - self.anchor_blend) * (1 + 2 * torch.sigmoid(-raw))

        def project(weight):
            return torch.einsum("nvd,vcd->nvc", f2, weight)

        reference_energy = project(w0.square())
        numerator = (
            slope.square() * reference_energy
            + 2 * slope * project(w0 * correction)
            + project(correction.square())
        )
        denominator = (
            slope.square() * w0.square().sum(-1)
            + 2 * slope * (w0 * correction).sum(-1)
            + correction.square().sum(-1)
        )
        directional = torch.where(
            denominator > 1e-10,
            numerator / denominator.clamp_min(1e-10),
            reference_energy / w0.square().sum(-1).clamp_min(1e-10),
        )
        return variance_scale * (features.shape[-1] * directional).clamp_min(0.05)

    def forward(self, features, raw_logits, mask, *, return_coordinates=False):
        observed = mask.bool().unsqueeze(-1)
        f = torch.where(observed, features, 0.0)
        raw_base = torch.where(observed, raw_logits, 0.0)

        def score(coefficient, bias):
            return torch.einsum("nvd,vcd->nvc", f, coefficient) + bias

        shared = score(self.shared_coefficient, self.shared_bias)
        private = score(self.private_coefficient, self.private_bias)
        shared_reference = score(self.shared_reference_coefficient, self.shared_reference_bias)
        private_reference = score(self.private_reference_coefficient, self.private_reference_bias)
        reference = score(self.reference_coefficient_full, self.reference_bias)
        shared_change, private_change = shared - shared_reference, private - private_reference
        gaussian = score(self.coefficient, self.bias)
        posterior = (
            (1 - self.anchor_blend) * raw_to_posterior_logit(raw_base)
            + self.anchor_blend * gaussian
            + (self.shared_blend - self.anchor_blend) * shared_change
            + (self.private_blend - self.anchor_blend) * private_change
        )
        raw = posterior_to_raw_logit(posterior)

        def distance(precision):
            fp = torch.einsum("nvd,vde->nve", f, precision)
            norm = (fp * f).sum(-1).unsqueeze(-1)
            cross = torch.einsum("nvd,vcd->nvc", fp, self.midpoint)
            mid_precision = torch.einsum("vcd,vde->vce", self.midpoint, precision)
            return (norm - 2 * cross + (mid_precision * self.midpoint).sum(-1)).clamp_min(0)

        distance_s, distance_r = distance(self.shared_precision), distance(self.private_precision)
        variance_s = self.shared_blend**2 * self.variance_factor * distance_s
        variance_r = self.private_blend**2 * self.variance_factor * distance_r
        variance = variance_s + variance_r + self.variance_floor
        raw_variance = variance / (1 + 2 * torch.sigmoid(-raw)).square()
        diagnostics = dict(
            shared_correction=shared_change,
            private_correction=private_change,
            semantic_reference=reference,
            adapted_posterior_logits=posterior,
        )
        if return_coordinates:
            coordinates = torch.einsum("nvd,vde->nve", f, self.coordinate_map)
            split = int(self.shared_dim)
            diagnostics.update(
                shared_coordinates=coordinates[..., :split],
                private_coordinates=coordinates[..., split:],
            )
        return raw, raw_variance, diagnostics


def prototype_graph(prototypes, topk=4):
    u = F.normalize(prototypes.double(), dim=-1)
    u = F.normalize(u - u.mean(0, keepdim=True), dim=-1)
    g = (u @ u.t()).clamp_min(0)
    g.fill_diagonal_(0)
    n = g.shape[0]
    k = min(topk, max(n - 1, 0))
    if k:
        keep = torch.zeros_like(g, dtype=torch.bool)
        keep.scatter_(1, g.topk(k, dim=1).indices, True)
        keep = keep | keep.t()
        g = g * keep
    degree = g.sum(1).clamp_min(1e-12)
    return (g / torch.sqrt(degree[:, None] * degree[None, :])).float()


class TaskGaussianHead(nn.Module):
    def __init__(
        self,
        prototypes,
        graph,
        prior,
        num_views,
        *,
        variance_scale=0.01,
        support_strength=0.5,
        shared_mix=0.25,
        semantic_strength=1.5,
        power_pool=1.0,
        innovation_prior_ratio=None,
        fusion_adaptation=0.0,
        variance_mix=0.0,
    ):
        super().__init__()
        if power_pool != 1.0 or fusion_adaptation != 0.0:
            raise ValueError("Expected fixed probability pooling")
        self.width = prototypes.shape[1]
        self.semantic_strength = float(semantic_strength)
        self.variance_scale = float(variance_scale)
        self.support_strength = float(support_strength)
        self.shared_mix = float(shared_mix)
        self.innovation_prior_ratio = innovation_prior_ratio
        self.variance_mix = float(variance_mix)
        self.register_buffer("directions", F.normalize(prototypes.float(), dim=-1))
        self.register_buffer("geometry", prototype_graph(prototypes))
        self.register_buffer("relation_graph", graph.float().clone())
        self.register_buffer("prior", prior.float().clone())
        nodes, weights = np.polynomial.hermite.hermgauss(5)
        self.register_buffer("gh_nodes", torch.from_numpy(nodes).float())
        self.register_buffer("gh_weights", torch.from_numpy(weights / math.sqrt(math.pi)).float())

    def gauss_probability(self, mean, variance):
        z = (
            mean.unsqueeze(-1)
            + torch.sqrt(2 * variance.clamp_min(1e-12)).unsqueeze(-1) * self.gh_nodes
        )
        return (z.sigmoid() * self.gh_weights).sum(-1)

    def forward(self, features, raw_logits, mask, external_variance=None):
        observed = mask.bool()
        if not bool(observed.any(1).all()):
            raise ValueError("Every row needs an available view")
        f = torch.where(observed.unsqueeze(-1), features, torch.zeros_like(features))
        ell = torch.where(observed.unsqueeze(-1), raw_logits, torch.zeros_like(raw_logits))
        f = F.normalize(f.float(), dim=-1, eps=1e-8)
        count = observed.sum(1, keepdim=True).to(ell.dtype)
        metric = self.directions.square() * self.width
        shape_variance = (f.square() @ metric.t()).clamp_min(0.05)
        prototype_variance = self.variance_scale * shape_variance
        variance = prototype_variance
        if self.variance_mix > 0:
            if external_variance is None or external_variance.shape != ell.shape:
                raise ValueError("Positive variance_mix requires local semantic variances")
            supplied = torch.where(observed.unsqueeze(-1), external_variance, 0.0)
            variance = (1 - self.variance_mix) * prototype_variance + self.variance_mix * supplied
        local_q = raw_to_posterior_logit(ell).sigmoid()
        support = (local_q - self.prior) @ self.geometry.t()
        log_selector = 2 * torch.tanh(self.support_strength * torch.tanh(support))
        variance = variance * torch.exp(-log_selector)
        precision = torch.where(observed.unsqueeze(-1), variance.clamp_min(1e-8).reciprocal(), 0.0)
        total_precision = precision.sum(1)
        shared_variance = total_precision.reciprocal()
        shared_weights = precision / total_precision.unsqueeze(1)
        shared_mean = (shared_weights * ell).sum(1)
        residual = ell - shared_mean.unsqueeze(1)
        residual = torch.where(observed.unsqueeze(-1), residual, 0.0)
        residual_variance = (variance - shared_variance.unsqueeze(1)).clamp_min(0.0)
        if self.innovation_prior_ratio is not None:
            local_average = (torch.where(observed.unsqueeze(-1), variance, 0.0)).sum(1) / count
            signal_prior = float(self.innovation_prior_ratio) * local_average.unsqueeze(1)
            base_gain = signal_prior / (signal_prior + residual_variance)
            margin = torch.logit(base_gain.clamp(1e-7, 1 - 1e-7))
            kappa = torch.sigmoid(margin)
        else:
            kappa = torch.ones_like(residual)
        private_mean = shared_mean.unsqueeze(1) + kappa * residual
        private_variance = shared_variance.unsqueeze(1) + kappa * residual_variance
        private_weights = F.softmax(
            log_selector.masked_fill(~observed.unsqueeze(-1), float("-inf")), dim=1
        )
        shared_p = self.gauss_probability(shared_mean, shared_variance)
        private_p = self.gauss_probability(private_mean, private_variance)
        private_pool = (private_weights * private_p).sum(1)
        logit = math.log(self.shared_mix / (1 - self.shared_mix))
        alpha = torch.full_like(shared_p, logit).sigmoid().clamp(0.05, 0.95)
        pooled = alpha * shared_p + (1 - alpha) * private_pool
        pooled = pooled.clamp(1e-12, 1 - 1e-7)
        unary = 3 * pooled.log() - torch.log1p(-pooled)
        eta = unary.sigmoid()
        message = self.semantic_strength * ((eta - self.prior) @ self.relation_graph.t())
        logits = unary + message
        return dict(
            weighted_pred=logits.sigmoid(),
            logits=logits,
            shared_weights=shared_weights,
            private_weights=private_weights,
        )
