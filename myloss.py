import torch
from torch import nn


def _promote(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _softplus(x):
    return torch.logaddexp(x, x.new_zeros(()))


def raw_to_posterior_logit(x):
    x = _promote(x)
    return x - 2.0 * _softplus(-x)


class _InverseLink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        x = torch.where(a >= 0, a, a / 3.0)
        for _ in range(8):
            error = raw_to_posterior_logit(x) - a
            x = x - error / (1.0 + 2.0 * torch.sigmoid(-x))
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad / (1.0 + 2.0 * torch.sigmoid(-x))


def posterior_to_raw_logit(a):
    return _InverseLink.apply(_promote(a))


class _NegativeRisk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        p = x.sigmoid()
        series = torch.full_like(p, 1.0 / 28.0)
        for k in range(27, 2, -1):
            series = p * series + 1.0 / k
        direct = _softplus(x) - p - 0.5 * p.square()
        ctx.save_for_backward(x)
        return torch.where(p <= 0.25, p.pow(3) * series, direct)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * x.sigmoid().pow(3)


def binary_risk(x, target):
    x = _promote(x)
    y = target.to(x.dtype)
    return y * _softplus(-x) + (1.0 - y) * _NegativeRisk.apply(x)


class Loss(nn.Module):
    def __init__(self, private_aux_weight=1.0, relay_weight=2.0, relay_warmup_epochs=5):
        super().__init__()
        self.private_aux_weight = private_aux_weight
        self.relay_weight = relay_weight
        self.relay_warmup_epochs = relay_warmup_epochs

    def forward(self, out, x_list, label, view_mask, label_mask, epoch=1):
        known = label_mask.bool()
        observed = view_mask.bool().unsqueeze(2)
        pooled = posterior_to_raw_logit(out["semantic_refined_logits"][known])
        fused = binary_risk(pooled, label[known]).sum() / known.sum().clamp_min(1)

        logits = torch.stack(out["pp_logits_list"], dim=1)
        active = known.unsqueeze(1) & observed
        count = active.sum().clamp_min(1)
        targets = label.unsqueeze(1).expand_as(logits)
        values = binary_risk(logits[active], targets[active])
        private = values.new_zeros(logits.shape).masked_scatter(active, values).sum() / count

        relay = fused * 0.0
        relay_count = relay.detach()
        if self.relay_weight:
            weights = out["relay_weight"].detach()
            selected = observed & ~known.unsqueeze(1) & (weights > 0)
            relay_count = selected.sum()
            if selected.any():
                q = out["relay_target"].detach()[selected]
                risk = binary_risk(logits[selected], q)
                relay = (risk * weights[selected].to(risk.dtype)).sum() / count

        ramp = 1.0
        if self.relay_warmup_epochs:
            ramp = min(1.0, max(0.0, epoch / self.relay_warmup_epochs))
        total = fused + self.private_aux_weight * private + ramp * self.relay_weight * relay
        return total, dict(fused=fused, private=private, relay=relay, relay_count=relay_count)
