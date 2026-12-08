"""Loss retention and finite-checkpoint reuse windows."""

import torch


def sample_nll(logits, targets, mask=None):
    """Mean negative log probability over each sample's scored positions."""
    if logits.ndim < 2 or logits.shape[:-1] != targets.shape:
        raise ValueError("Provide next-token logits aligned with their targets.")
    if mask is None:
        mask = torch.ones_like(targets, dtype=torch.bool)
    if mask.shape != targets.shape or mask.dtype != torch.bool or not mask.any(dim=-1).all():
        raise ValueError("Each sequence must have at least one scored token.")
    indices = torch.where(mask, targets, 0)
    losses = -logits.log_softmax(dim=-1).gather(-1, indices[..., None]).squeeze(-1)
    return torch.where(mask, losses, 0).sum(dim=-1) / mask.sum(dim=-1)


def retention_gap(first_loss, later_loss):
    return first_loss - later_loss


def _check_trace(lags, values):
    if lags.ndim != 1 or lags.shape != values.shape:
        raise ValueError("Supply equal one-dimensional checkpoint and value arrays.")


def observed_memorization(lags, gaps, epsilon, horizon):
    """Equation (3), evaluated at every supplied lag in the interval."""
    _check_trace(lags, gaps)
    return bool((gaps[(lags > 0) & (lags <= horizon)] >= epsilon).all())


def observed_retention_window(lags, gaps, epsilon):
    """Equation (4) on a finite trace, including later crossings."""
    _check_trace(lags, gaps)
    eligible = lags[(lags >= 0) & (gaps >= epsilon)]
    return int(eligible.max()) if eligible.numel() else None


def generalization_window(lags, scores, budget):
    _check_trace(lags, scores)
    eligible = (lags > 0) & (lags <= budget)
    if not eligible.any():
        return None
    return int(lags[eligible][scores[eligible].argmax()])


def effective_window(retention, generalization):
    return min(retention, generalization)


def safe_reuse(epoch_length, retention, generalization, epochs, maximum_epochs, *, low_fraction=None):
    safe = epoch_length >= effective_window(retention, generalization) and epochs <= maximum_epochs
    return safe if low_fraction is None else safe and low_fraction > 0


def rollback_gap(unseen_losses, past_losses):
    if unseen_losses.numel() == 0:
        raise ValueError("Rollback requires unseen losses at the same checkpoint.")
    return unseen_losses.mean() - past_losses


def fixed_order_positions(epoch_length, offset, epochs):
    if not 0 <= offset < epoch_length or epochs < 0:
        raise ValueError("The token offset must fit a positive epoch length.")
    return torch.arange(epochs) * epoch_length + offset
