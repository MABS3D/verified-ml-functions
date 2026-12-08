"""Pools, probes and four-cell decisions for frozen-model RAG features."""

import unicodedata

import torch
from torch import nn
from torch.nn import functional as F


def alias_match(answer, aliases):
    def tokens(text):
        text = unicodedata.normalize("NFKC", text).casefold()
        return "".join(char for char in text if not unicodedata.category(char).startswith("P")).split()

    predicted = tokens(answer)
    for alias in aliases:
        gold = tokens(alias)
        if gold and any(predicted[i:i + len(gold)] == gold for i in range(len(predicted) - len(gold) + 1)):
            return True
    return False


def pooled_conditional(hidden, reasoning_mask):
    """Pool the reasoning span per trace first, then weight all traces equally."""
    if hidden.ndim < 3 or hidden.shape[:-1] != reasoning_mask.shape or reasoning_mask.dtype != torch.bool:
        raise ValueError("Provide hidden states for [..., traces, tokens, width] and a Boolean mask.")
    counts = reasoning_mask.sum(dim=-1, keepdim=True)
    if not counts.numel() or (counts == 0).any():
        raise ValueError("Each side needs at least one trace with a nonempty reasoning span.")
    per_trace = torch.where(reasoning_mask[..., None], hidden, 0).sum(dim=-2) / counts
    return per_trace.mean(dim=-2)


def paired_features(prior, pk, ck):
    if prior.shape[:-1] != pk.shape[:-1] or pk.shape != ck.shape:
        raise ValueError("Prior and both conditional states must align by example.")
    return torch.cat((prior, pk, prior, ck), dim=-1)


class ReliabilityProbes(nn.Module):
    """Two independent Table 4 classifiers with one training-fitted input normalization."""

    def __init__(self, feature_width):
        super().__init__()
        self.register_buffer("center", torch.zeros(feature_width))
        self.register_buffer("scale", torch.ones(feature_width))
        self.pk_probe = self._head(feature_width)
        self.ck_probe = self._head(feature_width)

    @staticmethod
    def _head(width):
        return nn.Sequential(
            nn.Linear(width, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1),
        )

    @torch.no_grad()
    def fit_standardization(self, training_features):
        if training_features.ndim != 2 or not training_features.shape[0] or (
            training_features.shape[1] != self.center.numel()
        ):
            raise ValueError("Provide a nonempty matrix of training features of the probe's width.")
        x = training_features.to(self.center)
        self.center.copy_(x.mean(dim=0))
        scale = x.std(dim=0, correction=0)
        self.scale.copy_(torch.where(scale == 0, 1, scale))

    def forward(self, features):
        normalized = (features - self.center) / self.scale
        return torch.cat((self.pk_probe(normalized), self.ck_probe(normalized)), dim=-1)

    def beliefs(self, features):
        return self(features).sigmoid()


def independent_probe_losses(logits, labels):
    if logits.shape != labels.shape or logits.ndim != 2 or logits.shape[1] != 2 or not logits.numel():
        raise ValueError("Supply two logits and two correctness labels per example.")
    return F.binary_cross_entropy_with_logits(logits, labels.to(logits), reduction="none").mean(dim=0)


def choose_side(beliefs, threshold, *, abstain=True, prefer_pk=True):
    """Return 0 for abstention, 1 for PK, and 2 for CK."""
    if beliefs.ndim == 0 or beliefs.shape[-1] != 2:
        raise ValueError("Each item must have a PK and a CK belief.")
    pk, ck = beliefs.unbind(-1)
    choice = torch.where(pk >= ck if prefer_pk else pk > ck, 1, 2)
    if abstain:
        return torch.where(torch.maximum(pk, ck) >= threshold, choice, 0)
    return choice


def selective_metrics(labels, choices):
    """Appendix A.3 when the returned answer is one of the two source candidates."""
    if (
        labels.ndim != 2 or labels.shape[1] != 2 or labels.dtype != torch.bool
        or not labels.numel() or choices.shape != labels.shape[:1]
        or not ((choices == 0) | (choices == 1) | (choices == 2)).all()
    ):
        raise ValueError("Supply Boolean PK/CK correctness and one encoded decision per item.")
    pk, ck = labels.unbind(-1)
    accepted = choices != 0
    correct = ((choices == 1) & pk) | ((choices == 2) & ck)
    wrong = accepted & ~correct
    neither = ~(pk | ck)
    abstained = ~accepted
    both_abstain = (neither & abstained).sum()
    f1_denominator = neither.sum() + abstained.sum()

    def accuracy_on(group):
        return correct[group].to(torch.float64).mean() if group.any() else None

    cf, kf = accuracy_on(~pk & ck), accuracy_on(pk & ~ck)
    return {
        "accuracy": correct.sum() / choices.numel(),
        "context_faithfulness": cf,
        "knowledge_faithfulness": kf,
        "macro_faithfulness": (cf + kf) / 2 if cf is not None and kf is not None else None,
        "score": (correct.sum() - wrong.sum()) / choices.numel(),
        "coverage": accepted.sum() / choices.numel(),
        "risk": wrong.sum() / accepted.sum() if accepted.any() else None,
        "abstention_f1": 2 * both_abstain / f1_denominator if f1_denominator else None,
    }
