"""Token guard, answer routing and trainable ARB adapters."""

from dataclasses import dataclass
from math import log

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .core import WIDTH, ResidueCore, valid_domain


@dataclass(frozen=True)
class TokenIds:
    digits: tuple[int, ...]
    operators: tuple[int, ...]
    equals: int
    gaps: tuple[int, ...] = ()

    def __post_init__(self):
        entries = self.digits + self.operators + (self.equals,) + self.gaps
        if (
            len(self.digits) != 10 or len(self.operators) != 4
            or min(entries) < 0 or len(set(entries)) != len(entries)
        ):
            raise ValueError("map ten distinct digits, four operators (+ - * /), equals and optional gaps")


@dataclass(frozen=True)
class EquationBatch:
    left: Tensor
    right: Tensor
    op: Tensor
    boundary: Tensor
    syntax: Tensor


def extract_terminal(tokens, vocab, prompt_lengths=None):
    """Recognize the equation ending exactly at each prompt boundary."""
    if tokens.ndim != 2 or tokens.shape[1] == 0 or tokens.dtype != torch.long:
        raise ValueError("expected torch.long input [batch, positive sequence length]")
    batch, length = tokens.shape
    if prompt_lengths is not None and (
        prompt_lengths.shape != (batch,) or prompt_lengths.dtype != torch.long
        or prompt_lengths.device != tokens.device
    ):
        raise ValueError("prompt_lengths must be a torch.long vector on the input device")
    if prompt_lengths is None:
        prompt_lengths = tokens.new_full((batch,), length)
    pos = torch.arange(length, device=tokens.device)[None, :]
    places = torch.arange(WIDTH, device=tokens.device)
    powers = 10 ** places
    digits = tokens[..., None] == tokens.new_tensor(vocab.digits)
    operators = tokens[..., None] == tokens.new_tensor(vocab.operators)
    gap = (tokens[..., None] == tokens.new_tensor(vocab.gaps)).any(dim=-1)
    is_digit = digits.any(dim=-1)
    is_op = operators.any(dim=-1)
    is_eq = tokens == vocab.equals

    def gather(values, cursor):
        return values.gather(1, cursor.clamp(0, length - 1))

    def previous(cursor, skipped):
        return torch.where((pos <= cursor[:, None]) & ~skipped, pos, -1).amax(dim=1)

    def number(cursor):
        end = previous(cursor, gap)
        before = previous(end, is_digit)
        count = end - before
        decimal = gather(digits.long().argmax(dim=-1), end[:, None] - places)
        value = (decimal * powers * (places < count[:, None])).sum(dim=-1)
        return value, before, (1 <= count) & (count <= WIDTH)

    boundary = prompt_lengths - 1
    terminal = (boundary >= 0) & (boundary < length)
    terminal &= gather(is_eq, boundary[:, None]).squeeze(1)
    right, before_right, right_ok = number(boundary - 1)
    op_pos = previous(before_right, gap)
    has_op = (op_pos >= 0) & gather(is_op, op_pos[:, None]).squeeze(1)
    op = gather(operators.long().argmax(dim=-1), op_pos[:, None]).squeeze(1)
    left, before_left, left_ok = number(op_pos - 1)
    start = previous(before_left, gap)
    begins = (start < 0) | ~gather(is_digit | is_op | is_eq, start[:, None]).squeeze(1)
    return EquationBatch(left, right, op, boundary, terminal & right_ok & has_op & left_ok & begins)


@dataclass(frozen=True)
class AnswerRoute:
    results: Tensor
    boundary: Tensor
    digits: Tensor
    lengths: Tensor
    valid: Tensor

    def active(self, length, offset=0):
        """Offsets are global token positions, including during cached generation."""
        positions = torch.arange(offset, offset + length, device=self.results.device)
        step = positions - self.boundary[:, None]
        mask = self.valid[:, None] & (step >= 0) & (step < self.lengths[:, None])
        batch, token = mask.nonzero(as_tuple=True)
        return batch, token, step[batch, token]


class ResidualInjector(nn.Module):
    def __init__(self, hidden, mlp):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(log(0.95 / 0.05)))
        self.mapping = nn.Sequential(nn.Linear(11 * WIDTH, mlp), nn.GELU(), nn.Linear(mlp, hidden))

    def forward(self, hidden, route, offset=0):
        rows, positions, index = route.active(hidden.shape[1], offset)
        if rows.numel() == 0:
            return hidden
        rows_state = hidden[rows, positions]
        result = F.one_hot(route.digits[rows], 10)
        keep = torch.arange(WIDTH, device=hidden.device) < route.lengths[rows, None]
        digits = (result * keep[..., None]).flatten(1)
        position = F.one_hot(index, WIDTH)
        features = torch.cat((digits, position), dim=-1).to(self.gate)
        delta = (self.gate.sigmoid() * self.mapping(features)).to(hidden)
        return hidden.index_put((rows, positions), rows_state + delta)


class GatedHead(nn.Module):
    def __init__(self, base, hidden, vocab_size, rank, alpha=None, *, freeze_base=True):
        super().__init__()
        self.base = base
        if freeze_base:
            self.base.requires_grad_(False)
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, vocab_size, bias=False)
        self.scale = (rank if alpha is None else alpha) / rank
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden, route, offset=0):
        logits = self.base(hidden)
        rows, positions, _ = route.active(hidden.shape[1], offset)
        if rows.numel() == 0:
            return logits
        update = self.scale * self.up(self.down(hidden[rows, positions]))
        return logits.index_put((rows, positions), logits[rows, positions] + update.to(logits))


class ArithmeticResidualBlock(nn.Module):
    """Compute one guarded route and reuse it at the mid and final injection sites."""

    def __init__(self, token_ids, hidden, vocab_size, base_head, *, rank=1, mlp=32,
                 freeze_base=True):
        super().__init__()
        if min(hidden, vocab_size, rank, mlp) < 1:
            raise ValueError("model dimensions must be positive")
        self.token_ids = token_ids
        self.core = ResidueCore()
        self.mid = ResidualInjector(hidden, mlp)
        self.final = ResidualInjector(hidden, mlp)
        self.head = GatedHead(base_head, hidden, vocab_size, rank, freeze_base=freeze_base)

    @torch.no_grad()
    def prepare(self, tokens, prompt_lengths=None):
        equation = extract_terminal(tokens, self.token_ids, prompt_lengths)
        active = equation.syntax & valid_domain(equation.left, equation.right, equation.op)
        indices = active.nonzero(as_tuple=True)[0]
        results = torch.zeros_like(equation.left)
        if indices.numel():
            args = (x[indices] for x in (equation.left, equation.right, equation.op))
            results[indices] = self.core.compute_valid(*args)
        lsf = self.core.digits_lsf(results)
        lengths = (lsf != 0).mul(torch.arange(1, WIDTH + 1, device=tokens.device)).amax(dim=1)
        lengths = lengths.clamp_min(1)
        digit_indices = lengths[:, None] - 1 - torch.arange(WIDTH, device=tokens.device)
        digits = lsf.gather(1, digit_indices.clamp_min(0))
        return AnswerRoute(results, equation.boundary, digits, lengths, active)

    def forward(self, tokens, embed, before_mid, after_mid, final_norm, *, prompt_lengths=None):
        """Compose with a backbone split at the two §3.3 injection sites."""
        route = self.prepare(tokens, prompt_lengths)
        hidden = self.mid(before_mid(embed(tokens)), route)
        hidden = self.final(final_norm(after_mid(hidden)), route)
        return self.head(hidden, route)


def next_token_nll(logits, targets, scored=None):
    """Mean cross entropy over aligned next-token targets and optional mask."""
    if scored is not None:
        logits, targets = logits[scored], targets[scored]
    if targets.numel() == 0:
        return logits.sum()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def staged_loss(fact_nll, arithmetic_nll):
    return 0.75 * fact_nll + 0.25 * arithmetic_nll
