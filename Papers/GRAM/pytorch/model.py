"""GRAM recurrence, image and token frontends, and training/inference loops."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .objectives import (
    DiagonalGaussian, act_q_loss, balanced_kl, diagonal_kl, halt_bce, lprm_loss,
    scored_tokens, surrogate_loss,
)


@dataclass(frozen=True)
class ImageConfig:
    height: int = 28
    width: int = 28
    channels: int = 1
    patch: int = 2
    groups: int = 32


@dataclass(frozen=True)
class GRAMConfig:
    vocab_size: int
    seq_len: int
    dim: int = 512
    attention_heads: int = 8
    ffn_dim: int = 512
    blocks: int = 2
    register_tokens: int = 16
    puzzle_ids: int = 1
    refinements: int = 4
    transitions: int = 3
    supervision: int = 16
    noise_dim: int | None = None
    noise_on_registers: bool = False
    sudoku_mlp: bool = False
    image: ImageConfig | None = None
    beta: float = 0.1
    kl_balance: float = 0.8
    ignore_index: int | None = 0
    lprm_weight: float = 0.0
    placement: str = "high"
    low_kl: str = "last"
    guidance: str = "residual"

    def __post_init__(self):
        sizes = (
            self.vocab_size, self.seq_len, self.dim, self.attention_heads, self.ffn_dim,
            self.blocks, self.register_tokens, self.puzzle_ids, self.refinements,
            self.transitions, self.supervision,
        )
        if min(sizes) < 1 or (self.noise_dim is not None and self.noise_dim < 1):
            raise ValueError("model dimensions and recursion budgets must be positive")
        if not self.sudoku_mlp and self.dim % (2 * self.attention_heads):
            raise ValueError("RoPE needs an even number of coordinates in each attention head")
        if self.image is not None:
            i = self.image
            if (
                min(i.height, i.width, i.channels, i.patch, i.groups) < 1
                or i.height % i.patch or i.width % i.patch
                or self.seq_len != i.height * i.width * i.channels
                or self.dim % (2 * i.groups) or self.vocab_size != 3
            ):
                raise ValueError("image geometry, group count and binary vocabulary must match")
        if self.placement not in {"high", "last-low", "every-low"}:
            raise ValueError("unknown stochastic transition placement")
        if self.low_kl not in {"last", "mean"}:
            raise ValueError("low_kl must be 'last' or 'mean'")
        if self.guidance not in {"residual", "stochastic-only", "mean-only", "deterministic", "direct"}:
            raise ValueError("unknown guidance variant")
        if self.beta < 0 or self.lprm_weight < 0 or not 0 <= self.kl_balance <= 1:
            raise ValueError("invalid loss coefficients")

    @property
    def content_len(self):
        if self.image is None:
            return self.seq_len
        i = self.image
        return (i.height // i.patch) * (i.width // i.patch)


class SwiGLU(nn.Module):
    def __init__(self, source, hidden, target):
        super().__init__()
        self.up_gate = nn.Linear(source, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, target, bias=False)

    def forward(self, x):
        gate, up = self.up_gate(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


def _rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-5)


class RotaryAttention(nn.Module):
    def __init__(self, dim, heads, length):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        half = self.head_dim // 2
        inv_freq = 10_000 ** (-torch.arange(half).float() / half)
        angles = torch.arange(length).float()[:, None] * inv_freq
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def _rope(self, x):
        a, b = x.chunk(2, dim=-1)
        cos, sin = self.cos[:x.shape[-2]].to(x), self.sin[:x.shape[-2]].to(x)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    def forward(self, x):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim).unbind(dim=2)
        q, k, v = (s.transpose(1, 2) for s in (q, k, v))
        y = F.scaled_dot_product_attention(self._rope(q), self._rope(k), v)
        return self.out(y.transpose(1, 2).reshape(batch, length, dim))


class CoreBlock(nn.Module):
    def __init__(self, config, length):
        super().__init__()
        self.spatial_mlp = config.sudoku_mlp
        if self.spatial_mlp:
            self.mix = SwiGLU(length, config.ffn_dim, length)
        else:
            self.mix = RotaryAttention(config.dim, config.attention_heads, length)
        self.ff = SwiGLU(config.dim, config.ffn_dim, config.dim)

    def forward(self, x):
        if self.spatial_mlp:
            transposed = x.transpose(-1, -2)
            x = _rms(transposed + self.mix(transposed)).transpose(-1, -2)
        else:
            x = _rms(x + self.mix(x))
        return _rms(x + self.ff(x))


class PatchFrontend(nn.Module):
    def __init__(self, image, dim, vocab):
        super().__init__()
        h = dim // 2
        p = image.patch
        self.image = image
        self.vocab = vocab
        self.conv = nn.Sequential(
            nn.Conv2d(image.channels, h, 5, padding=2), nn.SiLU(), nn.GroupNorm(image.groups, h),
            nn.Conv2d(h, h, 5, padding=2), nn.SiLU(), nn.GroupNorm(image.groups, h),
        )
        self.project = nn.Linear(h * p * p, dim)
        self.unproject = nn.Linear(dim, image.channels * p * p * vocab)

    def encode(self, tokens):
        i = self.image
        pixels = tokens.reshape(-1, i.channels, i.height, i.width).to(self.project.weight)
        fmap = self.conv(2 * (pixels - 1) - 1)
        return self.project(F.unfold(fmap, kernel_size=i.patch, stride=i.patch).transpose(1, 2))

    def decode(self, features):
        i = self.image
        patches = self.unproject(features).transpose(1, 2)
        grid = F.fold(
            patches, (i.height, i.width), kernel_size=i.patch, stride=i.patch
        ).reshape(-1, i.channels, self.vocab, i.height, i.width)
        return grid.permute(0, 1, 3, 4, 2).reshape(features.shape[0], -1, self.vocab)


@dataclass(frozen=True)
class State:
    high: Tensor
    low: Tensor

    def detach(self):
        return State(self.high.detach(), self.low.detach())

    def select(self, index):
        return State(self.high.index_select(0, index), self.low.index_select(0, index))

    def replace(self, index, state):
        return State(
            self.high.index_copy(0, index, state.high),
            self.low.index_copy(0, index, state.low),
        )


@dataclass(frozen=True)
class NoiseDraw:
    prior: DiagonalGaussian
    posterior: DiagonalGaussian | None
    sample: Tensor


@dataclass(frozen=True)
class Segment:
    carry: State
    logits: Tensor
    q_values: Tensor
    ce: Tensor
    kl: Tensor
    correct: Tensor
    value_loss: Tensor | None


@dataclass(frozen=True)
class Prediction:
    selected: Tensor
    candidates: Tensor
    steps: Tensor
    scores: Tensor | None = None


def majority_vote(candidates):
    """Vote on whole outputs. A tie is resolved by the earliest candidate."""
    if candidates.ndim != 3 or candidates.shape[1] == 0:
        raise ValueError("expected candidates [batch, positive width, length]")
    if candidates.shape[1] == 1 or candidates.shape[0] == 0:
        return candidates[:, 0]
    voted = []
    for answers in candidates:
        _, index, counts = torch.unique(answers, dim=0, return_inverse=True, return_counts=True)
        voted.append(answers[counts[index].argmax()])
    return torch.stack(voted)


class GRAM(nn.Module):
    def __init__(self, config: GRAMConfig):
        super().__init__()
        self.config = c = config
        n = c.content_len + c.register_tokens
        r = c.dim if c.noise_dim is None else c.noise_dim
        self.register_embeddings = nn.Embedding(c.puzzle_ids, c.register_tokens * c.dim)
        nn.init.zeros_(self.register_embeddings.weight)
        self.patch = None if c.image is None else PatchFrontend(c.image, c.dim, c.vocab_size)
        if self.patch is None:
            self.tokens = nn.Embedding(c.vocab_size, c.dim)
            nn.init.normal_(self.tokens.weight, std=1 / sqrt(c.dim))
            self.decoder = SwiGLU(c.dim, c.ffn_dim, c.vocab_size)
        self.core = nn.Sequential(*(CoreBlock(c, n) for _ in range(c.blocks)))
        self.prior_head = SwiGLU(c.dim, c.ffn_dim, 2 * r)
        target_dim = c.vocab_size if self.patch is None else c.dim
        self.posterior_head = SwiGLU(c.dim + target_dim, c.ffn_dim, 2 * r)
        self.noise_projection = nn.Identity() if c.noise_dim is None else nn.Linear(r, c.dim)
        self.halt_head = nn.Linear(c.dim, 2)
        self.value_head = nn.Linear(c.dim, 1) if c.lprm_weight else None
        self.register_buffer("initial_high", torch.randn(c.dim))
        self.register_buffer("initial_low", torch.randn(c.dim))

    def encode(self, inputs, puzzle_ids=None):
        c = self.config
        if inputs.ndim != 2 or inputs.shape[1] != c.seq_len or not inputs.shape[0]:
            raise ValueError("inputs must have shape [positive batch, configured sequence length]")
        if puzzle_ids is None:
            puzzle_ids = torch.zeros(inputs.shape[0], dtype=torch.long, device=inputs.device)
        if puzzle_ids.shape != (inputs.shape[0],):
            raise ValueError("puzzle_ids must have shape [batch]")
        prefix = self.register_embeddings(puzzle_ids).reshape(-1, c.register_tokens, c.dim)
        features = self.tokens(inputs.long()) if self.patch is None else self.patch.encode(inputs)
        return sqrt(c.dim) * torch.cat((prefix, features), dim=1)

    def target_features(self, target):
        c = self.config
        labels = target.long()
        if c.ignore_index is not None and not 0 <= c.ignore_index < c.vocab_size:
            labels = labels.masked_fill(labels == c.ignore_index, 0)
        if self.patch is None:
            features = F.one_hot(labels, c.vocab_size).to(self.initial_high)
        else:
            features = self.patch.encode(labels)
        if c.noise_on_registers:
            prefix = features.new_zeros(features.shape[0], c.register_tokens, features.shape[-1])
            features = torch.cat((prefix, features), dim=1)
        return features

    def initial_state(self, embedding):
        return State(
            self.initial_high.to(embedding).expand_as(embedding),
            self.initial_low.to(embedding).expand_as(embedding),
        )

    def _noise_features(self, u):
        return u if self.config.noise_on_registers else u[:, self.config.register_tokens:]

    def prior(self, u):
        stats = self.prior_head(self._noise_features(u))
        return self._distribution(stats)

    def _distribution(self, stats):
        if stats.dtype in (torch.float16, torch.bfloat16):
            stats = stats.float()
        mean, log_var = stats.chunk(2, dim=-1)
        if self.config.guidance == "stochastic-only":
            mean = torch.zeros_like(mean)
        return DiagonalGaussian(mean, log_var)

    def inject(self, u, sample):
        c = self.config
        addition = self.noise_projection(sample.to(u))
        proposal = self._noise_features(u)
        high = addition if c.guidance == "direct" else proposal + addition
        if not c.noise_on_registers:
            high = torch.cat((u[:, :c.register_tokens], high), dim=1)
        return high

    def _draw(self, u, target_features, standard, generator):
        if self.config.guidance == "deterministic":
            return u, None
        p = self.prior(u)
        q = None
        if target_features is not None:
            feature = self._noise_features(u)
            q = self._distribution(self.posterior_head(torch.cat((feature, target_features.to(feature)), dim=-1)))
        chosen = p if q is None else q
        sample = (
            chosen.mean if self.config.guidance == "mean-only"
            else chosen.rsample(standard, generator=generator)
        )
        return self.inject(u, sample), NoiseDraw(p, q, sample)

    def proposal(self, state, embedding):
        """Unperturbed proposal for the default high-level placement."""
        low = state.low
        for _ in range(self.config.refinements):
            low = self.core(low + state.high + embedding)
        return State(self.core(state.high + low), low)

    def transition(self, state, embedding, target_features=None, *, standards=None, generator=None):
        """Equation (6)–(9). Omitting the target selects the prior."""
        c = self.config
        count = c.refinements if c.placement == "every-low" else 1
        if standards is not None and standards.shape[0] != count:
            raise ValueError("standards must supply one innovation per stochastic draw")
        if c.placement == "high":
            u = self.proposal(state, embedding)
            standard = None if standards is None else standards[0]
            high, draw = self._draw(u.high, target_features, standard, generator)
            return State(high, u.low), () if draw is None else (draw,)
        low = state.low
        draws = []
        i = 0
        for k in range(c.refinements):
            low = self.core(low + state.high + embedding)
            if c.placement == "every-low" or k + 1 == c.refinements:
                standard = None if standards is None else standards[i]
                low, draw = self._draw(low, target_features, standard, generator)
                i += 1
                if draw is not None:
                    draws.append(draw)
        return State(self.core(state.high + low), low), tuple(draws)

    def decode(self, state):
        features = state.high[:, self.config.register_tokens:]
        return self.decoder(features) if self.patch is None else self.patch.decode(features)

    def halt_values(self, state):
        return self.halt_head(state.high[:, 0])

    def value(self, state):
        if self.value_head is None:
            raise ValueError("enable a value head with lprm_weight > 0")
        features = state.high[:, self.config.register_tokens:]
        return self.value_head(features.mean(dim=1)).squeeze(-1).sigmoid()

    def training_segment(self, inputs, target, carry=None, *, puzzle_ids=None,
                         transitions=None, standards=None, generator=None):
        c = self.config
        depth = c.transitions if transitions is None else transitions
        if depth < 1 or (standards is not None and standards.shape[0] != depth):
            raise ValueError("one or more transitions are required")
        embedding = self.encode(inputs, puzzle_ids)
        target_features = self.target_features(target)
        state = self.initial_state(embedding) if carry is None else carry.detach()
        states = []
        with torch.no_grad():
            for t in range(depth - 1):
                noise = None if standards is None else standards[t]
                state, _ = self.transition(state, embedding, target_features,
                                           standards=noise, generator=generator)
                states.append(state)
        noise = None if standards is None else standards[depth - 1]
        state, draws = self.transition(state, embedding, target_features,
                                       standards=noise, generator=generator)
        logits = self.decode(state)
        losses, keep, correct = scored_tokens(logits, target, c.ignore_index)
        ce = losses.sum(dim=1) / keep.sum(dim=1).clamp_min(1)
        kl = ce.new_zeros(ce.shape)
        if draws and c.guidance != "mean-only":
            scored_draws = draws if c.low_kl == "mean" else draws[-1:]
            kl = torch.stack([
                balanced_kl(d.posterior, d.prior, c.kl_balance).sum(dim=-1).mean(dim=-1)
                for d in scored_draws
            ]).mean(dim=0)
        value_loss = None
        if self.value_head is not None:
            values = torch.stack([self.value(z) for z in (*states, state)], dim=-1)
            value_loss = lprm_loss(values, correct)
        return Segment(state, logits, self.halt_values(state), ce, kl, correct, value_loss)

    def full_elbo(self, inputs, target, *, puzzle_ids=None, supervision=None,
                  samples=1, generator=None):
        """Monte Carlo Eq. (13) with analytic conditional KL and summed token log likelihood."""
        c = self.config
        steps = c.supervision if supervision is None else supervision
        if steps < 1 or samples < 1:
            raise ValueError("positive depth and sample count are required")
        if c.guidance not in {"residual", "stochastic-only", "direct"}:
            raise ValueError("the stochastic ELBO requires a Gaussian variant")
        embedding = self.encode(inputs, puzzle_ids).repeat_interleave(samples, dim=0)
        labels = target.repeat_interleave(samples, dim=0)
        target_features = self.target_features(labels)
        state = self.initial_state(embedding)
        costs = []
        for _ in range(steps * c.transitions):
            state, draws = self.transition(state, embedding, target_features, generator=generator)
            costs.extend(diagonal_kl(d.posterior, d.prior).sum(dim=(-1, -2)) for d in draws)
        losses, _, _ = scored_tokens(self.decode(state), labels, c.ignore_index)
        elbo = -losses.sum(dim=1) - torch.stack(costs).sum(dim=0)
        return elbo.reshape(inputs.shape[0], samples).mean(dim=1)

    @torch.no_grad()
    def predict(self, inputs, *, puzzle_ids=None, width=1, supervision=None, act=None,
                selector="vote", generator=None):
        """Algorithm 2, with optional per-path ACT and LPRM selection."""
        c = self.config
        depth = c.supervision if supervision is None else supervision
        if width < 1 or depth < 1 or act not in {None, "single", "double"}:
            raise ValueError("invalid inference width, depth or halting mode")
        if selector not in {"vote", "lprm"}:
            raise ValueError("selector must be 'vote' or 'lprm'")
        e = self.encode(inputs, puzzle_ids).repeat_interleave(width, dim=0)
        state = self.initial_state(e)
        steps = torch.zeros(e.shape[0], device=e.device, dtype=torch.long)
        active = torch.arange(e.shape[0], device=e.device)
        for _ in range(depth):
            z = state.select(active)
            active_embedding = e.index_select(0, active)
            for _ in range(c.transitions):
                z, _ = self.transition(z, active_embedding, generator=generator)
            state = state.replace(active, z)
            steps.index_add_(0, active, torch.ones_like(active))
            if act is not None:
                q = self.halt_values(z)
                stop = q[:, 0] > (0 if act == "single" else q[:, 1])
                active = active[~stop]
                if active.numel() == 0:
                    break
        answers = self.decode(state).argmax(dim=-1).reshape(inputs.shape[0], width, c.seq_len)
        scores = None
        if selector == "vote":
            selected = majority_vote(answers)
        else:
            scores = self.value(state).reshape(inputs.shape[0], width)
            selected = answers[torch.arange(inputs.shape[0], device=e.device), scores.argmax(dim=1)]
        return Prediction(selected, answers, steps.reshape(inputs.shape[0], width), scores)

    def forward(self, inputs, *, puzzle_ids=None, generator=None):
        return self.predict(inputs, puzzle_ids=puzzle_ids, width=1, generator=generator).selected

    def generate(self, count, blank_token=1, *, generator=None, supervision=None):
        """Generate from a fixed blank input on the model's device."""
        blank = torch.full((count, self.config.seq_len), blank_token,
                           dtype=torch.long, device=self.initial_high.device)
        return self.predict(blank, generator=generator, supervision=supervision).selected


def train_batch(model, optimizer, inputs, target, *, puzzle_ids=None,
                act="single", generator=None, ema=None):
    """Algorithm 1 with one optimizer step per segment and carried, detached states."""
    if act not in {None, "single", "double"}:
        raise ValueError("invalid halting mode")
    c = model.config
    state = None
    active = torch.arange(inputs.shape[0], device=inputs.device)
    losses = []
    for step in range(c.supervision):
        x, y = inputs[active], target[active]
        ids = None if puzzle_ids is None else puzzle_ids[active]
        segment = model.training_segment(x, y, state, puzzle_ids=ids, generator=generator)
        q = segment.q_values
        if act == "double":
            last = step + 1 == c.supervision
            with torch.no_grad():
                next_q = torch.zeros_like(q) if last else model.training_segment(
                    x, y, segment.carry, puzzle_ids=ids, generator=generator
                ).q_values
            halt_loss = act_q_loss(q, segment.correct, next_q)
            stopped = q[:, 0] > q[:, 1]
        elif act == "single":
            halt_loss = halt_bce(q[:, 0], segment.correct)
            stopped = q[:, 0] > 0
        else:
            halt_loss = torch.zeros_like(segment.ce)
            stopped = torch.zeros_like(segment.correct)
        objective = surrogate_loss(segment.ce, segment.kl, halt_loss, c.beta)
        if segment.value_loss is not None:
            objective = objective + c.lprm_weight * segment.value_loss
        loss = objective.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update_parameters(model)
        losses.append(loss.detach())
        keep = (~stopped).nonzero(as_tuple=True)[0]
        if not keep.numel():
            break
        active, state = active[keep], segment.carry.detach().select(keep)
    return torch.stack(losses)
