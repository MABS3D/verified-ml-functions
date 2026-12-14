"""LoopMax finite probability laws and one-block reference verification."""
import torch
from torch.nn import functional as F


def recur(u, f, inject, depth):
    h = u
    for _ in range(depth):
        h = f(inject(h, u))
    return h


def tokens(x, mask, width):
    if width < 1:
        raise ValueError("positive block width required")
    return F.pad(x.unsqueeze(-1), (0, width-1), value=mask)


def attention(q, prefix_k, prefix_v, k, v):
    return F.scaled_dot_product_attention(q, torch.cat([prefix_k, k], -2),
                                          torch.cat([prefix_v, v], -2))


def block_loss(p, logits, targets, weight=.1, gamma=7.):
    logq = logits.log_softmax(-1)
    ce = -logq.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    loss = weight*ce+(1-weight)*(p.detach()-logq.exp()).abs().sum(-1)
    j = torch.arange(loss.shape[-1], dtype=loss.dtype, device=loss.device)
    return (loss*torch.exp(-j/gamma)).sum(-1)


def accept(p, q):
    positive = q > 0
    return torch.where(positive, (p/torch.where(positive, q, 1.)).clamp_max(1), 0.)


def residual(p, q):
    r = (p-q).relu()
    z = r.sum(-1, keepdim=True)
    return r/torch.where(z > 0, z, 1.)


def verify_mass(incoming, p, law):
    kept = incoming*accept(p, law)
    return kept+(incoming-kept).sum(-1, keepdim=True)*residual(p, law)


def suffix_mass(q, s, p, *, by_origin=False):
    """First position after a successful threshold gate. The default assigns
    the shallow marginal to both paths, as in the released sampler.
    by_origin=True is a diagnostic of an ambiguous reading of section 4.2.
    """
    retained = q*accept(s, q)
    corrected = (q-retained).sum(-1, keepdim=True)*residual(s, q)
    return verify_mass(retained, p, q if by_origin else s)+verify_mass(corrected, p, s)


def suffix_laws(q, s, threshold, passed):
    if not 0 <= threshold <= len(q) or q.shape != s.shape:
        raise ValueError("invalid threshold or laws")
    return torch.cat((q[:threshold], s[threshold:])) if passed else q


def verify(tokens, q, p, generator=None):
    """Return accepted count and a replacement or bonus. One sequence."""
    if q.ndim != 2 or tokens.shape != (len(q),) or p.shape != (len(q)+1, q.size(-1)):
        raise ValueError("one proposal row per token and one additional target row required")
    for j, token in enumerate(tokens):
        if q[j, token] <= 0:
            raise ValueError("impossible token under proposal")
        if torch.rand((), device=p.device, generator=generator) >= accept(p[j, token], q[j, token]):
            return j, torch.multinomial(residual(p[j], q[j]), 1, generator=generator).squeeze(0)
    return len(q), torch.multinomial(p[-1], 1, generator=generator).squeeze(0)


def verify_cost(blocks, shallow, depth):
    if not 0 < shallow <= depth or blocks < 1:
        raise ValueError("invalid depths")
    return blocks*shallow+depth-shallow


def rejection(p, q):
    return (p-q).relu().sum(-1)


def performance(blocks, shallow, depth, tokens, rounds, seconds):
    return blocks*depth/verify_cost(blocks, shallow, depth), tokens/rounds, tokens/seconds
