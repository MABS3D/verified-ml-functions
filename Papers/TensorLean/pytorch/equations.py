"""TensorLean finite traces and real-valued references, not a PTX interpreter."""
import torch


def phases(arrivals, quota, transferred, expected, parity, commits, pending):
    flips = (parity[1:] != parity[:-1]).long().cumsum(0)
    wait = torch.cat((-parity[:1].long(), flips-parity[0].long()))
    return arrivals//quota, transferred//expected, wait, commits, commits-pending


def occurrence(start, slot, k):
    return start+k//2+(slot < k % 2).long()


def ranks(bound, i, step, remaining, pending, multiplier, offset):
    if step <= 0:
        raise ValueError("positive loop increment required")
    loop = (bound-i+step-1).clamp_min(0)//step
    return loop, 2*remaining.sum(-1)+pending, multiplier*loop+offset


def check_trace(po, sync, conflict, rank):
    edges = po | sync
    ordered = edges.clone()
    for k in range(len(edges)):
        ordered = ordered | (ordered[:, k, None] & ordered[None, k, :])
    lowers = (rank[:, None] > rank[None, :]) | ~edges
    race = conflict & ~(ordered | ordered.T)
    return ordered, lowers.all(), race


def obligations(ext, internal, rely, guarantee):
    predecessors = lambda mask: (guarantee[None, :] | ~mask.T).all(-1)
    return (~(rely & predecessors(internal)) | guarantee).all(), (~predecessors(ext) | rely).all()


def four_lanes(a, b):
    parts = torch.stack([a[..., i::4] @ b[..., i::4, :] for i in range(4)])
    lane = torch.arange(4, device=a.device)
    for mask in (1, 2):
        parts = parts+parts[lane ^ mask]
    return parts


def rotate(x, y, c, s):
    return x*c-y*s, y*c+x*s


def fold(a, b, x):
    for ai, bi in zip(a, b):
        x = ai*x+bi
    return x


def closed(a, b, x):
    return x*a.prod(0)+sum(b[i]*a[i+1:].prod(0) for i in range(len(b)))


def online(m, z, tile):
    u = torch.maximum(m, tile.amax(-1, keepdim=True))
    return u, z*torch.exp(m-u)+torch.exp(tile-u).sum(-1, keepdim=True)


def magnitude(lo, hi):
    return torch.maximum(lo.abs(), hi.abs())


def round_bound(a, r, u):
    return (1+u)*a, (1+u)*r+u


def bound(op, x, y=None, u=2.**-24):
    ax, rx, sx = x
    if op == "convert":
        return round_bound(ax, rx, u)
    if op == "ex2":
        return round_bound(0, ax+rx*sx, u)
    ay, ry, sy = y
    if op in ("add", "sub"):
        return round_bound(ax+rx*sx+ay+ry*sy, 0, u)
    if op == "mul":
        return round_bound(ax*sy*(1+ry)+ay*sx*(1+rx)+ax*ay, rx+ry+rx*ry, u)
    raise ValueError(op)


def allclose(x, y, atol, rtol, scale=None):
    return (x-y).abs() <= atol+rtol*(y.abs() if scale is None else scale)


def ranges(x, y):
    lx, hx = x
    ly, hy = y
    corners = torch.stack((lx*ly, lx*hy, hx*ly, hx*hy))
    return (lx-hy, hx-ly), (corners.amin(0), corners.amax(0))


def last_write(memory, updates):
    for mask, value in updates:
        memory = torch.where(mask, value, memory)
    return memory


def oracle(order, groups, g, p):
    return order[:, p] & (groups != g)
