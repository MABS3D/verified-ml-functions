"""Inizializzazione della rete residua gaussiana di CompleteP v4, equazioni 8–13."""
import argparse
import json
import math
from pathlib import Path

import torch


def _scale(depth, alpha, sigma):
    if not isinstance(depth, int) or depth < 1:
        raise ValueError("la profondità deve essere un intero positivo")
    if not math.isfinite(alpha) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("alpha deve essere finito e sigma non negativo e finito")
    return sigma * depth ** (-alpha)


def _matrix_inputs(h, w):
    if h.ndim < 1 or h.shape[-1] < 1 or w.shape != h.shape + h.shape[-1:]:
        raise ValueError("richiesti uno stato di larghezza N e una matrice N per N per esempio")
    if not h.is_floating_point() or h.device != w.device or h.dtype != w.dtype:
        raise ValueError("stato e matrice devono avere lo stesso dispositivo e tipo reale")


def matrix_step(h, w, c, phi=torch.relu):
    """w contiene normali standard. La scala del peso fisico è sigma / sqrt(N)."""
    _matrix_inputs(h, w)
    p = phi(h)
    return h + (c / math.sqrt(h.shape[-1])) * (w @ p.unsqueeze(-1)).squeeze(-1)


def innovations_from_matrix(h, w, phi=torch.relu):
    """Proiezione normalizzata delle righe, compreso il caso di attivazione nulla."""
    _matrix_inputs(h, w)
    p = phi(h)
    norm = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
    raw = (w @ p.unsqueeze(-1)).squeeze(-1)
    # La prima colonna di una matrice fresca resta indipendente dal passato.
    return torch.where(norm > 0, raw / torch.where(norm > 0, norm, 1.), w[..., 0])


def noise_step(h, z, c, phi=torch.relu):
    if h.ndim < 1 or h.shape[-1] < 1 or h.shape != z.shape or h.dtype != z.dtype or h.device != z.device or not h.is_floating_point():
        raise ValueError("serve un'innovazione reale per neurone sullo stesso dispositivo")
    rms = torch.linalg.vector_norm(phi(h), dim=-1, keepdim=True) / math.sqrt(h.shape[-1])
    return h + c * rms * z


def trajectory(z, initial_std, sigma, alpha, phi=torch.relu):
    """z ha forma [..., neuroni, profondità + 1]. La colonna zero inizializza h."""
    if z.ndim < 2 or z.shape[-2] < 1 or not z.is_floating_point() or not math.isfinite(initial_std) or initial_std < 0:
        raise ValueError("inizializzazione non valida")
    depth = z.shape[-1] - 1
    c = _scale(depth, alpha, sigma)
    h = initial_std * z[..., 0]
    states = [h]
    for j in range(1, depth + 1):
        h = noise_step(h, z[..., j], c, phi)
        states.append(h)
    return torch.stack(states, dim=-1)


def relu_moments(initial_std, sigma, alpha, depth):
    c = _scale(depth, alpha, sigma)
    if not math.isfinite(initial_std) or initial_std < 0:
        raise ValueError("deviazione standard iniziale non valida")
    # L'esponente di H^j è j, con j=0 prima di qualsiasi blocco.
    return [initial_std**2 * (1 + c*c/2)**j for j in range(depth+1)]


def centered_weights(depth, *, device="cpu", dtype=torch.float64):
    if not isinstance(depth, int) or depth < 1:
        raise ValueError("profondità non valida")
    return (2*torch.arange(depth, device=device, dtype=dtype) + 1 - depth)/depth


@torch.no_grad()
def experiment(device, *, seed=41012, replicas=128):
    # Stesse innovazioni nei prefissi di larghezza crescente, indipendenti fra repliche.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.float64
    depth, s, sigma, alpha = 6, 0.8, 1.15, 0.5
    widths = (32, 128, 512, 2048, 8192)
    truth = relu_moments(s, sigma, alpha, depth)
    z = torch.randn(replicas, widths[-1], depth+1, generator=gen, dtype=dtype).to(device)
    rows = []
    for n in widths:
        paths = trajectory(z[:, :n], s, sigma, alpha)
        energy = paths[..., -1].square().mean(-1)
        err = energy-truth[-1]
        rows.append(dict(width=n, mean=float(energy.mean()), standard_error=float(energy.std()/math.sqrt(replicas)),
                         rms_error=float(err.square().mean().sqrt())))
    n = 32
    raw = s*z[:, :n, 0]
    compressed = raw.clone()
    maximum = 0.
    c = _scale(depth, alpha, sigma)
    for _ in range(depth):
        w = torch.randn(replicas, n, n, generator=gen, dtype=dtype).to(device)
        innovation = innovations_from_matrix(raw, w)
        raw = matrix_step(raw, w, c)
        compressed = noise_step(compressed, innovation, c)
        maximum = max(maximum, float((raw-compressed).abs().max()))
    return dict(seed=seed, replicas=replicas, device=str(device), dtype=str(dtype), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(device) if torch.device(device).type=="cuda" else None,
                depth=depth, initial_std=s, sigma=sigma, alpha=alpha, predicted=truth, empirical=rows,
                explicit_matrix_width=n, max_paired_coordinate_error=maximum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=41012)
    a = p.parse_args()
    msg = json.dumps(experiment(a.device, seed=a.seed), ensure_ascii=False, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(msg+"\n", encoding="utf-8")
    print(msg)
