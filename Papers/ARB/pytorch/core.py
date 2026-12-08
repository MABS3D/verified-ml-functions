"""Frozen residue-number core from §3.2 and Appendix A."""

import math
from enum import IntEnum

import torch
from torch import nn


class Op(IntEnum):
    ADD = 0
    SUB = 1
    MUL = 2
    DIV = 3


PRIMES = (7, 11, 13, 17, 19, 23)
PERIOD = math.prod(PRIMES)
WIDTH = len(str(PERIOD - 1))


def valid_domain(a, b, op):
    """All operands and results must be in [0, PERIOD)."""
    bounds = (a >= 0) & (b >= 0) & (a < PERIOD) & (b < PERIOD)
    a = torch.where(bounds, a, 0)
    b = torch.where(bounds, b, 0)
    return bounds & (
        ((op == Op.ADD) & (a + b < PERIOD))
        | ((op == Op.SUB) & (a >= b))
        | ((op == Op.MUL) & (a * b < PERIOD))
        | ((op == Op.DIV) & (b > 0) & (a.remainder(b.clamp_min(1)) == 0))
    )


def _crt_tables():
    rows, products = [], []
    for mask in range(1 << len(PRIMES)):
        present = [bool(mask & (1 << i)) for i in range(len(PRIMES))]
        modulus = math.prod(p for p, keep in zip(PRIMES, present) if keep)
        row = []
        for p, keep in zip(PRIMES, present):
            part = modulus // p if keep else 0
            row.append(part * pow(part, -1, p) if keep else 0)
        rows.append(row)
        products.append(modulus)
    return torch.tensor(rows), torch.tensor(products)


def _lookup_tables():
    size = max(PRIMES)
    mul = torch.zeros((len(PRIMES), size, size), dtype=torch.long)
    div = torch.zeros_like(mul)
    for i, p in enumerate(PRIMES):
        x = torch.arange(p)
        mul[i, :p, :p] = (x[:, None] * x).remainder(p)
        inverse = torch.tensor([pow(r, -1, p) for r in range(1, p)])
        div[i, :p, 1:p] = (x[:, None] * inverse).remainder(p)
    return mul, div


class ResidueCore(nn.Module):
    def __init__(self):
        super().__init__()
        primes = torch.tensor(PRIMES)
        powers = torch.tensor([10 ** k for k in range(WIDTH)])
        angles = (2 * math.pi) * torch.arange(max(PRIMES)).float() / primes[:, None]
        self.register_buffer("primes", primes)
        self.register_buffer("powers", powers)
        self.register_buffer("coefficients", powers.remainder(primes[:, None]))
        self.register_buffer("circle", torch.stack((angles.cos(), angles.sin()), dim=-1))
        self.register_buffer("template_valid", torch.arange(max(PRIMES)) < primes[:, None])
        self.register_buffer("lane_bits", 2 ** torch.arange(len(PRIMES)))
        self.register_buffer("lanes", torch.arange(len(PRIMES)))
        weights, products = _crt_tables()
        self.register_buffer("crt_weights", weights)
        self.register_buffer("crt_products", products)
        mul, div = _lookup_tables()
        self.register_buffer("multiply", mul)
        self.register_buffer("divide", div)

    def digits_lsf(self, values):
        return torch.div(values[..., None], self.powers, rounding_mode="floor").remainder(10)

    def encode(self, digits):
        return (digits[..., None, :] * self.coefficients).sum(dim=-1).remainder(self.primes)

    def points(self, residues):
        return self.circle[self.lanes, residues].float()

    def decode_points(self, points):
        dots = (points.unsqueeze(-2) * self.circle.float()).sum(dim=-1)
        return dots.masked_fill(~self.template_valid, -torch.inf).argmax(dim=-1)

    def _crt(self, residues, mask):
        return (residues * self.crt_weights[mask]).sum(dim=-1).remainder(self.crt_products[mask])

    @torch.no_grad()
    def compute_valid(self, a, b, op):
        """Evaluate aligned integer tensors whose entries passed the shared guard."""
        left = self.encode(self.digits_lsf(a))
        right = self.encode(self.digits_lsf(b))
        ax, ay = self.points(left).unbind(dim=-1)
        bx, by = self.points(right).unbind(dim=-1)
        by = torch.where((op == Op.SUB)[..., None], -by, by)
        circle = torch.stack((ax * bx - ay * by, ay * bx + ax * by), dim=-1)
        linear = self.decode_points(circle)
        mul = self.multiply[self.lanes, left, right]
        div = self.divide[self.lanes, left, right]
        good_mask = ((right != 0) * self.lane_bits).sum(dim=-1)
        quotient = self._crt(div, good_mask)
        repaired = torch.where(right != 0, div, quotient[..., None].remainder(self.primes))
        residues = torch.where((op == Op.MUL)[..., None], mul, linear)
        residues = torch.where((op == Op.DIV)[..., None], repaired, residues)
        return (residues * self.crt_weights[-1]).sum(dim=-1).remainder(PERIOD)

    @torch.no_grad()
    def forward(self, a, b, op):
        if a.shape != b.shape or a.shape != op.shape:
            raise ValueError("operands and operators must have the same shape")
        for value in (a, b, op):
            if value.dtype != torch.long:
                raise TypeError("operands and operators must use torch.long")
        valid = valid_domain(a, b, op)
        result = a.new_zeros(a.shape)
        active = valid.reshape(-1).nonzero(as_tuple=True)[0]
        if active.numel():
            operands = (x.reshape(-1)[active] for x in (a, b, op))
            result.reshape(-1)[active] = self.compute_valid(*operands)
        return result, valid
