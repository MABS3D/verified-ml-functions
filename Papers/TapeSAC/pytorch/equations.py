"""Exact finite Tape-SAC reference planner. Intended for small traces."""
from dataclasses import dataclass
from itertools import product, combinations

import torch


@dataclass(frozen=True)
class Node:
    inputs: frozenset
    outputs: frozenset
    cost: float


def coord(op, k, j):
    return op, k, j


def mandatory(collectives, dynamic, allocations):
    return set(collectives) | set(dynamic) | set(allocations)


def replay(tape, saved, live, demand):
    producer = {}
    for i, node in enumerate(tape):
        if not node.outputs or node.cost < 0:
            raise ValueError("invalid tape node")
        for v in node.outputs:
            if v in producer:
                raise ValueError("non-unique producer")
            producer[v] = i
    for i, node in enumerate(tape):
        if any(producer.get(v, -1) >= i for v in node.inputs):
            raise ValueError("expected topological order")
    required = set(demand)-saved-live
    selected = set()
    for i in reversed(range(len(tape))):
        node = tape[i]
        if node.outputs & required:
            selected.add(i)
            required -= node.outputs
            required |= node.inputs-saved-live
    if required:
        raise ValueError("unknown unsaved input")
    last = max((producer[v] for v in demand-saved-live if v in producer), default=-1)
    block = {i for i in range(last+1) if not tape[i].outputs <= saved}
    return selected, block


def total(tape, nodes):
    return sum(tape[i].cost for i in sorted(nodes))


def capacity(fraction, device, other, margin, frag):
    return fraction*device-other-margin-frag


def bucket(tokens, ceilings, cap, bases):
    # bases[rank, bucket] is evaluated at the bucket's upper boundary.
    j = int(torch.searchsorted(ceilings, tokens.max()))
    if j >= len(ceilings):
        raise ValueError("no safe bucket")
    return j, (cap-bases[:, j]).amin().item()


def frontier(tape, fixed, live, demand, sizes):
    base = total(tape, replay(tape, fixed, live, demand)[0])
    candidates = sorted(sizes.keys()-fixed-live)
    entries = []
    for n in range(len(candidates)+1):
        for subset in combinations(candidates, n):
            size = sum(sizes[s] for s in subset)
            time = total(tape, replay(tape, fixed.union(subset), live, demand)[0])
            entries.append((size, base-time, subset))
    best = -float("inf")
    out = []
    for size, gain, subset in sorted(entries, key=lambda a: (a[0], -a[1])):
        if gain > best:
            out.append((size, gain, subset))
            best = gain
    return out


def plan(frontiers, multiplicities, room):
    if len(frontiers) != len(multiplicities) or any(m < 1 for m in multiplicities):
        raise ValueError("one positive multiplicity per region")
    best = None
    for choices in product(*frontiers):
        size = sum(m*v[0] for m, v in zip(multiplicities, choices))
        gain = sum(m*v[1] for m, v in zip(multiplicities, choices))
        if size <= room and (best is None or (gain, -size) > (best[0], -best[1])):
            best = gain, size, {(r, v) for r, entry in enumerate(choices) for v in entry[2]}
    if best is None:
        raise ValueError("no feasible plan")
    return best


def materialize(policy, region, fixed):
    return fixed.union(v for r, v in policy if r == region)
