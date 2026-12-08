"""Reproducible calculations used by the paper's evaluation protocols."""

from dataclasses import dataclass
from math import exp, log

import torch


def pass_at_k(candidates, target, k=2):
    """Whether any of the first k whole candidates equals the target."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    return (candidates[:, :k] == target[:, None]).all(dim=-1).any(dim=-1)


def coverage(samples, valid):
    """Set coverage. Each distinct recovered valid output counts once."""
    valid = set(valid)
    return len(valid.intersection(samples)) / len(valid) if valid else 0.0


def weighted_coverage(recovered, total):
    denominator = sum(total)
    return sum(recovered) / denominator if denominator else 0.0


def unique_fraction(valid_samples):
    return len(set(valid_samples)) / len(valid_samples) if valid_samples else 0.0


def sudoku_valid(tokens, clues=None):
    """81 row-major tokens using PAD 0, blank 1 and digits 2 through 10."""
    grid = tokens.unflatten(-1, (9, 9))
    expected = torch.arange(2, 11, device=tokens.device)
    boxes = grid.unflatten(-2, (3, 3)).unflatten(-1, (3, 3))
    boxes = boxes.transpose(-2, -3).flatten(-2).flatten(-3, -2)
    valid = (
        (grid.sort(dim=-1).values == expected).all(dim=(-1, -2))
        & (grid.transpose(-1, -2).sort(dim=-1).values == expected).all(dim=(-1, -2))
        & (boxes.sort(dim=-1).values == expected).all(dim=(-1, -2))
    )
    if clues is not None:
        valid = valid & ((clues < 2) | (tokens == clues)).all(dim=-1)
    return valid


def queens_valid(tokens, n, clues=None):
    """Validate an N-Queens completion (empty 1, queen 2)."""
    board = tokens.unflatten(-1, (n, n))
    queens = board == 2
    valid = (
        ((board == 1) | queens).all(dim=(-1, -2))
        & (queens.sum(dim=-1) == 1).all(dim=-1)
        & (queens.sum(dim=-2) == 1).all(dim=-1)
    )
    row = torch.arange(n, device=tokens.device)
    col = queens.long().argmax(dim=-1)
    for diag in (row + col, row - col):
        sorted_diag = diag.sort(dim=-1).values
        valid = valid & (sorted_diag[..., 1:] != sorted_diag[..., :-1]).all(dim=-1)
    if clues is not None:
        valid = valid & ((clues != 2) | (tokens == 2)).all(dim=-1)
    return valid


def graph_input(adjacency):
    """Extract the upper triangle of a symmetric adjacency matrix."""
    n = adjacency.shape[-1]
    i, j = torch.triu_indices(n, n, device=adjacency.device)
    return adjacency[..., i, j].long() + 1


def graph_conflicts(inputs, colors, n):
    """Count conflicting upper-triangular edges for an encoded graph."""
    i, j = torch.triu_indices(n, n, device=inputs.device)
    adjacent = (inputs == 2) & (i < j)
    return (adjacent & (colors[..., i] == colors[..., j])).sum(dim=-1)


def graph_valid(inputs, colors, n):
    assigned = colors[..., :n]
    return ((3 <= assigned) & (assigned <= 5)).all(dim=-1) & (graph_conflicts(inputs, colors, n) == 0)


def canonical_coloring(colors):
    order = {}
    return tuple(order.setdefault(color, len(order)) for color in colors)


@dataclass(frozen=True)
class ArcTransform:
    turns: int
    reflect: bool
    palette: tuple[int, ...]

    def __post_init__(self):
        if sorted(self.palette) != list(range(len(self.palette))):
            raise ValueError("palette must be a permutation")

    def apply(self, grid):
        lookup = torch.tensor(self.palette, device=grid.device)
        grid = grid.rot90(self.turns, dims=(-2, -1))
        if self.reflect:
            grid = grid.flip(-1)
        return lookup[grid]

    def inverse(self, grid):
        lookup = torch.tensor(self.palette, device=grid.device).argsort()
        grid = lookup[grid]
        if self.reflect:
            grid = grid.flip(-1)
        return grid.rot90(-self.turns, dims=(-2, -1))


def compute_budget(cost_per_step, depth, width):
    return cost_per_step * depth * width


def compute_at_accuracy(low_cost, low_accuracy, high_cost, high_accuracy, target):
    if not low_accuracy <= target <= high_accuracy or low_accuracy == high_accuracy:
        raise ValueError("target must be bracketed by distinct measured accuracies")
    weight = (target - low_accuracy) / (high_accuracy - low_accuracy)
    return exp((1 - weight) * log(low_cost) + weight * log(high_cost))


def inception_score(probabilities):
    """Compute IS from conditional class probabilities for the generated samples."""
    p = probabilities.double()
    mean = p.mean(dim=0)
    return (torch.special.xlogy(p, p) - torch.special.xlogy(p, mean)).sum(dim=1).mean().exp()


def _psd_sqrt(matrix):
    eigenvalues, eigenvectors = torch.linalg.eigh((matrix + matrix.T) / 2)
    return (eigenvectors * eigenvalues.clamp_min(0).sqrt()) @ eigenvectors.T


def frechet_distance(real_features, generated_features):
    """FID from two sets of feature vectors, with sample covariance."""
    if (
        real_features.ndim != 2 or generated_features.ndim != 2
        or real_features.shape[1] != generated_features.shape[1]
        or min(real_features.shape[0], generated_features.shape[0]) < 2
    ):
        raise ValueError("FID requires two feature matrices with the same width and at least two rows each")
    a, b = real_features.double(), generated_features.double()
    ma, mb = a.mean(0), b.mean(0)
    ac, bc = a - ma, b - mb
    ca, cb = ac.T @ ac / (len(ac) - 1), bc.T @ bc / (len(bc) - 1)
    root = _psd_sqrt(ca)
    middle = _psd_sqrt(root @ cb @ root)
    return ((ma - mb).square().sum() + (ca + cb - 2 * middle).trace()).clamp_min(0)


def latent_pca(reference, trajectories):
    """Fit the two principal directions on reference states and project trajectories."""
    if reference.ndim != 2 or min(reference.shape) < 2:
        raise ValueError("two principal directions require at least two states and features")
    center = reference.mean(dim=0)
    _, _, directions = torch.linalg.svd(reference - center, full_matrices=False)
    return (trajectories - center) @ directions[:2].T
