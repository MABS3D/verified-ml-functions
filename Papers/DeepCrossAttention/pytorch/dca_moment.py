"""Deterministic independent oracle for the corrected DCA Gaussian fourth moment."""
import itertools,math,torch
def gauss_hermite_b6(w):
    """Three-point Gauss-Hermite tensor rule. Intended only for small checking dimensions."""
    if w.ndim!=1 or not 1<=w.numel()<=8 or not w.is_floating_point():raise ValueError("A real vector with 1 to 8 coordinates is required")
    ids=torch.tensor(list(itertools.product(range(3),repeat=len(w))),device=w.device)
    nodes=w.new_tensor([-math.sqrt(3),0,math.sqrt(3)])[ids]
    mass=w.new_tensor([1/6,2/3,1/6])[ids].prod(-1)
    return (mass*(nodes@w).relu().square()*nodes.square().sum(-1)).sum()
