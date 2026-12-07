import torch
from Papers.SoftThinking.pytorch.softthinking import pass_at
def pass_k(results,k):
    if not results:raise ValueError("Empty evaluation")
    return sum(pass_at(len(r),sum(r),k) for r in results)/len(results)
def generalization(logp,valid):
    n=valid.sum()
    if not int(n):raise ValueError("No validation targets")
    return -logp[valid].mean()
def select_checkpoint(observations,entropy_floor=0.):
    eligible=[r for r in observations if r["entropy"]>=entropy_floor]
    if not eligible:raise ValueError("No checkpoint above entropy floor")
    return min(eligible,key=lambda r:(r["validation_nll"],-r["pass_k"]))
