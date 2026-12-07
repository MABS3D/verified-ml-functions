"""Filtering, Eq. (1), Proposition C.1 and Fact C.2 on finite data. No textual filtering policy is assumed."""
import torch

def measured_crossover(sizes,raw_losses,filtered_losses):
    """Minimum observed N strictly better than every measured filtered run, minimizing over steps."""
    sizes=torch.as_tensor(sizes);raw=torch.as_tensor(raw_losses);filt=torch.as_tensor(filtered_losses)
    if sizes.ndim!=1 or raw.ndim!=2 or len(raw)!=len(sizes) or not filt.isfinite().any():raise ValueError("Invalid run grids")
    masked=raw.masked_fill(~raw.isfinite(),float("inf"));eligible=sizes[masked.amin(1).to(sizes.device)<filt[filt.isfinite()].min().to(sizes.device)]
    return eligible.min().item() if eligible.numel() else None

def filter_gain(similar,label,keep,target):
    """Similarity weights and nonnegative retention, including a binary filter."""
    w=similar;good=label==target
    if w.ndim!=1 or w.shape!=keep.shape or w.shape!=label.shape or (w<0).any() or (keep<0).any() or (keep>1).any():raise ValueError("Invalid filter data")
    a,b=w[good].sum(),w[~good].sum();ra,rb=(w*keep)[good].sum(),(w*keep)[~good].sum()
    if min(a,b,ra)<=0:raise ValueError("Positive weighted class masses and retained target mass required")
    p=a/(a+b);c,d=ra/a,rb/b;post=ra/(ra+rb)
    return p,post,-(p+(1-p)*d/c).log()

def orthogonal_rank_fit(prob,cov,us,vs,rank,noise=0.):
    """Covariances are raw second moments. Project each right task vector onto its active support."""
    if cov.ndim!=3 or cov.size(1)!=cov.size(2) or us.ndim!=2 or prob.shape!=(len(cov),) or vs.shape!=cov.shape[:2] or len(us)!=len(cov) or rank<0 or noise<0:
        raise ValueError("Invalid task dimensions or rank")
    if (prob<=0).any() or not torch.allclose(prob.sum(),prob.new_ones(())):raise ValueError("Positive task probabilities must sum to one")
    if not torch.allclose(cov,cov.mT):raise ValueError("Covariances must be symmetric")
    ev,basis=torch.linalg.eigh(cov);tol=64*torch.finfo(cov.dtype).eps*cov.shape[-1]*ev.abs().amax(-1,True)
    if (ev < -tol).any():raise ValueError("Covariances must be positive semidefinite")
    active=ev>tol;proj=(basis*active[:,None,:])@basis.mT
    overlaps=(proj.flatten(1)@proj.flatten(1).T).triu(1)
    if overlaps.abs().max()>64*torch.finfo(cov.dtype).eps*cov.shape[-1]:raise ValueError("Non-orthogonal task supports")
    projected=(proj@vs[...,None]).squeeze(-1)
    target=us.T@projected;C=(cov*prob[:,None,None]).sum(0);lam,Q=torch.linalg.eigh(C)
    root=(Q*lam.clamp_min(0).sqrt())@Q.T
    U,sv,_=torch.linalg.svd(target@root,full_matrices=False)
    head=U[:,:rank];predictor=head@(head.T@target)
    return predictor,sv[rank:].square().sum()+noise,sv
