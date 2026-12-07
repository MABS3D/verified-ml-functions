"""Construct matrices achieving the base-model class in DCA Theorem 4.1."""
import torch

def base_factors(M,ranks,atol=None):
    """Newest layer first. A tolerance is needed to interpret numerical rank."""
    if M.ndim!=2 or M.size(0)!=M.size(1) or not M.is_floating_point() or not ranks or min(ranks)<0:
        raise ValueError("A square floating matrix and a nonempty sequence of rank caps are required")
    x=M if M.dtype==torch.float64 else M.float()
    u,s,_=torch.linalg.svd(x,full_matrices=False)
    threshold=(x.size(0)*torch.finfo(x.dtype).eps*s.max()) if atol is None else atol
    if threshold<0:raise ValueError("Negative singular-value tolerance")
    n=int((s>threshold).sum())
    if n>min(ranks):raise ValueError("Target rank exceeds a layer budget")
    proj=u[:,:n]@u[:,:n].T
    return [proj.clone() for _ in ranks[:-1]]+[x]

def gated_factors(M,ranks,atol=None):
    """Split a matrix across additive GRN reads with bounded-rank linear sublayers."""
    if M.ndim!=2 or M.size(0)!=M.size(1) or not M.is_floating_point() or any(r<0 for r in ranks):
        raise ValueError("Square floating matrix and nonnegative budgets required")
    x=M if M.dtype==torch.float64 else M.float()
    u,s,vh=torch.linalg.svd(x,full_matrices=False)
    threshold=x.size(0)*torch.finfo(x.dtype).eps*s.max() if atol is None else atol
    if threshold<0:raise ValueError("Negative singular-value tolerance")
    n=int((s>threshold).sum())
    if n>sum(ranks):raise ValueError("Target rank exceeds total capacity")
    parts=[];i=0
    for budget in ranks:
        end=min(i+budget,n)
        parts.append((u[:,i:end]*s[i:end])@vh[i:end]);i=end
    return parts

def gated_read(x,parts,offset):
    """Construct the Appendix A v1/v2 network using the real GRN implementation."""
    from Papers.DeepCrossAttention.pytorch.dca import GRN,history
    if offset.ndim not in (0,1) or (offset.ndim==1 and offset.shape[0]!=x.size(-1)):
        raise ValueError("A scalar offset or a diagonal vector is required")
    d=x.size(-1);version=1 if offset.ndim==0 else 2;outputs=[]
    for p in parts:
        s=history(x,outputs);gate=GRN(d,s.size(-2),version).to(x)
        with torch.no_grad():gate.b.zero_();gate.b[-1].fill_(1)
        outputs.append(gate(s)@p.T)
    s=history(x,outputs);last=GRN(d,s.size(-2),version).to(x)
    with torch.no_grad():last.b[-1].copy_(offset.expand_as(last.b[-1]))
    return last(s)
