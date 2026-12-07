"""Gaussian risk for the Appendix B witness family after correcting B.6.
These objectives evaluate witnesses. Interpreting them as network-class bounds
also requires the claimed representation by GRN-v3.
"""
import math
import torch

def best_relu_witness(B):
    """Minimize E||Bx - relu(wᵀx)x||² over w, for X standard normal."""
    if B.ndim!=2 or B.shape[0]!=B.shape[1] or B.shape[0]<1 or not B.is_floating_point():
        raise ValueError("A nonempty square real matrix is required")
    x=B if B.dtype==torch.float64 else B.float()
    eigenvalues,eigenvectors=torch.linalg.eigh((x+x.T)/2)
    q=(x.trace()+eigenvalues[-1]).clamp_min(0)
    d=x.size(0); radius=math.sqrt(2/math.pi)*q/(d+2)
    return dict(w=eigenvectors[:,-1]*radius,radius=radius,
                minimum=x.square().sum()-q.square()/(math.pi*(d+2)))

def two_choices(A, rank):
    """Return both feasible (D,M,w) and their risks for the B.10 construction."""
    if A.ndim!=2 or A.shape[0]!=A.shape[1] or not 0<=rank<A.size(0) or not A.is_floating_point():
        raise ValueError("Square matrix and collective rank strictly below d required")
    A=A if A.dtype==torch.float64 else A.float()
    d=A.size(0); I=torch.eye(d,device=A.device,dtype=A.dtype)
    Z=A-I; U,s,Vh=torch.linalg.svd(Z); Q=U[:,:rank]; M0=(Q*s[:rank])@Vh[:rank]
    delta=Z-M0; alpha=1+delta.trace()/(d-rank)
    def make(D,M):
        B=A-D-M
        return dict(D=D,M=M,B=B,**best_relu_witness(B))
    one=make(alpha*I,M0+(1-alpha)*(Q@Q.T))
    two=make(I+torch.diag(delta.diagonal()),M0)
    return one,two,torch.minimum(one["minimum"],two["minimum"])
