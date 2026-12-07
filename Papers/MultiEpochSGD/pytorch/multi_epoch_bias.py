"""Bias effettivo in una passata e limite smorzato per feature limitate."""
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_continuous import transfer


def one_pass(atoms,p,initial_error,eta,n):
    if type(n)!=int or n<1 or atoms.ndim!=2 or len(atoms)==0 or atoms.shape[1]==0 or p.shape!=(len(atoms),) or initial_error.shape!=(atoms.shape[1],) or eta.ndim:
        raise ValueError("dimensioni non valide per il problema di regressione")
    if not atoms.is_floating_point() or any(q.dtype!=atoms.dtype or q.device!=atoms.device for q in (p,initial_error,eta)):
        raise ValueError("dtype e dispositivo devono coincidere")
    if not all(torch.isfinite(q).all() for q in (atoms,p,initial_error,eta)) or (p<0).any() or not torch.isclose(p.sum(),p.new_ones(())):
        raise ValueError("legge discreta non valida")
    dim=atoms.shape[1];d2=atoms.square().sum(-1).amax()
    cov=atoms.T@(p[:,None]*atoms);mu=torch.linalg.eigvalsh(cov).amin()
    if eta<0 or eta*d2>1 or mu<0:raise ValueError("richiesto 0 ≤ eta max||x||² ≤ 1")
    fourth=torch.einsum("s,si,sj,sk,sl->ijkl",p,atoms,atoms,atoms,atoms)
    g,r=transfer(cov,fourth,cov,eta,n)
    true=.5*(initial_error@g@initial_error)
    propagated=r@initial_error
    proxy=.5*(propagated@cov@propagated)
    beta=1-eta*mu*(2-eta*d2)
    bound=d2/2*initial_error.square().sum()*n*eta.square()*d2.square()*dim*beta.pow(n-1)
    return dict(actual=true,proxy=proxy,beta=beta,bound=bound)
