"""Trasferimento esatto delle forme quadratiche tramite i momenti di ordine due e quattro."""
import torch


def transfer(cov,fourth,test,eta,n):
    """E[Pᵀ test P] per n righe IID. fourth[i,k,l,j] è E[X_i X_k X_l X_j]."""
    if cov.ndim!=2 or cov.shape[0]!=cov.shape[1] or fourth.shape!=cov.shape*2 or test.shape!=cov.shape or eta.ndim or type(n)!=int or n<0:
        raise ValueError("dimensioni dei momenti o orizzonte non validi")
    if not cov.is_floating_point() or any(q.dtype!=cov.dtype or q.device!=cov.device for q in (fourth,test,eta)):
        raise ValueError("attesi tensori floating point sullo stesso dispositivo")
    g=test
    for _ in range(n):
        quartic=torch.einsum("iklj,kl->ij",fourth,g)
        g=g-eta*(cov@g+g@cov)+eta.square()*quartic
    mean=torch.linalg.matrix_power(torch.eye(len(cov),device=cov.device,dtype=cov.dtype)-eta*cov,n)
    return g,mean


def uniform_affine_moments(base,direction):
    """Momenti analitici di X=base+U*direction con U uniforme su [-1,1]."""
    if base.ndim!=1 or direction.shape!=base.shape or base.dtype!=direction.dtype or base.device!=direction.device:
        raise ValueError("i due vettori devono avere stessa forma, dtype e dispositivo")
    cov=torch.outer(base,base)+torch.outer(direction,direction)/3
    d=len(base);m4=base.new_zeros((d,d,d,d))
    for mask in range(16):
        deg=mask.bit_count()
        if deg%2:continue
        four=[direction if mask>>i&1 else base for i in range(4)]
        m4=m4+torch.einsum("i,k,l,j->iklj",*four)/(deg+1)
    return cov,m4
