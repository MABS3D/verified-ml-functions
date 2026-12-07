"""Controllo esatto su leggi finite del limite per il prodotto di aggiornamenti SGD."""
import torch


def finite_block(atoms, p, left, right, eta, steps, slope, threshold, max_paths=200000):
    """Enumera le traiettorie del riferimento matematico, con tensori sul dispositivo chiamante.

    L'evento riguarda il massimo valore assoluto delle entrate di P - E[P].
    Il limite log-MGF riguarda la forma bilineare con i due vettori specificati.
    """
    if atoms.ndim != 2 or not atoms.numel() or not atoms.is_floating_point():
        raise ValueError("attesa una matrice non vuota in virgola mobile")
    count, dim = atoms.shape
    if type(steps) != int or steps < 0 or type(max_paths) != int or max_paths < 1:
        raise ValueError("numero di passi o limite di enumerazione non valido")
    scalars = (eta, slope, threshold)
    if p.shape != (count,) or any(q.shape != (dim,) for q in (left,right)) or any(q.ndim for q in scalars):
        raise ValueError("dimensioni incompatibili")
    args = (atoms,p,left,right,*scalars)
    if any(q.device != atoms.device or q.dtype != atoms.dtype or not torch.isfinite(q).all() for q in args):
        raise ValueError("servono tensori finiti con dispositivo e precisione comuni")
    if (p < 0).any() or not torch.isclose(p.sum(), eta.new_ones(())):
        raise ValueError("probabilità non normalizzate")
    if left.square().sum() > 1 or right.square().sum() > 1 or eta < 0 or threshold < 0:
        raise ValueError("passo, soglia o vettori di prova fuori dominio")
    paths = count**steps
    if paths > max_paths:
        raise ValueError("enumerazione superiore al limite richiesto")
    d2 = atoms.square().sum(-1).amax()
    if eta*d2 > 2:
        raise ValueError("gli aggiornamenti devono essere contrazioni")
    opts = dict(device=atoms.device,dtype=atoms.dtype)
    eye = torch.eye(dim,**opts)
    matrices = eye - eta*atoms[:,:,None]*atoms[:,None,:]
    r = eye - eta*(atoms.T @ (p[:,None]*atoms))
    prod = eye.expand(paths,dim,dim)
    mass = torch.ones(paths,**opts)
    digits = torch.arange(paths,device=atoms.device)
    for _ in range(steps):
        ix = digits.remainder(count)
        digits = digits.div(count,rounding_mode="floor")
        prod = matrices[ix] @ prod
        mass = mass*p[ix]
    delta = prod - torch.linalg.matrix_power(r,steps)
    probe = ((delta @ right)*left).sum(-1)
    # Evita log(0) e tratta esattamente gli atomi di massa nulla.
    supported = mass > 0
    logw = torch.where(supported,mass,torch.ones_like(mass)).log().masked_fill(~supported,-torch.inf)
    logmgf = torch.logsumexp(logw+slope*probe,0)
    tail = (mass*(delta.abs().amax(dim=(-1,-2)) >= threshold)).sum()
    c = steps*(eta*d2).square()
    den = torch.where(c>0,2*c,torch.ones_like(c))
    tail_bound = (2*dim**2*torch.exp(-threshold.square()/den)).clamp(max=1)
    tail_bound = torch.where(c>0,tail_bound,(threshold==0).to(atoms.dtype))
    return dict(mean=(mass*probe).sum(),logmgf=logmgf,logmgf_bound=c*slope.square()/2,
                tail=tail,tail_bound=tail_bound)
