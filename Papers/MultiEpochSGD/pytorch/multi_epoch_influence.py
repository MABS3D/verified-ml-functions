"""Varianza del riuso di righe etichettate. L'ordine cronologico è un input esplicito."""
import itertools
import torch


def _check(x,weights,probes,eta,var,order):
    if x.ndim!=2 or weights.shape!=(x.shape[1],) or probes.ndim!=2 or probes.shape[1]!=x.shape[1] or eta.ndim or var.shape!=(len(x),):
        raise ValueError("dimensioni del disegno, varianze e sonde incompatibili")
    if not x.is_floating_point() or any(q.device!=x.device or q.dtype!=x.dtype for q in (weights,probes,eta,var)):
        raise ValueError("richiesto lo stesso dtype floating point e dispositivo")
    if (var<0).any() or any(not isinstance(i,int) or not 0<=i<len(x) for i in order):
        raise ValueError("varianza negativa o indice di riga non valido")


def conditional(x,truth,probes,eta,var,order):
    """Probe rows give H = probes.T @ probes. Each original row has its own persistent label noise."""
    order=tuple(order);_check(x,truth,probes,eta,var,order)
    n,d=x.shape
    bias=-truth
    gain=x.new_zeros((d,n))
    for j in order:
        row=x[j]
        col=(torch.arange(n,device=x.device)==j).to(x.dtype)
        gain=gain+eta*torch.outer(row,col-row@gain)
        bias=bias-eta*row*(row@bias)
    mean=probes@bias
    noise=(probes@gain).square()@var
    return dict(bias=bias,gain=gain,means=mean,variance=noise,excess=.5*(mean.square()+noise).sum())


def enumerate_noise(x,truth,probes,eta,var,order):
    """Execute ordinary SGD from zero on complete labels; integrate every original noise vector."""
    order=tuple(order);_check(x,truth,probes,eta,var,order)
    if len(x)>16:raise ValueError("enumerazione limitata a 16 righe")
    signs=x.new_tensor(list(itertools.product((-1.,1.),repeat=len(x))))
    labels=(x@truth)[None,:]+signs*var.sqrt()
    weights=x.new_zeros((len(signs),len(truth)))
    for j in order:
        row=x[j]
        weights=weights-eta*((weights@row-labels[:,j])[:,None]*row[None,:])
    pred=(weights-truth[None,:])@probes.T
    return .5*pred.square().sum(-1).mean()


def bounded_onepass(eta,n):
    if eta.ndim or n<0 or not eta.is_floating_point():
        raise ValueError("attesi un passo reale scalare e N non negativo")
    q=(1+(1-eta).square())/2
    r=(1-eta/2).square()
    j=torch.arange(n,device=eta.device)
    return torch.stack((eta.square()*q.pow(j).sum()/8,eta.square()*r.pow(j).sum()/8))
