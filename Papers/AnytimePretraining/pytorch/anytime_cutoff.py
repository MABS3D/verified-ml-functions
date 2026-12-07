"""Stime su finestre distinte e controesempio uniforme per il paper 28."""
import math
import torch
from Papers.AnytimePretraining.pytorch.anytime_window import window_envelope


def unequal_window(eigen, initial_second, tau, gamma, variance, burn, length):
    """Limiti di bias e varianza dell'appendice. Lunghezze espresse in iterate."""
    if tau <= 0 or not 0 < gamma <= .5 or burn < 1 or length < 2:
        raise ValueError("controllare passo, esponente e finestra")
    def c(t):
        return 1/(1-2*gamma) if gamma < .5 else 1+math.log(t)
    h = burn + length
    rates = tau*torch.arange(1,h+1,device=eigen.device,dtype=eigen.dtype).pow(-gamma)
    bias, fluctuation = window_envelope(eigen,initial_second,rates,variance,burn,length)
    principal = tau*eigen*burn**(1-gamma) >= math.log(length)
    vb = 4*c(burn)/burn + h*(2*h/burn)**2/length**2
    vt = tau**2*c(h)*h**(1-2*gamma)
    tail = eigen.square()*vt
    return dict(bias=bias, variance=fluctuation, head=principal,
                bias_bound=.5*eigen*initial_second*torch.where(principal,eigen.new_tensor(1./length),eigen.new_tensor(1.)),
                variance_bound=.5*7*variance*torch.where(principal,vb,tail), rates=rates)


def witness(burn, *, device="cpu"):
    """Due modi con lo stesso autovalore e segnale soltanto nel primo. τ=1/2, σ²=1."""
    if not isinstance(burn,int) or burn < 1:
        raise ValueError("burn deve essere un intero positivo")
    n=32*burn
    z=math.log(n)/n**.75
    if 2*z>.5:
        raise ValueError("orizzonte troppo corto per il vincolo sulla traccia")
    # At t=0 the deterministic response is one, with no samples used.
    t=torch.arange(1,burn+n,dtype=torch.double,device=device)
    u=z*t.pow(-.25)
    log_response=torch.cat((u.new_zeros(1),torch.log1p(-u).cumsum(0)))
    response=log_response[burn:burn+n].exp().mean()
    return dict(n=n, eigenvalue=2*z, bias=.5*response.square(),
                proved_lower=n**(-2/3)/2048, theorem_rhs=3./n,
                appendix_head=z*burn**.75>=math.log(n))
