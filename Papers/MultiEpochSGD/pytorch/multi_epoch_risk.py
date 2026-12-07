"""Rischio di SGD con etichette originali persistenti e surrogato dell'appendice G."""
import itertools
import math
import torch
from Papers.MultiEpochSGD.pytorch.multi_epoch_variance import shuffled_variance


def labelled_risk(atoms,p,initial_error,eta,variance,n,k,*,limit=200000):
    """Media esatta su piccoli dataset, tutte le etichette di Rademacher e tutti gli ordini."""
    if type(n)!=int or type(k)!=int or min(n,k)<1 or n>12:
        raise ValueError("N e K devono essere positivi e il riferimento enumerabile")
    if len(atoms)**n*math.factorial(n)**k*2**n>limit:
        raise ValueError("troppe traiettorie con etichette")
    var=shuffled_variance(atoms,p,eta,variance,n,k,limit=limit)
    d=atoms.shape[1]
    if initial_error.shape!=(d,) or initial_error.device!=atoms.device or initial_error.dtype!=atoms.dtype or not torch.isfinite(initial_error).all():
        raise ValueError("errore iniziale non valido")
    H=atoms.T@(p[:,None]*atoms);mu=torch.linalg.eigvalsh(H).amin();d2=atoms.square().sum(-1).amax()
    perms=list(itertools.permutations(range(n)))
    orders=torch.tensor([sum(o,()) for o in itertools.product(perms,repeat=k)],device=atoms.device)
    words=torch.tensor(list(itertools.product(range(len(atoms)),repeat=n)),device=atoms.device)
    signs=atoms.new_tensor(list(itertools.product((-1.,1.),repeat=n)))
    nw,no,ns=len(words),len(orders),len(signs)
    # Dataset e y sono condivisi da tutte le visite della medesima riga, anche dopo uno shuffle.
    xs=atoms[words];teacher=-initial_error
    noise=signs*variance.sqrt()
    weights=p[words].prod(-1)
    w=atoms.new_zeros(nw,no,ns,d);b=initial_error.expand(nw,no,d)
    for ids in orders.T:
        x=xs[:,ids,:]
        y=(x@teacher)[:,:,None]+noise[:,ids].T[None,:,:]
        w=w-eta*x[:,:,None,:]*((w*x[:,:,None,:]).sum(-1)-y)[:,:,:,None]
        b=b-eta*x*(b*x).sum(-1,keepdim=True)
    err=w-teacher
    actual=(weights*(((err@H)*err).sum(-1).mean((1,2)))).sum()/2
    bias=(weights*(((b@H)*b).sum(-1).mean(1))).sum()/2
    r=torch.eye(d,dtype=atoms.dtype,device=atoms.device)-eta*H;T=k*n
    ref=torch.linalg.matrix_power(r,T)@initial_error
    mean_bias=(ref@H@ref)/2
    C=d2*initial_error.square().sum()/2
    ok=(2*T**.75*(eta*mu)<=.5).item()
    # La stima relativa asintotica non impone che un piccolo dataset abbia già un errore minimo.
    bound=C*(1-eta*mu).pow(2*T)*torch.expm1(8*d*d2*eta*k*T**.75)+C*(4*d*d*T*math.exp(-T**.25/4))
    return dict(actual=actual,actual_bias=bias,actual_variance=var['actual'],proxy_bias=mean_bias,
                proxy=mean_bias+var['proxy'],bias_bound=bound,bound_valid=ok,paths=nw*no*ns)


def bernoulli_risk(n,k,p,eta,variance,initial_error):
    """O(N) nello spazio e nel tempo. X è uno con probabilità p, altrimenti è zero.

    Si condiziona sul numero M di righe attive. Il loro ordine relativo in ogni epoca
    è una permutazione uniforme, con le etichette mantenute da un'epoca all'altra.
    """
    args=(p,eta,variance,initial_error)
    if type(n)!=int or type(k)!=int or min(n,k)<1 or not p.is_floating_point() or any(q.ndim or q.device!=p.device or q.dtype!=p.dtype or not torch.isfinite(q) for q in args):
        raise ValueError("attesi quattro scalari floating point compatibili")
    if not (0<p<1 and 0<eta<1 and variance>=0):
        raise ValueError("richiesti 0<p<1, 0<η<1, σ²≥0")
    m=torch.arange(n+1,dtype=p.dtype,device=p.device)
    # Binomial combinatorics depend only on integer n and m. Calculate the constant on the host.
    # This avoids launching the CUDA lgamma kernel on the Windows/Pascal reference path.
    host=torch.arange(n+1,dtype=torch.float64,device="cpu")
    logchoose=(torch.lgamma(host.new_tensor(n+1))-torch.lgamma(host+1)-torch.lgamma(n-host+1)).to(p)
    logmass=logchoose+m*p.log()+(n-m)*torch.log1p(-p)
    mass=logmass.softmax(0);logq=torch.log1p(-eta)
    hit=lambda v:-torch.expm1(v)
    # q^M - q^(KM) calcolato senza sottrarre due numeri vicini.
    a=m*logq;b=k*a
    cross=torch.exp(a)*hit((k-1)*a)*hit(b)/(m.clamp_min(1)*(1+torch.exp(a)))
    within=eta/2*hit(2*b)/(2-eta)
    noise=p*variance*(mass*(cross+within)).sum()
    bias=p*initial_error.square()/2*torch.exp(n*torch.log1p(-p*hit(2*k*logq)))
    logR=torch.log1p(-eta*p);A=n*logR;B=k*A
    surrogate=p*initial_error.square()/2*torch.exp(2*B)+variance/n*hit(B)*torch.exp(A)*hit((k-1)*A)/(1+torch.exp(A))+eta*variance/2*p*hit(2*B)/(2-eta*p)
    return dict(actual=bias+noise,bias=bias,variance=noise,proxy=surrogate)
