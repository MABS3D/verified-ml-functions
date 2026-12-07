"""Rischio I.1, minimo del passo e attraversamento intero per gli spettri della sezione 5."""
import argparse
import json
import math
from pathlib import Path
import torch


def atoms(kind,d,a,b,device='cpu'):
    if type(d) is not int or d<1 or kind not in ('power','log') or not (math.isfinite(a) and math.isfinite(b) and a>1 and b>0):
        raise ValueError('specificare distribuzione, dimensione ed esponenti ammissibili')
    x=torch.arange(1,d+1,device=device,dtype=torch.float64)
    if kind=='power':
        if a-b<=1:
            raise ValueError('lo spettro a potenza richiede a-b>1')
        logL=-b*x.log()
    else:
        logL=-b*torch.log(torch.log1p(x))
    prob=(-a*x.log()-logL).softmax(0)
    return prob,logL.exp()


def _hit(u,m):
    """1-(1-u)^m. Gli estremi mantengono le derivate esatte per m≥1."""
    if m==1:
        return u
    safe=torch.where(u==1,torch.zeros_like(u),u)
    val=-torch.expm1(m*torch.log1p(-safe))
    return torch.where(u==1,torch.ones_like(u),val)


def _survival(prob,hit,n):
    if n==0:
        return torch.ones_like(prob)
    z=prob*hit
    if n==1:
        return 1-z
    safe=torch.where(z==1,torch.zeros_like(z),z)
    return torch.where(z==1,torch.zeros_like(z),torch.exp(n*torch.log1p(-safe)))


def _risk(p,L,u,k,n):
    return ((p*L)*_survival(p,_hit(u,2*k),n)).sum()/2


def risk(p,L,eta,k,n):
    if type(n) is not int or type(k) is not int or n<0 or k<1 or p.dtype!=torch.float64 or p.ndim!=1 or not p.numel():
        raise ValueError('richiesti K positivo, N non negativo e probabilità FP64')
    if L.shape!=p.shape or L.dtype!=p.dtype or eta.ndim or eta.dtype!=p.dtype or p.device!=L.device or p.device!=eta.device:
        raise ValueError('forma, tipo o device incompatibili')
    if not (torch.isfinite(p).all() and torch.isfinite(L).all() and (L>0).all() and (p>=0).all() and torch.isfinite(eta) and torch.abs(p.sum()-1)<2e-13 and eta>0 and eta<=L.amax().reciprocal()):
        raise ValueError('parametri fuori dal dominio stabile del paper')
    return _risk(p,L,(eta*L).clamp_max(1),k,n)


def _threshold_logs(logw,logbase,m):
    # La somma in spazio log mantiene il confronto anche se il rischio è minuscolo.
    if m==0:
        return torch.logsumexp(logw,0)
    return torch.logsumexp(logw+m*logbase,0)


@torch.no_grad()
def equivalent(p,L,k,n):
    """Minimo intero su [0,KN] al passo ottimo. Il confronto numerico usa logsumexp in FP64."""
    if type(n) is not int or type(k) is not int or n<=0 or k<=0:
        raise ValueError('N e K devono essere positivi')
    eta=L.amax().reciprocal()
    risk(p,L,eta,k,n)  # convalida connessione fra i dati e il dominio del passo
    u=(L/L.amax()).clamp_max(1)
    w=(p*L/2).log()
    single=torch.log1p(-p*_hit(u,2))
    multi=torch.log1p(-p*_hit(u,2*k))
    target=_threshold_logs(w,multi,n)
    lo,hi=0,k*n
    while lo<hi:
        m=(lo+hi)//2
        if _threshold_logs(w,single,m)<=target:
            hi=m
        else:
            lo=m+1
    below=_threshold_logs(w,single,lo-1).item() if lo else None
    achieved=_threshold_logs(w,single,lo).item()
    tau=target.item()
    return dict(first=lo,reuse=lo/n,target_log=tau,fresh_log=achieved,
                previous_log=below,step=eta.item(),risk=math.exp(tau))


def report(device):
    rows=[]
    for kind,a,b in [('power',3.,1.),('log',3.,2.)]:
        for n in (32,512,8192,131072):
            threshold=n**(b/(a-b)) if kind=='power' else math.log(n)**b
            for regime,k in [('small',2),('large',math.ceil(threshold*math.log(n)))]:
                d=math.ceil(8*(k*n)**(1/a))
                p,L=atoms(kind,d,a,b,device)
                rec=equivalent(p,L,k,n)
                rows.append(dict(kind=kind,regime=regime,a=a,b=b,n=n,k=k,d=d,
                                 threshold=threshold,relative_to_k=rec['reuse']/k,
                                 relative_to_threshold=rec['reuse']/threshold,**rec))
    return dict(device=(torch.cuda.get_device_name(device) if str(device).startswith('cuda') else 'CPU'),
                torch=torch.__version__,cuda=torch.version.cuda,results=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--device',default='cpu')
    cli.add_argument('--output',type=Path)
    opt=cli.parse_args()
    evidence=json.dumps(report(opt.device),indent=2,ensure_ascii=False,allow_nan=False)
    if opt.output:
        opt.output.write_text(evidence+'\n',encoding='utf-8')
    else:
        print(evidence)
