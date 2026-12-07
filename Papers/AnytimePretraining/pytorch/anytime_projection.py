"""Rischio esatto di una regressione gaussiana diagonale. Memoria O(d) in modalità senza gradienti."""
import argparse
import json
import time
import torch


def averaged_modes(eigen, initial_second, rates, variance, first, count):
    """Ogni voce del risultato è il contributo di un modo all'eccesso di rischio."""
    if eigen.ndim!=1 or eigen.shape!=initial_second.shape or rates.ndim!=1 or variance.ndim!=0:
        raise ValueError("attesi due vettori di modi, una schedule e una varianza scalare")
    if min(first,count)<0 or not count or first+count>len(rates)+1:
        raise ValueError("finestra fuori dai passi forniti")
    if not eigen.is_floating_point() or any(x.dtype!=eigen.dtype or x.device!=eigen.device for x in (initial_second,rates,variance)):
        raise ValueError("i tensori devono avere lo stesso dtype floating point e dispositivo")
    if not all(torch.isfinite(x).all().item() for x in (eigen,initial_second,rates,variance)) or (eigen<0).any() or (initial_second<0).any() or variance<0:
        raise ValueError("richiesti dati finiti, autovalori e secondi momenti non negativi")
    m=initial_second
    front=torch.zeros_like(m)
    accum=torch.zeros_like(m)
    h=first+count
    for t in range(h):
        if t>=first:
            accum=accum+2*front+m
            front=front+m
        if t+1<h:
            e=rates[t]
            u=e*eigen
            decay=1-u
            front=front*decay
            m=(decay.square()+u.square())*m+e.square()*eigen*(eigen.dot(m)+variance)
    return (.5/count**2)*eigen*accum


def measure(dim,burn,length,a,b,tau,sig2,device):
    if dim<1 or burn<0 or length<1 or not 1<a<b<=2*a or tau<=0 or sig2<0:
        raise ValueError("dimensione, finestra, esponenti o scale non validi")
    with torch.inference_mode():
        k=torch.arange(1,dim+1,device=device,dtype=torch.double)
        eigen=k.pow(-a);m=k.pow(-(b-a))
        t=torch.arange(1,burn+length,device=device,dtype=torch.double)
        rates=tau*t.pow(-(1-a/b))
        var=k.new_tensor(sig2)
        if k.is_cuda:torch.cuda.synchronize(k.device)
        clock=time.perf_counter()
        risk=averaged_modes(eigen,m,rates,var,burn,length).sum().item()
        elapsed=time.perf_counter()-clock
        return dict(dim=dim,burn=burn,length=length,gamma=1-a/b,a=a,b=b,tau=tau,
                    variance=sig2,initial_energy=eigen.dot(m).item(),trace=eigen.sum().item(),
                    excess_risk=risk,seconds=elapsed,device=torch.cuda.get_device_name(k.device) if k.is_cuda else 'CPU',
                    torch=torch.__version__,cuda=torch.version.cuda,dtype='float64')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dims",type=int,nargs="+",default=[128,2048,32768,500000])
    p.add_argument("--burn",type=int,default=32)
    p.add_argument("--length",type=int,default=32)
    p.add_argument("--a",type=float,default=1.5)
    p.add_argument("--b",type=float,default=2.25)
    p.add_argument("--tau",type=float,default=.1)
    p.add_argument("--variance",type=float,default=2.)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    print(json.dumps([measure(d,args.burn,args.length,args.a,args.b,args.tau,args.variance,args.device) for d in args.dims],indent=2))
