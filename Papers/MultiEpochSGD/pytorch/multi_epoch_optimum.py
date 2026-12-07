"""Verifica dei teoremi 4.1 e 4.2 su regressioni scalari, con etichette riutilizzate."""
from fractions import Fraction as F
import heapq
import itertools
import math
import torch


def bernoulli_coefficients(n, k, p, variance, initial):
    """Coefficienti razionali di R(q), q=1-eta, a X bernoulliana. Per piccoli N e K."""
    if type(n) is not int or type(k) is not int or n < 0 or k < 1 or 2*n*k > 96:
        raise ValueError("attesi N≥0, K≥1 e grado 2NK≤96")
    p, v, u = (F(str(a)) for a in (p, variance, initial))
    if not 0 < p <= 1 or v < 0:
        raise ValueError("richiesti 0<p≤1 e varianza non negativa")
    coeff = [F(0)]*(2*n*k+1)
    for m in range(n+1):
        mass = math.comb(n,m)*p**m*(1-p)**(n-m)
        coeff[2*m*k] += mass*p*u*u/2
        if not m or not mass or not v:
            continue
        # Un'unica riga attiva ha età uniforme in ogni epoca; età indipendenti fra epoche.
        weights = [F(0)]*(2*m*k-1)
        for r in range(k):
            for a in range(m):
                weights[2*(r*m+a)] += 1
            for s in range(r):
                for h in range(2*m-1):
                    pairs = min(h+1, 2*m-1-h)
                    weights[(r+s)*m+h] += F(2*pairs,m)
        for j,w in enumerate(weights):
            t = w*mass*p*v/2
            coeff[j] += t
            coeff[j+1] -= 2*t
            coeff[j+2] += t
    return tuple(coeff)


def evaluate(coeff, eta):
    """Horner su un tensore di passi, con autograd sul device di eta."""
    if not eta.is_floating_point():
        raise ValueError("eta deve avere tipo floating point")
    a = eta.new_tensor(tuple(float(c) for c in coeff))
    out = torch.zeros_like(eta) + a[-1]
    for v in reversed(a[:-1].unbind()):
        out = out*(1-eta) + v
    return out


def _split(b):
    left, right = [], []
    while True:
        left.append(b[0]); right.append(b[-1])
        if len(b)==1:
            return tuple(left), tuple(reversed(right))
        b = tuple((x+y)/2 for x,y in zip(b,b[1:]))


def certified_minimum(coeff, tol=F(1,10**11), max_boxes=20000):
    """Involucro di Bernstein e bisezione razionale. Restituisce minore, maggiore e passo ammissibile."""
    a = tuple(map(F, coeff)); tol = F(tol)
    if not a or tol <= 0 or max_boxes < 1:
        raise ValueError("specifica della certificazione non valida")
    deg = len(a)-1
    b = tuple(sum((a[j]*F(math.comb(i,j),math.comb(deg,j)) for j in range(i+1)), F(0))
              for i in range(deg+1))
    # q=0 è ammesso, q=1 è solo un estremo del dominio chiuso per la minorazione.
    upper, best = b[0], F(0)
    count = itertools.count()
    queue = [(min(b), next(count), F(0), F(1), b)]
    boxes = 0
    while queue and upper-queue[0][0] > tol:
        if boxes >= max_boxes:
            raise RuntimeError("precisione richiesta non raggiunta")
        _, _, lo, hi, b = heapq.heappop(queue); boxes += 1
        left,right = _split(b); mid = (lo+hi)/2
        if left[-1] < upper:
            upper,best = left[-1],mid
        for a0,b0,block in ((lo,mid,left),(mid,hi,right)):
            lower = min(block)
            if lower < upper:
                heapq.heappush(queue,(lower,next(count),a0,b0,block))
    lower = min(upper,queue[0][0]) if queue else upper
    return dict(lower=lower, upper=upper, eta=1-best, subdivisions=boxes)


def certified_reuse(n,k,p,variance,initial,*,limit=32,tol=F(1,10**11)):
    """Primo intero m con R*(1,m) ≤ R*(k,n); rifiuta confronti non risolti."""
    if n < 1 or limit < 1:
        raise ValueError("attesi N e limite positivi")
    coeff = bernoulli_coefficients(n,k,p,variance,initial)
    target = certified_minimum(coeff,tol)
    for m in range(limit+1):
        candidate = bernoulli_coefficients(m,1,p,variance,initial)
        if candidate == coeff:
            return m,F(m,n)
        risk = certified_minimum(candidate,tol)
        if risk['upper'] <= target['lower']:
            return m,F(m,n)
        if risk['lower'] <= target['upper']:
            raise ArithmeticError(f"intervalli sovrapposti per m={m}")
    raise LookupError("nessun attraversamento entro il limite")


def constant_reference(n,k,variance,initial):
    """Rischio ESATTO per X=1 al passo di riferimento log(T)/(2T), stabile su grandi orizzonti."""
    if type(n) is not int or type(k) is not int or min(n,k)<1 or n*k<2:
        raise ValueError("richiesti K,N positivi e KN>1")
    if not (variance.ndim==initial.ndim==0 and variance.dtype==initial.dtype and
            variance.device==initial.device and variance.dtype==torch.float64 and
            torch.isfinite(variance) and torch.isfinite(initial) and variance>0):
        raise ValueError("attesi scalari finiti FP64 con varianza positiva sul medesimo device")
    N,T=float(n),float(n*k)
    eta=variance.new_tensor(math.log(T)/(2*T))
    age=N*torch.log1p(-eta); horizon=float(k)*age
    stay=torch.exp(age); hit=lambda a:-torch.expm1(a)
    bias=initial.square()*torch.exp(2*horizon)/2
    cross=(variance/N)*hit(horizon)*stay*hit((k-1)*age)/(1+stay)
    within=eta*variance*hit(2*horizon)/(2*(2-eta))
    risk=bias+cross+within
    return dict(eta=eta,risk=risk,log_ratio=(risk*T/math.log(T))/(variance/8),
                saturated_ratio=(risk*N)/(variance/2))


def report(device):
    mk=lambda x:torch.tensor(x,device=device,dtype=torch.float64)
    p,v,u='.47','.76','-1.23'
    n,k=3,2
    coeff=bernoulli_coefficients(n,k,p,v,u)
    cert=certified_minimum(coeff); eta=float(cert['eta'])
    m,r=certified_reuse(n,k,p,v,u)
    from Papers.MultiEpochSGD.pytorch.multi_epoch_risk import labelled_risk
    path=labelled_risk(mk([[0.],[1.]]),mk([.53,.47]),mk([-1.23]),mk(eta),mk(.76),n,k)
    samples={}
    for name,pairs in [('small',[(10**j,2) for j in (5,20,80,200)]),
                       ('large',[(10**j,10**(j//12)) for j in (12,24,48,96)])]:
        samples[name]=[dict(n=str(N),k=str(K),**{s:t.item() for s,t in constant_reference(N,K,mk(.76),mk(-1.23)).items()}) for N,K in pairs]
    return dict(device=(torch.cuda.get_device_name(device) if str(device).startswith('cuda') else 'CPU'),
                torch=torch.__version__,cuda=torch.version.cuda,n=n,k=k,p=p,variance=v,initial=u,
                certificate={s:str(t) for s,t in cert.items()},lower=float(cert['lower']),upper=float(cert['upper']),
                labelled_paths=path['paths'],labelled_risk=path['actual'].item(),step=eta,
                first_matching_size=m,reuse=str(r),at_reference_step=samples)


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    cli=argparse.ArgumentParser()
    cli.add_argument('--device',default='cpu')
    cli.add_argument('--output',type=Path)
    opt=cli.parse_args()
    evidence=json.dumps(report(opt.device),indent=2,ensure_ascii=False,allow_nan=False)
    if opt.output:
        opt.output.write_text(evidence+'\n',encoding='utf-8')
    else:
        print(evidence)
