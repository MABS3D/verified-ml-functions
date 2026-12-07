"""CompleteP v4, Table 1. Factors multiply the corresponding base values."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Scales:
    width:float
    depth:float
    alpha:float=1.
    def __post_init__(self):
        if min(self.width,self.depth)<=0:raise ValueError("Positive width and depth ratios required")
    @property
    def branch(self):return self.depth**(-self.alpha)
    @property
    def readout(self):return 1/self.width
    def factors(self,group):
        """Return (init variance, learning rate, weight decay, epsilon) factors."""
        m,l,a=self.width,self.depth,self.alpha
        if group=="hidden":return 1/m,l**(a-1)/m,m,self.branch/m
        if group in ("pre_norm","bias"):return 1,l**(a-1),1,self.branch/m
        if group in ("emb","unemb","final_norm"):return 1,1,1,1/m
        raise KeyError(group)
    def optimizer(self,group,lr,wd,eps):
        _,s,w,e=self.factors(group)
        return dict(lr=s*lr,weight_decay=wd*w,eps=eps*e)
def feature_update(u,v,du,dv,x):
    return du@v@x + u@dv@x,du@dv@x
def variance(h,s,l,a,k):return h*(1+s**2*l**(-2*a)/2)**k
def taylor_exponent(alpha,k):return -alpha+k*(alpha-1)
