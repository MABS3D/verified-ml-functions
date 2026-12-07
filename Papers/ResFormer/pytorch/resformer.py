"""Zhou et al. v5. Values have layout [batch, KV heads, tokens, width]."""
import torch
from torch import nn

class ValueResidual(nn.Module):
    def __init__(self,heads=1,complementary=False):
        super().__init__();self.a=nn.Parameter(torch.full((1,heads,1,1),.5))
        self.b=None if complementary else nn.Parameter(torch.full((1,heads,1,1),.5))
    def forward(self,v,first):
        if first is None:return v
        a=self.a.to(v.dtype); b=1-a if self.b is None else self.b.to(v.dtype)
        return a*first+b*v
def plus_weights(raw,scale):return scale*raw.softmax(0)
def dense(values,coeff):return torch.einsum("l,l...->...",coeff,torch.stack(tuple(values)))
def neutreno(attn,v,first,weight):return attn+weight*(first-v)
def shared_value(attn,first):return attn@first
