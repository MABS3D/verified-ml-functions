import torch
def moment(eigen,m,eta,sigma2):
    el=eigen*eta;return (1-2*el+2*el.square())*m+eta**2*eigen*(eigen.dot(m)+sigma2)
def gamma(a,b):return 1-a/b
def horizon_free(t,peak,power=.5):return peak/max(1,t)**power
class WeightAverage:
    """CPU fp32 parameters. beta=None computes a uniform average of supplied snapshots."""
    def __init__(self,beta=None):
        if beta is not None and not 0<=beta<1:raise ValueError("Invalid EMA decay")
        self.beta,self.n,self.values=beta,0,{}
    @torch.no_grad()
    def update(self,model):
        self.n+=1;weight=1/self.n if self.beta is None else 1-self.beta
        for name,p in model.named_parameters():
            x=p.detach().to(device="cpu",dtype=torch.float32)
            if name in self.values:self.values[name].lerp_(x,weight)
            else:self.values[name]=x.clone()
    def state_dict(self):return dict(n=self.n,beta=self.beta,values=self.values)
    def load_state_dict(self,s):self.n,self.beta,self.values=s["n"],s["beta"],{k:t.cpu() for k,t in s["values"].items()}
    @torch.no_grad()
    def apply_to(self,model):
        for name,p in model.named_parameters():p.copy_(self.values[name].to(p))
def tail_mean(states):
    if not states:raise ValueError("Empty window")
    return {k:torch.stack([s[k].cpu().float() for s in states]).mean(0) for k in states[0]}
