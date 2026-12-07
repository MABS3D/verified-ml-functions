import torch
def trace_hessian(loss,w,probes=16,generator=None):
    g=torch.autograd.grad(loss,w,create_graph=True)[0];out=[]
    for i in range(probes):
        z=torch.randint(2,w.shape,device=w.device,generator=generator).to(w.dtype)*2-1
        hz=torch.autograd.grad((g*z).sum(),w,retain_graph=i+1<probes)[0]
        out.append((hz*z).sum().detach())
    return torch.stack(out).mean()
def coefficients(trace,delta2,target=.5,alpha=.15):
    s=trace*delta2;span=s.max()-s.min()
    if not span.item():return torch.full_like(s,target)
    v=(s-s.min())/span
    return target+alpha*(2*v-1-v.mean())
def merge(base,reason,coeff):return base+coeff*(reason-base)
