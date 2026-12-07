import torch
def epoch_map(x,y,order,eta):
    d=x.size(-1);I=torch.eye(d,device=x.device,dtype=x.dtype);A=I.clone();b=x.new_zeros(d)
    for i in order:
        mat=I-eta*torch.outer(x[i],x[i]);A=mat@A;b=mat@b+eta*y[i]*x[i]
    return A,b
def sgd(x,y,perms,eta):
    w=x.new_zeros(x.size(-1))
    for perm in perms:
        for i in perm:w=w-eta*(w.dot(x[i])-y[i])*x[i]
    return w
def effective_reuse(n,target_risk,fresh_trials):
    candidates=[size for size,risk in fresh_trials if risk<=target_risk]
    return min(candidates)/n if candidates else float("inf")
def excess(w,wstar,h):return .5*(w-wstar)@h@(w-wstar)
