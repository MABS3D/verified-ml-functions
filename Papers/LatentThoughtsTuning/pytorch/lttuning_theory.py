"""LT-Tuning on the recurrent backbone. Single-example reference for dynamic control steps."""
import torch
from torch import nn
import torch.nn.functional as F
from Papers.LatentThoughtsTuning.pytorch.lttuning import prediction,fusion,latent_positions
class LTFrontend(nn.Module):
    def __init__(self,model,control_id,*,layer=None,adapter_width=None):
        super().__init__();self.model=model;self.control=int(control_id);self.layer=layer;d=model.config.d
        if not 0<=self.control<model.config.vocab or layer is not None and not 0<=layer<len(model.layers):
            raise ValueError("Invalid control token or source layer")
        self.adapter=nn.Identity() if adapter_width is None else nn.Sequential(nn.Linear(d,adapter_width,bias=False),nn.GELU(),nn.Linear(adapter_width,d,bias=False))
    @torch.no_grad()
    def mark(self,prefix,targets,tau,k=1):
        ids=torch.cat((prefix,targets),1)
        return latent_positions(self.model(ids[:,:-1],k)[:,prefix.size(1)-1:],targets,tau)
    def state(self,ids,x,real,k):
        saved=[];hook=None
        if self.layer is not None:
            hook=self.model.layers[self.layer].register_forward_hook(lambda m,inps,out:saved.append(out[0][:,-1]))
        try:final=self.model.hidden_from_embeddings(ids,x,real,k)[:,-1]
        finally:
            if hook is not None:hook.remove()
        return self.model.logits(final),saved[-1] if saved else final
    def feedback(self,z,h,stage,alpha,temperature,top_p):
        if stage==2:return self.adapter(h)
        if stage!=3 or not 0<=alpha<=1:raise ValueError("Choose stage 2 or 3 and a convex fusion")
        return fusion(alpha,self.adapter(h),prediction(z,self.model.lm_head_weight,self.control,temperature,top_p))
    def run(self,prefix,steps,*,targets=None,mark=None,k=1,stage=3,alpha=.5,temperature=1.,top_p=1.,eos=None):
        if prefix.ndim!=2 or len(prefix)!=1 or prefix.size(1)==0 or steps<0:raise ValueError("One nonempty prefix and a nonnegative horizon required")
        scripted=targets is not None
        if stage not in (2,3) or not 0<=alpha<=1:raise ValueError("Invalid training stage or fusion weight")
        if scripted and (mark is None or targets.ndim!=2 or len(targets)!=1 or targets.shape!=mark.shape or (targets==self.control).any()):
            raise ValueError("Explicit targets and a matching marker mask are required")
        if scripted:
            actions=[t for token,b in zip(targets[0].tolist(),mark[0].tolist()) for t in ((self.control,token) if b else (token,))]
        ids=prefix;x=self.model.embed(prefix);real=torch.ones_like(prefix,dtype=torch.bool);losses=[];emitted=[]
        for i in range(len(actions) if scripted else steps):
            z,h=self.state(ids,x,real,k);act=actions[i] if scripted else int(z.argmax(-1).item())
            token=prefix.new_tensor([[act]])
            if scripted:losses.append(F.cross_entropy(z,token[:,0]))
            v=self.feedback(z,h,stage,alpha,temperature,top_p)[:,None] if act==self.control else self.model.embed(token)
            ids=torch.cat((ids,token),1);x=torch.cat((x,v),1)
            real=torch.cat((real,torch.full_like(token,act!=self.control,dtype=torch.bool)),1);emitted.append(act)
            if not scripted and act==eos:break
        return dict(actions=emitted,embeddings=x,lexical=real,loss=torch.stack(losses).mean() if losses else None)
def segment_distance(x,left,right):
    u=right-left;den=u.square().sum(-1,keepdim=True);s=((x-left)*u).sum(-1,keepdim=True)/torch.where(den>0,den,torch.ones_like(den))
    return (x-left-s.clamp(0,1)*u).norm(dim=-1)
