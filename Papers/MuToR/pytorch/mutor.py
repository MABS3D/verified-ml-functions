"""Interleaved MuToR registers. Figure 2 permits a register to read itself."""
import torch
import torch.nn.functional as F
def target_layout(tokens,segments,offset):
    b,t=tokens.shape
    if t<1:raise ValueError("Empty example")
    d=torch.as_tensor(offset,device=tokens.device).expand(b).long()
    if (d<1).any():raise ValueError("Positive offset required")
    i=torch.arange(2*t-1,device=tokens.device);src=i//2;reg=i%2==1
    seg=segments[:,src]
    idx=torch.arange(t,device=tokens.device).expand(b,-1)
    starts=torch.where(torch.cat([torch.ones_like(segments[:,:1],dtype=torch.bool),
        segments[:,1:]!=segments[:,:-1]],1),idx,0).cummax(1).values
    run=starts[:,src]
    pos=src-run+reg*(d[:,None]-1)
    targets=src+torch.where(reg,d[:,None],1)
    safe=targets.clamp_max(t-1)
    valid=(targets<t)&(starts.gather(1,safe)==run)&(seg>=0)
    labels=tokens.gather(1,safe).masked_fill(~valid,-100)
    return i,src,reg,run,pos,labels
def layout(tokens,segments,offset,reg_id):
    i,src,reg,run,pos,labels=target_layout(tokens,segments,offset)
    mask=(i[None,:]<=i[:,None])&(~reg[None,:]|(i[None,:]==i[:,None]))
    mask=mask[None]&(run[:,None,:]==run[:,:,None])
    return tokens[:,src].masked_fill(reg,reg_id),pos,mask[:,None],labels,reg
def losses(logits,labels,reg,alpha=.5):
    def group(select):
        x,y=logits[:,select],labels[:,select];n=(y!=-100).sum()
        return F.cross_entropy(x.reshape(-1,x.size(-1)).float(),y.reshape(-1),ignore_index=-100,reduction="sum")/n.clamp_min(1)
    return (1-alpha)*group(~reg)+alpha*group(reg)
def sample_offsets(batch,max_d,device,generator=None):return torch.randint(1,max_d+1,(batch,),device=device,generator=generator)
def image_offset(h,w,width):return (h-1)*width+w-1
