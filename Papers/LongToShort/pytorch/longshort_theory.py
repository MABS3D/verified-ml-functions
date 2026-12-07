"""Offline layerwise merging. No RL reward or token-length loss is used here."""
from collections import OrderedDict
import torch
from Papers.LongToShort.pytorch.longshort import coefficients
def group_trace(loss,params,probes=16,generator=None):
    if not params or probes<1 or loss.numel()!=1:raise ValueError("A scalar loss, nonempty layer and probes required")
    g=torch.autograd.grad(loss,params,create_graph=True,allow_unused=True)
    total=loss.detach().new_zeros(())
    for j in range(probes):
        vs=[torch.randint(2,p.shape,device=p.device,generator=generator).to(p.dtype)*2-1 for p in params]
        terms=[(v*dg).sum() for v,dg in zip(vs,g) if dg is not None and dg.requires_grad]
        if terms:
            hz=torch.autograd.grad(sum(terms),params,allow_unused=True,retain_graph=j+1<probes)
            total=total+sum(((v*t).sum().detach() for v,t in zip(vs,hz) if t is not None),start=loss.detach().new_zeros(()))
    return total/probes
def hierarchical_merge(base,reason,groups,calibration,*,target=.5,alpha=.15,probes=16,seed=1,other=0.):
    """Return a merged CPU state dict and diagnostics. Calibration(model, group) returns scalar.
    The mapping groups lists disjoint parameter names per physical block. Ungrouped weights use other.
    Buffers must coincide since the linear interpolation has no meaning for IDs or positional metadata.
    """
    basep=dict(base.named_parameters());rp=dict(reason.named_parameters());names=[n for sets in groups.values() for n in sets]
    if set(basep)!=set(rp) or len(names)!=len(set(names)) or not set(names)<=set(basep):raise ValueError("Incompatible models or overlapping groups")
    if any(basep[n].shape!=rp[n].shape for n in basep):raise ValueError("Mismatched model dimensions")
    bb,rb=dict(base.named_buffers()),dict(reason.named_buffers())
    if set(bb)!=set(rb) or any(not torch.equal(q.detach().cpu(),rb[n].detach().cpu()) for n,q in bb.items()):raise ValueError("Incompatible model buffers")
    dev=next(base.parameters()).device;gen=torch.Generator(device=dev).manual_seed(seed)
    trace=[];norm2=[]
    for group,keys in groups.items():
        ps=[basep[n] for n in keys]
        trace.append(group_trace(calibration(base,group),ps,probes,gen))
        norm2.append(sum((rp[n].detach().to(basep[n])-basep[n].detach()).square().sum() for n in keys))
    tr=torch.stack(trace);ds=torch.stack(norm2);lam=coefficients(tr,ds,target,alpha)
    mult={n:float(c) for keys,c in zip(groups.values(),lam) for n in keys}
    merged=OrderedDict()
    for n,p in base.state_dict().items():
        if n in rp:merged[n]=torch.lerp(p.detach().cpu(),rp[n].detach().cpu().to(p.dtype),mult.get(n,other))
        else:merged[n]=p.detach().cpu().clone()
    return merged,{"groups":list(groups),"trace":tr.tolist(),"delta2":ds.tolist(),"coefficient":lam.tolist(),"unassigned_coefficient":other}
def backbone_merge(base,reason,length=512,examples=32,probes=16,k=1,seed=17,**kwargs):
    if base.config!=reason.config:raise ValueError("Identical model configurations required")
    gen=torch.Generator(device=base.lm_head_weight.device).manual_seed(seed)
    tokens=torch.randint(base.config.vocab,(examples,length+1),device=gen.device,generator=gen)
    groups={str(i):["layers."+str(i)+"."+n for n,_ in layer.named_parameters()] for i,layer in enumerate(base.layers)}
    def loss(model,_):
        from torch.nn.attention import sdpa_kernel,SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            z=model(tokens[:,:-1],k);return torch.nn.functional.cross_entropy(z.flatten(0,-2),tokens[:,1:].reshape(-1))
    return hierarchical_merge(base,reason,groups,loss,probes=probes,seed=seed,**kwargs)
