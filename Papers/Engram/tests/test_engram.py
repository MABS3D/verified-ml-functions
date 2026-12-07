import math

import pytest
import torch
import torch.nn.functional as F

from Papers.Engram.pytorch.engram import Engram, alignment, allocate, cka, compression, lens_kl, pack_segments, retained

def small(branches=2, device="cpu"):
    torch.manual_seed(43)
    return Engram(compression(["c", "a", " A", "b"]), 4, heads=2, width=3, table_start=11,
                  branches=branches).to(device)

def test_canonical():
    assert compression([" À", "a", "𝔸", " ", "\n", "�","�"]).tolist() == [0,0,0,1,1,2,3]

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA is unavailable"))])
def test_lookup_and_convolution_reference(device):
    m = small(device=device).double()
    with torch.no_grad(): m.taps.normal_(0,0.2)
    ids = torch.tensor([[0,1,2,3,1,0,3,2,2,1]], device=device)
    docs = torch.tensor([[4,4,4,4,4,4,5,5,4,4]], device=device)
    x = torch.randn(1,10,2,4, device=device,dtype=torch.double,requires_grad=True)
    y = m(x,ids,docs)
    # Independent scalar-time reference. Compute N-grams and convolution inside each run.
    W = m.table.weight
    can = m.canon[ids].tolist()[0]
    mod = m.slots.tolist()
    mult = m.mult.tolist()
    runs = pack_segments(docs)
    def norm(a,g):
        return g*a/(a.square().sum()/a.numel()+m.eps).sqrt()
    rows = []
    histories = []
    for t, token in enumerate(can):
        if t==0 or docs[0,t]!=docs[0,t-1]:
            start=t
            histories=[]
        emb, offset = [], 0
        for n in (2,3):
            hh = 0
            for lag in range(n): hh ^= (can[t-lag] if t-lag >= start else m.pad)*mult[lag]
            for slots in mod[n-2]:
                emb.append(W[offset + hh%slots])
                offset += slots
        e = torch.cat(emb)
        v = m.value.weight@e
        us=[]
        for b in range(2):
            k = m.key.weight.reshape(2,4,-1)[b] @ e
            a = (torch.dot(norm(x[0,t,b],m.gq[b]),norm(k,m.gk[b]))/2).sigmoid()
            us.append(v*a)
        u = torch.stack(us)
        histories.append(torch.stack([norm(u[b],m.gc[b]) for b in range(2)]))
        conv = sum(m.taps[j]*histories[-1-j*m.n] for j in range(m.w) if j*m.n<len(histories))
        rows.append(x[0,t]+u+F.silu(conv))
    torch.testing.assert_close(y[0],torch.stack(rows),rtol=1e-10,atol=1e-10)
    y.square().sum().backward()
    assert x.grad.isfinite().all() and m.table.weight.grad.is_sparse
    assert set(m.table.weight.grad.coalesce().indices()[0].tolist()) == set(m.addresses(ids,runs).flatten().tolist())

def test_perturbations():
    m = small(1)
    with torch.no_grad(): m.taps.uniform_(-.3,.3)
    ids = torch.tensor([[0,1,2,3]*4])
    x = torch.randn(1,16,4)
    d = torch.tensor([[4]*8+[6]*8])
    y = m(x,ids,d)
    xp, ip = x.clone(), ids.clone()
    xp[:, :8] += 5; ip[:, :8] = 3
    torch.testing.assert_close(m(xp,ip,d)[:,8:],y[:,8:])
    xp, ip = x.clone(), ids.clone()
    xp[:, 5:] += 5; ip[:,5:] = 3
    torch.testing.assert_close(m(xp,ip,d)[:,:5],y[:,:5])
    torch.testing.assert_close(m(x[:,:1], ids[:,:1]), y[:,:1])

def test_metrics():
    x = torch.randn(3,9,7)
    assert cka(x,x*3).item()==pytest.approx(1)
    assert cka(x,torch.zeros_like(x)).isnan()
    assert alignment(torch.tensor([.1,.4,.4]),1).item()==2
    assert allocate(10,4,.75)==(4.5,1.5)
    assert retained(3,6)==50
    assert lens_kl(x,x,torch.randn(5,7)).abs().max()==0

@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0]<8,
                    reason="Native BF16 requires an Ampere or newer CUDA GPU")
def test_native_bf16():
    m=small(1,"cuda")
    x=torch.randn(1,8,4,device="cuda",requires_grad=True)
    ids=torch.arange(8,device="cuda")[None,:]%4
    with torch.autocast("cuda",dtype=torch.bfloat16): y=m(x,ids)
    y.square().mean().backward()
    assert y.isfinite().all() and m.key.weight.grad.isfinite().all()
