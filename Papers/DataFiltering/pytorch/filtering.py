import math,torch,zlib
from collections import Counter
def best(grid):
    losses=torch.as_tensor(grid)
    if losses.ndim!=2 or not torch.isfinite(losses).any():raise ValueError("No measured grid")
    x=losses.masked_fill(~torch.isfinite(losses),float("inf"));i=int(x.argmin())
    return float(x.flatten()[i]),divmod(i,x.shape[1])
def random_baseline(vocab):return math.log(vocab)
def text_metrics(text):
    raw=text.encode("utf-8");n=len(raw)
    if not n:return dict(byte_entropy=0.,compressed_fraction=0.)
    return dict(byte_entropy=-sum(k/n*math.log2(k/n) for k in Counter(raw).values()),compressed_fraction=len(zlib.compress(raw))/n)
