"""Appendix G.1. Stable differentiable parametrization in log10 compute."""
import math,torch
def log_curve(x,low,high,mid_log10,gamma):
    return low+(high-low)*torch.sigmoid((x-mid_log10)*gamma*math.log(10))
def local_line(x,reference,low,high,mid_log10,gamma):
    y=log_curve(reference,low,high,mid_log10,gamma)
    if high==low:return torch.zeros_like(x)+y
    return y+gamma*math.log(10)*(y-low)*(high-y)/(high-low)*(x-reference)
