import math
def factor(step,warm,decay_at=None,decay_steps=1,shape="linear",floor=0.):
    if min(step,warm)<0 or not 0<=floor<=1:raise ValueError("Invalid WSD boundaries")
    if warm and step<warm:return step/warm
    if decay_at is None or step<=decay_at:return 1.
    if decay_steps<=0:raise ValueError("Positive decay interval required")
    t=min(1.,(step-decay_at)/decay_steps)
    if shape=="linear":w=1-t
    elif shape=="cosine":w=(1+math.cos(math.pi*t))/2
    elif shape=="sqrt":w=1-t**.5
    else:raise ValueError("Unknown decay")
    return floor+(1-floor)*w
def scaling(n,d,cn,cd,a,b,irreducible):return cn*n**(-a)+cd*d**(-b)+irreducible
def optimal(compute,cn,cd,a,b):
    k=(a*cn/(b*cd))**(1/(a+b));n=k*(compute/6)**(b/(a+b));return n,compute/(6*n)
