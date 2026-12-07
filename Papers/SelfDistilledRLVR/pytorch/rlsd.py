import math,torch
def credit(adv,teacher_token_logp,student_token_logp,eps=.2):
    if not 0<=eps<1:raise ValueError("Require strictly positive lower multiplier")
    with torch.no_grad():
        a=adv[...,None]
        logw=a.sign()*(teacher_token_logp-student_token_logp)
        return a*logw.clamp(math.log1p(-eps),math.log1p(eps)).exp()
def kl_decomposition(teachers,weights,student):
    bar=(weights[:,None]*teachers).sum(0)
    kl=lambda a,b:(torch.xlogy(a,a)-torch.xlogy(a,b)).sum(-1)
    return (weights*kl(teachers,student)).sum(),(weights*kl(teachers,bar)).sum(),kl(bar,student)
def gradient_deviation(teacher,bar,score):return -(teacher-bar)@score
def telescoped(prob):return (prob[...,1:]/prob[...,:-1]).prod(-1)
