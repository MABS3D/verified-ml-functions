import torch
import torch.nn.functional as F
def distill(teacher,student,normalize=True,eps=1e-6):
    """Designated answer-prefix token activations [layers, batch, width]."""
    if teacher.shape!=student.shape or teacher.ndim!=3:raise ValueError("Mismatched designated token states")
    teacher=teacher.detach()
    scale=teacher.std((1,2),correction=0,keepdim=True).clamp_min(eps) if normalize else 1
    return ((teacher-student).abs()/scale).mean()
def objective(student_logits,answer,teacher_logits,reason_answer,ht,hs,weights=(1.,1.,1.)):
    ce=lambda x,y:F.cross_entropy(x.float().flatten(0,-2),y.flatten(),ignore_index=-100)
    a,b,c=weights;return a*ce(student_logits,answer)+b*distill(ht,hs)+c*ce(teacher_logits,reason_answer)
def reason_term(values,keys,q):return values.mT@(keys@q)
