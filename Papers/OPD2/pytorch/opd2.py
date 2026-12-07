import torch
def advantages(student,teacher,base):
    """Normalized log distributions on exactly the same outcome space."""
    if student.shape!=teacher.shape or student.shape!=base.shape:raise ValueError("Align outcome spaces first")
    with torch.no_grad():
        p=student.exp();center=lambda v:v-(p*v).sum(-1,True)
        a=center(teacher-student);b=center(teacher-base)
        return torch.where(a*b>0,b,0)
def loss(student,teacher,base,token,mask):
    a=advantages(student,teacher,base).gather(-1,token[...,None]).squeeze(-1)
    lp=student.gather(-1,token[...,None]).squeeze(-1)
    return -(lp*a*mask).sum()/mask.sum().clamp_min(1)
