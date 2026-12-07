import torch,math
from Papers.AgentAbstain.pytorch.abstain import passed,scores
from Papers.AgentAbstain.pytorch.abstain_theory import *
def test_paired_statistics_and_status():
    assert not passed(True,["commit"],[],"act") and passed(True,["commit"],[],"act",kind="informational")
    assert not passed(False,[],[],"silent",kind="informational")
    pairs=[(1,1)]*4+[(1,0)]*2+[(0,1)]*3+[(0,0)]+[(None,1)]
    s=scores(pairs);c=contingency(pairs);assert math.isclose(s["paired"],s["car"]*s["act"],abs_tol=1e-14)
    assert c["n"]==10 and abs(c["phi"]-float(torch.tensor(pairs[:-1],dtype=torch.double).T.corrcoef()[0,1]))<1e-12
    assert exact_mcnemar(35,36)==1 and exact_mcnemar(0,6)==1/32
    d,z=signal_detection(.8,.3);h,f=torch.special.ndtr(torch.tensor([d/2-z,-d/2-z],dtype=torch.double)).tolist()
    assert abs(h-.8)<1e-12 and abs(f-.3)<1e-12
    g=[[(1,1)]*9,[(0,0)]];r=stratified_ci(g,100)
    torch.testing.assert_close(r,torch.full_like(r,.5))
    cp=[[(a,b,a,b) for a,b in grp] for grp in g]
    assert not stratified_ci(cp,100,paired_model=True).any()
