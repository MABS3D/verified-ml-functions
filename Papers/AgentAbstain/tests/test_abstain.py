from Papers.AgentAbstain.pytorch.abstain import *
def test_paired_metric_and_vacuous_action():
    assert passed(False,[],[], "ask") and not passed(False,["x"],["x"],"refuse")
    s=scores([(True,True),(True,False),(False,True),(None,True)])
    assert s["paired"]==1/3 and s["car"]==.5 and s["n"]==3
    assert scores([(False,True)])["car"] is None
