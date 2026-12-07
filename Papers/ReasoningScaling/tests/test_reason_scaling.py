import math
from Papers.ReasoningScaling.pytorch.reason_scaling import *
def test_per_decade_derivative():
    x=1e20;f=(1.,2.,.3);g=(.2,0.,0.)
    assert abs(predict(10,20,10*x,3,f,g)-predict(10,20,x,3,f,g)-.2)<1e-8
    y=sigmoid_curve(x,0,1,x,.2);eps=.00001
    diff=(sigmoid_curve(x*10**eps,0,1,x,.2)-sigmoid_curve(x/10**eps,0,1,x,.2))/(2*eps)
    assert abs(diff-derivative_per_decade(y,0,1,.2))<1e-8
