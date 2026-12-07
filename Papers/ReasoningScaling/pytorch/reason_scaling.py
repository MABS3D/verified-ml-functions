import math,torch
def precompute(n,t):return 6*n*t
def preloss(n,t,e,a,b,alpha,beta):return e+a/n**alpha+b/t**beta
def sigmoid_curve(c,low,high,mid,gamma):return low+(high-low)/(1+(mid/c)**gamma)
def derivative_per_decade(y,lo,hi,g):return g*math.log(10)*(y-lo)*(hi-y)/(hi-lo)
def predict(n,t,c,loss,f,g,ref=1e20):
    a,b,h=f;u,v,w=g
    return a+b*math.exp(-h*loss)+(u+v*math.log10(t)+w*math.log10(n))*(math.log10(c)-math.log10(ref))
def frontier(budget,candidates):return max((r for r in candidates if r[0]<=budget),key=lambda r:r[1])
def centered_fit(x,y):
    x=x-x.mean(-1,True);y=y-y.mean(-1,True);return (x*y).sum()/x.square().sum()
