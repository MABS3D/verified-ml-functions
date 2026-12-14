"""Stale-momentum interventions for Muon. Inputs are explicit, no optimizer mutation."""
import math
import torch


def polynomial(z):
    return 3.4445*z-4.775*z**3+2.0315*z**5


def spectrum(s, steps=5):
    for _ in range(steps):
        s = polynomial(s)
    return s


def fro(x):
    return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)


def spectral(x, steps=5, radius=None):
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    r = fro(x) if radius is None else radius
    return (u*spectrum(s.unsqueeze(-2)/r.clamp_min(torch.finfo(x.dtype).tiny), steps)) @ vh


def phi(x, steps=5, eps=0.):
    y = x/(fro(x)+eps).clamp_min(torch.finfo(x.dtype).tiny)
    transposed = y.size(-2) > y.size(-1)
    if transposed:
        y = y.mT
    for _ in range(steps):
        a = y @ y.mT
        y = 3.4445*y+(-4.775*a+2.0315*(a @ a)) @ y
    return y.mT if transposed else y


def step(w, momentum, grad, lr, beta=.95, steps=5):
    m = beta*momentum+(1-beta)*grad
    x = beta*m+(1-beta)*grad
    return w-lr*.2*math.sqrt(max(w.shape[-2:]))*phi(x, steps), m, x


def history(m0, t, beta=.95):
    return beta**(t+2)*m0


def delta(n, h, a=1., steps=5):
    return phi(n+a*h, steps)-phi(n, steps)


def doses(n, h, a, lam, steps=5):
    base = phi(n, steps)
    return phi(n+a*h, steps), base+lam*delta(n, h, steps=steps)


def split(n, h, a, steps=5):
    """Requires orthogonal column and row spaces and nonnegative a."""
    rho = (fro(n)**2+a**2*fro(h)**2).sqrt()
    return spectral(n, steps, rho)-spectral(n, steps), spectral(a*h, steps, rho)


def diagnostics(n, h, steps=5):
    u = delta(n, h, 1., steps)
    v = delta(n, h, .5, steps)
    return fro(v)/fro(u), v-u/2


def integral_form(nodes, weights, second):
    return -.5*torch.einsum("i,i...->...", weights*torch.minimum(nodes, 1-nodes), second)


def attenuation(z, j):
    a = 3.4445
    return 1-spectrum(z, j)/(a**j*z), (4.775/a)*(a**(2*j)-1)/(a*a-1)*z**2


def interval(n, h, delta_bar):
    r = fro(n+h)/fro(n+h/2)
    return (1-delta_bar)*r/2, r/(2*(1-delta_bar))


def exposure(n, h, a, weights):
    energy = lambda v: (weights*fro(delta(n, h, v)).square().flatten(-2).squeeze(-1)).sum()
    p = energy(a)/energy(1.)
    return p, p.sqrt()


def effects(muon, adam, b, retain_a, new_a, retain_b, new_b):
    shock = lambda loss: loss[b+50]-loss[b]
    return shock(muon), shock(muon)-shock(adam), retain_a-new_a, new_b-retain_b


def controls(n, h, beta, t):
    base = phi(n)
    u, v = delta(n, h), delta(n, h, .5)
    q0, q5 = diagnostics(n, h, 0)[0], diagnostics(n, h, 5)[0]
    return base+v, base+q5*u, base+q0*u, base+u/2, fro(u)*beta**t


def auxiliary(g, beta, count):
    return g.sign()/math.sqrt(max(g.shape[-2:])), 1/(1-beta), .26*math.exp(-count/378)
