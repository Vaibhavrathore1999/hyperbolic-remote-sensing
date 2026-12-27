"""The flat switch must equal the c -> 0 limit of every hyperbolic operation the three methods use."""
import warnings; warnings.filterwarnings('ignore')
import torch, hyptorch.geometry_switch as g, hyptorch.pmath as pm, hyptorch.nn as hn
D = torch.float64
def unit(n, d, s):
    torch.manual_seed(s); x = torch.randn(n, d, dtype=D); return x / x.norm(dim=1, keepdim=True)
x, y = unit(40, 64, 0), unit(30, 64, 1)
torch.manual_seed(1); L = hn.HypLinear(64, 10, c=.1).double()
def run(mode, c):
    g.GEOMETRY = mode; P = hn.ToPoincare(c=c, ball_dim=64, riemannian=False, clip_r=.8); a, b = P(x), P(y)
    # Released HypLinear omits c in mobius_add, fixing that step at c=1. Pass c here to test the true limit.
    cls = pm.project(pm.mobius_add(pm.mobius_matvec(L.weight, a, c=c), pm.expmap0(L.bias, c=c), c=c), c=c)
    return a, pm.dist_matrix(a, b, c=c), cls
for name, h, f in zip(('point', 'distance', 'classifier'), run('hyperbolic', 1e-9), run('flat', .1)):
    e = (h - f).abs().max().item(); print(f'{name}: max difference from limit {e:.1e}'); assert e < 5e-5
g.GEOMETRY = 'flat'; assert torch.allclose(L(x), x @ L.weight.T + L.bias)
g.GEOMETRY = 'hyperbolic'
for d in (256, 8192):
    for c in (.05, .1):
        z = pm.expmap0(unit(24, d, 3), c=c); ct = torch.tensor(c, dtype=D); off = ~torch.eye(24, dtype=bool); G = []; V = []
        for fn in (pm._dist_matrix_released, pm._dist_matrix):
            q = z.clone().requires_grad_(); v = fn(q, q, ct); v[off].sum().backward(); V.append(v[off]); G.append(q.grad)
        rv = ((V[0] - V[1]).abs() / V[0]).max().item(); rg = ((G[0] - G[1]).norm() / G[0].norm()).item()
        print(f'closed form vs released, d={d} c={c}: relative value {rv:.1e}, gradient {rg:.1e}'); assert rv < 1e-4 and rg < 1e-4
for c, r, m in ((.1, 1.2, 'GCD'), (.1, 1.0, 'SimGCD'), (.05, 1.0, 'SelEx')):
    rr = c ** .5 * r; print(f'{m}: max dimensionless radius {rr:.3f}, conformal factor {2/(1-torch.tanh(torch.tensor(rr))**2):.3f} (2 = flat)')
