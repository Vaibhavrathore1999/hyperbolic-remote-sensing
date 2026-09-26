"""Same projection and tangent prototype parameters; different geometry."""
import geoopt
import torch
from torch import nn
from torch.nn import functional as F


def clip_tangent(x, radius=1.0):
    norms = x.norm(dim=-1, keepdim=True)
    return x * (radius / norms.clamp_min(1e-12)).clamp(max=1), (norms > radius).float().mean()


class GeometryHead(nn.Module):
    def __init__(self, input_dim, dim, classes, geometry, curvature=1.0, learnable=False, clip_norm=1.0, temperature=1.0):
        super().__init__()
        self.geometry, self.clip_norm, self.temperature = geometry, clip_norm, temperature
        self.projection = nn.Linear(input_dim, dim)
        self.prototypes = nn.Parameter(torch.randn(classes, dim) * .02)
        # geoopt owns the exponential map and metric. Curvature is passed explicitly
        # to its functional operations so bounded c remains differentiable.
        if learnable:
            t = torch.tensor((curvature - .01) / (10 - .01)).clamp(1e-6, 1-1e-6)
            self.raw_c = nn.Parameter(torch.logit(t))
        else:
            self.register_buffer("fixed_c", torch.tensor(float(curvature)))

    @property
    def c(self):
        if hasattr(self, "raw_c"):
            return .01 + 9.99 * self.raw_c.sigmoid()
        return self.fixed_c

    def expmap(self, x):
        return geoopt.manifolds.stereographic.math.expmap0(x, k=-self.c)

    def embed(self, x):
        z = self.projection(x)
        if self.geometry == "euclidean":
            return F.normalize(z, dim=-1), z.new_tensor(0.)
        z, fraction = clip_tangent(z, self.clip_norm)
        return self.expmap(z), fraction

    def prototype_points(self):
        if self.geometry == "euclidean":
            return F.normalize(self.prototypes, dim=-1)
        p, _ = clip_tangent(self.prototypes, self.clip_norm)
        return self.expmap(p)

    def similarity(self, x, y):
        if self.geometry == "euclidean":
            return x @ y.T
        return -poincare_pairwise(x, y, self.c)

    def radius(self, x):
        if self.geometry == "euclidean":
            return x.norm(dim=-1)
        return geoopt.manifolds.stereographic.math.dist0(x, k=-self.c)

    def forward(self, x):
        z, fraction = self.embed(x)
        return self.similarity(z, self.prototype_points()) / self.temperature, fraction


def poincare_pairwise(x, y, c):
    """The Poincaré metric, without a query×gallery×dimension intermediate.

    d_c(x,y) = 2/sqrt(c) asinh(sqrt(c)||x-y|| /
                   sqrt((1-c||x||²)(1-c||y||²))).
    float64 inner products avoid cancellation for nearby points; returning the
    input dtype preserves the training precision. Tests compare this expression
    and its gradients to geoopt's Möbius-addition implementation.
    """
    xd, yd, cd = x.double(), y.double(), c.double()
    x2, y2 = xd.square().sum(-1), yd.square().sum(-1)
    squared = (x2[:,None] + y2[None,:] - 2*(xd @ yd.T)).clamp_min(0.)
    # Tiny floor makes the derivative at coincident points finite.
    euclidean = squared.clamp_min(1e-24).sqrt()
    denominator = ((1-cd*x2).clamp_min(1e-15)[:,None] * (1-cd*y2).clamp_min(1e-15)[None,:]).sqrt()
    distance = 2/cd.sqrt() * torch.asinh(cd.sqrt()*euclidean/denominator)
    return distance.to(x.dtype)
