import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch_geometric.utils import scatter


class CaHD(nn.Module):
    def __init__(self, d=24, discrepancy=True):
        super().__init__()
        self.discrepancy = discrepancy
        self.input = nn.Linear(8, d)
        self.relation = nn.Embedding(7, d)
        self.freq = nn.Parameter(torch.randn(d // 2))
        self.similar = nn.Linear(2 * d, d)
        self.different = nn.Linear(3 * d, d)
        self.gate = nn.Linear(3 * d, d)
        self.mix = spectral_norm(nn.Linear(2 * d, d))
        self.head = nn.Linear(d, 2)

    def encode(self, b, augment=False):
        s, v = b.edge_index
        valid = b.time[s] <= b.time[v]
        if augment:
            valid = valid & (torch.rand_like(s, dtype=torch.float) > 0.15)
        s, v = s[valid], v[valid]
        x = F.dropout(b.x, p=0.15, training=augment)
        h = F.silu(self.input(x))
        phase = (b.time[v] - b.time[s])[:, None] * self.freq
        ctx = self.relation(b.edge_type[valid]) + torch.cat(
            [phase.sin(), phase.cos()], 1
        )
        u, target = h[s], h[v]
        msg = self.similar(torch.cat([u, ctx], 1))
        if self.discrepancy:
            diff = self.different(torch.cat([u - target, u * target, ctx], 1))
            gate = self.gate(torch.cat([target, u, ctx], 1)).sigmoid()
            msg = msg.lerp(diff, gate)
        agg = scatter(F.silu(msg), v, dim=0, dim_size=len(h), reduce="mean")
        return F.silu(self.mix(torch.cat([h, agg], 1))) + h

    def forward(self, b):
        return self.head(self.encode(b)).gather(1, b.kind.long()[:, None]).flatten()


def contrast(model, b):
    a, c = [F.normalize(model.encode(b, True)[: b.batch_size]) for _ in range(2)]
    logits = a @ c.T / 0.2
    ids = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2


def focal(logits, y):
    loss = F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
    return (1 + 3 * y) * loss * (1 - (-loss).exp()).square()


class GroupDRO(nn.Module):
    def __init__(self, eta=0.1):
        super().__init__()
        self.eta = eta
        self.register_buffer("q", torch.ones(5) / 5)

    def forward(self, loss, t):
        group = (t - 1) // 7
        risks = scatter(loss, group, dim=0, dim_size=5, reduce="mean")
        with torch.no_grad():
            self.q.copy_((self.q.log() + self.eta * risks.detach()).softmax(0))
        return self.q @ risks
