"""CaHD-GNN+: Causal Heterophily-Discrepancy Temporal GNN with Contrastive SSL & GroupDRO."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch_geometric.utils import scatter


class DiscrepancyLayer(nn.Module):
    """One causal heterophily-aware message-passing layer with Bochner time encoding."""

    def __init__(self, d=64, discrepancy=True):
        super().__init__()
        self.discrepancy = discrepancy
        self.relation = nn.Embedding(7, d)
        self.freq = nn.Parameter(torch.randn(d // 2) * 0.25)
        self.similar = nn.Linear(2 * d, d)
        self.different = nn.Linear(3 * d, d)
        self.gate = nn.Linear(3 * d, d)
        self.mix = spectral_norm(nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, edge_index, edge_type, time, augment=False):
        s, v = edge_index
        valid = time[s] <= time[v]
        if augment:
            valid = valid & (torch.rand_like(s, dtype=torch.float) > 0.15)
        s, v = s[valid], v[valid]
        phase = (time[v] - time[s]).float()[:, None] * self.freq[None, :]
        ctx = self.relation(edge_type[valid]) + torch.cat([phase.sin(), phase.cos()], dim=1)
        u, target = h[s], h[v]
        msg = self.similar(torch.cat([u, ctx], dim=1))
        if self.discrepancy:
            diff = self.different(torch.cat([u - target, u * target, ctx], dim=1))
            gate = self.gate(torch.cat([target, u, ctx], dim=1)).sigmoid()
            msg = msg.lerp(diff, gate)
        agg = scatter(F.silu(msg), v, dim=0, dim_size=len(h), reduce="mean")
        return self.norm(F.silu(self.mix(torch.cat([h, agg], dim=1))) + h)


class CaHD(nn.Module):
    """2-layer Causal Heterophily-Discrepancy Temporal GNN for Tx & Wallet AML."""

    def __init__(self, in_dim=8, d=64, discrepancy=True, num_layers=2):
        super().__init__()
        self.in_dim = in_dim
        self.d = d
        self.discrepancy = discrepancy
        self.tx_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.wallet_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.layers = nn.ModuleList(
            [DiscrepancyLayer(d=d, discrepancy=discrepancy) for _ in range(num_layers)]
        )
        self.head = nn.Linear(d, 2)

    def encode(self, b, augment=False):
        x = F.dropout(b.x, p=0.15, training=augment)
        is_tx = b.kind.bool()[:, None]
        h = torch.where(is_tx, self.tx_proj(x), self.wallet_proj(x))
        for layer in self.layers:
            h = layer(h, b.edge_index, b.edge_type, b.time, augment=augment)
        return h

    def forward(self, b):
        return self.head(self.encode(b)).gather(1, b.kind.long()[:, None]).flatten()


def contrast(model, b):
    """InfoNCE contrastive SSL over unlabeled (Unknown) nodes with causal subgraph views."""
    a, c = [F.normalize(model.encode(b, True)[: b.batch_size], dim=-1) for _ in range(2)]
    logits = a @ c.T / 0.2
    ids = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) / 2


def focal(logits, y, pos_weight=3.0):
    """Class-balanced focal binary cross-entropy for highly imbalanced AML classes."""
    loss = F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
    return (1.0 + pos_weight * y.float()) * loss * (1.0 - (-loss).exp()).square()


class GroupDRO(nn.Module):
    """Temporal GroupDRO (Sagawa et al.) across 5 chronological buckets of training steps 1..34."""

    def __init__(self, eta=0.1, num_groups=5):
        super().__init__()
        self.eta = eta
        self.num_groups = num_groups
        self.register_buffer("q", torch.ones(num_groups) / num_groups)

    def forward(self, loss, t):
        group = ((t - 1) // 7).clamp(0, self.num_groups - 1)
        risks = scatter(loss, group, dim=0, dim_size=self.num_groups, reduce="mean")
        with torch.no_grad():
            self.q.copy_((self.q.log() + self.eta * risks.detach()).softmax(0))
        return self.q @ risks
