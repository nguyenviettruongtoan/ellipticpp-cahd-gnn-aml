"""GNN baselines (GraphSAGE, GATv2, H2GCN, EvolveGCN-O) on identical causal inputs."""

import warnings
import torch
from torch import nn
from torch_geometric.nn import SAGEConv, GATv2Conv
from torch_geometric.utils import scatter

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def aggregate(h, edge):
    s, v = edge
    return scatter(h[s], v, dim=0, dim_size=len(h), reduce="mean")


def strict_two(b):
    # On the same-step bipartite projection two hops always return to the same type.
    s, v = b.edge_index[:, b.edge_type < 4]
    n = len(b.x)
    adj = torch.sparse_coo_tensor(
        torch.stack([v, s]), torch.ones_like(s, dtype=b.x.dtype), (n, n)
    ).coalesce()
    row, col = torch.sparse.mm(adj, adj).coalesce().indices()
    valid = (row != col) & (row < b.batch_size)
    return torch.stack([col[valid], row[valid]])


class Network(nn.Module):
    def __init__(self, name, in_dim=8, d=64):
        super().__init__()
        self.name = name
        self.input = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.ReLU())
        if name == "SAGE":
            self.conv1 = SAGEConv(d, d)
            self.conv2 = SAGEConv(d, d)
        elif name == "GATv2":
            self.conv1 = GATv2Conv(d, d // 2, heads=2, concat=True)
            self.conv2 = GATv2Conv(d, d // 2, heads=2, concat=True)
        elif name == "EvolveGCN-O":
            self.initial = nn.Parameter(torch.eye(d))
            self.cell = nn.LSTMCell(d, d)
        elif name != "H2GCN":
            raise ValueError(name)
        self.head = nn.Linear(d * (3 if name == "H2GCN" else 2), 2)

    def forward(self, b):
        h = self.input(b.x)
        if self.name == "H2GCN":
            m = torch.cat(
                [
                    aggregate(h, b.edge_index[:, b.edge_type < 4]),
                    aggregate(h, strict_two(b)),
                ],
                1,
            )
        elif self.name == "EvolveGCN-O":
            weight = self.initial
            state = torch.zeros_like(weight)
            history = []
            for _ in range(49):
                weight, state = self.cell(weight, (weight, state))
                history.append(weight)
            pooled = (aggregate(h, b.edge_index) + h) / 2
            m = torch.bmm(pooled[:, None, :], torch.stack(history)[b.time - 1]).squeeze(1)
        else:
            m1 = self.conv1(h, b.edge_index).relu()
            m = self.conv2(m1, b.edge_index)
        return (
            self.head(torch.cat([h, m.relu()], 1))
            .gather(1, b.kind.long()[:, None])
            .flatten()
        )
