"""CaHD-GNN+ v2.1: Directional 4-Family & Bochner-FiLM Adaptive Discrepancy Temporal GNN
with Native CUDA scatter_reduce_, Shared-Anchor Projection, Jumping Knowledge Ego-Skip,
Causal Cross-Entity Risk Fusion, Contrastive SSL & Target-Decoupled Temporal GroupDRO.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch_geometric.utils import scatter

# Directional 4-family macro edge mapping for fine relations 0..7:
#   0: Tx -> Tx            (rel 7)             — full discrepancy gate (UTXO spend flow)
#   1: Wallet -> Tx        (rels 0, 1, 5, 6)   — full discrepancy gate (target is Tx hub)
#   2: Tx -> Wallet        (rels 2, 3)         — bounded protective gate (target is 1-deg Wallet)
#   3: Wallet -> Wallet    (rel 4)             — temporal velocity gate (same-entity history)
MACRO_MAP = [1, 1, 2, 2, 3, 1, 1, 0]
MACRO_NAMES = ("Tx-Tx", "Wallet->Tx", "Tx->Wallet", "Wallet-Wallet")


def _scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Fast native PyTorch CUDA/CPU segment max (avoids slow PyG fallback without torch-scatter)."""
    if src.dim() == 1:
        out = torch.full((dim_size,), float("-inf"), dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, index, src, reduce="amax", include_self=False)
        return out
    out = torch.full((dim_size, src.size(1)), float("-inf"), dtype=src.dtype, device=src.device)
    idx = index[:, None].expand(-1, src.size(1))
    out.scatter_reduce_(0, idx, src, reduce="amax", include_self=False)
    return out


class AdaDiscrepancyLayer(nn.Module):
    """Causal heterophily-aware message passing with 4-Family Directional & Bochner-FiLM Adaptive Gate."""

    def __init__(self, d=64, discrepancy=True, adaptive_gate=True, num_relations=8, dropout=0.20):
        super().__init__()
        self.d = d
        self.discrepancy = discrepancy
        self.adaptive_gate = adaptive_gate
        self.num_relations = num_relations
        self.dropout = dropout
        self.register_buffer("macro_map", torch.tensor(MACRO_MAP, dtype=torch.long))
        self.relation = nn.Embedding(num_relations, d)

        if adaptive_gate:
            # 4 directional macro edge families: 0=Tx-Tx, 1=Wallet->Tx, 2=Tx->Wallet, 3=Wallet-Wallet
            self.freq = nn.Parameter(torch.randn(4, d // 2) * 0.25)
            self.sim_projs = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])
            if discrepancy:
                self.diff_projs = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(4)])
                self.gate_projs = nn.ModuleList([nn.Linear(3 * d, d) for _ in range(4)])
                self.film = nn.Linear(d, 2 * d)
                self.time_gate = nn.Linear(d, d)
                self.type_decay_bias = nn.Parameter(torch.full((4, d), 0.5))
                # Directional initialization: full expressiveness on Tx targets (0,1),
                # protective damping on 1-degree Wallet targets (2) & homophilous self-history (3)
                init_bias = torch.zeros(num_relations, d)
                init_bias[2] = -2.0
                init_bias[3] = -2.0
                init_bias[4] = -1.5
                self.rel_gate_bias = nn.Parameter(init_bias)
                # Bounded gate ceiling per directional family (protects Tx->Wallet against Post-Shock noise)
                self.register_buffer("gate_cap", torch.tensor([1.0, 1.0, 0.35, 0.50], dtype=torch.float32))
            self.attn_q = nn.Parameter(torch.randn(4, d) * (1.0 / math.sqrt(d)))
            self.mix = spectral_norm(nn.Linear(3 * d, d))
        else:
            self.freq = nn.Parameter(torch.randn(d // 2) * 0.25)
            self.similar = nn.Linear(2 * d, d)
            if discrepancy:
                self.different = nn.Linear(3 * d, d)
                self.gate = nn.Linear(3 * d, d)
            self.mix = spectral_norm(nn.Linear(2 * d, d))

        self.norm = nn.LayerNorm(d)
        self.last_gate_stats = None

    def forward(self, h, edge_index, edge_type, time, augment=False, record_gates=False):
        n_nodes = len(h)
        s, v = edge_index
        valid = time[s] <= time[v]
        if augment:
            valid = valid & (torch.rand_like(s, dtype=torch.float) > 0.15)
        s, v = s[valid], v[valid]
        et = edge_type[valid].clamp(0, self.num_relations - 1)

        if len(s) == 0:
            return self.norm(h)

        if not self.adaptive_gate:
            phase = (time[v] - time[s]).float()[:, None] * self.freq.float()[None, :]
            ctx = self.relation(et).to(h.dtype) + torch.cat([phase.sin(), phase.cos()], dim=1).to(h.dtype)
            u, target = h[s], h[v]
            msg = self.similar(torch.cat([u, ctx], dim=1))
            if self.discrepancy:
                diff = self.different(torch.cat([u - target, u * target, ctx], dim=1))
                gate = self.gate(torch.cat([target, u, ctx], dim=1)).sigmoid()
                msg = msg.lerp(diff, gate)
            agg = scatter(F.silu(msg).float(), v, dim=0, dim_size=n_nodes, reduce="mean").to(h.dtype)
            mixed = F.dropout(F.silu(self.mix(torch.cat([h, agg], dim=1))), p=self.dropout, training=self.training)
            return self.norm(h.float() + mixed.float()).to(h.dtype)

        macro = self.macro_map[et]
        dt_log = torch.log1p((time[v] - time[s]).float().clamp(min=0.0))[:, None]
        omega = self.freq[macro].float()
        phase = dt_log * omega
        scale = math.sqrt(2.0 / self.d)
        phi = (scale * torch.cat([phase.sin(), phase.cos()], dim=1)).to(h.dtype)
        ctx = self.relation(et).to(h.dtype) + phi

        u, target = h[s], h[v]
        u_hat = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-6).to(h.dtype)
        v_hat = F.normalize(target.float(), p=2.0, dim=-1, eps=1e-6).to(h.dtype)
        delta = u_hat - v_hat
        prod = u_hat * v_hat

        work_dtype = (
            torch.get_autocast_dtype("cuda")
            if (h.is_cuda and torch.is_autocast_enabled("cuda"))
            else h.dtype
        )
        msg = torch.empty((len(s), self.d), dtype=work_dtype, device=h.device)
        if self.discrepancy:
            gamma, beta = self.film(ctx).chunk(2, dim=-1)
            rho = torch.sigmoid(self.time_gate(phi) + self.type_decay_bias[macro])
            gate_all = torch.empty_like(msg) if record_gates else None

        for k in (0, 1, 2, 3):
            mk = macro == k
            if not mk.any():
                continue
            m_sim = self.sim_projs[k](u[mk]) + ctx[mk].to(work_dtype)
            if self.discrepancy:
                diff_in = torch.cat([delta[mk], prod[mk]], dim=-1)
                m_diff = (1.0 + torch.tanh(gamma[mk])) * self.diff_projs[k](diff_in) + beta[mk]
                gate_in = torch.cat([v_hat[mk], delta[mk], ctx[mk]], dim=-1)
                g_k = (
                    self.gate_cap[k]
                    * rho[mk]
                    * torch.sigmoid(self.gate_projs[k](gate_in) + self.rel_gate_bias[et[mk]])
                )
                msg[mk] = (m_sim + g_k * (m_diff - m_sim)).to(work_dtype)
                if record_gates:
                    gate_all[mk] = g_k.detach().to(work_dtype)
            else:
                msg[mk] = m_sim.to(work_dtype)

        if self.discrepancy and record_gates and gate_all is not None:
            stats = {}
            for k, label in enumerate(MACRO_NAMES):
                mk = macro == k
                if mk.any():
                    stats[label] = float(gate_all[mk].float().mean().item())
            self.last_gate_stats = stats

        act = F.silu(msg)
        act_f = act.float()
        scores = (act_f * self.attn_q[macro].float()).sum(dim=-1) / math.sqrt(self.d)
        s_max = _scatter_max(scores, v, n_nodes)
        weights = torch.exp((scores - s_max[v]).clamp(max=0.0))
        denom = scatter(weights, v, dim=0, dim_size=n_nodes, reduce="sum")
        alpha = weights / (denom[v] + 1e-12)

        agg_att = scatter(alpha[:, None] * act_f, v, dim=0, dim_size=n_nodes, reduce="sum").to(act.dtype)
        has_nb = denom > 0
        agg_max_raw = _scatter_max(act_f, v, n_nodes)
        agg_max = torch.where(has_nb[:, None], agg_max_raw, torch.zeros_like(agg_max_raw)).to(act.dtype)

        mixed = F.silu(self.mix(torch.cat([h.to(act.dtype), agg_att, agg_max], dim=1)))
        mixed = F.dropout(mixed, p=self.dropout, training=self.training)
        return self.norm(h.float() + mixed.float()).to(h.dtype)


DiscrepancyLayer = AdaDiscrepancyLayer


class CaHD(nn.Module):
    """CaHD-GNN+ v2.1 for heterogeneous Tx & Wallet AML under regime shift."""

    def __init__(
        self,
        in_dim=8,
        d=64,
        discrepancy=True,
        adaptive_gate=True,
        cross_fusion=True,
        num_layers=2,
        num_relations=8,
        dropout=0.20,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d = d
        self.discrepancy = discrepancy
        self.adaptive_gate = adaptive_gate
        self.cross_fusion = cross_fusion
        self.num_layers = num_layers
        self.dropout = dropout

        # Shared semantic anchor + type-specific residual projection
        self.shared_proj = nn.Linear(in_dim, d)
        self.tx_proj = nn.Linear(in_dim, d)
        self.wallet_proj = nn.Linear(in_dim, d)
        self.in_norm = nn.LayerNorm(d)

        # Direct Ego-Feature Highway (preserves sharp local Tx/Wallet signals)
        self.ego_proj = nn.Linear(in_dim, d)
        self.ego_norm = nn.LayerNorm(d)

        self.layers = nn.ModuleList(
            [
                AdaDiscrepancyLayer(
                    d=d,
                    discrepancy=discrepancy,
                    adaptive_gate=adaptive_gate,
                    num_relations=num_relations,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        jk_dim = d * (1 + num_layers)
        self.trunk = nn.Sequential(
            spectral_norm(nn.Linear(jk_dim, d)),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.wallet_head = nn.Linear(d, 1)
        self.tx_head = nn.Linear(d, 1)

        # Learnable softplus-positive causal Wallet -> Tx risk consistency weights
        self.w2tx_mean_raw = nn.Parameter(torch.tensor(-1.25))  # softplus ~ 0.25
        self.w2tx_max_raw = nn.Parameter(torch.tensor(-1.80))   # softplus ~ 0.15

    def encode_jk(self, b, augment=False, record_gates=False):
        x = F.dropout(b.x, p=0.15 if augment else (0.10 if self.training else 0.0), training=(augment or self.training))
        is_tx = b.kind.bool()[:, None]
        h_type = torch.where(is_tx, F.silu(self.tx_proj(x)), F.silu(self.wallet_proj(x)))
        h = self.in_norm(F.silu(self.shared_proj(x)) + 0.5 * h_type)
        h_ego = self.ego_norm(F.silu(self.ego_proj(x)))

        states = [h_ego]
        for layer in self.layers:
            h = layer(h, b.edge_index, b.edge_type, b.time, augment=augment, record_gates=record_gates)
            states.append(h)
        return torch.cat(states, dim=-1)

    def encode(self, b, augment=False):
        return self.trunk(self.encode_jk(b, augment=augment))

    def forward(self, b, record_gates=False):
        H = self.trunk(self.encode_jk(b, augment=False, record_gates=record_gates))
        H_drop = F.dropout(H, p=self.dropout, training=self.training)
        z_w = self.wallet_head(H_drop).squeeze(-1).float()
        z_tx = self.tx_head(H_drop).squeeze(-1).float()

        if self.cross_fusion and b.edge_index.numel() > 0:
            s, v = b.edge_index
            valid_w2tx = (b.time[s] <= b.time[v]) & (~b.kind[s].bool()) & (b.kind[v].bool())
            if valid_w2tx.any():
                sw, vw = s[valid_w2tx], v[valid_w2tx]
                n_nodes = len(H)
                cnt = scatter(torch.ones_like(sw, dtype=torch.float32), vw, dim=0, dim_size=n_nodes, reduce="sum")
                has_w = cnt > 0
                zw_src = z_w[sw]
                zw_mean = scatter(zw_src, vw, dim=0, dim_size=n_nodes, reduce="mean")
                zw_max_raw = _scatter_max(zw_src, vw, n_nodes)
                zw_max = torch.where(has_w, zw_max_raw, torch.zeros_like(zw_max_raw))
                z_tx = (
                    z_tx
                    + F.softplus(self.w2tx_mean_raw.float()) * zw_mean
                    + F.softplus(self.w2tx_max_raw.float()) * zw_max
                )

        return torch.where(b.kind.bool(), z_tx, z_w)


def contrast(model, b, tau=0.2):
    """InfoNCE contrastive SSL over unlabeled/step causal subgraph views (FP32 logits)."""
    n = getattr(b, "batch_size", len(b.x))
    a, c = [F.normalize(model.encode(b, True)[:n].float(), dim=-1, eps=1e-6) for _ in range(2)]
    logits = a @ c.T / tau
    ids = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids))


def focal(logits, y, pos_weight=3.0):
    """Class-balanced focal binary cross-entropy in FP32 for AMP stability."""
    logits_f = logits.float()
    yf = y.float()
    loss = F.binary_cross_entropy_with_logits(logits_f, yf, reduction="none")
    return (1.0 + pos_weight * yf) * loss * (1.0 - (-loss).exp()).square()


class GroupDRO(nn.Module):
    """Target-Decoupled Temporal GroupDRO (calibrated focal risk, avoiding 72x positive saturation)."""

    def __init__(self, eta=0.1, num_groups=5):
        super().__init__()
        self.eta = eta
        self.num_groups = num_groups
        self.register_buffer("q", torch.ones(num_groups) / num_groups)
        self.register_buffer("q_target", torch.ones(2, num_groups) / num_groups)

    def forward(self, loss, t, y=None, kind=None, activity=None):
        group = ((t - 1) // 7).clamp(0, self.num_groups - 1)
        if kind is None:
            risks = scatter(loss, group, dim=0, dim_size=self.num_groups, reduce="mean")
            with torch.no_grad():
                self.q.copy_((self.q.log() + self.eta * risks.detach()).softmax(0))
            return self.q @ risks

        # Decouple Wallet (k=0) and Tx (k=1) GroupDRO risks with 0.65/0.35 weighting:
        # gives Tx 2.4x more gradient than v1's 14.7% share while preserving sharp Wallet calibration.
        target_weights = (0.65, 0.35)
        total_obj = loss.new_tensor(0.0)
        weight_sum = 0.0
        for k in (0, 1):
            mk = kind.long() == k
            if not mk.any():
                continue
            lk, gk = loss[mk], group[mk]
            cnt = scatter(torch.ones_like(lk), gk, dim=0, dim_size=self.num_groups, reduce="sum")
            has_g = cnt > 0
            risks_k = scatter(lk, gk, dim=0, dim_size=self.num_groups, reduce="sum") / cnt.clamp(min=1.0)
            with torch.no_grad():
                qk = self.q_target[k]
                upd = torch.where(has_g, risks_k.detach(), risks_k.detach().mean())
                qk_next = (qk.log() + self.eta * upd).softmax(0)
                self.q_target[k].copy_(qk_next)
            total_obj = total_obj + target_weights[k] * (qk_next.detach() @ risks_k)
            weight_sum += target_weights[k]

        return total_obj / max(weight_sum, 1e-6)
