"""Strictly Causal Post-Shock Adaptation (Task 2a & 2b):
  (a) Causal Test-Time Adaptation (Causal-TTA) via InfoNCE SSL on step-t unlabeled nodes
      (updates ONLY LayerNorm affine parameters on induced causal subgraph G_{<=t} with L2 anchor + collapse guard).
  (b) Precision-Guarded Saerens-EM Prior-Shift & Quantile-Tempered Online Threshold Calibration
      (strictly unlabeled at test step t, preserving bit-for-bit causal invariance).
"""

import copy
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from src.models.cahd_gnn import contrast
from src.metrics import calibrate


def induced_causal_prefix_graph(g: Data, max_t: int) -> tuple[Data, torch.Tensor]:
    """Extract strictly causal subgraph G_{<= max_t} (zero nodes or edges from t' > max_t)."""
    node_mask = g.time <= max_t
    node_idx = torch.where(node_mask)[0]
    remap = torch.full((g.num_nodes,), -1, dtype=torch.long)
    remap[node_idx] = torch.arange(len(node_idx), dtype=torch.long)

    s, v = g.edge_index
    edge_mask = node_mask[s] & node_mask[v] & (g.time[s] <= g.time[v])
    sub_edges = torch.stack([remap[s[edge_mask]], remap[v[edge_mask]]], dim=0)

    sub = Data(
        x=g.x[node_idx],
        y=g.y[node_idx],
        time=g.time[node_idx],
        kind=g.kind[node_idx],
        eligible=g.eligible[node_idx],
        edge_index=sub_edges,
        edge_type=g.edge_type[edge_mask],
    )
    return sub, node_idx


def _collect_ln_params(model: nn.Module) -> list[nn.Parameter]:
    params = []
    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters(recurse=False):
                params.append(p)
    return params


def causal_tta_predict(
    base_model: nn.Module,
    g: Data,
    steps_to_eval: list[int],
    num_neighbors: list[int],
    batch_size: int,
    device: str,
    tta_steps: int = 2,
    tta_lr: float = 5e-4,
    anchor_lambda: float = 10.0,
    min_unlabeled: int = 128,
    max_delta_inf: float = 0.15,
    min_embed_std: float = 0.05,
    seed: int = 17,
    use_amp: bool = False,
) -> np.ndarray:
    """Sequentially adapt LayerNorm affine parameters on G_{<=t} using unlabeled InfoNCE SSL
    and predict probabilities strictly for nodes at step t.

    Step-local episodic reset from base_model guarantees closed-form bit-for-bit
    invariance to any future steps > t and prevents multi-step catastrophic drift.
    """
    out = np.zeros(g.num_nodes, dtype=np.float32)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    work_model = copy.deepcopy(base_model).to(device)

    for t_cur in sorted(steps_to_eval):
        sub_g, orig_ids = induced_causal_prefix_graph(g, int(t_cur))
        at_t = sub_g.time == int(t_cur)
        if not at_t.any():
            continue

        # Reset from frozen post-training weights (zero drift accumulation across steps)
        work_model.load_state_dict(base_state)

        # Unlabeled pool at step t: prioritize Unknown nodes (y < 0), or all unlabeled feature vectors at step t
        unk_t = at_t & (sub_g.y < 0)
        pool_mask = unk_t if int(unk_t.sum()) >= min_unlabeled else at_t

        if tta_steps > 0 and int(pool_mask.sum()) >= min_unlabeled:
            torch.manual_seed(seed * 100 + int(t_cur))
            for p in work_model.parameters():
                p.requires_grad_(False)
            ln_params = _collect_ln_params(work_model)
            for p in ln_params:
                p.requires_grad_(True)
            ln_init = [p.detach().clone() for p in ln_params]

            opt = torch.optim.AdamW(ln_params, lr=tta_lr, weight_decay=0.0)
            tta_loader = NeighborLoader(
                sub_g,
                input_nodes=pool_mask,
                num_neighbors=num_neighbors,
                batch_size=min(512, int(pool_mask.sum())),
                shuffle=True,
            )

            prev_ssl = float("inf")
            reverted = False
            work_model.train()
            step_idx = 0
            for b in tta_loader:
                if step_idx >= tta_steps:
                    break
                if b.batch_size < 32:
                    continue
                b = b.to(device)
                opt.zero_grad()
                ssl_loss = contrast(work_model, b)
                anc_loss = sum((p - p0).pow(2).sum() for p, p0 in zip(ln_params, ln_init))
                total_loss = ssl_loss + anchor_lambda * anc_loss
                if not torch.isfinite(total_loss):
                    reverted = True
                    break
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(ln_params, 1.0)
                opt.step()

                # Safety guard 1: L_inf bound around source LayerNorm parameters
                max_shift = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(ln_params, ln_init))
                if max_shift > max_delta_inf:
                    reverted = True
                    break

                # Early-stop guard 2: stop if SSL loss fails to improve meaningfully
                cur_val = float(ssl_loss.detach().item())
                if step_idx > 0 and cur_val >= 0.995 * prev_ssl:
                    break
                prev_ssl = cur_val
                step_idx += 1

            # Safety guard 3: check representation std against dimensional collapse
            if not reverted:
                work_model.eval()
                with torch.no_grad():
                    sample_b = next(iter(tta_loader)).to(device)
                    z_chk = work_model.encode(sample_b, augment=False)[: sample_b.batch_size]
                    if len(z_chk) > 1 and float(z_chk.std(dim=0, correction=0).mean().item()) < min_embed_std:
                        reverted = True

            if reverted:
                work_model.load_state_dict(base_state)

        # Predict strictly for eligible/evaluated nodes at step t_cur using only G_{<= t_cur}
        work_model.eval()
        is_cuda = str(device).startswith("cuda")
        eval_loader = NeighborLoader(
            sub_g,
            input_nodes=at_t,
            num_neighbors=num_neighbors,
            batch_size=batch_size * 2,
            shuffle=False,
            pin_memory=is_cuda,
        )
        sub_pred = np.zeros(sub_g.num_nodes, dtype=np.float32)
        with torch.no_grad():
            for b in eval_loader:
                b = b.to(device, non_blocking=is_cuda)
                n = b.batch_size
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and is_cuda)):
                    logits = work_model(b)[:n]
                sub_pred[b.n_id[:n].cpu().numpy()] = logits.float().sigmoid().cpu().numpy()

        at_t_np = at_t.numpy()
        out[orig_ids.numpy()[at_t_np]] = sub_pred[at_t_np]

    return out


class PriorShiftCalibrator:
    """Precision-Guarded Saerens-EM Prior-Shift & Quantile-Tempered Online Threshold Calibrator.

    Fits reference statistics strictly on Validation (t in [35, 40]) and calibrates step-t
    predictions using ONLY unlabeled step-t scores (zero test labels, zero future steps).
    """

    def __init__(
        self,
        em_iters: int = 25,
        reg_prior: float = 0.25,
        fp_damping: float = 0.55,
        blend_omega: float = 0.35,
        q_min: float = 0.004,
    ):
        self.em_iters = em_iters
        self.reg_prior = reg_prior
        self.fp_damping = fp_damping
        self.blend_omega = blend_omega
        self.q_min = q_min
        self.tau_val = 0.5
        self.pi_val = 0.05
        self.q_val = 0.05
        self.kappa_val = 1.0
        self.logit_mu_val = 0.0
        self.logit_iqr_val = 1.0

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def fit_validation(self, y_val_known: np.ndarray, p_val_known: np.ndarray, p_val_all_unlabeled: np.ndarray):
        """Fit frozen reference threshold and unlabeled score distribution on Validation (35..40)."""
        self.tau_val = float(calibrate(y_val_known, p_val_known))
        self.pi_val = float(np.clip(np.mean(y_val_known == 1), 1e-3, 0.5))
        p_all = np.asarray(p_val_all_unlabeled, dtype=np.float64)
        self.q_val = float(np.clip(np.mean(p_all >= self.tau_val), self.q_min, 0.5))
        self.kappa_val = self.q_val / self.pi_val
        z_all = self._to_logit(p_all)
        self.logit_mu_val = float(np.median(z_all))
        q75, q25 = np.quantile(z_all, [0.75, 0.25])
        self.logit_iqr_val = float(max(q75 - q25, 0.25))
        return self

    def _estimate_prior_em(self, p_step: np.ndarray) -> float:
        """Damped Saerens-Latinne-Decaestecker MLLS/EM prior estimation on unlabeled scores."""
        pi_t = self.pi_val
        p0 = np.clip(p_step, 1e-5, 1.0 - 1e-5)
        for _ in range(self.em_iters):
            r_pos = (pi_t / self.pi_val) * p0
            r_neg = ((1.0 - pi_t) / (1.0 - self.pi_val)) * (1.0 - p0)
            post = r_pos / np.maximum(r_pos + r_neg, 1e-12)
            pi_next = (1.0 - self.reg_prior) * float(np.mean(post)) + self.reg_prior * self.pi_val
            pi_next = float(np.clip(pi_next, 0.15 * self.pi_val, 2.0 * self.pi_val))
            if abs(pi_next - pi_t) < 1e-5:
                pi_t = pi_next
                break
            pi_t = pi_next
        return pi_t

    @staticmethod
    def _monotonic_map_threshold(p: np.ndarray, tau_t: float, tau_ref: float) -> np.ndarray:
        """Strictly increasing piecewise-linear bijection mapping [0, tau_t, 1] -> [0, tau_ref, 1].
        Preserves exact within-step ranking (PR-AUC invariant) while aligning decision boundary to tau_ref.
        """
        tau_t = float(np.clip(tau_t, 1e-4, 1.0 - 1e-4))
        tau_ref = float(np.clip(tau_ref, 1e-4, 1.0 - 1e-4))
        below = p < tau_t
        out = np.empty_like(p, dtype=np.float64)
        out[below] = (p[below] / tau_t) * tau_ref
        out[~below] = tau_ref + ((p[~below] - tau_t) / (1.0 - tau_t)) * (1.0 - tau_ref)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def calibrate_stream(self, p_all: np.ndarray, time_all: np.ndarray, eligible_mask: np.ndarray, test_steps: list[int]) -> np.ndarray:
        """Causally calibrate test stream step-by-step t = 41..49 using only unlabeled scores <= t."""
        p_out = np.asarray(p_all, dtype=np.float32).copy()
        ema_med = self.logit_mu_val
        ema_iqr = self.logit_iqr_val

        for t_cur in sorted(test_steps):
            m_t = (time_all == int(t_cur)) & eligible_mask
            if int(m_t.sum()) < 32:
                continue
            p_raw = np.asarray(p_all[m_t], dtype=np.float64)
            tail_ratio = float(np.mean(p_raw >= self.tau_val)) / max(self.q_val, 1e-6)

            # Causal robust logit alignment when severe OOD logit compression occurs (tail_ratio < 0.45)
            z_raw = self._to_logit(p_raw)
            cur_med = float(np.median(z_raw))
            q75, q25 = np.quantile(z_raw, [0.75, 0.25])
            cur_iqr = float(max(q75 - q25, 0.25))
            ema_med = 0.6 * ema_med + 0.4 * cur_med
            ema_iqr = 0.6 * ema_iqr + 0.4 * cur_iqr

            # Conservative shift-activated calibration: strictly preserves tau_val when tail_ratio
            # is within [0.75, 1.35] (protecting Wallet & Pre-Shock), and gently recovers Post-Shock
            # recall only when extreme OOD tail collapse (tail_ratio < 0.75) occurs.
            if tail_ratio < 0.75:
                omega_t = self.blend_omega * float(np.clip((0.75 - tail_ratio) / 0.45, 0.0, 1.0))
                z_aligned = self.logit_mu_val + self.logit_iqr_val * np.clip(
                    (z_raw - ema_med) / ema_iqr, -6.0, 6.0
                )
                alpha_z = 0.35 * float(np.clip((0.75 - tail_ratio) / 0.45, 0.0, 1.0))
                p_step = self._sigmoid((1.0 - alpha_z) * z_raw + alpha_z * z_aligned)
                pi_hat = self._estimate_prior_em(p_step)
                shrink = (pi_hat / self.pi_val) ** self.fp_damping
                q_target = float(np.clip(self.kappa_val * pi_hat * shrink, self.q_min, self.q_val))
                tau_quant = float(np.quantile(p_step, 1.0 - q_target))
                tau_t = (1.0 - omega_t) * self.tau_val + omega_t * tau_quant
                p_out[m_t] = self._monotonic_map_threshold(p_step, tau_t, self.tau_val)
            else:
                p_out[m_t] = p_raw.astype(np.float32)

        return p_out
