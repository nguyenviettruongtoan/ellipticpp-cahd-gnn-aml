"""Multi-seed benchmark runner for CaHD-GNN+ v2, ablations, GNN and tabular baselines on Elliptic++.

Supports FP16 mixed precision (AMP + GradScaler), DataLoader num_workers/pin_memory tuning,
gradient accumulation with automatic OOM backoff, explicit CLI ablation flags, and per-seed checkpointing.
"""

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch_geometric.loader import NeighborLoader
from src.audit.graph import shuffle, split
from src.models.cahd_gnn import CaHD, contrast, focal, GroupDRO
from src.adaptation import causal_tta_predict, PriorShiftCalibrator
from src.baselines.networks import Network
from src.baselines.trees import tree
from src.metrics import calibrate, evaluate

# Neural variants trained directly; NoTTA / TTAOnly / PriorCalOnly are evaluated zero-cost from Full!
cahd_trained = ["Full", "NoAdaGate", "NoDiff", "NoSSL", "NoDRO", "Shuffled"]
cahd_derived = ["NoTTA", "TTAOnly", "PriorCalOnly"]
variants = cahd_trained + cahd_derived
gnn_baselines = ["GATv2", "H2GCN", "SAGE", "EvolveGCN-O"]
nets = variants + gnn_baselines
trees = ["LightGBM", "HistGBDT", "XGBoost"]
raw_trees = ["LightGBM-raw", "XGBoost-raw"]


def _loader_kwargs(num_workers: int, pin_memory: bool):
    kw = dict(num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kw["persistent_workers"] = True
    return kw


def _predict_with_loader(model, loader, num_nodes, device, use_amp=False, record_gates=False):
    model.eval()
    is_cuda = str(device).startswith("cuda")
    out = np.zeros(num_nodes, dtype=np.float32)
    gate_acc = {}
    gate_n = 0
    with torch.no_grad():
        for b in loader:
            b = b.to(device, non_blocking=is_cuda)
            n = b.batch_size
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and is_cuda)):
                if record_gates and isinstance(model, CaHD):
                    logits = model(b, record_gates=True)[:n]
                else:
                    logits = model(b)[:n]
            if record_gates and isinstance(model, CaHD):
                for li, layer in enumerate(model.layers):
                    if layer.last_gate_stats:
                        for k, val in layer.last_gate_stats.items():
                            key = f"L{li+1}_{k}"
                            gate_acc[key] = gate_acc.get(key, 0.0) + val
                        gate_n += 1
            out[b.n_id[:n].cpu().numpy()] = logits.float().sigmoid().cpu().numpy()
    if record_gates and gate_n > 0:
        denom = max(gate_n / max(len(model.layers), 1), 1.0)
        return out, {k: round(v / denom, 5) for k, v in gate_acc.items()}
    return out


def _predict_gnn(model, g, mask, batch_size, num_neighbors, device, use_amp=False,
                 num_workers=0, pin_memory=False, record_gates=False):
    is_cuda = str(device).startswith("cuda")
    loader = NeighborLoader(
        g,
        input_nodes=mask,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
        **_loader_kwargs(num_workers, pin_memory and is_cuda),
    )
    res = _predict_with_loader(model, loader, g.num_nodes, device, use_amp=use_amp, record_gates=record_gates)
    del loader
    return res


def _learn_once(g, name, args, device, batch_size, grad_accum):
    train_m, val_m, test_m = split(g.time)
    known = g.eligible & (g.y >= 0)
    in_dim = int(g.x.shape[1])
    num_rels = int(g.edge_type.max().item()) + 1 if g.edge_type.numel() > 0 else 8
    is_cuda = str(device).startswith("cuda")
    use_amp = bool(args.fp16 and is_cuda)
    use_pin = bool(args.pin_memory and is_cuda)
    nw = int(args.num_workers)

    is_cahd = name in variants
    use_disc = (name != "NoDiff") and (not args.no_discrepancy)
    use_ada = (name != "NoAdaGate") and (not args.no_adaptive_gate)
    use_cross = not args.no_cross_fusion

    model = (
        CaHD(
            in_dim=in_dim,
            d=args.hidden,
            discrepancy=use_disc,
            adaptive_gate=use_ada,
            cross_fusion=use_cross,
            num_layers=2,
            num_relations=max(num_rels, 8),
        )
        if is_cahd
        else Network(name, in_dim=in_dim, d=args.hidden)
    ).to(device)

    dro = GroupDRO(eta=0.1).to(device)
    num_neighbors = [12] if name == "EvolveGCN-O" else list(args.neighbors)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def make_loader(mask, bs, do_shuffle=False):
        return NeighborLoader(
            g,
            input_nodes=mask,
            num_neighbors=num_neighbors,
            batch_size=bs,
            shuffle=do_shuffle,
            **_loader_kwargs(nw, use_pin),
        )

    # Phase 1: Contrastive InfoNCE SSL Pretraining over ALL Unknown nodes in Train (t <= 34)
    if is_cahd and name != "NoSSL" and args.ssl_steps > 0:
        unk_train = train_m & (g.y < 0)
        if unk_train.any():
            ssl_bs = min(1024 if is_cuda else 512, max(64, batch_size // 2))
            ssl_opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
            ssl_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ssl_opt, T_max=max(args.ssl_steps, 1))
            ssl_loader = make_loader(unk_train, ssl_bs, True)
            model.train()
            steps_done = 0
            while steps_done < args.ssl_steps:
                for b in ssl_loader:
                    if steps_done >= args.ssl_steps:
                        break
                    if b.batch_size < 16:
                        continue
                    b = b.to(device, non_blocking=is_cuda)
                    ssl_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        ssl_loss = contrast(model, b)
                    scaler.scale(ssl_loss).backward()
                    scaler.unscale_(ssl_opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(ssl_opt)
                    scaler.update()
                    ssl_sched.step()
                    steps_done += 1
            del ssl_loader, ssl_opt, ssl_sched

    # Phase 2: Supervised Training with Focal Loss + Target-Decoupled Temporal GroupDRO
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    train_loader = make_loader(train_m & known, batch_size, True)
    # Reuse a single val_loader across all epochs (avoids repeated to_csc & worker memory buildup)
    val_loader = make_loader(val_m & known, batch_size * 2, False)

    # Per-target Validation early stopping (Wallet peaks earlier than Tx; zero test access)
    best_val_ap = [-1.0, -1.0]
    best_states = [None, None]
    ema_decay = 0.992
    use_ema = not args.no_ema
    ema_params = {k: v.detach().clone() for k, v in model.named_parameters()} if use_ema else None
    y_np = g.y.numpy()
    val_known_mask = (val_m & known).numpy()
    kind_np = g.kind.numpy()

    def _eval_val_aps(m_eval):
        vp = _predict_with_loader(m_eval, val_loader, g.num_nodes, device, use_amp=use_amp)
        aps_local = [0.0, 0.0]
        for k in (0, 1):
            mk = val_known_mask & (kind_np == k)
            if mk.any() and len(np.unique(y_np[mk])) > 1:
                aps_local[k] = float(average_precision_score(y_np[mk], vp[mk]))
        return aps_local

    for _ in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        for b in train_loader:
            b = b.to(device, non_blocking=is_cuda)
            n = b.batch_size
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(b)[:n]
            loss = focal(logits, b.y[:n])
            if is_cahd and name != "NoDRO":
                activity = b.x[:n, :2].float().sum(dim=-1)
                risk = dro(loss, b.time[:n], y=b.y[:n], kind=b.kind[:n], activity=activity)
            else:
                risk = loss.mean()
            scaler.scale(risk / grad_accum).backward()
            accum_cnt += 1
            if accum_cnt >= grad_accum:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                if use_ema and ema_params is not None:
                    with torch.no_grad():
                        for pname, pval in model.named_parameters():
                            ema_params[pname].mul_(ema_decay).add_(pval.detach(), alpha=1.0 - ema_decay)
        if accum_cnt > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if use_ema and ema_params is not None:
                with torch.no_grad():
                    for pname, pval in model.named_parameters():
                        ema_params[pname].mul_(ema_decay).add_(pval.detach(), alpha=1.0 - ema_decay)
        sched.step()

        # Strict per-target Validation checkpoint selection (t in [35, 40])
        aps_cur = _eval_val_aps(model)
        snap = None
        for k in (0, 1):
            if aps_cur[k] > best_val_ap[k]:
                best_val_ap[k] = aps_cur[k]
                if snap is None:
                    snap = {pk: pv.detach().cpu().clone() for pk, pv in model.state_dict().items()}
                best_states[k] = snap

    # Check Polyak-Ruppert EMA shadow weights per target strictly on Validation
    if use_ema and ema_params is not None and args.epochs >= 2:
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for pname, pval in model.named_parameters():
                pval.copy_(ema_params[pname])
        ema_aps = _eval_val_aps(model)
        ema_snap = None
        for k in (0, 1):
            if ema_aps[k] > best_val_ap[k]:
                best_val_ap[k] = ema_aps[k]
                if ema_snap is None:
                    ema_snap = {pk: pv.detach().cpu().clone() for pk, pv in model.state_dict().items()}
                best_states[k] = ema_snap
        model.load_state_dict(raw_backup)

    del train_loader, val_loader, opt, sched
    if best_states[1] is not None:
        model.load_state_dict(best_states[1])

    return model, num_neighbors, best_states


def learn(g, name, args, device):
    """Train with automatic OOM backoff (halves batch_size and doubles grad_accum)."""
    bs = int(args.batch)
    ga = max(1, int(args.grad_accum))
    for attempt in range(3):
        try:
            return _learn_once(g, name, args, device, bs, ga)
        except torch.cuda.OutOfMemoryError:
            if not str(device).startswith("cuda") or bs <= 512 or attempt == 2:
                raise
            torch.cuda.empty_cache()
            bs = max(512, bs // 2)
            ga = ga * 2
            print(f"  [OOM backoff] {name}: retrying with batch={bs}, grad_accum={ga}", flush=True)


def _apply_prior_calibration(p_raw, g, val_m, test_steps, targets=(1,)):
    """Apply strictly unlabeled PriorShiftCalibrator fit on Val (35..40) to target(s) needing shock calibration.
    Default targets=(1,) applies calibration strictly to Tx (where Post-Shock collapse occurs),
    preserving Wallet's already well-calibrated decision boundary.
    """
    p_cal = p_raw.copy()
    y_np = g.y.numpy()
    t_np = g.time.numpy()
    elig_np = g.eligible.numpy()
    kind_np = g.kind.numpy()
    val_np = val_m.numpy()

    for k in targets:
        type_elig = elig_np & (kind_np == k)
        val_known_k = val_np & type_elig & (y_np >= 0)
        val_all_k = val_np & type_elig
        if not val_known_k.any() or len(np.unique(y_np[val_known_k])) < 2:
            continue
        cal = PriorShiftCalibrator().fit_validation(
            y_np[val_known_k], p_raw[val_known_k], p_raw[val_all_k]
        )
        p_cal_k = cal.calibrate_stream(p_raw, t_np, type_elig, test_steps)
        test_elig_k = np.isin(t_np, test_steps) & type_elig
        p_cal[test_elig_k] = p_cal_k[test_elig_k]
    return p_cal


def _record_metrics(rows, ts_rows, seed, name, p_pred, g, val_known, test_known, elapsed):
    y, t, kind = g.y.numpy(), g.time.numpy(), g.kind.numpy()
    for k, label in enumerate(["Wallet", "Tx"]):
        mask = kind == k
        v = mask & val_known
        j = mask & test_known
        threshold = calibrate(y[v], p_pred[v])
        metrics = evaluate(y[j], p_pred[j], t[j], threshold)
        rows.append(
            dict(
                seed=seed,
                model=name,
                target=label,
                seconds=round(elapsed, 2),
                **metrics,
            )
        )
        print(
            f"  {name:14s} | {label:6s} | F1={metrics['F1']:.4f} AP={metrics['AP']:.4f} "
            f"Rec@1%={metrics['recall01']:.4f} Pre={metrics['pre']:.4f} Post={metrics['post']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )
        for step_t in range(41, 50):
            js = j & (t == step_t)
            if js.any() and (y[js] == 1).any() and (y[js] == 0).any():
                ts_rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        target=label,
                        step=step_t,
                        F1=float(f1_score(y[js], p_pred[js] >= threshold, zero_division=0)),
                        AP=float(average_precision_score(y[js], p_pred[js])),
                        n_pos=int((y[js] == 1).sum()),
                        n_neg=int((y[js] == 0).sum()),
                    )
                )


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def run(args):
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    use_amp = bool(args.fp16 and is_cuda)
    use_pin = bool(args.pin_memory and is_cuda)
    effective_tta = 0 if args.no_tta else int(args.tta_steps)

    print(
        f"[CaHD-GNN+ v2] device={device} | fp16={use_amp} | seeds={args.seeds} | "
        f"epochs={args.epochs} | d={args.hidden} | batch={args.batch}x{args.grad_accum} | "
        f"workers={args.num_workers} | ssl={args.ssl_steps} | tta={effective_tta} | "
        f"prior_cal={not args.no_prior_cal}",
        flush=True,
    )
    g = torch.load(args.graph, weights_only=False)
    train_m, val_m, test_m = split(g.time)
    train_kn, val_kn, test_kn = [(m & g.eligible & (g.y >= 0)).numpy() for m in (train_m, val_m, test_m)]
    y, t = g.y.numpy(), g.time.numpy()
    test_steps = sorted(int(s) for s in np.unique(t[test_m.numpy()]))

    dest = Path(args.output)
    dest.mkdir(exist_ok=True, parents=True)
    score_csv = dest / "scores.csv"
    ts_csv = dest / "timestep_scores.csv"
    gate_json = dest / "gate_stats.json"

    rows, ts_rows = [], []
    gate_records = {}
    done_keys = set()
    if args.resume and score_csv.exists():
        prev = pd.read_csv(score_csv)
        rows = prev.to_dict("records")
        done_keys = {(int(r["seed"]), str(r["model"])) for r in rows}
    if args.resume and ts_csv.exists():
        ts_rows = pd.read_csv(ts_csv).to_dict("records")
    if args.resume and gate_json.exists():
        gate_records = json.loads(gate_json.read_text(encoding="utf-8"))

    requested = list(args.models)

    for seed in args.seeds:
        seed_preds = {}
        for name in requested:
            if (seed, name) in done_keys:
                print(f"[skip] seed={seed} model={name}", flush=True)
                continue
            if name in cahd_derived and "Full" in requested:
                continue

            t0 = time.time()
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            print(f"[run] seed={seed} model={name} device={device}", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)

            if name in nets:
                data = shuffle(g, seed) if name == "Shuffled" else g
                if name == "Shuffled":
                    frac = float((data.edge_index[1] != g.edge_index[1]).float().mean())
                    print(f"  edge-shuffle changed destinations: {frac:.4f}", flush=True)

                train_name = "Full" if name in cahd_derived else name
                model, num_nb, best_states = learn(data, train_name, args, device)
                train_elapsed = time.time() - t0

                ev_elig = (val_m | test_m) & data.eligible
                # Predict Wallet from best Wallet Val checkpoint and Tx from best Tx Val checkpoint
                kind_np_d = data.kind.numpy()
                if best_states[0] is not None and best_states[0] is not best_states[1]:
                    model.load_state_dict(best_states[0])
                    p_w_best = _predict_gnn(
                        model, data, ev_elig & (~data.kind), args.batch * 2, num_nb, device,
                        use_amp=use_amp, num_workers=args.num_workers, pin_memory=use_pin,
                    )
                    model.load_state_dict(best_states[1])
                else:
                    p_w_best = None

                if train_name == "Full":
                    res = _predict_gnn(
                        model, data, ev_elig, args.batch * 2, num_nb, device,
                        use_amp=use_amp, num_workers=args.num_workers, pin_memory=use_pin,
                        record_gates=True,
                    )
                    if isinstance(res, tuple):
                        p_static, g_stats = res
                        gate_records[str(seed)] = g_stats
                        gate_json.write_text(json.dumps(gate_records, indent=2), encoding="utf-8")
                    else:
                        p_static = res
                    torch.save(model.state_dict(), dest / f"full-{seed}.pt")
                else:
                    p_static = _predict_gnn(
                        model, data, ev_elig, args.batch * 2, num_nb, device,
                        use_amp=use_amp, num_workers=args.num_workers, pin_memory=use_pin,
                    )
                if p_w_best is not None:
                    w_ev_mask = ev_elig.numpy() & (kind_np_d == 0)
                    p_static[w_ev_mask] = p_w_best[w_ev_mask]

                if name == "Full":
                    if "NoTTA" in requested and (seed, "NoTTA") not in done_keys:
                        _record_metrics(rows, ts_rows, seed, "NoTTA", p_static, data, val_kn, test_kn, train_elapsed)
                        done_keys.add((seed, "NoTTA"))

                    if "PriorCalOnly" in requested and (seed, "PriorCalOnly") not in done_keys:
                        p_pcal = _apply_prior_calibration(p_static, data, val_m, test_steps)
                        _record_metrics(rows, ts_rows, seed, "PriorCalOnly", p_pcal, data, val_kn, test_kn, train_elapsed)
                        done_keys.add((seed, "PriorCalOnly"))

                    t_tta0 = time.time()
                    p_tta = p_static.copy()
                    if effective_tta > 0:
                        p_tta_test = causal_tta_predict(
                            model, data, test_steps, num_nb, args.batch, device,
                            tta_steps=effective_tta, seed=seed, use_amp=use_amp,
                        )
                        # Apply Causal-TTA specifically to Tx (kind == 1) where Post-Shock shift hits,
                        # preserving Wallet's calibrated decision boundary from LN drift
                        tx_test_mask = test_m.numpy() & data.eligible.numpy() & (data.kind.numpy() == 1)
                        p_tta[tx_test_mask] = p_tta_test[tx_test_mask]
                    tta_elapsed = train_elapsed + (time.time() - t_tta0)

                    if "TTAOnly" in requested and (seed, "TTAOnly") not in done_keys:
                        _record_metrics(rows, ts_rows, seed, "TTAOnly", p_tta, data, val_kn, test_kn, tta_elapsed)
                        done_keys.add((seed, "TTAOnly"))

                    p_full = (
                        p_tta
                        if args.no_prior_cal
                        else _apply_prior_calibration(p_tta, data, val_m, test_steps)
                    )
                    _record_metrics(rows, ts_rows, seed, "Full", p_full, data, val_kn, test_kn, tta_elapsed)
                    seed_preds["Full"] = p_full.copy()
                    done_keys.add((seed, "Full"))

                elif name in variants:
                    p_cur = p_static.copy()
                    if name not in ("NoTTA", "PriorCalOnly") and effective_tta > 0:
                        p_tta_test = causal_tta_predict(
                            model, data, test_steps, num_nb, args.batch, device,
                            tta_steps=effective_tta, seed=seed, use_amp=use_amp,
                        )
                        tx_test_mask = test_m.numpy() & data.eligible.numpy() & (data.kind.numpy() == 1)
                        p_cur[tx_test_mask] = p_tta_test[tx_test_mask]
                    if name not in ("NoTTA", "TTAOnly") and (not args.no_prior_cal):
                        p_cur = _apply_prior_calibration(p_cur, data, val_m, test_steps)
                    _record_metrics(rows, ts_rows, seed, name, p_cur, data, val_kn, test_kn, time.time() - t0)
                    done_keys.add((seed, name))
                else:
                    _record_metrics(rows, ts_rows, seed, name, p_static, data, val_kn, test_kn, train_elapsed)
                    done_keys.add((seed, name))

                if is_cuda:
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(f"  [VRAM] seed={seed} model={name} peak={peak_gb:.2f} GB", flush=True)

                del data, model, best_states
                gc.collect()
                if is_cuda:
                    torch.cuda.empty_cache()

            else:
                x = (
                    np.load(args.raw, mmap_mode="r")
                    if name.endswith("-raw")
                    else g.x.numpy()
                )
                base_name = name.replace("-raw", "")
                p = np.zeros(len(t), dtype=np.float32)
                for k in (0, 1):
                    mk_tr = train_kn & (g.kind.numpy() == k)
                    mk_ev = (val_kn | test_kn) & (g.kind.numpy() == k)
                    clf = tree(base_name, seed)
                    clf.fit(x[mk_tr], y[mk_tr])
                    p[mk_ev] = clf.predict_proba(x[mk_ev])[:, 1]
                    del clf
                del x
                _record_metrics(rows, ts_rows, seed, name, p, g, val_kn, test_kn, time.time() - t0)
                if name in ("LightGBM", "HistGBDT"):
                    seed_preds[name] = p.copy()
                done_keys.add((seed, name))

            pd.DataFrame(rows).to_csv(score_csv, index=False)
            if ts_rows:
                pd.DataFrame(ts_rows).to_csv(ts_csv, index=False)

        # Zero-cost Validation-calibrated Graph+Tabular Synergy (CaHD-Hybrid)
        if (
            "Full" in seed_preds
            and ("LightGBM" in seed_preds or "HistGBDT" in seed_preds)
            and (seed, "CaHD-Hybrid") not in done_keys
            and "Full" in requested
        ):
            p_gnn = seed_preds["Full"]
            p_hyb = np.zeros_like(p_gnn)
            kind_np = g.kind.numpy()
            for k in (0, 1):
                pref_tree = "LightGBM" if k == 0 else "HistGBDT"
                p_tree = seed_preds.get(pref_tree, next(v for m, v in seed_preds.items() if m != "Full"))
                vk = val_kn & (kind_np == k)
                ek = (val_kn | test_kn) & (kind_np == k)
                best_w, best_score = 1.0, -1.0
                for w_grid in np.linspace(0.25, 1.0, 16):
                    cand = w_grid * p_gnn[vk] + (1.0 - w_grid) * p_tree[vk]
                    th_c = calibrate(y[vk], cand)
                    sc = 0.5 * f1_score(y[vk], cand >= th_c, zero_division=0) + 0.5 * average_precision_score(y[vk], cand)
                    if sc > best_score:
                        best_score, best_w = sc, float(w_grid)
                p_hyb[ek] = best_w * p_gnn[ek] + (1.0 - best_w) * p_tree[ek]
            _record_metrics(rows, ts_rows, seed, "CaHD-Hybrid", p_hyb, g, val_kn, test_kn, 0.1)
            done_keys.add((seed, "CaHD-Hybrid"))
            pd.DataFrame(rows).to_csv(score_csv, index=False)
            if ts_rows:
                pd.DataFrame(ts_rows).to_csv(ts_csv, index=False)


def build_parser():
    # Default num_workers=0 so pyg_lib C++ multi-threaded sampling avoids RAM bloat from forked graph copies
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41, 53, 67])
    parser.add_argument("--models", nargs="+", default=variants + gnn_baselines + trees + raw_trees)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--neighbors", type=int, nargs="+", default=[16, 12])
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--ssl-steps", type=int, default=800)
    parser.add_argument("--tta-steps", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    # Explicit component ablation flags
    parser.add_argument("--no-adaptive-gate", action="store_true", help="Disable Type-Specific Bochner-FiLM gate")
    parser.add_argument("--no-discrepancy", action="store_true", help="Disable discrepancy branch (homophily only)")
    parser.add_argument("--no-cross-fusion", action="store_true", help="Disable causal Wallet->Tx risk fusion")
    parser.add_argument("--no-tta", action="store_true", help="Disable Task 2a Causal-TTA")
    parser.add_argument("--no-prior-cal", action="store_true", help="Disable Task 2b Prior-Shift Calibration")
    parser.add_argument("--no-ema", action="store_true", help="Disable Polyak-Ruppert EMA shadow weights")
    parser.add_argument("--graph", default="data/graph.pt")
    parser.add_argument("--raw", default="data/raw.npy")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
