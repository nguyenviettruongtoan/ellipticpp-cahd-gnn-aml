"""Multi-seed benchmark runner for CaHD-GNN+, ablations, GNN and tabular baselines on Elliptic++."""

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import NeighborLoader
from src.audit.graph import shuffle, split
from src.models.cahd_gnn import CaHD, contrast, focal, GroupDRO
from src.baselines.networks import Network
from src.baselines.trees import tree
from src.metrics import calibrate, evaluate

variants = ["Full", "NoDiff", "NoSSL", "NoDRO", "Shuffled"]
nets = variants + ["SAGE", "GATv2", "H2GCN", "EvolveGCN-O"]
trees = ["XGBoost", "LightGBM", "HistGBDT"]


def _predict_gnn(model, g, mask, batch_size, num_neighbors, device):
    model.eval()
    out = np.zeros(g.num_nodes, dtype=np.float32)
    loader = NeighborLoader(
        g,
        input_nodes=mask,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
    )
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            n = b.batch_size
            out[b.n_id[:n].cpu().numpy()] = model(b)[:n].sigmoid().cpu().numpy()
    return out


def learn(g, name, args, device):
    train_m, val_m, test_m = split(g.time)
    known = g.eligible & (g.y >= 0)
    in_dim = int(g.x.shape[1])
    model = (
        CaHD(in_dim=in_dim, d=args.hidden, discrepancy=(name != "NoDiff"), num_layers=2)
        if name in variants
        else Network(name, in_dim=in_dim, d=args.hidden)
    ).to(device)
    dro = GroupDRO(eta=0.1).to(device)
    num_neighbors = [12] if name == "EvolveGCN-O" else [12, 8]

    def make_loader(mask, batch_size, do_shuffle=False):
        return NeighborLoader(
            g,
            input_nodes=mask,
            num_neighbors=num_neighbors,
            batch_size=batch_size,
            shuffle=do_shuffle,
        )

    # Phase 1: Contrastive Self-Supervised Pretraining on Unknown nodes in Train (t <= 34)
    if name in variants and name != "NoSSL" and args.ssl_steps > 0:
        ssl_opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
        model.train()
        for i, b in enumerate(make_loader(train_m & (g.y < 0), 512, True)):
            if i >= args.ssl_steps:
                break
            ssl_opt.zero_grad()
            contrast(model, b.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            ssl_opt.step()

    # Phase 2: Supervised Training with Focal Loss + Temporal GroupDRO
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    train_loader = make_loader(train_m & known, args.batch, True)

    best_val_ap = -1.0
    best_state = None
    y_np = g.y.numpy()
    val_known_mask = (val_m & known).numpy()
    kind_np = g.kind.numpy()

    for ep in range(args.epochs):
        model.train()
        for b in train_loader:
            b = b.to(device)
            opt.zero_grad()
            n = b.batch_size
            loss = focal(model(b)[:n], b.y[:n])
            risk = (
                dro(loss, b.time[:n])
                if (name in variants and name != "NoDRO")
                else loss.mean()
            )
            risk.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation selection (strictly on Val 35..40, never touching Test)
        val_pred = _predict_gnn(model, g, val_m & known, args.batch * 2, num_neighbors, device)
        from sklearn.metrics import average_precision_score
        aps = []
        for k in (0, 1):
            mk = val_known_mask & (kind_np == k)
            if mk.any() and len(np.unique(y_np[mk])) > 1:
                aps.append(average_precision_score(y_np[mk], val_pred[mk]))
        mean_ap = float(np.mean(aps)) if aps else 0.0
        if mean_ap > best_val_ap:
            best_val_ap = mean_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out = _predict_gnn(model, g, (val_m | test_m) & known, args.batch * 2, num_neighbors, device)
    return out, model


def run(args):
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.load(args.graph, weights_only=False)
    train, val, test = [(m & g.eligible & (g.y >= 0)).numpy() for m in split(g.time)]
    y, t = g.y.numpy(), g.time.numpy()
    rows = []
    dest = Path(args.output)
    dest.mkdir(exist_ok=True, parents=True)

    # Load existing rows if resuming
    score_csv = dest / "scores.csv"
    done_keys = set()
    if args.resume and score_csv.exists():
        prev = pd.read_csv(score_csv)
        rows = prev.to_dict("records")
        done_keys = {(int(r["seed"]), str(r["model"])) for r in rows}

    for seed in args.seeds:
        for name in args.models:
            if (seed, name) in done_keys:
                print(f"[skip] seed={seed} model={name}", flush=True)
                continue
            t0 = time.time()
            print(f"[run] seed={seed} model={name} device={device}", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            if name in nets:
                data = shuffle(g, seed) if name == "Shuffled" else g
                if name == "Shuffled":
                    frac = float((data.edge_index[1] != g.edge_index[1]).float().mean())
                    print(f"  edge-shuffle changed destinations: {frac:.4f}", flush=True)
                p, model = learn(data, name, args, device)
                if name == "Full":
                    torch.save(model.state_dict(), dest / f"full-{seed}.pt")
                del data, model
            else:
                x = (
                    np.load(args.raw, mmap_mode="r")
                    if name.endswith("-raw")
                    else g.x.numpy()
                )
                base_name = name.replace("-raw", "")
                p = np.zeros(len(t), dtype=np.float32)
                # Train separate tabular classifiers per node type (Wallet vs Tx) for fair comparison
                for k in (0, 1):
                    mk_tr = train & (g.kind.numpy() == k)
                    mk_ev = (val | test) & (g.kind.numpy() == k)
                    clf = tree(base_name, seed)
                    clf.fit(x[mk_tr], y[mk_tr])
                    p[mk_ev] = clf.predict_proba(x[mk_ev])[:, 1]
                    del clf
                del x

            elapsed = time.time() - t0
            for k, label in enumerate(["Wallet", "Tx"]):
                mask = g.kind.numpy() == k
                v = mask & val
                j = mask & test
                threshold = calibrate(y[v], p[v])
                metrics = evaluate(y[j], p[j], t[j], threshold)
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
                    f"Pre={metrics['pre']:.4f} Post={metrics['post']:.4f} Drop={metrics['drop']:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )
            pd.DataFrame(rows).to_csv(score_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument(
        "--models",
        nargs="+",
        default=nets + trees + ["XGBoost-raw", "LightGBM-raw"],
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--ssl-steps", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--graph", default="data/graph.pt")
    parser.add_argument("--raw", default="data/raw.npy")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
