import argparse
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


def learn(g, name, args, device):
    train, val, test = split(g.time)
    known = g.eligible & (g.y >= 0)
    model = (
        CaHD(discrepancy=name != "NoDiff") if name in variants else Network(name)
    ).to(device)
    dro = GroupDRO().to(device)

    def loader(mask, batch, random=False):
        return NeighborLoader(
            g,
            input_nodes=mask,
            num_neighbors=[12, 8] if name == "H2GCN" else [12],
            batch_size=batch,
            shuffle=random,
        )

    if name in variants and name != "NoSSL":
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for i, b in enumerate(loader(train & (g.y < 0), 512, True)):
            if i >= args.ssl_steps:
                break
            opt.zero_grad()
            contrast(model, b.to(device)).backward()
            opt.step()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    batches = loader(train & known, args.batch, True)
    for _ in range(args.epochs):
        for b in batches:
            b = b.to(device)
            opt.zero_grad()
            n = b.batch_size
            loss = focal(model(b)[:n], b.y[:n])
            risk = (
                dro(loss, b.time[:n])
                if name in variants and name != "NoDRO"
                else loss.mean()
            )
            risk.backward()
            opt.step()
    model.eval()
    out = np.zeros(g.num_nodes)
    with torch.no_grad():
        for b in loader((val | test) & known, args.batch):
            b = b.to(device)
            out[b.n_id[: b.batch_size].cpu().numpy()] = (
                model(b)[: b.batch_size].sigmoid().cpu().numpy()
            )
    return out, model


def run(args):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.load("data/graph.pt", weights_only=False)
    train, val, test = [(m & g.eligible & (g.y >= 0)).numpy() for m in split(g.time)]
    y, t = g.y.numpy(), g.time.numpy()
    rows = []
    dest = Path(args.output)
    dest.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for name in args.models:
            print(seed, name, flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            if name in nets:
                data = shuffle(g, seed) if name == "Shuffled" else g
                if name == "Shuffled":
                    print(
                        "changed destinations",
                        float((data.edge_index[1] != g.edge_index[1]).float().mean()),
                    )
                p, model = learn(data, name, args, device)
                if name == "Full":
                    torch.save(model.state_dict(), dest / f"full-{seed}.pt")
                del data, model
            else:
                x = (
                    np.load("data/raw.npy", mmap_mode="r")
                    if name.endswith("-raw")
                    else g.x.numpy()
                )
                clf = tree(name.split("-")[0], seed)
                clf.fit(x[train], y[train])
                p = np.zeros(len(t))
                p[val | test] = clf.predict_proba(x[val | test])[:, 1]
                del clf, x
            for k, label in enumerate(["Wallet", "Tx"]):
                mask = g.kind.numpy() == k
                v = mask & val
                j = mask & test
                threshold = calibrate(y[v], p[v])
                rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        target=label,
                        **evaluate(y[j], p[j], t[j], threshold),
                    )
                )
                np.savez_compressed(
                    dest / f"{name}-{label}-{seed}.npz",
                    y=y[j],
                    p=p[j],
                    t=t[j],
                    threshold=threshold,
                )
            pd.DataFrame(rows).to_csv(dest / "scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41, 53, 67])
    parser.add_argument(
        "--models", nargs="+", default=nets + trees + [n + "-raw" for n in trees]
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--ssl-steps", type=int, default=1500)
    parser.add_argument("--output", default="reports")
    run(parser.parse_args())
