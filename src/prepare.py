from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd
import torch
from src.audit.graph import build, split


def audit(columns):
    return {
        c: (
            "lifetime candidate"
            if re.search("total|last|lifetime|num_txs|timesteps", c, re.I)
            else "unverified window"
        )
        for c in columns
    }


def prepare(root):
    def read(name, **kwargs):
        return pd.read_csv(next(root.rglob(name + ".csv")), **kwargs)

    txraw = read(
        "txs_features",
        dtype={
            "txId": "int64",
            **{c: "float32" for c in read("txs_features", nrows=0).columns[2:]},
        },
    )
    tx = txraw.iloc[:, :2].copy()
    tx.columns = ["id", "step"]
    tx["label"] = tx.id.map(read("txs_classes").set_index("txId")["class"])
    assert tx.label.notna().all()
    index = pd.Index(tx.id)

    def edge(name, side):
        e = read(name)
        ids = index.get_indexer(e.pop("txId"))
        assert ids.min() >= 0
        return pd.DataFrame(dict(tx=ids, wallet=e.iloc[:, 0], side=side))

    events = pd.concat(
        [edge("AddrTx_edgelist", 0), edge("TxAddr_edgelist", 1)], ignore_index=True
    )
    columns = read("wallets_features_classes_combined", nrows=0).columns[3:]
    raw = read(
        "wallets_features_classes_combined", dtype={c: "float32" for c in columns}
    )
    labels = raw.drop_duplicates("address").set_index("address")["class"]
    assert (raw.address.map(labels) == raw["class"]).all()
    graph, w = build(tx, events, labels)
    raw_index = raw.drop_duplicates(["address", "Time step"]).set_index(
        ["address", "Time step"]
    )
    aligned = raw_index.reindex(pd.MultiIndex.from_frame(w[["wallet", "step"]]))
    rawx = np.zeros((graph.num_nodes, len(txraw.columns) - 1), np.float32)
    rawx[: len(tx), :-1] = txraw.iloc[:, 2:]
    rawx[: len(tx), -1] = 1
    rawx[len(tx) :, : len(columns)] = aligned[columns]
    np.save("data/raw.npy", np.nan_to_num(rawx))
    torch.save(graph, "data/graph.pt")
    stats = dict(
        wallet_rows=len(raw),
        addresses=len(labels),
        unknown=int((labels == 3).sum()),
        tx=len(tx),
        incidences=len(events),
        versions=len(w),
        missing_raw=int(aligned["class"].isna().sum()),
        discarded=audit(columns),
        total_exceeds_observed=int(
            (aligned.total_txs.to_numpy() > (w.cum_in + w.cum_out).to_numpy()).sum()
        ),
        splits={},
    )
    for name, mask in zip(["train", "val", "test"], split(graph.time)):
        stats["splits"][name] = {
            k: torch.bincount(
                graph.y[mask & graph.eligible & (graph.kind == i)] + 1, minlength=3
            ).tolist()
            for i, k in enumerate(["Wallet", "Tx"])
        }
    Path("reports/audit.json").write_text(json.dumps(stats, indent=2))
    print(stats["splits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("data"))
    Path("data").mkdir(exist_ok=True)
    prepare(parser.parse_args().root)
