"""Prepare real Elliptic++ dataset with 3-layer leakage audit and causal graph construction."""

from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
import torch
from src.audit.graph import build, split


def audit(columns):
    """Flag wallet columns that aggregate lifetime/future activity beyond step t."""
    return {
        c: (
            "lifetime candidate"
            if re.search("total|last|lifetime|num_txs|timesteps", c, re.I)
            else "unverified window"
        )
        for c in columns
    }


def select_local_tx_columns(columns):
    """Select strictly local same-step transaction features (exclude 1-hop Aggregate_feature_*)."""
    local_cols = [
        c for c in columns
        if c.startswith("Local_feature_") or (
            not c.startswith("Aggregate_feature_") and c not in ("txId", "Time step")
        )
    ]
    return local_cols


def prepare(root, include_tx_tx=True):
    root = Path(root)

    def read(name, **kwargs):
        return pd.read_csv(next(root.rglob(name + ".csv")), **kwargs)

    tx_header = list(read("txs_features", nrows=0).columns)
    txraw = read(
        "txs_features",
        dtype={"txId": "int64", **{c: "float32" for c in tx_header[2:]}},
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

    wallet_cols = list(read("wallets_features_classes_combined", nrows=0).columns[3:])
    raw = read(
        "wallets_features_classes_combined",
        dtype={c: "float32" for c in wallet_cols},
    )
    labels = raw.drop_duplicates("address").set_index("address")["class"]
    assert (raw.address.map(labels) == raw["class"]).all()

    local_tx_cols = select_local_tx_columns(tx_header)
    local_tx_mat = txraw[local_tx_cols].to_numpy(dtype=np.float32)

    graph, w = build(tx, events, labels, tx_features=local_tx_mat, include_tx_tx=include_tx_tx)

    # Save raw (leaky lifetime wallet + all tx) features strictly for the Leakage Audit baseline
    raw_index = raw.drop_duplicates(["address", "Time step"]).set_index(
        ["address", "Time step"]
    )
    aligned = raw_index.reindex(pd.MultiIndex.from_frame(w[["wallet", "step"]]))
    rawx = np.zeros((graph.num_nodes, len(tx_header) - 1), np.float32)
    rawx[: len(tx), :-1] = txraw.iloc[:, 2:].to_numpy(dtype=np.float32)
    rawx[: len(tx), -1] = 1.0
    rawx[len(tx) :, : len(wallet_cols)] = aligned[wallet_cols].to_numpy(dtype=np.float32)
    np.save("data/raw.npy", np.nan_to_num(rawx))
    torch.save(graph, "data/graph.pt")

    stats = dict(
        wallet_rows=len(raw),
        addresses=len(labels),
        unknown=int((labels == 3).sum()),
        tx=len(tx),
        incidences=len(events),
        versions=len(w),
        num_nodes=int(graph.num_nodes),
        num_edges=int(graph.num_edges),
        tx_tx_edges=int((graph.edge_type == 7).sum().item()),
        causal_feature_dim=int(graph.x.shape[1]),
        local_tx_features_used=len(local_tx_cols),
        missing_raw=int(aligned["class"].isna().sum()),
        discarded=audit(wallet_cols),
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
    Path("reports").mkdir(exist_ok=True)
    Path("reports/audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Prepared causal graph: nodes={graph.num_nodes}, edges={graph.num_edges}, dim={graph.x.shape[1]}")
    print("Splits:", stats["splits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("data"))
    parser.add_argument("--no-tx-tx", action="store_true", help="Disable induced causal Tx->Tx UTXO edges")
    args = parser.parse_args()
    Path("data").mkdir(exist_ok=True)
    prepare(args.root, include_tx_tx=(not args.no_tx_tx))
