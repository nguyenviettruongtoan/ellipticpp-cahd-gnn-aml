"""One wallet version per observed bucket. Labels are never node inputs."""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def split(t):
    return t <= 34, (t >= 35) & (t <= 40), (t >= 41) & (t <= 49)


def prefix(events):
    counts = (
        events.groupby(["wallet", "step", "side"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
    )
    counts.columns = ["spent", "received"]
    w = counts.reset_index()
    by = w.groupby("wallet", sort=False)
    w[["cum_out", "cum_in"]] = by[["spent", "received"]].cumsum()
    w["age"] = w.step - by.step.transform("first")
    w["gap"] = by.step.diff().fillna(0)
    w["active"] = by.cumcount() + 1
    return w


def encode(labels):
    return (
        labels.fillna(3)
        .replace({"unknown": 3})
        .map({1: 1, 2: 0, 3: -1, "1": 1, "2": 0, "3": -1})
        .to_numpy(dtype="int64")
    )


def build(tx, events, labels):
    events = events.copy()
    events["step"] = tx.step.to_numpy()[events.tx]
    w = prefix(events)
    n = len(tx)
    ids = pd.MultiIndex.from_frame(w[["wallet", "step"]]).get_indexer(
        pd.MultiIndex.from_frame(events[["wallet", "step"]])
    )
    assert ids.min() >= 0
    a = ids + n
    b = events.tx.to_numpy()
    side = events.side.to_numpy()
    repeat = np.where(w.active > 1)[0] + n
    # Include previous wallet state for transaction queries, even with one layer.
    hist = w.active.to_numpy()[ids] > 1
    src = np.r_[a, b, repeat - 1, a[hist] - 1]
    dst = np.r_[b, a, repeat, b[hist]]
    rel = np.r_[side, side + 2, np.full(len(repeat), 4), 5 + side[hist]]
    t = np.r_[tx.step, w.step]
    assert np.all(t[src] <= t[dst]) and t.min() >= 1 and t.max() <= 49
    degree = np.stack([np.bincount(b[side == s], minlength=n) for s in (0, 1)], axis=1)
    x = np.zeros((len(t), 8), np.float32)
    x[:n, :2] = degree
    x[:n, 7] = 1
    x[n:, :7] = w.iloc[:, 2:].to_numpy()
    y = np.r_[encode(tx.label), encode(w.wallet.map(labels))]
    graph = Data(
        x=torch.from_numpy(np.log1p(x)),
        y=torch.from_numpy(y),
        time=torch.tensor(t, dtype=torch.long),
        kind=torch.arange(len(t)) < n,
        eligible=torch.from_numpy(np.r_[np.ones(n, bool), w.active == 1]),
        edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
        edge_type=torch.tensor(rel, dtype=torch.long),
    )
    return graph, w


def shuffle(g, seed):
    """Permute destinations within relation and both timestamps (multigraph)."""
    rng = np.random.default_rng(seed)
    src, dst = g.edge_index.numpy()
    time = g.time.numpy()
    key = (g.edge_type.numpy() * 50 + time[src]) * 50 + time[dst]
    order = np.argsort(key, kind="stable")
    result = g.clone()
    out = result.edge_index[1].numpy()
    for idx in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        out[idx] = rng.permutation(dst[idx])
    return result
