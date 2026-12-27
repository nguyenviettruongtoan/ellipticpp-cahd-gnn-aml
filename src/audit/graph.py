"""Causal temporal heterogeneous graph builder for Elliptic++ (Tx <-> Wallet + Causal Tx -> Tx).

One wallet node version is created per (wallet, timestep) bucket so that
every feature and edge obeys strict temporal causality (t_src <= t_dst).
Labels are never used as node inputs.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def split(t):
    """Strict chronological split: Train <=34, Val 35-40, Locked Test 41-49."""
    return t <= 34, (t >= 35) & (t <= 40), (t >= 41) & (t <= 49)


def prefix(events):
    """Compute strictly causal cumulative structural statistics per (wallet, step)."""
    counts = (
        events.groupby(["wallet", "step", "side"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[0, 1], fill_value=0)
    )
    counts.columns = ["spent", "received"]
    w = counts.reset_index().sort_values(["wallet", "step"], kind="mergesort").reset_index(drop=True)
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


def _standardize_train_only(tx_features, tx_steps):
    """Standardize transaction features using strictly train (t <= 34) moments."""
    arr = np.nan_to_num(np.asarray(tx_features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    train_mask = np.asarray(tx_steps) <= 34
    if not train_mask.any():
        train_mask = np.ones(len(arr), dtype=bool)
    mean = arr[train_mask].mean(axis=0, keepdims=True)
    std = arr[train_mask].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return np.clip((arr - mean) / std, -10.0, 10.0).astype(np.float32)


def _causal_wallet_tx_prefix(events, w, tx_feat_std):
    """Compute strictly causal prefix mean of incident local tx features up to step t."""
    num_versions = len(w)
    feat_dim = tx_feat_std.shape[1]
    ids = pd.MultiIndex.from_frame(w[["wallet", "step"]]).get_indexer(
        pd.MultiIndex.from_frame(events[["wallet", "step"]])
    )
    tx_idx = events["tx"].to_numpy()

    step_sum = np.zeros((num_versions, feat_dim), dtype=np.float64)
    np.add.at(step_sum, ids, tx_feat_std[tx_idx])

    wallet_codes = pd.factorize(w["wallet"], sort=False)[0]
    boundaries = np.flatnonzero(np.r_[True, wallet_codes[1:] != wallet_codes[:-1]])
    cum_sum = np.cumsum(step_sum, axis=0)
    if len(boundaries) > 1:
        offsets = np.zeros((len(boundaries), feat_dim), dtype=np.float64)
        offsets[1:] = cum_sum[boundaries[1:] - 1]
        seg_ids = np.repeat(np.arange(len(boundaries)), np.diff(np.r_[boundaries, num_versions]))
        cum_sum -= offsets[seg_ids]

    denom = np.maximum((w["cum_in"] + w["cum_out"]).to_numpy(dtype=np.float64)[:, None], 1.0)
    return (cum_sum / denom).astype(np.float32)


def _build_causal_tx_tx_edges(events, w, ids, max_prefix_deg=16, max_prev=4):
    """Induce strictly causal Tx_u -> Tx_v UTXO spend flow edges (relation 7).

    Uses ONLY causal prefix degrees cum_in(w, t) <= max_prefix_deg and
    cum_out(w, t) <= max_prefix_deg at the respective event timestamps so that
    edges arriving at <= t are bit-for-bit invariant to any future events > t.
    """
    prefix_ok = (w["cum_in"].to_numpy() <= max_prefix_deg) & (
        w["cum_out"].to_numpy() <= max_prefix_deg
    )
    ev_ok = prefix_ok[ids]
    side = events["side"].to_numpy()

    out_ev = events.loc[ev_ok & (side == 1), ["wallet", "tx", "step"]].rename(
        columns={"tx": "tx_src", "step": "t_src"}
    )
    in_ev = events.loc[ev_ok & (side == 0), ["wallet", "tx", "step"]].rename(
        columns={"tx": "tx_dst", "step": "t_dst"}
    )
    if out_ev.empty or in_ev.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    pairs = out_ev.merge(in_ev, on="wallet", how="inner")
    causal_mask = (pairs["tx_src"].to_numpy() != pairs["tx_dst"].to_numpy()) & (
        pairs["t_src"].to_numpy() <= pairs["t_dst"].to_numpy()
    )
    pairs = pairs.loc[causal_mask]
    if pairs.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    pairs = pairs.sort_values(
        ["wallet", "tx_dst", "t_src", "tx_src"], kind="mergesort"
    )
    rev_rank = pairs.groupby(["wallet", "tx_dst"], sort=False).cumcount(ascending=False)
    pairs = pairs.loc[rev_rank < max_prev, ["tx_src", "tx_dst"]].drop_duplicates()
    return (
        pairs["tx_src"].to_numpy(dtype=np.int64),
        pairs["tx_dst"].to_numpy(dtype=np.int64),
    )


def build(tx, events, labels, tx_features=None, include_tx_tx=True):
    """Build causal temporal heterogeneous graph with 8 directed relation types.

    Relations
    ---------
    0, 1 : Wallet(w, t) -> Tx(t)   [spent, received reverse]   (macro 1: Tx-Wallet)
    2, 3 : Tx(t) -> Wallet(w, t)   [spent reverse, received]   (macro 1: Tx-Wallet)
    4    : Wallet(w, t_prev) -> Wallet(w, t) [self-history]    (macro 2: Wallet-Wallet)
    5, 6 : Wallet(w, t_prev) -> Tx(t) [historical wallet->tx]  (macro 1: Tx-Wallet)
    7    : Tx(t_u) -> Tx(t_v)      [causal UTXO spend flow]    (macro 0: Tx-Tx)
    """
    events = events.copy()
    tx_steps = tx.step.to_numpy()
    events["step"] = tx_steps[events.tx]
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
    hist = w.active.to_numpy()[ids] > 1

    src_parts = [a, b, repeat - 1, a[hist] - 1]
    dst_parts = [b, a, repeat, b[hist]]
    rel_parts = [side, side + 2, np.full(len(repeat), 4), 5 + side[hist]]

    if include_tx_tx:
        tx_src, tx_dst = _build_causal_tx_tx_edges(events, w, ids)
        if len(tx_src) > 0:
            src_parts.append(tx_src)
            dst_parts.append(tx_dst)
            rel_parts.append(np.full(len(tx_src), 7, dtype=np.int64))

    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    rel = np.concatenate(rel_parts)
    t = np.r_[tx_steps, w.step.to_numpy()]
    assert np.all(t[src] <= t[dst]) and t.min() >= 1 and t.max() <= 49

    degree = np.stack([np.bincount(b[side == s], minlength=n) for s in (0, 1)], axis=1)
    x_struct = np.zeros((len(t), 8), np.float32)
    x_struct[:n, :2] = degree
    x_struct[:n, 7] = 1.0
    x_struct[n:, :7] = w.iloc[:, 2:9].to_numpy(dtype=np.float32)
    x_struct = np.log1p(np.maximum(x_struct, 0.0))

    if tx_features is not None:
        tx_std = _standardize_train_only(tx_features, tx_steps)
        w_prefix_feat = _causal_wallet_tx_prefix(events, w, tx_std)
        x_extra = np.vstack([tx_std, w_prefix_feat])
        x = np.hstack([x_struct, x_extra]).astype(np.float32)
    else:
        x = x_struct.astype(np.float32)

    y = np.r_[encode(tx.label), encode(w.wallet.map(labels))]
    graph = Data(
        x=torch.from_numpy(x),
        y=torch.from_numpy(y),
        time=torch.tensor(t, dtype=torch.long),
        kind=torch.arange(len(t)) < n,
        eligible=torch.from_numpy(np.r_[np.ones(n, bool), w.active.to_numpy() == 1]),
        edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
        edge_type=torch.tensor(rel, dtype=torch.long),
    )
    return graph, w


def shuffle(g, seed):
    """Maganti (2026) Edge-Shuffle Sanity Check: permute destinations within relation and timestamps."""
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
