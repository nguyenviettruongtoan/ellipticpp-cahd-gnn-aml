import numpy as np
import pandas as pd
import pytest
import torch
from src.audit.graph import split, build, shuffle
from src.models.cahd_gnn import CaHD, GroupDRO, contrast
from src.baselines.networks import Network
from src.prepare import audit
from src.metrics import calibrate, evaluate


def fixture():
    tx = pd.DataFrame(dict(step=[1, 1, 35, 49], label=[1, 2, 2, 3]))
    events = pd.DataFrame(
        dict(tx=[0, 0, 1, 1, 2, 2, 3, 3], wallet=list("abcdacae"), side=[0, 1] * 4)
    )
    labels = pd.Series(dict(a=1, b=2, c=3, d=2, e=1))
    return tx, events, labels


def test_split():
    masks = split(torch.arange(1, 50))
    assert [int(x.sum()) for x in masks] == [34, 6, 9]
    assert (sum(masks) == 1).all()


def test_future_and_identity():
    tx, e, y = fixture()
    rng = np.random.default_rng(7)
    tx_feat = rng.normal(size=(len(tx), 6)).astype(np.float32)

    graph, w = build(tx, e, y, tx_features=tx_feat)
    small, old = build(tx[:2], e[:4], y, tx_features=tx_feat[:2])
    pd.testing.assert_frame_equal(old, w[w.step == 1].reset_index(drop=True))
    # Causal prefix features at t==1 must be bit-for-bit invariant to future t>1 events!
    torch.testing.assert_close(graph.x[graph.time == 1], small.x)
    assert graph.eligible.sum() == 9
    assert graph.y[graph.eligible & ~graph.kind].tolist() == [1, 0, -1, 0, 1]
    src, dst = graph.edge_index
    assert (graph.time[src] <= graph.time[dst]).all()
    model = CaHD(in_dim=graph.x.shape[1], d=16).eval()
    torch.testing.assert_close(model(graph)[graph.time == 1], model(small))
    assert audit(
        ["last_timestep", "total_txs", "volume_total", "lifetime"]
    ) == dict.fromkeys(
        ["last_timestep", "total_txs", "volume_total", "lifetime"], "lifetime candidate"
    )


def test_shuffle():
    g, _ = build(*fixture())
    out = shuffle(g, 17)
    for relation in g.edge_type.unique():
        idx = g.edge_type == relation
        assert torch.equal(
            g.edge_index[:, idx].sort(1).values, out.edge_index[:, idx].sort(1).values
        )
    assert torch.equal(g.time[g.edge_index], out.time[out.edge_index])
    assert not torch.equal(out.edge_index, g.edge_index)


def test_dro():
    dro = GroupDRO()
    loss = torch.tensor([1.0, 3.0, 1.0, 1.0, 1.0], requires_grad=True)
    dro(loss, torch.arange(1, 34, 7)).backward()
    assert dro.q.argmax() == 1 and dro.q.sum().isclose(torch.tensor(1.0))
    assert loss.grad.min() > 0


@pytest.mark.parametrize("name", ["Full", "SAGE", "GATv2", "H2GCN", "EvolveGCN-O"])
def test_gradient(name):
    g, _ = build(*fixture())
    g.batch_size = 4
    model = CaHD(in_dim=g.x.shape[1], d=16) if name == "Full" else Network(name, in_dim=g.x.shape[1], d=16)
    loss = model(g).square().mean()
    if name == "Full":
        loss = loss + contrast(model, g)
    loss.backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


def test_metric():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.3])
    threshold = calibrate(y[:2], p[:2])
    stats = evaluate(y, p, np.array([41, 42, 43, 49]), threshold)
    assert stats["drop"] == 1 and stats["AP"] == 1
