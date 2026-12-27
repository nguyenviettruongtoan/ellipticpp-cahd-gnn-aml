import numpy as np
import pandas as pd
import pytest
import torch
from src.audit.graph import split, build, shuffle
from src.models.cahd_gnn import CaHD, GroupDRO, contrast
from src.adaptation import causal_tta_predict, PriorShiftCalibrator, induced_causal_prefix_graph
from src.baselines.networks import Network
from src.prepare import audit
from src.metrics import calibrate, evaluate


def fixture():
    # Includes multi-tx wallet path at step 1 (tx 0 -> wallet 'b' -> tx 1) AND future events at t=35, 49
    tx = pd.DataFrame(dict(step=[1, 1, 35, 49], label=[1, 2, 2, 3]))
    events = pd.DataFrame(
        dict(
            tx=[0, 0, 1, 1, 2, 2, 3, 3],
            wallet=["a", "b", "b", "c", "a", "c", "b", "e"],
            side=[0, 1, 0, 1, 0, 1, 0, 1],
        )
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

    graph, w = build(tx, e, y, tx_features=tx_feat, include_tx_tx=True)
    small, old = build(tx[:2], e[:4], y, tx_features=tx_feat[:2], include_tx_tx=True)
    pd.testing.assert_frame_equal(old, w[w.step == 1].reset_index(drop=True))

    # Verify causal Tx->Tx relation (rel == 7) was induced and is strictly causal
    assert (graph.edge_type == 7).any()
    src, dst = graph.edge_index
    assert (graph.time[src] <= graph.time[dst]).all()

    # Causal prefix features AND forward logits at t==1 must be bit-for-bit invariant to future t>1 events!
    torch.testing.assert_close(graph.x[graph.time == 1], small.x)
    assert graph.eligible.sum() == 8
    assert graph.y[graph.eligible & ~graph.kind].tolist() == [1, 0, -1, 1]

    torch.manual_seed(17)
    model = CaHD(in_dim=graph.x.shape[1], d=16, adaptive_gate=True, discrepancy=True).eval()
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

    # Target-decoupled class-balanced regime DRO
    dro2 = GroupDRO()
    loss2 = torch.tensor([0.5, 2.5, 0.4, 3.0, 0.3, 1.8], requires_grad=True)
    t2 = torch.tensor([2, 2, 15, 15, 30, 30])
    y2 = torch.tensor([0, 1, 0, 1, 0, 1])
    k2 = torch.tensor([0, 0, 1, 1, 1, 1])
    act2 = torch.tensor([0.1, 0.9, 0.2, 1.2, 0.3, 0.8])
    obj = dro2(loss2, t2, y=y2, kind=k2, activity=act2)
    obj.backward()
    assert torch.isfinite(obj) and dro2.q_target.sum(dim=1).allclose(torch.ones(2))


def test_causal_tta_and_prior_calibrator_invariance():
    tx, e, y = fixture()
    g_full, _ = build(tx, e, y)
    g_prefix35, _ = induced_causal_prefix_graph(g_full, 35)

    torch.manual_seed(29)
    model = CaHD(in_dim=g_full.x.shape[1], d=16).eval()
    # Causal-TTA predictions at step 35 must be bit-for-bit identical whether step 49 exists or not!
    p_full = causal_tta_predict(model, g_full, [35, 49], [4, 4], 16, "cpu", tta_steps=2, min_unlabeled=1, seed=29)
    p_pref = causal_tta_predict(model, g_prefix35, [35], [4, 4], 16, "cpu", tta_steps=2, min_unlabeled=1, seed=29)
    np.testing.assert_allclose(p_full[g_full.time.numpy() == 35], p_pref[g_prefix35.time.numpy() == 35], rtol=1e-5, atol=1e-6)

    # PriorShiftCalibrator stationary identity & causal stream invariance
    rng = np.random.default_rng(42)
    y_val = np.array([0] * 180 + [1] * 20)
    p_val = np.r_[rng.uniform(0.01, 0.45, 180), rng.uniform(0.55, 0.98, 20)]
    cal = PriorShiftCalibrator().fit_validation(y_val, p_val, p_val)
    # Stream calibration at t=41 must not depend on scores at t=43
    p_stream_a = np.r_[p_val, p_val * 0.4]
    p_stream_b = np.r_[p_val, p_val * 0.1]
    t_stream = np.array([41] * 200 + [43] * 200)
    elig = np.ones(400, dtype=bool)
    out_a = cal.calibrate_stream(p_stream_a, t_stream, elig, [41, 43])
    out_b = cal.calibrate_stream(p_stream_b, t_stream, elig, [41, 43])
    np.testing.assert_allclose(out_a[:200], out_b[:200], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", ["Full", "NoAdaGate", "NoDiff", "SAGE", "GATv2", "H2GCN", "EvolveGCN-O"])
def test_gradient(name):
    g, _ = build(*fixture())
    g.batch_size = 4
    if name in ("Full", "NoAdaGate", "NoDiff"):
        model = CaHD(
            in_dim=g.x.shape[1],
            d=16,
            discrepancy=(name != "NoDiff"),
            adaptive_gate=(name != "NoAdaGate"),
        )
    else:
        model = Network(name, in_dim=g.x.shape[1], d=16)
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


def test_cli_flags_and_gate_recording():
    from src.train import build_parser
    args = build_parser().parse_args([
        "--seeds", "17", "--models", "Full", "--fp16", "--grad-accum", "2",
        "--no-adaptive-gate", "--no-cross-fusion", "--no-tta", "--no-prior-cal", "--no-ema"
    ])
    assert args.fp16 and args.grad_accum == 2
    assert args.no_adaptive_gate and args.no_cross_fusion and args.no_tta and args.no_prior_cal and args.no_ema

    g, _ = build(*fixture())
    model = CaHD(in_dim=g.x.shape[1], d=16, adaptive_gate=True, discrepancy=True).eval()
    _ = model(g, record_gates=True)
    assert model.layers[0].last_gate_stats is not None
    assert "Tx-Tx" in model.layers[0].last_gate_stats and "Wallet->Tx" in model.layers[0].last_gate_stats
    for val in model.layers[0].last_gate_stats.values():
        assert 0.0 <= val <= 1.0


def test_prior_calibrator_ranking_invariance():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(123)
    y_val = np.array([0] * 180 + [1] * 20)
    p_val = np.r_[rng.uniform(0.01, 0.45, 180), rng.uniform(0.55, 0.98, 20)]
    cal = PriorShiftCalibrator().fit_validation(y_val, p_val, p_val)
    # Severe Post-Shock compression at step 43
    y_post = np.array([0] * 190 + [1] * 10)
    p_post = np.r_[rng.uniform(0.01, 0.25, 190), rng.uniform(0.18, 0.45, 10)]
    p_cal = cal.calibrate_stream(p_post, np.full(200, 43), np.ones(200, dtype=bool), [43])
    # Monotonic piecewise mapping must preserve exact within-step PR-AUC
    assert np.isclose(
        average_precision_score(y_post, p_post),
        average_precision_score(y_post, p_cal),
        atol=1e-6,
    )
