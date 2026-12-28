# CaHD-GNN+ v2 — Bitcoin AML & Distribution-Shift Forensics on Real Elliptic++

**Causal Heterophily-Discrepancy Temporal GNN v2 (`CaHD-GNN+ v2`)** với **4-Family Directional & Log-Bochner FiLM Adaptive Discrepancy Gating** (`Tx-Tx`, `Wallet→Tx`, `Tx→Wallet`, `Wallet-Wallet`) trên **3.179.531 cạnh nhân quả** (bao gồm **278.295 cạnh dòng tiền UTXO `Tx→Tx`**), **Contrastive InfoNCE SSL** khai thác **557.588 địa chỉ ví Unknown**, **Target-Decoupled Temporal GroupDRO**, **Tx-Targeted Causal Test-Time Adaptation (`Causal-TTA`) & Saerens-EM Prior-Shift Calibration**, **Kiểm toán chống rò rỉ 3 lớp**, và **Smart Contract Risk Oracle (`AMLRiskOracle.sol`)** trên bộ dữ liệu thật **Elliptic++** (203.769 giao dịch, 822.942 địa chỉ ví, 49 timesteps).

---

## Điểm nhấn kết quả thực nghiệm (5 Seeds: `17, 29, 41, 53, 67` — Kaggle GPU T4 x2)

Chia thời gian khóa cứng nghiêm ngặt: **Train** $t \in [1, 34]$, **Validation** $t \in [35, 40]$ (chọn checkpoint & khóa ngưỡng), **Locked Test** $t \in [41, 49]$ (tách **Pre-Shock** $t = 41\text{–}42$ và **Post-Shock** $t = 43\text{–}49$); loại bỏ 100% 55 cột ví thô rò rỉ tương lai, thay bằng **118 đặc trưng tiền tố nhân quả** (bảo chứng bit-for-bit bởi `test_future_and_identity`).

| Tác vụ | Mô hình | Illicit F1 (Mean ± 95% CI) | PR-AUC (AP) | Recall@1%FPR | Post-Shock F1 ($t \ge 43$) |
|---|---|---:|---:|---:|---:|
| **Wallet AML** *(822.942 ví)* | **`CaHD-Hybrid` (#1/19)** | **`0.5745 ± 0.0230`** | **`0.5655 ± 0.0116`** | `0.4424` | `0.5394` |
| Wallet AML | `NoAdaGate` *(Neural)* | `0.5714 ± 0.0161` | `0.5619 ± 0.0209` | **`0.4511`** | **`0.5419`** |
| Wallet AML | `CaHD-GNN+ v2 (Full)` | `0.5496 ± 0.0171` | `0.5624 ± 0.0165` | `0.4372` | `0.5379` |
| Wallet AML | `XGBoost` / `LightGBM` *(Causal)* | `0.5657` / `0.5652` | `0.5256` / `0.5355` | `0.4420` / `0.4387` | `0.5348` / `0.5295` |
| Wallet AML | `GraphSAGE` / `GATv2` / `H2GCN` | `0.5371` / `0.5261` / `0.5043` | `0.5268` / `0.5120` / `0.5113` | `0.4272` / `0.4289` / `0.4223` | `0.4906` / `0.4806` / `0.4702` |
| Wallet AML | `Shuffled` *(Edge-Shuffle, p=0.0037)* | `0.4903 ± 0.0240` | `0.4858 ± 0.0247` | `0.3909` | `0.5147` |
| **Transaction AML** *(203.769 Tx)* | **`CaHD-Hybrid` (#1/19)** | **`0.7088 ± 0.0054`** | **`0.6718 ± 0.0115`** | `0.5851` | `0.0311` |
| Transaction AML | **`NoTTA` / `CaHD-GNN+ v2 (Full)`** | **`0.6990`** / **`0.6963 ± 0.0255`** | `0.6705` / `0.6704` | **`0.5870`** / `0.5832` | **`0.0331`** / **`0.0325`** *(3.4× v1)* |
| Transaction AML | `H2GCN` / `HistGBDT` / `GATv2` | `0.6869` / `0.6796` / `0.6670` | `0.6455` / `0.6471` / `0.6190` | `0.5794` / `0.5706` / `0.5676` | `0.0154` / `0.0288` / `0.0059` |
| Transaction AML | `XGBoost` / `LightGBM` / `EvolveGCN-O` | `0.6667` / `0.6606` / `0.6598` | `0.6312` / `0.6391` / `0.5723` | `0.5553` / `0.5687` / `0.5519` | `0.0328` / `0.0271` / `0.0277` |
| Transaction AML | `Shuffled` *(Edge-Shuffle, p=0.0149)* | `0.6194 ± 0.0299` | `0.5587 ± 0.0147` | `0.5237` | `0.0330` |

![Model comparison across Wallet and Tx AML tasks](reports/figures/model_comparison.png)

![Per-timestep Post-Shock trajectory and learned 4-family directional gates](reports/figures/post_shock_trajectory_and_gates.png)

---

## Kiến trúc thư mục

- `src/audit/graph.py` — Xây dựng đồ thị dị thể nhân quả v2 (`Tx ↔ Wallet` + `278.295` cạnh dòng tiền UTXO `Tx→Tx`), chia thời gian khóa cứng ($t\le 34$ / $35\text{–}40$ / $41\text{–}49$), tái tạo 118 đặc trưng tiền tố nhân quả và kiểm định xáo trộn cạnh (`Edge-Shuffle Sanity Check`).
- `src/prepare.py` — Kiểm toán 55 cột ví rò rỉ tương lai (`reports/audit.json`, phát hiện `96.526` dòng rò rỉ), hỗ trợ `--no-tx-tx`, đóng gói `data/graph.pt`.
- `src/models/cahd_gnn.py` — Kiến trúc 2 lớp `CaHD-GNN+ v2` (`4-Family Directional AdaDiscrepancyLayer` + Log-Bochner FiLM + Shared-Anchor & Ego-Feature Highway + Cross-Entity `Wallet→Tx` Risk Fusion + Contrastive InfoNCE SSL + Target-Decoupled Temporal GroupDRO).
- `src/adaptation.py` — Thích nghi thời điểm kiểm thử nhân quả ngặt nghèo (`causal_tta_predict` trên đồ thị cảm sinh $\mathcal{G}_{\le t}$ với L2 Anchor & collapse guard) và hiệu chuẩn dịch chuyển tiên nghiệm không nhãn (`PriorShiftCalibrator` Saerens-EM).
- `src/baselines/` — Mặt bằng đối chứng đầy đủ (`GraphSAGE`, `GATv2`, `H2GCN`, `EvolveGCN-O`, `XGBoost`, `LightGBM`, `HistGBDT`, cùng các bản `-raw` kiểm chứng rò rỉ).
- `src/train.py` & `src/report.py` — Runner huấn luyện đa seed hỗ trợ FP16 AMP, Polyak–Ruppert EMA, dừng sớm riêng theo tác vụ, OOM backoff tự động, cờ CLI cho từng ablation (`--no-adaptive-gate`, `--no-discrepancy`, `--no-cross-fusion`, `--no-tta`, `--no-prior-cal`, `--no-ema`), xuất `reports/summary.csv`, `reports/timestep_scores.csv`, `reports/gate_stats.json`, 4 biểu đồ (`reports/figures/`), `dashboard/index.html` và `PAPER.md`.
- `contracts/AMLRiskOracle.sol` — Smart Contract Oracle Solidity (Sorted-Pair Merkle Proofs + Epoch Invalidation, kèm Hardhat test).
- `notebooks/train_ellipticpp_gpu.ipynb` — Notebook tự hành song song 2 GPU (Kaggle T4 x2 / Colab / RTX 4050) chạy trọn 5 seeds × 19 mô hình.

## Tái lập thực nghiệm từ dữ liệu thật

```bash
# 1. Cài đặt môi trường (CPU hoặc cu124 trên GPU cục bộ / Kaggle)
./install.sh cpu

# 2. Tải bộ dữ liệu thật Elliptic++ (có xác thực SHA256)
./download.sh

# 3. Kiểm toán rò rỉ 3 lớp & xây dựng đồ thị nhân quả v2 (3.18M cạnh)
python -m src.prepare data

# 4. Chạy benchmark 5 seeds đầy đủ (hỗ trợ FP16 AMP & --resume)
python -m src.train --seeds 17 29 41 53 67 --fp16

# 5. Xuất bảng thống kê p-value, 4 biểu đồ, dashboard tương tác & PAPER.md
python -m src.report

# 6. Chạy kiểm thử tự động (15/15 pytest nhân quả + Solidity Hardhat)
python -m pytest -q
cd contracts && npm ci && npx hardhat test
```

## Kết quả & Báo cáo chi tiết

- Toàn văn báo cáo kỹ thuật và bảng số liệu đầy đủ 19 mô hình × 5 seeds: xem [`PAPER.md`](PAPER.md).
- Bảng số liệu gốc & chẩn đoán cổng tự học: [`reports/summary.csv`](reports/summary.csv), [`reports/scores.csv`](reports/scores.csv), [`reports/timestep_scores.csv`](reports/timestep_scores.csv), [`reports/gate_stats.json`](reports/gate_stats.json).
- Dashboard tương tác: mở [`dashboard/index.html`](dashboard/index.html) trực tiếp bằng trình duyệt.
