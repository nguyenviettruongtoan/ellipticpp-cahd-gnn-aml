# CaHD-GNN+ — Bitcoin AML & Distribution-Shift Forensics on Real Elliptic++

**Causal Heterophily-Discrepancy Temporal GNN (`CaHD-GNN+`)** kết hợp **Contrastive Self-Supervised Learning** trên 557.588 địa chỉ chưa gán nhãn, **Temporal GroupDRO** chống sụp đổ hậu cú sốc ($t \ge 43$), **Kiểm toán chống rò rỉ 3 lớp**, và **Smart Contract Risk Oracle (Solidity)** trên bộ dữ liệu thật **Elliptic++** (203.769 giao dịch, 822.942 địa chỉ ví, 49 timesteps).

## Kiến trúc thư mục

- `src/audit/graph.py` — Xây dựng đồ thị dị thể nhân quả (`Tx ↔ Wallet`), chia thời gian chuẩn ($t\le 34$ / $35\text{–}40$ / $41\text{–}49$), tái tạo đặc trưng prefix nhân quả và kiểm định xáo trộn cạnh (`Edge-Shuffle Sanity Check`).
- `src/prepare.py` — Kiểm toán 55 cột ví rò rỉ tương lai (`reports/audit.json`) và đóng gói `data/graph.pt`.
- `src/models/cahd_gnn.py` — Kiến trúc 2 lớp `CaHD-GNN+` (Discrepancy Message Passing + Bochner Time Encoding + Spectral Norm + Contrastive SSL + Focal + Temporal GroupDRO).
- `src/baselines/` — Mặt bằng đối chứng đầy đủ (`GraphSAGE`, `GATv2`, `H2GCN`, `EvolveGCN-O`, `XGBoost`, `LightGBM`, `HistGBDT`, cùng các bản `-raw` kiểm chứng rò rỉ).
- `src/train.py` & `src/report.py` — Runner huấn luyện đa seed, tự động tạo bảng, biểu đồ (`reports/figures/`), dashboard tương tác (`dashboard/index.html`) và `PAPER.md`.
- `contracts/AMLRiskOracle.sol` — Smart Contract Oracle Solidity (kèm Hardhat test & script deploy Sepolia).
- `notebooks/train_ellipticpp_gpu.ipynb` — Notebook 1-click cho RTX 4050 (6GB VRAM) & Kaggle GPU chạy trọn 5 seeds.

## Tái lập thực nghiệm từ dữ liệu thật

```bash
# 1. Cài đặt môi trường (CPU hoặc cu124 trên RTX 4050 / Kaggle)
./install.sh cpu

# 2. Tải bộ dữ liệu thật Elliptic++ (có xác thực SHA256)
./download.sh

# 3. Kiểm toán rò rỉ 3 lớp & xây dựng đồ thị nhân quả
python -m src.prepare data

# 4. Chạy benchmark đa seed (hỗ trợ --resume)
python -m src.train --seeds 17 29 41

# 5. Xuất biểu đồ, dashboard tương tác & PAPER.md
python -m src.report

# 6. Chạy kiểm thử tự động (Python + Solidity Hardhat)
python -m pytest -q
cd contracts && npm ci && npx hardhat test
```

## Kết quả & Báo cáo

- Toàn văn kết quả thực nghiệm thật, bảng đối chứng Pre/Post-shock và Edge-Shuffle Sanity Check: xem [`PAPER.md`](PAPER.md).
- Dashboard tương tác: mở [`dashboard/index.html`](dashboard/index.html) bằng trình duyệt.
