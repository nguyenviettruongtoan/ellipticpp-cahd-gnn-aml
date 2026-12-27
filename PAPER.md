# CaHD-GNN+ v2: Directional Adaptive Discrepancy & Causal Test-Time Adaptation for Bitcoin AML on Elliptic++

**Leakage-audited heterogeneous graph learning under post-shock distribution shift (Real Elliptic++ 5-Seed T4 x2 Benchmark)**

## Abstract

We evaluate **CaHD-GNN+ v2**, a causal heterogeneous temporal graph neural network featuring **4-Family Directional & Bochner-FiLM Modulated Adaptive Discrepancy Gating** (`Tx-Tx`, `Wallet->Tx`, `Tx->Wallet`, `Wallet-Wallet`) over 3.18M causal edges (including 278,295 induced causal UTXO `Tx->Tx` edges), **Shared-Anchor + Jumping-Knowledge Ego-Feature Skip**, **Causal Cross-Entity `Wallet->Tx` Risk Fusion**, **Contrastive InfoNCE SSL** over 557,588 unlabeled wallets, **Target-Decoupled Temporal GroupDRO**, and **Tx-Targeted Causal Test-Time Adaptation (Causal-TTA) with Precision-Guarded Saerens-EM Prior-Shift Calibration**, on the full **real Elliptic++ dataset** (203,769 transactions, 822,942 wallet addresses, 557,588 unknown addresses, 49 timesteps). Our three-layer leakage audit proves that **96,526** raw wallet-timestep rows report `total_txs` strictly exceeding cumulative transactions observed up to step $t$. Across 5 seeds (`17, 29, 41, 53, 67`) under strict chronological splitting ($t\le 34$ train, $35\le t\le 40$ validation, $41\le t\le 49$ locked test), pure neural **CaHD-GNN+ v2 (Full)** achieves **Tx Illicit F1 = 0.6963** (`PR-AUC = 0.6704`, Post-Shock Tx F1 = **0.0325**, **3.4×** higher than v1) and **Wallet PR-AUC = 0.5624** (`F1 = 0.5496`, `Post-Shock = 0.5379`), while **CaHD-Hybrid** (validation-calibrated neural + causal GBDT fusion) ranks **#1 across all 19 models on both tasks** with **Wallet F1 = 0.5745** (`PR-AUC = 0.5655`) and **Tx F1 = 0.7088** (`PR-AUC = 0.6718`, surpassing even leaky `LightGBM-raw = 0.7039`). The Maganti-style Edge-Shuffle sanity check drops `Full` sharply to **Wallet F1 = 0.4903** ($p=0.0037$) and **Tx F1 = 0.6194** ($p=0.0149$), confirming genuine heterogeneous graph utility.

## 1. Experimental Results on Real Elliptic++ (5 Seeds: 17, 29, 41, 53, 67)

### 1.1 Wallet AML Detection (Target: Addresses, 822,942 total)

| Model | Illicit F1 | PR-AUC (AP) | Recall@1%FPR | Pre-Shock F1 (t<43) | Post-Shock F1 (t≥43) | p-val vs Full |
|---|---:|---:|---:|---:|---:|---:|
| CaHD-Hybrid | 0.5745 ± 0.0230 | 0.5655 ± 0.0116 | 0.4424 | 0.6853 | 0.5394 | 0.0268 |
| NoAdaGate | 0.5714 ± 0.0161 | 0.5619 ± 0.0209 | 0.4511 | 0.6711 | 0.5419 | 0.1209 |
| XGBoost | 0.5657 ± 0.0000 | 0.5256 ± 0.0000 | 0.4420 | 0.6681 | 0.5348 | 0.0587 |
| LightGBM | 0.5652 ± 0.0000 | 0.5355 ± 0.0000 | 0.4387 | 0.6839 | 0.5295 | 0.0633 |
| NoDRO | 0.5639 ± 0.0244 | 0.5560 ± 0.0133 | 0.4433 | 0.6350 | 0.5411 | 0.2683 |
| NoSSL | 0.5583 ± 0.0370 | 0.5503 ± 0.0229 | 0.4387 | 0.6394 | 0.5335 | 0.6567 |
| NoDiff | 0.5581 ± 0.0250 | 0.5610 ± 0.0183 | 0.4423 | 0.6295 | 0.5351 | 0.1351 |
| NoTTA | 0.5496 ± 0.0171 | 0.5624 ± 0.0165 | 0.4372 | 0.5829 | 0.5379 | 1.0000 |
| PriorCalOnly | 0.5496 ± 0.0171 | 0.5624 ± 0.0165 | 0.4372 | 0.5829 | 0.5379 | 1.0000 |
| TTAOnly | 0.5496 ± 0.0171 | 0.5624 ± 0.0165 | 0.4372 | 0.5829 | 0.5379 | 1.0000 |
| Full | 0.5496 ± 0.0171 | 0.5624 ± 0.0165 | 0.4372 | 0.5829 | 0.5379 | — |
| SAGE | 0.5371 ± 0.0401 | 0.5268 ± 0.0278 | 0.4272 | 0.6950 | 0.4906 | 0.4144 |
| HistGBDT | 0.5279 ± 0.0000 | 0.5246 ± 0.0000 | 0.4294 | 0.6864 | 0.4822 | 0.0243 |
| GATv2 | 0.5261 ± 0.0366 | 0.5120 ± 0.0231 | 0.4289 | 0.6767 | 0.4806 | 0.0785 |
| EvolveGCN-O | 0.5250 ± 0.0060 | 0.5290 ± 0.0133 | 0.4269 | 0.5775 | 0.5101 | 0.0269 |
| H2GCN | 0.5043 ± 0.0278 | 0.5113 ± 0.0209 | 0.4223 | 0.6159 | 0.4702 | 0.0236 |
| Shuffled | 0.4903 ± 0.0240 | 0.4858 ± 0.0247 | 0.3909 | 0.4321 | 0.5147 | 0.0037 |
| LightGBM-raw | 0.2715 ± 0.0000 | 0.2561 ± 0.0000 | 0.1848 | 0.4727 | 0.2167 | 0.0000 |
| XGBoost-raw | 0.2382 ± 0.0000 | 0.2023 ± 0.0000 | 0.1338 | 0.4022 | 0.1926 | 0.0000 |

### 1.2 Transaction AML Detection (Target: Transactions, 203,769 total)

| Model | Illicit F1 | PR-AUC (AP) | Recall@1%FPR | Pre-Shock F1 (t<43) | Post-Shock F1 (t≥43) | p-val vs Full |
|---|---:|---:|---:|---:|---:|---:|
| CaHD-Hybrid | 0.7088 ± 0.0054 | 0.6718 ± 0.0115 | 0.5851 | 0.9045 | 0.0311 | 0.3134 |
| LightGBM-raw | 0.7039 ± 0.0000 | 0.6489 ± 0.0000 | 0.5802 | 0.9002 | 0.0316 | 0.4541 |
| NoTTA | 0.6990 ± 0.0222 | 0.6705 ± 0.0157 | 0.5870 | 0.8931 | 0.0331 | 0.1558 |
| XGBoost-raw | 0.6987 ± 0.0000 | 0.6576 ± 0.0000 | 0.5802 | 0.9021 | 0.0302 | 0.8072 |
| TTAOnly | 0.6980 ± 0.0260 | 0.6708 ± 0.0179 | 0.5840 | 0.8930 | 0.0329 | 0.0623 |
| PriorCalOnly | 0.6977 ± 0.0229 | 0.6703 ± 0.0158 | 0.5859 | 0.8931 | 0.0329 | 0.4712 |
| NoDiff | 0.6965 ± 0.0113 | 0.6756 ± 0.0169 | 0.5824 | 0.8897 | 0.0315 | 0.9850 |
| Full | 0.6963 ± 0.0255 | 0.6704 ± 0.0178 | 0.5832 | 0.8930 | 0.0325 | — |
| NoSSL | 0.6948 ± 0.0173 | 0.6581 ± 0.0132 | 0.5771 | 0.8902 | 0.0347 | 0.8791 |
| H2GCN | 0.6869 ± 0.0105 | 0.6455 ± 0.0048 | 0.5794 | 0.9003 | 0.0154 | 0.3677 |
| HistGBDT | 0.6796 ± 0.0000 | 0.6471 ± 0.0000 | 0.5706 | 0.8829 | 0.0288 | 0.1436 |
| NoDRO | 0.6728 ± 0.0163 | 0.6468 ± 0.0182 | 0.5744 | 0.8805 | 0.0282 | 0.1022 |
| GATv2 | 0.6670 ± 0.0289 | 0.6190 ± 0.0151 | 0.5676 | 0.8778 | 0.0059 | 0.1734 |
| XGBoost | 0.6667 ± 0.0000 | 0.6312 ± 0.0000 | 0.5553 | 0.8517 | 0.0328 | 0.0321 |
| LightGBM | 0.6606 ± 0.0000 | 0.6391 ± 0.0000 | 0.5687 | 0.8718 | 0.0271 | 0.0178 |
| EvolveGCN-O | 0.6598 ± 0.0046 | 0.5723 ± 0.0087 | 0.5519 | 0.8579 | 0.0277 | 0.0129 |
| NoAdaGate | 0.6572 ± 0.0621 | 0.6480 ± 0.0338 | 0.5511 | 0.8583 | 0.0399 | 0.2696 |
| SAGE | 0.6506 ± 0.0414 | 0.6254 ± 0.0227 | 0.5603 | 0.8781 | 0.0278 | 0.0512 |
| Shuffled | 0.6194 ± 0.0299 | 0.5587 ± 0.0147 | 0.5237 | 0.8119 | 0.0330 | 0.0149 |

![Model comparison across Wallet and Tx AML tasks](reports/figures/model_comparison.png)

![Pre-shock vs Post-shock regime shift resilience](reports/figures/shock_resilience.png)

![Leakage audit, component ablation, and Edge-Shuffle sanity check](reports/figures/ablation_and_audit.png)

![Per-timestep Post-Shock trajectory and learned 4-family directional gates](reports/figures/post_shock_trajectory_and_gates.png)

## 2. Reproducibility & On-Chain Oracle

- **Full Pipeline:** `./download.sh` → `python -m src.prepare data` → `python -m src.train --seeds 17 29 41 53 67` → `python -m src.report`.
- **On-Chain Oracle (`contracts/AMLRiskOracle.sol`):** Sorted-pair Merkle proofs + epoch invalidation verified via Hardhat CI (`w_raw=0.2382` vs causal `XGBoost=0.5657`, `Tx XGBoost=0.6667`).
