# Online Supplementary Material

This document archives the full configuration grids, diagnostic tables, and supplementary figures referenced in the journal manuscript (*Graph Density and Representational Collapse in Fraud-Detection Graph Neural Networks: Why Normalisation Matters More Than Head Initialisation*) to keep the printed article concise. All raw per-run CSVs are available in [`experiments-output/`](experiments-output/).

---

## S1. Pipeline Calibration & Full 45-Configuration Grids

Before running the factorial grid, we verified that our implementation reproduces three previously published Elliptic configurations at a single matched seed:
- **GCN (default):** `0.5925` AUPRC / `0.8761` AUC (published: `0.5993` / `0.8728`)
- **GraphSAGE (Xavier):** `0.6517` AUPRC / `0.8725` AUC (published: `0.6678` / `0.8826`)
- **GAT (GraphNorm + Xavier):** `0.6584` AUPRC / `0.8736` AUC (published: `0.6568` / `0.8700`)

Complete 45-configuration grids (mean ± std over 5 seeds) are provided as both raw CSVs and publication-ready LaTeX tables:
- **Elliptic AUPRC & AUC-ROC:** [`experiments-output/elliptic_all.csv`](experiments-output/elliptic_all.csv) · [`table_elliptic_auprc.tex`](experiments-output/analysis/table_elliptic_auprc.tex) · [`table_elliptic_auc.tex`](experiments-output/analysis/table_elliptic_auc.tex)
- **YelpChi AUPRC & AUC-ROC:** [`experiments-output/yelp_all.csv`](experiments-output/yelp_all.csv) · [`table_yelp_auprc.tex`](experiments-output/analysis/table_yelp_auprc.tex) · [`table_yelp_auc.tex`](experiments-output/analysis/table_yelp_auc.tex)
- **Amazon AUPRC & AUC-ROC:** [`experiments-output/amazon_all.csv`](experiments-output/amazon_all.csv) · [`table_amazon_auprc.tex`](experiments-output/analysis/table_amazon_auprc.tex) · [`table_amazon_auc.tex`](experiments-output/analysis/table_amazon_auc.tex)

### Mean Average Distance (MAD) Across Connected Node Pairs

| Dataset | Model | None | BatchNorm | LayerNorm | GraphNorm | PairNorm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Elliptic ($\bar{k}=2.3$) | GCN | 0.0886 | 0.2831 | 0.0631 | 0.2796 | 0.0913 |
| | GAT | 0.0630 | 0.1770 | 0.0988 | 0.1691 | 0.0596 |
| | GraphSAGE | 0.2312 | 0.2227 | 0.2198 | 0.2122 | 0.1431 |
| YelpChi ($\bar{k}=167.4$) | GCN | 0.0001 | 0.0872 | 0.0002 | 0.0660 | 0.0028 |
| | GAT | 0.0016 | 0.0906 | 0.0039 | 0.0465 | 0.0248 |
| | GraphSAGE | 0.0658 | 0.2122 | 0.0818 | 0.2016 | 0.0289 |
| Amazon ($\bar{k}=736.5$) | GCN | 0.0040 | 0.1506 | 0.0066 | 0.1500 | 0.0084 |
| | GAT | 0.0005 | 0.1172 | 0.0009 | 0.1278 | 0.0044 |
| | GraphSAGE | 0.1351 | 0.2197 | 0.1210 | 0.2206 | 0.0241 |

---

## S2. Edge-Thinning Structural Diagnostics

Raw data: [`experiments-output/edge_thinning.csv`](experiments-output/edge_thinning.csv). Edge homophily stays constant at `0.772` (YelpChi R-S-R) and `0.968` (Amazon U-V-U) across all retention levels, and $p_{90}/\bar{k}$ remains constant at `1.82` and `2.37`.

| Dataset | Retention | $\bar{k}$ | Isolated Frac. | Largest CC Frac. |
| :--- | :---: | :---: | :---: | :---: |
| YelpChi (R-S-R) | 5% | 7.4 | 0.064 | 0.010 |
| | 10% | 14.8 | 0.027 | 0.010 |
| | 20% | 29.6 | 0.011 | 0.010 |
| | 40% | 59.2 | 0.004 | 0.010 |
| | 60% | 88.9 | 0.002 | 0.010 |
| | 80% | 118.5 | 0.001 | 0.010 |
| | 100% | 148.1 | 0.001 | 0.010 |
| Amazon (U-V-U) | 5% | 8.7 | 0.163 | 0.060 |
| | 10% | 17.4 | 0.066 | 0.589 |
| | 20% | 34.7 | 0.035 | 0.941 |
| | 40% | 69.4 | 0.021 | 0.973 |
| | 60% | 104.2 | 0.013 | 0.982 |
| | 80% | 138.9 | 0.009 | 0.986 |
| | 100% | 173.6 | 0.007 | 0.988 |

---

## S3. Normalisation-Statistics Leakage Audit

Raw data: [`experiments-output/leakage_check.csv`](experiments-output/leakage_check.csv). Controls (LayerNorm, None) bound non-deterministic GPU scatter noise at mean `0.0005`, max `0.0017`.

| Dataset | Model | Operator | All Nodes | Non-Test Nodes | $\Delta$ (Non-Test − All) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Elliptic | GCN | BatchNorm | 0.5629 | 0.5695 | +0.0066 |
| | GCN | GraphNorm | 0.5604 | 0.5653 | +0.0049 |
| | SAGE | BatchNorm | 0.6522 | 0.6547 | +0.0025 |
| | SAGE | GraphNorm | 0.6535 | 0.6539 | +0.0004 |
| YelpChi | GCN | BatchNorm | 0.2698 | 0.2697 | −0.0000 |
| | GCN | GraphNorm | 0.2788 | 0.2788 | −0.0000 |
| | SAGE | BatchNorm | 0.6397 | 0.6396 | −0.0001 |
| | SAGE | GraphNorm | 0.6413 | 0.6414 | +0.0001 |

---

## S4. Full 30-Row Hyperparameter Sensitivity Grid (YelpChi & Amazon)

Raw data: [`experiments-output/hparam_sensitivity.csv`](experiments-output/hparam_sensitivity.csv) (360 runs; baseline `lr=5e-4, h_cat=128` taken from seeds 1–3, default init of the main grid).

| Dataset | Model | LR | $h_{\text{cat}}$ | None | Batch | Layer | Graph | Pair | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YelpChi | GCN | 1e-4 | 128 | 0.181 | 0.187 | 0.188 | **0.199** | 0.145 | +0.80 |
| | | 5e-4 | 64 | 0.187 | 0.251 | 0.201 | **0.261** | 0.222 | +0.90 |
| | | 5e-4 | 128 | 0.194 | 0.266 | 0.238 | **0.279** | 0.233 | 1.00 |
| | | 5e-4 | 256 | 0.224 | 0.281 | 0.262 | **0.289** | 0.246 | +1.00 |
| | | 5e-3 | 128 | 0.244 | 0.252 | 0.250 | **0.290** | 0.272 | +0.70 |
| | GAT | 1e-4 | 128 | 0.164 | 0.188 | 0.168 | **0.205** | 0.146 | +0.70 |
| | | 5e-4 | 64 | 0.194 | 0.241 | 0.219 | **0.254** | 0.216 | +0.90 |
| | | 5e-4 | 128 | 0.211 | 0.259 | 0.217 | **0.269** | 0.231 | 1.00 |
| | | 5e-4 | 256 | 0.224 | 0.269 | 0.244 | **0.280** | 0.232 | +0.90 |
| | | 5e-3 | 128 | 0.241 | 0.233 | 0.225 | 0.267 | **0.327** | +0.30 |
| | SAGE | 1e-4 | 128 | 0.309 | 0.432 | 0.320 | **0.433** | 0.315 | +1.00 |
| | | 5e-4 | 64 | 0.442 | 0.601 | 0.543 | **0.607** | 0.508 | +1.00 |
| | | 5e-4 | 128 | 0.480 | 0.635 | 0.567 | **0.641** | 0.533 | 1.00 |
| | | 5e-4 | 256 | 0.539 | 0.653 | 0.604 | **0.662** | 0.552 | +1.00 |
| | | 5e-3 | 128 | 0.566 | 0.628 | 0.614 | **0.736** | 0.690 | +0.70 |
| Amazon | GCN | 1e-4 | 128 | **0.272** | 0.234 | 0.139 | 0.239 | 0.175 | +0.30 |
| | | 5e-4 | 64 | 0.272 | **0.351** | 0.252 | 0.348 | 0.278 | +1.00 |
| | | 5e-4 | 128 | 0.278 | **0.372** | 0.253 | 0.363 | 0.281 | 1.00 |
| | | 5e-4 | 256 | 0.279 | **0.425** | 0.253 | 0.423 | 0.284 | +1.00 |
| | | 5e-3 | 128 | 0.249 | 0.454 | 0.268 | **0.468** | 0.315 | +0.80 |
| | GAT | 1e-4 | 128 | 0.233 | **0.250** | 0.242 | 0.211 | 0.126 | +0.70 |
| | | 5e-4 | 64 | 0.232 | **0.367** | 0.279 | 0.307 | 0.305 | +0.70 |
| | | 5e-4 | 128 | 0.320 | **0.478** | 0.395 | 0.437 | 0.157 | 1.00 |
| | | 5e-4 | 256 | 0.224 | 0.489 | 0.455 | **0.552** | 0.221 | +0.90 |
| | | 5e-3 | 128 | 0.154 | **0.580** | 0.302 | 0.559 | 0.411 | +0.70 |
| | SAGE | 1e-4 | 128 | **0.753** | 0.614 | 0.418 | 0.622 | 0.166 | +0.40 |
| | | 5e-4 | 64 | 0.819 | 0.859 | 0.834 | **0.863** | 0.350 | +1.00 |
| | | 5e-4 | 128 | 0.724 | 0.869 | 0.844 | **0.871** | 0.356 | 1.00 |
| | | 5e-4 | 256 | 0.817 | 0.872 | 0.844 | **0.874** | 0.359 | +1.00 |
| | | 5e-3 | 128 | 0.823 | 0.885 | 0.880 | **0.890** | 0.876 | +0.90 |

---

## S5. GAT Dense-Graph Memory Probe (4 Heads, GraphNorm, NVIDIA A100-40GB)

Raw data: [`experiments-output/gat_memory_probe.csv`](experiments-output/gat_memory_probe.csv).

| Dataset | Per-Head $h$ | Concat $h_{\text{cat}}$ | Step (ms) | Infer (ms) | Peak VRAM Train / Infer (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YelpChi | 16 | 64 | 162.9 | 64.58 | 10.33 / 4.08 |
| | 32 | 128 | 194.0 | 72.43 | 15.65 / 7.79 |
| | 64 | 256 | 262.3 | 88.87 | 30.43 / 15.22 |
| | 96, 128 | 384, 512 | OOM | OOM | $>40$ GB (OOM) |
| Amazon | 16 | 64 | 297.0 | 69.07 | 11.67 / 4.62 |
| | 32 | 128 | 330.3 | 77.84 | 17.78 / 8.82 |
| | 64 | 256 | 452.0 | 94.37 | 34.58 / 17.24 |
| | 96, 128 | 384, 512 | OOM | OOM | $>40$ GB (OOM) |

---

## S6. High-Confidence Operating Points & Validation Trajectory

### Elliptic High-Confidence Alert Budgets (5-Seed Means)

| Model | Configuration | Top 10% (P / R / F1) | Top 1% (P / R / F1) | Top 0.1% (P / R / F1) |
| :--- | :--- | :---: | :---: | :---: |
| GCN | default + LayerNorm | 0.364 / 0.641 / 0.465 | 0.984 / 0.173 / 0.295 | 1.000 / 0.019 / 0.037 |
| GAT | Xavier + GraphNorm | 0.368 / 0.647 / 0.469 | 1.000 / 0.176 / 0.300 | 1.000 / 0.019 / 0.038 |
| GraphSAGE | Xavier + LayerNorm | 0.376 / 0.662 / 0.480 | 0.989 / 0.174 / 0.296 | 1.000 / 0.019 / 0.037 |

### Validation Trajectory Summary
On Elliptic, GraphNorm accelerates GCN convergence but roughly doubles the epochs GraphSAGE requires, while LayerNorm is both fastest and best for GraphSAGE. On YelpChi, nearly all configurations peak at the 300-epoch cap (epochs 295–299). On Amazon, unnormalised GCN and GAT peak early (epochs 70 and 46 vs. 297 under GraphNorm) because collapsed representations stall immediately at their ceiling. Full per-configuration convergence logs are in [`experiments-output/analysis/agg_*_convergence.csv`](experiments-output/analysis/).

---

## S7. Supplementary Figures

Additional diagnostic plots omitted from the concise journal appendix are archived as both vector PDFs and PNGs in [`supplementary-figures/`](supplementary-figures/):

### Within-Architecture Variance Decomposition ([PDF](supplementary-figures/Fig3.pdf))
Tabulated in Appendix B.1 (Table B2) of the manuscript.

![Within-architecture ANOVA variance decomposition](supplementary-figures/Fig3.png)

### GCN YelpChi Initialisation Interaction & Coupled Amazon Seed Plot ([PDF](supplementary-figures/Fig4.pdf))
(a) GCN YelpChi head-initialisation $\times$ normalisation interaction; (b) coupled per-seed Amazon AUPRC (superseded by the decoupled $5\times3$ variance decomposition in Appendix B.5, Table B6 of the manuscript).

![GCN YelpChi interaction and Amazon per-seed plot](supplementary-figures/Fig4.png)

### One-Layer vs. Two-Layer Unnormalised GCN Collapse ([PDF](supplementary-figures/Fig8.pdf))
Summarised in Section 4.4 of the manuscript.

![One-layer vs two-layer collapse](supplementary-figures/Fig8.png)
