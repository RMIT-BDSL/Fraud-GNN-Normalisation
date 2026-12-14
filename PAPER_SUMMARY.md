# Paper Summary: Density and Collapse in Fraud-Detection GNNs

**Title:** Graph Density and Representational Collapse in Fraud-Detection Graph Neural Networks: Why Normalisation Matters More Than Head Initialisation

## Overview
Graph neural networks (GNNs) are widely applied to financial and review fraud detection, yet two foundational training practices—weight initialisation and inter-layer activation normalisation—are rarely ablated and inherit assumptions from vision and text domains that graph-structured data violate.

This paper evaluates three classification-head initialisation schemes (Default, Xavier, Kaiming) against five normalisation strategies (None, BatchNorm, LayerNorm, GraphNorm, PairNorm) across three architectures (GCN, GAT, GraphSAGE) on three public fraud benchmarks: the **Elliptic** Bitcoin transaction graph (temporal splits) and the **YelpChi** and **Amazon** opinion-fraud graphs. The study spans **918 core seeded runs** (675-run main factorial grid, 216-run relation-density sweep, 27 single-layer depth tests), controlled edge thinning (1,008 runs), normalisation leakage audits (96 runs), **762 additional diagnostic runs** (hyperparameter sensitivity, Elliptic mechanism ablation, full-network initialisation, and decoupled Amazon GAT variance), and **55 GPU overhead profiles**.

Complete raw lookup tables, per-run CSVs, and supplementary diagnostic figures are archived in [SUPPLEMENTARY.md](SUPPLEMENTARY.md).

## Key Findings

### 1. Normalisation Dominates Initialisation
Normalisation is statistically significant for every architecture and dataset, accounting for $\eta^2 = 0.42\text{--}0.76$ of within-architecture variance on Elliptic. Classification-head initialisation reaches at most $\eta^2 = 0.031$, becoming consequential only when normalisation has failed and representations have collapsed. Extending initialisation to **all message-passing layers plus the head** preserves normalisation's dominance ($\eta^2_{\text{norm}} = 0.288\text{--}0.734$) and leaves GCN and GAT largely insensitive ($\eta^2_{\text{mp\_init}} \le 0.097$), while revealing that overriding PyG's default message-passing weights with Kaiming degrades GraphSAGE on dense YelpChi ($\eta^2_{\text{mp\_init}} = 0.336$, dropping GraphNorm AUPRC from `0.639` to `0.528`).

### 2. Per-Feature Across-Node Variance Standardisation Prevents Collapse
The operative property is **per-feature variance standardisation across nodes** (shared by BatchNorm and GraphNorm), not graph-awareness as such. Operators lacking it fail on dense graphs: LayerNorm standardises within each node and cannot prevent cross-node angular collapse, while PairNorm divides by a single global RMS scalar without equalising per-feature variance. These rankings persist across a $50\times$ learning-rate sweep (`1e-4`, `5e-4`, `5e-3`), a $4\times$ hidden-width sweep (winning **18/18** width settings, including doubled GAT width `64×4=256`), and all eight relation-specific graph densities.

### 3. Graph Density Drives Neighbourhood-Averaging Collapse in One Layer
Across eight relation-specific and union graphs spanning mean degree $\bar{k} = 2.2$ to $736.5$ and under controlled random edge thinning, random-pair embedding spread ($\mathrm{MAD}_{\mathrm{rand}}$) decays log-linearly with mean degree—near $\bar{k}^{-0.7}$ for unnormalised GCN and GAT against $\bar{k}^{-0.18}$ for GraphSAGE on YelpChi—and is held constant by GraphNorm and BatchNorm. A **single message-passing layer** suffices to collapse both dense graphs at receptive-field coverage below 7%, separating density-driven *neighbourhood-averaging collapse* from depth-driven over-smoothing. Density predicts collapse ($\rho = -0.90$) but not accuracy ($\rho = 0.07$), which edge homophily governs independently ($\rho = 0.86$).

### 4. Elliptic's LayerNorm Preference & Amazon GAT Instability Explained
- **Elliptic–LayerNorm mechanism:** A four-arm ablation rules out pre-aggregated 1-hop features (removing all 72 aggregated features widens GCN's LayerNorm margin over GraphNorm to `+0.060` AUPRC) and unlabelled-node dilution (`+0.037`). Switching Elliptic from temporal splits to a random stratified 60/20/20 split eliminates and reverses the gap (`GraphNorm 0.939`, `BatchNorm 0.937` > `LayerNorm 0.934`), tracing Elliptic's LayerNorm preference to **temporal covariate shift** across Bitcoin time steps.
- **Amazon GAT instability:** Decoupling split seeds from model seeds ($5 \times 3$ factorial audit) shows **96–99% of within-operator AUPRC variance** across None, BatchNorm, LayerNorm, and GraphNorm stems from model-seed stochasticity ($\eta^2_{\text{model}} = 0.963\text{--}0.994$), while split variance accounts for only `0.3–3.4%`.

### 5. Computational Efficiency Aligns with Robustness
Hardware profiling (NVIDIA L4 training times + A100-40GB latency/VRAM benchmarks) shows:
- **BatchNorm** matches GraphNorm's dense-graph protection with negligible overhead (`<0.3%` step time on dense graphs, `4–7%` on sparse Elliptic vs. `2.2–3.1×` for PyG's scatter-based GraphNorm on Elliptic).
- **GraphSAGE** achieves the highest dense-graph AUPRC while using roughly **4× less GPU memory** (`3.9–4.4 GB` vs. `15.7–17.8 GB`) and **2.7–3.9× lower inference latency** (`19.7–26.2 ms` vs. `69.7–76.8 ms`) than GAT, which hits a hard memory wall at wider hidden widths (`30.4–34.6 GB` at `h=64`; OOM $>40\text{ GB}$ at `h ≥ 96`).
