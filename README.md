# Fraud-GNN-Normalisation

This repository contains the code and experimental data for evaluating the interaction between graph density, node representation collapse, normalisation strategies, and initialisation schemes in Graph Neural Networks (GNNs) for financial and review fraud detection.

## 📄 Paper

*Placeholder: A link to the arXiv preprint or the final published journal version will be added here once available.* 

For a quick overview of the methodology and results, please see [PAPER_SUMMARY.md](PAPER_SUMMARY.md). Full 45-configuration grids, edge-thinning structural tables, leakage audit tables, the full 30-row hyperparameter sensitivity grid, GAT memory probes, and supplementary diagnostic figures are archived in [SUPPLEMENTARY.md](SUPPLEMENTARY.md).

## 🚀 Experiments & Codebase

The `experiments/` directory contains all Python scripts required to run the grid search, evaluate models, and generate the figures and tables used in the paper.

### Prerequisites

You will need a Python environment with PyTorch and PyTorch Geometric installed.

### Reproducing Results

1. **Running the Models:** Use `run_grid.py` to execute the experiment grid across the datasets. The script supports filtering by model architecture, initialisation scheme, and normalisation method.
   ```bash
   python experiments/run_grid.py --dataset elliptic --out experiments-output/
   python experiments/run_grid.py --dataset yelp --out experiments-output/
   python experiments/run_grid.py --dataset amazon --out experiments-output/
   ```
2. **Additional Analysis & Diagnostic Audits:** You can run specific sweep and diagnostic scripts for deeper analysis:
   - `run_density_sweep.py` — relation-specific density sweep (216 runs)
   - `run_depth_sweep.py` — single-layer vs. two-layer depth sweep
   - `run_edge_thinning.py` — controlled random edge thinning (1,008 runs)
   - `run_leakage_check.py` — normalisation-statistics leakage audit (96 runs)
   - `profile_overhead.py` — GPU step/inference latency, peak VRAM, and GAT width memory probe (55 profiles)
   - `run_elliptic_ablation.py` — four-arm Elliptic–LayerNorm mechanism ablation (165 runs)
   - `run_gat_split_decouple.py` — Amazon GAT decoupled split vs. model seed variance audit (75 runs)
   - `run_hparam_sensitivity.py` — YelpChi & Amazon learning-rate and hidden-width sensitivity sweep (360 runs)
   - `run_mp_init_check.py` — full-network (message-passing + head) initialisation ANOVA (162 runs)

3. **Generating Tables and Figures:**
   Once the models have been run (or using the provided CSV and NPZ files in the `experiments-output/` folder), you can automatically generate the paper's graphics and statistical tables:
   ```bash
   python experiments/make_figures.py
   python experiments/make_anova_table.py
   python experiments/analyze_results.py
   ```

## 📊 Pre-computed Outputs

To facilitate rapid reproducibility and allow for immediate generation of figures without requiring hours of GPU compute time, we have provided the aggregated output logs (`.csv`) and model prediction arrays (`.npz`) in the `experiments-output/` directory. 

## 📝 License

This project is licensed under the [MIT License](LICENSE).
