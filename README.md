# Sparse Network Recovery from Gene Expression Data

Precision matrix estimation on TCGA Pan-Cancer RNA-Seq data (`801 × 20,531`) comparing **Easy (Convex Graphical Lasso)** vs. **Hard (Non-Convex Multivariate-t + Group Lasso)** formulations.

## Project Structure

```text
Opti_SparseNetwork/
├── data/
│   ├── raw/                  # Raw UCI TCGA expression matrix & tumor labels
│   └── processed/            # Filtered & standardized data (X_std.npy, gene_names_filtered.npy)
├── src/
│   ├── __init__.py
│   ├── utils.py              # Shared matrix, covariance, PD-cone projection & graph helpers
│   ├── load_data.py          # Load CSVs, filter top-variance genes, standardize
│   ├── easy_model.py         # GraphicalLasso / GraphicalLassoCV solver
│   ├── pathway_groups.py     # Co-expression clustering & MSigDB .gmt pathway grouping
│   ├── hard_model.py         # Hand-written EM + G-ISTA proximal-gradient solver
│   ├── verify.py             # Independent symmetry, PD, objective, and KKT verification
│   └── compare.py            # Jaccard overlap, outlier sensitivity test, & figure export
├── results/
│   ├── theta_easy.npy        # Easy precision matrix
│   ├── theta_hard.npy        # Hard precision matrix
│   ├── weights_hard.npy      # Per-patient trust weights u_i
│   ├── metrics.json          # Full verification & comparison metrics
│   └── figures/              # network_easy.png, network_hard.png, convergence_hard.png,
│                             # outlier_sensitivity.png, weights_vs_tumor_type.png
├── tests/
│   └── test_pipeline.py      # Unit & integration tests
├── main.py                   # End-to-end pipeline runner
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Run Full End-to-End Pipeline
```bash
python3 main.py --data data/raw/TCGA-PANCAN-HiSeq-801x20531.csv \
                --labels data/raw/labels.csv \
                --n-genes 750 \
                --nu 4.0 \
                --out results/
```

### Run Individual Stages
```bash
# 1. Load, filter top-variance genes, and standardize
python3 src/load_data.py --n-genes 750

# 2. Solve Easy Model (Graphical Lasso)
python3 src/easy_model.py --input data/processed/X_std.npy --lambda-grid 0.80 0.85 0.90 --cv 5 --out results/theta_easy.npy

# 3. Inspect pathway / co-expression gene groups
python3 src/pathway_groups.py --input data/processed/X_std.npy --n-groups 20

# 4. Solve Hard Model (Multivariate-t EM + Sparse Group Lasso)
python3 src/hard_model.py --input data/processed/X_std.npy --theta-init results/theta_easy.npy --nu 4.0

# 5. Verify Easy Model independently
python3 src/verify.py --theta results/theta_easy.npy --data data/processed/X_std.npy --lambda 0.80

# 6. Compare Easy vs. Hard + Outlier Sensitivity + Plots
python3 src/compare.py --data data/processed/X_std.npy --theta-easy results/theta_easy.npy --theta-hard results/theta_hard.npy
```

### Run Tests
```bash
python3 -m pytest tests/test_pipeline.py -v
```
