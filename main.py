"""
main.py - Full end-to-end orchestration pipeline for Precision Medicine Sparse Network Recovery.

Implements Section 3.9 & Section 4 of Complete_Implementation_Guide.md:
    python3 main.py --data data/raw/TCGA-PANCAN-HiSeq-801x20531.csv \
                    --labels data/raw/labels.csv \
                    --n-genes 750 \
                    --nu 4.0 \
                    --out results/

Pipeline Steps executed:
1. Data loading & validation (src/load_data.py)
2. Gene variance filtering & standardization (src/load_data.py + src/utils.py)
3. Easy Model: Convex Graphical Lasso via GraphicalLassoCV (src/easy_model.py)
4. Independent Easy Verification (src/verify.py)
5. Pathway / Co-expression Group Construction (src/pathway_groups.py)
6. Hard Model: Hand-written EM + Proximal Gradient (src/hard_model.py)
7. Independent Hard Verification (src/verify.py)
8. Structural & Outlier Robustness Comparison + Figures (src/compare.py)
"""

import os
import json
import time
import argparse
import numpy as np

from src.utils import sample_covariance
from src.load_data import run_preprocessing
from src.easy_model import solve_easy
from src.pathway_groups import build_pathway_groups, per_group_lambda
from src.hard_model import solve_hard
from src.verify import verify_solution, verify_hard
from src.compare import run_comparison


def run_pipeline(
    data_path: str = None,
    labels_path: str = None,
    n_genes: int = 750,
    lambda_grid: list[float] = None,
    cv: int = 5,
    nu: float = 4.0,
    groups_source: str = "coexpression",
    gmt_path: str = None,
    n_groups: int = 20,
    base_lambda: float = 0.04,
    l1_reg: float = 0.76,
    max_outer_iters: int = 30,
    out_dir: str = "results",
    processed_dir: str = "data/processed",
) -> dict:
    """
    Execute the complete easy + hard + comparison pipeline end-to-end.
    """
    t_total = time.time()
    os.makedirs(out_dir, exist_ok=True)
    figures_dir = os.path.join(out_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    print("\n" + "#" * 68)
    print("  OPTIMIZING PRECISION MEDICINE: SPARSE NETWORK RECOVERY")
    print("  Easy (Graphical Lasso) vs. Hard (Multivariate-t + Group Lasso)")
    print("#" * 68 + "\n")

    # ------------------------------------------------------------------
    # Step 1 & 2: Load Data, Filter Top-Variance Genes, Standardize
    # ------------------------------------------------------------------
    print(">>> STEP 1 & 2: Loading & Preprocessing Gene Expression Matrix...")
    prep_summary = run_preprocessing(
        data_path=data_path,
        labels_path=labels_path,
        n_genes=n_genes,
        out_dir=processed_dir,
    )

    X_std = np.load(prep_summary["output_files"]["X_std"])
    gene_names = np.load(prep_summary["output_files"]["selected_genes"], allow_pickle=True)
    labels = np.load(prep_summary["output_files"]["labels"], allow_pickle=True)
    n_samples, p = X_std.shape
    print(f"[Done] Standardized matrix ready: {n_samples} patients x {p} genes.")

    # ------------------------------------------------------------------
    # Step 3: Solve & Verify Easy Model (Graphical Lasso)
    # ------------------------------------------------------------------
    print("\n>>> STEP 3: Solving Easy Model (Convex Graphical Lasso)...")
    if lambda_grid is None or len(lambda_grid) == 0:
        lambda_grid = [0.80, 0.85, 0.90]

    Theta_easy, lambda_star, easy_solve_info = solve_easy(
        X_std=X_std,
        lambda_grid=lambda_grid,
        cv=cv,
        assume_centered=True,
    )

    theta_easy_path = os.path.join(out_dir, "theta_easy.npy")
    np.save(theta_easy_path, Theta_easy)
    print(f"[Done] Saved Theta_easy to: {theta_easy_path}")

    S = sample_covariance(X_std, assume_centered=True)
    easy_verif = verify_solution(
        Theta=Theta_easy,
        S=S,
        lam=lambda_star,
        kind="easy",
        verbose=True,
    )

    # ------------------------------------------------------------------
    # Step 4: Build Pathway Groups & Solve Hard Model
    # ------------------------------------------------------------------
    print("\n>>> STEP 4: Building Pathway Groups & Solving Hard Model...")
    groups = build_pathway_groups(
        gene_names=gene_names,
        X_std=X_std,
        source=groups_source,
        gmt_path=gmt_path,
        n_groups=n_groups,
    )
    lambda_g = per_group_lambda(groups, base_lambda=base_lambda)

    t_hard_start = time.time()
    Theta_hard, weights_hard, history_hard = solve_hard(
        X_std=X_std,
        groups=groups,
        lambda_g=lambda_g,
        nu=nu,
        theta_init=Theta_easy,
        max_outer_iters=max_outer_iters,
        l1_reg=l1_reg,
        show_progress=True,
    )
    hard_solve_seconds = round(time.time() - t_hard_start, 4)

    theta_hard_path = os.path.join(out_dir, "theta_hard.npy")
    weights_hard_path = os.path.join(out_dir, "weights_hard.npy")
    np.save(theta_hard_path, Theta_hard)
    np.save(weights_hard_path, weights_hard)
    print(f"[Done] Saved Theta_hard to: {theta_hard_path}")
    print(f"[Done] Saved weights_hard to: {weights_hard_path}")

    # ------------------------------------------------------------------
    # Step 5: Verify Hard Solution
    # ------------------------------------------------------------------
    print("\n>>> STEP 5: Independent Verification of Hard Solution...")
    hard_verif = verify_hard(
        Theta=Theta_hard,
        X=X_std,
        nu=nu,
        groups=groups,
        lambda_g=lambda_g,
        l1_reg=l1_reg,
        verbose=True,
    )

    # ------------------------------------------------------------------
    # Step 6: Compare Easy vs. Hard & Generate Figures
    # ------------------------------------------------------------------
    print("\n>>> STEP 6: Comparing Networks & Running Outlier Sensitivity Test...")
    comparison = run_comparison(
        Theta_easy=Theta_easy,
        Theta_hard=Theta_hard,
        X_std=X_std,
        gene_names=gene_names,
        groups=groups,
        lambda_g=lambda_g,
        nu=nu,
        out_dir=figures_dir,
        lambda_star=lambda_star,
        l1_reg=l1_reg,
        history=history_hard,
        weights=weights_hard,
        labels=labels,
    )

    # ------------------------------------------------------------------
    # Step 7: Save Consolidated metrics.json
    # ------------------------------------------------------------------
    metrics_path = os.path.join(out_dir, "metrics.json")
    metrics_data = {
        "dataset": {
            "n_samples": int(n_samples),
            "n_genes": int(p),
            "min_variance_selected": prep_summary["min_variance_selected"],
            "max_variance_selected": prep_summary["max_variance_selected"],
        },
        "easy": {
            "lambda": float(lambda_star),
            "lambda_grid": [float(x) for x in lambda_grid],
            "objective_value": easy_verif.get("objective_value_full_l1"),
            "objective_value_offdiag": easy_verif.get("objective_value_offdiag_l1"),
            "n_nonzero_edges": easy_verif["n_nonzero_edges"],
            "total_possible_edges": easy_verif["total_possible_edges"],
            "sparsity_percent": easy_verif["sparsity_percent"],
            "theta_min_eigenvalue": easy_verif["min_eigenvalue"],
            "theta_max_eigenvalue": easy_verif["max_eigenvalue"],
            "condition_number": easy_verif["condition_number"],
            "is_positive_definite": easy_verif["is_positive_definite"],
            "is_symmetric": easy_verif["is_symmetric"],
            "kkt_relative_residual": easy_verif.get("kkt_relative_frobenius_residual"),
            "solve_time_seconds": easy_solve_info["elapsed_seconds"],
        },
        "hard": {
            "nu": float(nu),
            "groups_source": groups_source,
            "n_groups": hard_verif["n_groups"],
            "n_active_groups": hard_verif["n_active_groups"],
            "base_lambda": float(base_lambda),
            "l1_reg": float(l1_reg),
            "lambda_g": {g: round(float(v), 4) for g, v in lambda_g.items()},
            "objective_value": hard_verif["objective_value"],
            "n_nonzero_edges": hard_verif["n_nonzero_edges"],
            "total_possible_edges": hard_verif["total_possible_edges"],
            "sparsity_percent": hard_verif["sparsity_percent"],
            "theta_min_eigenvalue": hard_verif["theta_min_eigenvalue"],
            "theta_max_eigenvalue": hard_verif["theta_max_eigenvalue"],
            "condition_number": hard_verif["condition_number"],
            "is_positive_definite": hard_verif["is_positive_definite"],
            "is_symmetric": hard_verif["is_symmetric"],
            "outer_iterations_to_converge": int(len(history_hard) - 1),
            "objective_monotonic_nondecreasing": bool(
                all(history_hard[i + 1] >= history_hard[i] - 1e-6 for i in range(len(history_hard) - 1))
            ),
            "solve_time_seconds": hard_solve_seconds,
        },
        "comparison": comparison,
        "total_pipeline_seconds": round(time.time() - t_total, 2),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics_data, f, indent=2)

    print("\n" + "=" * 68)
    print("FULL END-TO-END PIPELINE COMPLETE!")
    print(f"  Dataset Shape:          {n_samples} patients x {p} genes")
    print(f"  Easy Model (lam={lambda_star}):   {easy_verif['n_nonzero_edges']} edges, min_eig={easy_verif['min_eigenvalue']:.4f}, PD={easy_verif['is_positive_definite']}")
    print(f"  Hard Model (nu={nu}):    {hard_verif['n_nonzero_edges']} edges, {hard_verif['n_active_groups']}/{hard_verif['n_groups']} active groups, min_eig={hard_verif['theta_min_eigenvalue']:.4f}, PD={hard_verif['is_positive_definite']}")
    print(f"  Edge Jaccard Overlap:   {comparison['edge_jaccard_overlap']:.4f}")
    print(f"  Outlier Sensitivity:    easy={comparison['outlier_sensitivity_easy']:.4f} vs hard={comparison['outlier_sensitivity_hard']:.4f} ({comparison['robustness_gain_ratio']}x more stable)")
    print(f"  Saved Deliverables:")
    print(f"    - {theta_easy_path}")
    print(f"    - {theta_hard_path}")
    print(f"    - {weights_hard_path}")
    print(f"    - {metrics_path}")
    for fig_key, fig_path in comparison["figures"].items():
        print(f"    - {fig_path} ({fig_key})")
    print("=" * 68 + "\n")

    return metrics_data


def main():
    parser = argparse.ArgumentParser(
        description="Run full Easy + Hard + Comparison Precision Medicine Sparse Network Pipeline."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to raw expression CSV (e.g. data/raw/TCGA-PANCAN-HiSeq-801x20531.csv)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Path to labels CSV (e.g. data/raw/labels.csv)",
    )
    parser.add_argument(
        "--n-genes",
        type=int,
        default=750,
        help="Number of top-variance genes to select (default: 750)",
    )
    parser.add_argument(
        "--lambda-grid",
        type=float,
        nargs="+",
        default=[0.80, 0.85, 0.90],
        help="Candidate lambda grid for GraphicalLassoCV (default: 0.80 0.85 0.90)",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Cross-validation folds for GraphicalLassoCV (default: 5)",
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=4.0,
        help="Degrees of freedom nu for multivariate-t hard model (default: 4.0)",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default="coexpression",
        choices=["coexpression", "msigdb", "msigdb_hallmark"],
        help="Pathway group source (default: coexpression)",
    )
    parser.add_argument(
        "--gmt-path",
        type=str,
        default=None,
        help="Optional path to MSigDB .gmt file if using msigdb groups",
    )
    parser.add_argument(
        "--n-groups",
        type=int,
        default=20,
        help="Number of co-expression gene clusters (default: 20)",
    )
    parser.add_argument(
        "--base-lambda",
        type=float,
        default=0.04,
        help="Base group-lasso penalty multiplier (default: 0.04)",
    )
    parser.add_argument(
        "--l1-reg",
        type=float,
        default=0.76,
        help="Off-diagonal L1 penalty for hard model Sparse Group Lasso (default: 0.76)",
    )
    parser.add_argument(
        "--max-outer-iters",
        type=int,
        default=30,
        help="Maximum outer EM iterations for hard model (default: 30)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/",
        help="Output directory for matrices, metrics, and figures (default: results/)",
    )

    args = parser.parse_args()

    run_pipeline(
        data_path=args.data,
        labels_path=args.labels,
        n_genes=args.n_genes,
        lambda_grid=args.lambda_grid,
        cv=args.cv,
        nu=args.nu,
        groups_source=args.groups,
        gmt_path=args.gmt_path,
        n_groups=args.n_groups,
        base_lambda=args.base_lambda,
        l1_reg=args.l1_reg,
        max_outer_iters=args.max_outer_iters,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
