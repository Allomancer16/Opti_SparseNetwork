"""
src/verify.py - Independent mathematical verification of precision matrix solutions.

Performs Step 5 of the pipeline and satisfies viva requirements:
1. Checks exact numerical symmetry: ||Theta - Theta^T||_max < tol.
2. Proves positive definiteness: confirms min(eig(Theta)) > 0 (Theta > 0 constraint).
3. Evaluates sparsity metrics: active off-diagonal edges, sparsity ratio, degree stats.
4. Independently recomputes objective values from scratch:
   f(Theta) = log det(Theta) - tr(S Theta) - lambda * ||Theta||_1
5. Evaluates First-Order Necessary Condition (FONC) / KKT subgradient stationarity:
   Residual of: Theta^{-1} - S - lambda * sign(Theta) = 0.

Can be run standalone:
    python src/verify.py --theta results/theta_easy.npy --data data/processed/X_std.npy --lambda 0.1
"""

import os
import sys
import json
import argparse
import numpy as np

try:
    from src.utils import (
        compute_covariance,
        is_symmetric,
        is_pd,
        is_positive_definite,
        min_eigenvalue,
        matrix_logdet,
        count_nonzero_edges,
        compute_graph_stats,
    )
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import (
        compute_covariance,
        is_symmetric,
        is_pd,
        is_positive_definite,
        min_eigenvalue,
        matrix_logdet,
        count_nonzero_edges,
        compute_graph_stats,
    )


def compute_easy_objective(
    Theta: np.ndarray,
    S: np.ndarray,
    lam: float,
    off_diagonal_only: bool = False,
) -> float:
    """
    Compute Graphical Lasso objective independently:
        f(Theta) = log det(Theta) - tr(S Theta) - lambda * ||Theta||_1

    Parameters
    ----------
    Theta : np.ndarray (p, p)
        Precision matrix (must be PD).
    S : np.ndarray (p, p)
        Sample covariance matrix.
    lam : float
        Regularization penalty parameter.
    off_diagonal_only : bool, default=False
        If True, penalizes only off-diagonal entries (standard in sklearn).
        If False, penalizes all entries (per slide deck formulation).

    Returns
    -------
    obj_val : float
    """
    logdet = matrix_logdet(Theta)
    # tr(S @ Theta) is efficiently computed as sum(S * Theta) for symmetric S, Theta
    tr_S_Theta = float(np.sum(S * Theta))

    if off_diagonal_only:
        p = Theta.shape[0]
        off_diag_mask = ~np.eye(p, dtype=bool)
        penalty = lam * float(np.sum(np.abs(Theta[off_diag_mask])))
    else:
        penalty = lam * float(np.sum(np.abs(Theta)))

    return float(logdet - tr_S_Theta - penalty)


def check_kkt_stationarity(
    Theta: np.ndarray,
    S: np.ndarray,
    lam: float,
    tol_zero: float = 1e-5,
) -> dict:
    """
    Check the First-Order Necessary Condition (FONC) / KKT subgradient stationarity:
        Theta^{-1} - S - lambda * G = 0
    where G is a subgradient of ||Theta||_1:
        G_ij = sign(Theta_ij) if |Theta_ij| > tol_zero
        G_ij in [-1, 1]       if |Theta_ij| <= tol_zero

    Returns residual norms measuring how closely Theta satisfies stationarity.
    """
    p = Theta.shape[0]
    W = np.linalg.inv(Theta)  # estimated covariance matrix Sigma = Theta^{-1}
    diff = W - S

    # For off-diagonal nonzeros, subgradient is sign(Theta)
    # For zeros, projected subgradient is clip(diff / lam, -1, 1)
    subgrad = np.zeros_like(Theta)
    nonzero_mask = np.abs(Theta) > tol_zero
    zero_mask = ~nonzero_mask

    subgrad[nonzero_mask] = np.sign(Theta[nonzero_mask])
    if lam > 0:
        subgrad[zero_mask] = np.clip(diff[zero_mask] / lam, -1.0, 1.0)

    # Note: If diagonals are unpenalized (sklearn default), subgradient on diag is 0
    subgrad_unpen_diag = subgrad.copy()
    np.fill_diagonal(subgrad_unpen_diag, 0.0)

    # Residuals
    res_all = diff - lam * subgrad
    res_offdiag = diff - lam * subgrad_unpen_diag
    np.fill_diagonal(res_offdiag, diff.diagonal())  # W_ii - S_ii

    rel_error = float(np.linalg.norm(res_offdiag, 'fro') / max(np.linalg.norm(S, 'fro'), 1e-12))

    return {
        "kkt_relative_frobenius_residual": rel_error,
        "max_absolute_kkt_violation": float(np.max(np.abs(res_offdiag))),
        "stationarity_verified": bool(rel_error < 0.05),
    }


def verify_solution(
    Theta: np.ndarray,
    S: np.ndarray = None,
    X: np.ndarray = None,
    lam: float = None,
    kind: str = "easy",
    tol_pd: float = 1e-8,
    tol_sym: float = 1e-8,
    tol_zero: float = 1e-5,
    verbose: bool = True,
) -> dict:
    """
    Comprehensive verification suite for a recovered precision matrix Theta.

    Checks:
    1. Symmetry: ||Theta - Theta^T||_max < tol_sym
    2. Positive Definiteness: min(eig(Theta)) > tol_pd
    3. Network sparsity & topology
    4. Exact objective value recomputation (if S or X and lam provided)
    5. KKT stationarity / optimality residual

    Returns
    -------
    results : dict
        Full verification metrics.
    """
    if not isinstance(Theta, np.ndarray):
        Theta = np.asarray(Theta, dtype=np.float64)

    p = Theta.shape[0]
    if Theta.ndim != 2 or p != Theta.shape[1]:
        raise ValueError(f"Theta must be square 2D matrix, got shape {Theta.shape}")

    # 1. Symmetry check
    max_sym_err = float(np.max(np.abs(Theta - Theta.T)))
    symmetric = bool(max_sym_err < tol_sym)

    # 2. Positive-definiteness check
    Theta_sym = 0.5 * (Theta + Theta.T)
    eigenvalues = np.linalg.eigvalsh(Theta_sym)
    min_eig = float(np.min(eigenvalues))
    max_eig = float(np.max(eigenvalues))
    condition_number = float(max_eig / max(min_eig, 1e-15))
    strictly_pd = bool(min_eig > tol_pd)

    # 3. Sparsity & Topology
    graph_stats = compute_graph_stats(Theta_sym, tol=tol_zero)

    # 4. Objective & KKT Checks (if S or X provided)
    if S is None and X is not None:
        S = compute_covariance(X, assume_centered=True)

    obj_metrics = {}
    kkt_metrics = {}
    if S is not None and strictly_pd:
        logdet_val = matrix_logdet(Theta_sym)
        tr_S_Theta_val = float(np.sum(S * Theta_sym))
        l1_norm_all = float(np.sum(np.abs(Theta_sym)))
        l1_norm_offdiag = float(np.sum(np.abs(Theta_sym)) - np.trace(np.abs(Theta_sym)))

        obj_metrics = {
            "logdet_Theta": logdet_val,
            "tr_S_Theta": tr_S_Theta_val,
            "l1_norm_all": l1_norm_all,
            "l1_norm_offdiag": l1_norm_offdiag,
        }

        if lam is not None:
            obj_all = logdet_val - tr_S_Theta_val - lam * l1_norm_all
            obj_offdiag = logdet_val - tr_S_Theta_val - lam * l1_norm_offdiag
            obj_metrics["objective_value_full_l1"] = float(obj_all)
            obj_metrics["objective_value_offdiag_l1"] = float(obj_offdiag)

            kkt_metrics = check_kkt_stationarity(Theta_sym, S, lam, tol_zero=tol_zero)

    verification = {
        "model": kind,
        "n_genes": int(p),
        "is_symmetric": symmetric,
        "max_symmetry_error": max_sym_err,
        "is_positive_definite": strictly_pd,
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "condition_number": condition_number,
        "n_nonzero_edges": graph_stats["n_nonzero_edges"],
        "total_possible_edges": graph_stats["total_possible_edges"],
        "sparsity_percent": round(graph_stats["sparsity_ratio"] * 100.0, 3),
        "mean_node_degree": round(graph_stats["mean_degree"], 2),
        "min_node_degree": graph_stats["min_degree"],
        "max_node_degree": graph_stats["max_degree"],
        "isolated_nodes": graph_stats["isolated_nodes"],
    }
    verification.update(obj_metrics)
    verification.update(kkt_metrics)

    if verbose:
        print("\n" + "=" * 60)
        print(f"VERIFICATION REPORT: {kind.upper()} MODEL (p = {p})")
        print("=" * 60)
        print(f"  Symmetry:           {'PASSED' if symmetric else 'FAILED'} (max diff = {max_sym_err:.2e})")
        print(f"  Positive Definite:  {'PASSED (Theta > 0)' if strictly_pd else 'FAILED (Theta NOT PD)'}")
        print(f"    Min Eigenvalue:   {min_eig:.6e}")
        print(f"    Max Eigenvalue:   {max_eig:.6e}")
        print(f"    Condition Number: {condition_number:.2e}")
        print(f"  Sparsity Analysis:")
        print(f"    Active Edges:     {graph_stats['n_nonzero_edges']} / {graph_stats['total_possible_edges']}")
        print(f"    Graph Sparsity:   {verification['sparsity_percent']:.2f}% zero edges")
        print(f"    Mean Node Degree: {graph_stats['mean_degree']:.2f} (range [{graph_stats['min_degree']}, {graph_stats['max_degree']}])")
        print(f"    Isolated Genes:   {graph_stats['isolated_nodes']}")

        if "objective_value_full_l1" in verification:
            print(f"  Objective Values (lambda = {lam}):")
            print(f"    log det(Theta):   {obj_metrics['logdet_Theta']:.4f}")
            print(f"    tr(S Theta):      {obj_metrics['tr_S_Theta']:.4f}")
            print(f"    Obj (Full L1):    {verification['objective_value_full_l1']:.4f}")
            print(f"    Obj (OffDiag L1): {verification['objective_value_offdiag_l1']:.4f}")

        if "kkt_relative_frobenius_residual" in verification:
            print(f"  FONC / KKT Optimality Check:")
            print(f"    Stationarity:     {'CONFIRMED' if kkt_metrics['stationarity_verified'] else 'APPROXIMATE'}")
            print(f"    Rel KKT Residual: {kkt_metrics['kkt_relative_frobenius_residual']:.4e}")
            print(f"    Max KKT Violation:{kkt_metrics['max_absolute_kkt_violation']:.4e}")
        print("=" * 60 + "\n")

    return verification


def verify_easy(
    Theta: np.ndarray,
    S: np.ndarray,
    lam: float,
    atol: float = 1e-4,
) -> dict:
    """
    Independent verification for the easy Graphical Lasso solution
    (per Complete_Implementation_Guide.md Section 3.7).
    """
    assert is_positive_definite(Theta, tol=1e-10), "Easy Theta failed positive-definiteness check!"
    obj = compute_easy_objective(Theta, S, lam, off_diagonal_only=False)
    obj_offdiag = compute_easy_objective(Theta, S, lam, off_diagonal_only=True)
    kkt = check_kkt_stationarity(Theta, S, lam, tol_zero=1e-5)
    return {
        "lambda": float(lam),
        "objective_value": float(obj),
        "objective_value_offdiag": float(obj_offdiag),
        "n_nonzero_edges": count_nonzero_edges(Theta, tol=atol),
        "theta_min_eigenvalue": float(min_eigenvalue(Theta)),
        "is_symmetric": is_symmetric(Theta),
        "is_positive_definite": True,
        "kkt_relative_residual": kkt["kkt_relative_frobenius_residual"],
        "stationarity_verified": kkt["stationarity_verified"],
    }


def verify_hard(
    Theta: np.ndarray,
    X: np.ndarray,
    nu: float,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    l1_reg: float = 0.76,
    atol: float = 1e-4,
    verbose: bool = True,
) -> dict:
    """
    Independent verification for the hard Robust Structured Recovery solution
    (per Complete_Implementation_Guide.md Section 3.7).
    """
    try:
        from src.hard_model import _hard_objective
    except ModuleNotFoundError:
        from hard_model import _hard_objective

    assert is_positive_definite(Theta, tol=1e-10), "Hard Theta failed positive-definiteness check!"
    Theta_sym = 0.5 * (Theta + Theta.T)
    obj = _hard_objective(Theta_sym, X, nu, groups, lambda_g, l1_reg=l1_reg)

    n_active_groups = 0
    for idx in groups.values():
        if len(idx) <= 1:
            continue
        sub = Theta_sym[np.ix_(idx, idx)].copy()
        np.fill_diagonal(sub, 0.0)
        if np.any(np.abs(sub) > atol):
            n_active_groups += 1

    eigs = np.linalg.eigvalsh(Theta_sym)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    graph_stats = compute_graph_stats(Theta_sym, tol=atol)

    metrics = {
        "nu": float(nu),
        "l1_reg": float(l1_reg),
        "n_groups": int(len(groups)),
        "n_active_groups": int(n_active_groups),
        "objective_value": float(obj),
        "n_nonzero_edges": int(graph_stats["n_nonzero_edges"]),
        "total_possible_edges": int(graph_stats["total_possible_edges"]),
        "sparsity_percent": round(graph_stats["sparsity_ratio"] * 100.0, 3),
        "theta_min_eigenvalue": min_eig,
        "theta_max_eigenvalue": max_eig,
        "condition_number": float(max_eig / max(min_eig, 1e-15)),
        "is_symmetric": is_symmetric(Theta),
        "is_positive_definite": True,
    }

    if verbose:
        print("\n" + "=" * 60)
        print(f"VERIFICATION REPORT: HARD MODEL (p = {Theta.shape[0]})")
        print("=" * 60)
        print(f"  Symmetry:           {'PASSED' if metrics['is_symmetric'] else 'FAILED'}")
        print(f"  Positive Definite:  PASSED (Theta > 0, min eig = {min_eig:.6e})")
        print(f"  Active Edges:       {metrics['n_nonzero_edges']} / {metrics['total_possible_edges']} ({metrics['sparsity_percent']:.2f}% sparse)")
        print(f"  Active Pathways:    {n_active_groups} / {len(groups)}")
        print(f"  Objective (t-lik):  {obj:.4f}")
        print("=" * 60 + "\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Verify mathematical correctness of a precision matrix solution."
    )
    parser.add_argument(
        "--theta",
        type=str,
        default="results/theta_easy.npy",
        help="Path to Theta .npy file (default: results/theta_easy.npy)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/X_std.npy",
        help="Path to standardized data X_std.npy (optional for covariance & objective check)",
    )
    parser.add_argument(
        "--lambda-val",
        "--lambda",
        dest="lambda_val",
        type=float,
        default=None,
        help="Penalty parameter lambda for objective value recomputation",
    )
    parser.add_argument(
        "--kind",
        type=str,
        default="easy",
        choices=["easy", "hard"],
        help="Model type to verify: 'easy' or 'hard' (default: easy)",
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=4.0,
        help="Degrees of freedom nu for hard model (default: 4.0)",
    )
    parser.add_argument(
        "--n-groups",
        type=int,
        default=20,
        help="Number of co-expression clusters for hard model (default: 20)",
    )
    parser.add_argument(
        "--base-lambda",
        type=float,
        default=0.04,
        help="Base group-lasso penalty multiplier for hard model (default: 0.04)",
    )
    parser.add_argument(
        "--l1-reg",
        type=float,
        default=0.76,
        help="Off-diagonal L1 penalty for hard model (default: 0.76)",
    )
    parser.add_argument(
        "--genes",
        type=str,
        default="data/processed/selected_genes.npy",
        help="Path to selected_genes.npy (default: data/processed/selected_genes.npy)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Path to save verification metrics JSON (e.g. results/metrics.json)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.theta):
        print(f"Error: Theta file not found at: {args.theta}")
        sys.exit(1)

    Theta = np.load(args.theta)
    X = np.load(args.data) if args.data and os.path.exists(args.data) else None

    if args.kind == "hard":
        if X is None:
            print(f"Error: Standardized data (--data) is required to verify the hard model.")
            sys.exit(1)
        try:
            from src.pathway_groups import build_pathway_groups, per_group_lambda
        except ModuleNotFoundError:
            from pathway_groups import build_pathway_groups, per_group_lambda

        gene_names = (
            np.load(args.genes, allow_pickle=True)
            if args.genes and os.path.exists(args.genes)
            else np.array([f"gene_{i}" for i in range(X.shape[1])])
        )
        groups = build_pathway_groups(gene_names=gene_names, X_std=X, n_groups=args.n_groups)
        lambda_g = per_group_lambda(groups, base_lambda=args.base_lambda)
        results = verify_hard(
            Theta=Theta,
            X=X,
            nu=args.nu,
            groups=groups,
            lambda_g=lambda_g,
            l1_reg=args.l1_reg,
            verbose=True,
        )
    else:
        results = verify_solution(
            Theta=Theta,
            X=X,
            lam=args.lambda_val,
            kind="easy",
            verbose=True,
        )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        # Convert any numpy types to native Python for json serialization
        serializable = {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in results.items()
        }
        with open(args.out, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"Saved verification metrics to: {args.out}")


if __name__ == "__main__":
    main()
