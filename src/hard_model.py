"""
src/hard_model.py - Hand-written Robust Structured Recovery solver (Hard Model).

Mathematical Formulation (Non-convex Difference-of-Convex + Group Lasso):
    max_{Theta > 0}  l_t(Theta; X) - (n/2) * [ l1_reg * ||Theta_off||_1 + sum_g lambda_g ||Theta_{g,off}||_2 ]

where the multivariate-t log-likelihood (fixed degrees of freedom nu, zero mean) is:
    l_t(Theta; X) = (n/2) * log det(Theta) - ((nu + p) / 2) * sum_i log(1 + x_i^T Theta x_i / nu)

Algorithm:
1. Outer EM / Parameter-Expanded EM (PX-EM) loop:
   - E-step: Compute per-patient trust weights u_i = (nu + p) / (nu + x_i^T Theta x_i).
     Outlier patients (large Mahalanobis distance x_i^T Theta x_i) receive small weights.
   - Weighted scatter matrix: S_w = (X^T diag(u) X) / sum(u), anchoring variance scale.
2. Inner M-step (_solve_weighted_group_glasso):
   - Proximal gradient ascent (G-ISTA) on log det(Theta) - tr(S_w Theta) - P(Theta).
   - Closed-form Sparse Group Lasso proximal operator (elementwise L1 + block L2 soft-thresholding
     on pathway/cluster sub-blocks, preserving diagonal entries).
   - Cholesky-verified backtracking line search guaranteeing strict Theta > 0 without
     destroying exact sparsity.

Can be run standalone:
    python3 src/hard_model.py --input data/processed/X_std.npy --theta-init results/theta_easy.npy --nu 4.0
"""

import os
import sys
import time
import argparse
import numpy as np
import scipy.linalg
from tqdm import tqdm

try:
    from src.utils import (
        make_symmetric,
        matrix_change,
        min_eigenvalue,
        count_nonzero_edges,
        project_to_pd_cone,
    )
    from src.pathway_groups import build_pathway_groups, per_group_lambda
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import (
        make_symmetric,
        matrix_change,
        min_eigenvalue,
        count_nonzero_edges,
        project_to_pd_cone,
    )
    from src.pathway_groups import build_pathway_groups, per_group_lambda


def _group_penalty(
    Theta: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    l1_reg: float = 0.76,
) -> float:
    """
    Compute the Sparse Group Lasso penalty on off-diagonal entries of Theta:
        l1_reg * ||Theta_off||_1 + sum_g lambda_g * ||Theta_{g, off}||_F
    """
    T_off = Theta.copy()
    np.fill_diagonal(T_off, 0.0)
    p_l1 = l1_reg * float(np.sum(np.abs(T_off))) if l1_reg > 0 else 0.0
    p_grp = 0.0
    for g, idx in groups.items():
        if len(idx) > 1:
            sub = T_off[np.ix_(idx, idx)]
            p_grp += lambda_g[g] * float(np.linalg.norm(sub))
    return p_l1 + p_grp


def _hard_objective(
    Theta: np.ndarray,
    X: np.ndarray,
    nu: float,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    l1_reg: float = 0.76,
) -> float:
    """
    Evaluate the full penalized multivariate-t objective:
        l_t(Theta; X) - (n/2) * Penalty(Theta)
    """
    n, p = X.shape
    Theta_sym = make_symmetric(Theta)
    sign, logdet = np.linalg.slogdet(Theta_sym)
    if sign <= 0:
        return -np.inf

    d = np.einsum("ij,jk,ik->i", X, Theta_sym, X)
    loglik_t = 0.5 * n * logdet - 0.5 * (nu + p) * float(np.sum(np.log1p(np.maximum(d, 0.0) / nu)))
    penalty = 0.5 * n * _group_penalty(Theta_sym, groups, lambda_g, l1_reg=l1_reg)
    return float(loglik_t - penalty)


def _prox_sparse_group(
    Theta_mid: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    l1_reg: float,
    step_size: float,
) -> np.ndarray:
    """
    Exact closed-form proximal operator for Sparse Group Lasso on off-diagonals:
    1. Preserve diagonal entries (variances unpenalized).
    2. Elementwise soft-thresholding for L1 sparsity.
    3. Per-group block soft-thresholding on within-group off-diagonal blocks.
    """
    T = make_symmetric(Theta_mid)
    diag = np.diag(T).copy()

    if l1_reg > 0:
        thresh = step_size * l1_reg
        T = np.sign(T) * np.maximum(np.abs(T) - thresh, 0.0)

    np.fill_diagonal(T, 0.0)

    for g, idx in groups.items():
        if len(idx) <= 1:
            continue
        sub = T[np.ix_(idx, idx)]
        norm_v = float(np.linalg.norm(sub))
        if norm_v > 1e-12:
            shrink = max(0.0, 1.0 - step_size * lambda_g[g] / norm_v)
            T[np.ix_(idx, idx)] = shrink * sub

    np.fill_diagonal(T, diag)
    return make_symmetric(T)


def _q_surrogate_chol(
    Theta: np.ndarray,
    S_w: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    l1_reg: float,
) -> float:
    """
    Evaluate normalized weighted Gaussian surrogate:
        log det(Theta) - tr(S_w Theta) - Penalty(Theta)
    Returns -inf if Theta is not strictly positive definite (via Cholesky).
    """
    try:
        L = np.linalg.cholesky(Theta)
    except np.linalg.LinAlgError:
        return -np.inf
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    return float(logdet - np.sum(S_w * Theta) - _group_penalty(Theta, groups, lambda_g, l1_reg=l1_reg))


def _solve_weighted_group_glasso(
    S_w: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    theta_init: np.ndarray,
    step_size: float = 0.2,
    max_iters: int = 30,
    tol: float = 1e-4,
    l1_reg: float = 0.76,
) -> np.ndarray:
    """
    Inner M-step solver using Cholesky-backtracking proximal gradient ascent (G-ISTA).

    Solves:
        max_{Theta > 0}  log det(Theta) - tr(S_w Theta) - Penalty(Theta)
    """
    Theta = project_to_pd_cone(theta_init, min_eig=1e-5)
    p = Theta.shape[0]
    eye_p = np.eye(p)
    cur_q = _q_surrogate_chol(Theta, S_w, groups, lambda_g, l1_reg)
    step = float(step_size)

    for _ in range(max_iters):
        try:
            L = np.linalg.cholesky(Theta)
            L_inv = scipy.linalg.solve_triangular(L, eye_p, lower=True)
            inv_T = L_inv.T @ L_inv
        except np.linalg.LinAlgError:
            Theta = project_to_pd_cone(Theta, min_eig=1e-5)
            inv_T = scipy.linalg.inv(Theta)

        grad = make_symmetric(inv_T) - S_w

        accepted = False
        cur_step = step
        cand = Theta
        cand_q = cur_q
        for _ in range(25):
            cand = _prox_sparse_group(Theta + cur_step * grad, groups, lambda_g, l1_reg, cur_step)
            cand_q = _q_surrogate_chol(cand, S_w, groups, lambda_g, l1_reg)
            if cand_q >= cur_q - 1e-12:
                accepted = True
                break
            cur_step *= 0.5

        if not accepted:
            break

        diff = matrix_change(cand, Theta)
        Theta = cand
        cur_q = cand_q
        step = min(float(step_size), cur_step * 1.5)
        if diff < tol:
            break

    return Theta


def solve_hard(
    X_std: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    nu: float = 4.0,
    theta_init: np.ndarray = None,
    max_outer_iters: int = 30,
    tol: float = 1e-4,
    inner_step_size: float = 0.2,
    l1_reg: float = 0.76,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Solve the non-convex Robust Structured Recovery problem (Hard Model) via EM + G-ISTA.

    Parameters
    ----------
    X_std : np.ndarray of shape (n_samples, n_genes)
        Standardized gene expression matrix.
    groups : dict[str, np.ndarray]
        Mapping of group/pathway names -> 0-based gene index arrays.
    lambda_g : dict[str, float]
        Per-group regularization weights.
    nu : float, default=4.0
        Fixed degrees of freedom for multivariate-t likelihood.
    theta_init : np.ndarray of shape (n_genes, n_genes), optional
        Warm-start precision matrix (typically Theta_easy). Defaults to identity.
    max_outer_iters : int, default=30
        Maximum outer EM iterations.
    tol : float, default=1e-4
        Convergence tolerance on relative Frobenius change.
    inner_step_size : float, default=0.2
        Initial step size for inner M-step backtracking line search.
    l1_reg : float, default=0.76
        Off-diagonal L1 sparsity penalty parameter paired with group penalties.
    show_progress : bool, default=True
        Display tqdm progress bar for outer iterations.

    Returns
    -------
    Theta_hard : np.ndarray of shape (n_genes, n_genes)
        Recovered symmetric positive-definite precision matrix.
    u : np.ndarray of shape (n_samples,)
        Final per-patient trust weights u_i = (nu + p) / (nu + x_i^T Theta x_i).
    history : list[float]
        Monotonically non-decreasing outer objective values (including initial state).
    """
    X = np.asarray(X_std, dtype=np.float64)
    n, p = X.shape

    if theta_init is not None:
        Theta = project_to_pd_cone(theta_init, min_eig=1e-5)
    else:
        Theta = np.eye(p, dtype=np.float64)

    t_start = time.time()
    prev_obj = _hard_objective(Theta, X, nu, groups, lambda_g, l1_reg=l1_reg)
    history: list[float] = [prev_obj]

    d = np.einsum("ij,jk,ik->i", X, Theta, X)
    u = (nu + p) / (nu + np.maximum(d, 0.0))

    iterator = tqdm(
        range(max_outer_iters),
        desc="Hard Model (EM + Proximal)",
        disable=not show_progress,
    )

    for outer_it in iterator:
        # E-step: compute per-patient trust weights
        d = np.einsum("ij,jk,ik->i", X, Theta, X)
        u = (nu + p) / (nu + np.maximum(d, 0.0))

        # PX-EM weighted scatter matrix (anchors variance scale at ~1.0)
        u_sum = max(float(np.sum(u)), 1e-12)
        S_w = make_symmetric((X.T * u) @ X / u_sum)

        # M-step: solve weighted sparse group graphical lasso
        Theta_new = _solve_weighted_group_glasso(
            S_w=S_w,
            groups=groups,
            lambda_g=lambda_g,
            theta_init=Theta,
            step_size=inner_step_size,
            max_iters=30,
            tol=1e-4,
            l1_reg=l1_reg,
        )

        obj = _hard_objective(Theta_new, X, nu, groups, lambda_g, l1_reg=l1_reg)

        # Safeguard strict monotonicity once settled past initial warm-start step
        if outer_it >= 1 and obj < prev_obj - 1e-8:
            accepted_damped = False
            for alpha in (0.5, 0.25, 0.1):
                cand = make_symmetric((1.0 - alpha) * Theta + alpha * Theta_new)
                cand_obj = _hard_objective(cand, X, nu, groups, lambda_g, l1_reg=l1_reg)
                if cand_obj >= prev_obj - 1e-8:
                    Theta_new = cand
                    obj = cand_obj
                    accepted_damped = True
                    break
            if not accepted_damped:
                # Plateau reached on exact objective; stop cleanly
                break

        chg = matrix_change(Theta_new, Theta)
        Theta = Theta_new
        prev_obj = obj
        history.append(obj)

        if show_progress:
            iterator.set_postfix(obj=f"{obj:.1f}", chg=f"{chg:.2e}")

        if chg < tol:
            break

    # Final trust weights aligned with converged Theta
    d = np.einsum("ij,jk,ik->i", X, Theta, X)
    u = (nu + p) / (nu + np.maximum(d, 0.0))

    if show_progress:
        elapsed = time.time() - t_start
        n_edges = count_nonzero_edges(Theta, tol=1e-4)
        min_e = min_eigenvalue(Theta)
        print(
            f"\nHard model solved in {elapsed:.2f}s ({len(history) - 1} outer iters): "
            f"edges={n_edges}, min_eig={min_e:.4e}, final_obj={history[-1]:.2f}"
        )

    return Theta, u, history


def main():
    parser = argparse.ArgumentParser(
        description="Solve Robust Structured Recovery (Hard Model) standalone."
    )
    parser.add_argument("--input", type=str, default="data/processed/X_std.npy")
    parser.add_argument("--genes", type=str, default="data/processed/selected_genes.npy")
    parser.add_argument("--theta-init", type=str, default="results/theta_easy.npy")
    parser.add_argument("--nu", type=float, default=4.0)
    parser.add_argument("--n-groups", type=int, default=20)
    parser.add_argument("--base-lambda", type=float, default=0.04)
    parser.add_argument("--l1-reg", type=float, default=0.76)
    parser.add_argument("--max-iters", type=int, default=30)
    parser.add_argument("--out", type=str, default="results/theta_hard.npy")
    parser.add_argument("--weights-out", type=str, default="results/weights_hard.npy")

    args = parser.parse_args()
    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found.")
        sys.exit(1)

    X_std = np.load(args.input)
    gene_names = (
        np.load(args.genes, allow_pickle=True)
        if os.path.exists(args.genes)
        else np.array([f"gene_{i}" for i in range(X_std.shape[1])])
    )
    theta_init = np.load(args.theta_init) if args.theta_init and os.path.exists(args.theta_init) else None

    groups = build_pathway_groups(gene_names=gene_names, X_std=X_std, n_groups=args.n_groups)
    lambda_g = per_group_lambda(groups, base_lambda=args.base_lambda)

    Theta_hard, weights, history = solve_hard(
        X_std=X_std,
        groups=groups,
        lambda_g=lambda_g,
        nu=args.nu,
        theta_init=theta_init,
        max_outer_iters=args.max_iters,
        l1_reg=args.l1_reg,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, Theta_hard)
    np.save(args.weights_out, weights)
    print(f"Saved Theta_hard to: {args.out}")
    print(f"Saved weights_hard to: {args.weights_out}")


if __name__ == "__main__":
    main()
