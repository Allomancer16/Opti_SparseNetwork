"""
src/easy_model.py - Solve the convex Graphical Lasso precision matrix estimation problem.

Mathematical Formulation (Convex SDP / Block Coordinate Descent):
    max_{Theta > 0}  log det(Theta) - tr(S Theta) - lambda * ||Theta||_1

Implements Step 3 of the pipeline:
1. Takes preprocessed, standardized gene expression matrix X_std.
2. Solves the Graphical Lasso using sklearn.covariance.GraphicalLassoCV (or GraphicalLasso).
3. Selects optimal lambda via cross-validation over the user-specified grid.
4. Extracts and symmetrizes Theta_easy, returning (Theta, lambda_star, info).
5. Provides NetworkX graph visualization of the recovered gene network.

Can be run standalone:
    python src/easy_model.py --input data/processed/X_std.npy --lambda-grid 0.75 0.80 0.85 0.90 --cv 5
"""

import os
import sys
import time
import json
import argparse
import numpy as np

# This is the ONLY file in the project permitted to import from sklearn.covariance
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV

try:
    from src.utils import (
        compute_covariance,
        is_pd,
        min_eigenvalue,
        make_symmetric,
        count_nonzero_edges,
    )
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import (
        compute_covariance,
        is_pd,
        min_eigenvalue,
        make_symmetric,
        count_nonzero_edges,
    )


def solve_easy(
    X_std: np.ndarray,
    lambda_grid: list[float] | None = None,
    cv: int = 5,
    max_iter: int = 100,
    tol: float = 1e-4,
    assume_centered: bool = True,
    verbose: bool = False,
    alphas: int | list[float] | None = None,
) -> tuple[np.ndarray, float, dict]:
    """
    Solve the convex Graphical Lasso problem using block coordinate descent.

    Parameters
    ----------
    X_std : np.ndarray of shape (n_samples, n_genes)
        Standardized expression matrix (mean 0, std 1).
    lambda_grid : list[float] | None, default=None
        Grid of lambda regularization parameters to evaluate via CV.
        If None, defaults to [0.75, 0.80, 0.85, 0.90].
        If a single value is provided, fits GraphicalLasso directly.
    cv : int, default=5
        Number of cross-validation folds.
    max_iter : int, default=100
        Maximum iterations for coordinate descent.
    tol : float, default=1e-4
        Convergence tolerance for coordinate descent.
    assume_centered : bool, default=True
        Whether data is already centered.
    verbose : bool, default=False
        Verbosity flag for solver progress.

    Returns
    -------
    Theta_easy : np.ndarray of shape (n_genes, n_genes)
        Estimated sparse precision matrix (symmetric, positive definite).
    lambda_star : float
        Optimal regularization parameter selected by cross-validation.
    info : dict
        Solver metadata including runtime, iterations, and CV results.
    """
    if not isinstance(X_std, np.ndarray):
        X_std = np.asarray(X_std, dtype=np.float64)

    n_samples, p = X_std.shape
    print(f"\n--- Solving Easy Model (Graphical Lasso) ---")
    print(f"Data dimensions: N = {n_samples} samples, p = {p} genes")

    # Support either lambda_grid or alphas (int or list)
    if alphas is not None and lambda_grid is None:
        if isinstance(alphas, int):
            lambda_grid_or_int = alphas
        else:
            lambda_grid_or_int = list(alphas)
    elif lambda_grid is None or len(lambda_grid) == 0:
        lambda_grid_or_int = [0.80, 0.85, 0.90]
    else:
        lambda_grid_or_int = list(lambda_grid)

    t_start = time.time()

    if isinstance(lambda_grid_or_int, list) and len(lambda_grid_or_int) == 1:
        # Single lambda: fit GraphicalLasso directly
        alpha_val = float(lambda_grid_or_int[0])
        print(f"Single lambda specified: {alpha_val}. Fitting GraphicalLasso directly...")
        model = GraphicalLasso(
            alpha=alpha_val,
            max_iter=max_iter,
            tol=tol,
            assume_centered=assume_centered,
            verbose=verbose,
        )
        model.fit(X_std)
        lambda_star = alpha_val
        cv_scores = None
        n_iter = int(model.n_iter_)
    else:
        # Multiple lambdas or integer n_alphas: cross-validate with GraphicalLassoCV
        print(f"Evaluating lambda grid {lambda_grid_or_int} with {cv}-fold cross-validation...")
        model = GraphicalLassoCV(
            alphas=lambda_grid_or_int,
            cv=cv,
            max_iter=max_iter,
            tol=tol,
            assume_centered=assume_centered,
            verbose=verbose,
            n_jobs=1,
        )
        model.fit(X_std)
        lambda_star = float(model.alpha_)
        cv_scores = {
            float(a): [float(s) for s in scores]
            for a, scores in zip(model.cv_results_["alphas"], model.cv_results_["split_scores"])
        } if hasattr(model, "cv_results_") and "split_scores" in model.cv_results_ else None
        n_iter = int(getattr(model, "n_iter_", 0))

    elapsed = time.time() - t_start
    print(f"Solve complete in {elapsed:.2f} seconds.")
    print(f"Selected optimal lambda: {lambda_star}")

    # Extract and guarantee strict symmetry
    Theta_raw = model.precision_
    Theta_easy = make_symmetric(Theta_raw)
    cov_est = make_symmetric(model.covariance_)

    # Sanity checks
    min_eig = min_eigenvalue(Theta_easy)
    n_nonzero = count_nonzero_edges(Theta_easy, tol=1e-5)
    total_edges = p * (p - 1) // 2

    print(f"Theta_easy properties:")
    print(f"  Shape: {Theta_easy.shape}")
    print(f"  Min Eigenvalue: {min_eig:.6e} ({'Positive Definite' if min_eig > 0 else 'WARNING: Non-PD'})")
    print(f"  Nonzero Off-Diagonal Edges: {n_nonzero} / {total_edges} ({100.0 * n_nonzero / total_edges:.2f}%)")

    evaluated_grid = (
        [float(a) for a in lambda_grid_or_int]
        if isinstance(lambda_grid_or_int, list)
        else [float(a) for a in model.cv_results_["alphas"]]
    )
    info = {
        "lambda_star": lambda_star,
        "lambda_grid_evaluated": evaluated_grid,
        "elapsed_seconds": round(elapsed, 4),
        "n_iterations": n_iter,
        "min_eigenvalue": float(min_eig),
        "is_positive_definite": bool(min_eig > 0),
        "n_nonzero_edges": int(n_nonzero),
        "total_possible_edges": int(total_edges),
        "sparsity_percent": round(100.0 * (1.0 - n_nonzero / total_edges), 2),
        "covariance_estimate": cov_est,
        "cv_scores": cv_scores,
    }

    return Theta_easy, lambda_star, info


def plot_network_graph(
    Theta: np.ndarray,
    gene_names: np.ndarray = None,
    out_path: str = "results/figures/network_easy.png",
    max_edges_to_plot: int = 250,
    title: str = "Recovered Precision Gene Network (Graphical Lasso)",
) -> str:
    """
    Generate and save a visual network graph of recovered precision connections.

    Parameters
    ----------
    Theta : np.ndarray (p, p)
        Estimated precision matrix.
    gene_names : np.ndarray (p,), optional
        Gene symbol labels for nodes.
    out_path : str
        File path to save the generated figure.
    max_edges_to_plot : int, default=250
        Maximum strongest edges to plot to keep layout clear and legible.
    title : str
    """
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import networkx as nx

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    p = Theta.shape[0]

    # Create NetworkX graph
    G = nx.Graph()
    if gene_names is None or len(gene_names) != p:
        gene_names = np.array([f"g_{i}" for i in range(p)])

    # Add all candidate edges with weights
    upper_idx = np.triu_indices(p, k=1)
    edge_weights = []
    for i, j in zip(upper_idx[0], upper_idx[1]):
        val = abs(Theta[i, j])
        if val > 1e-5:
            edge_weights.append((val, i, j, Theta[i, j]))

    # Sort descending by magnitude
    edge_weights.sort(key=lambda x: x[0], reverse=True)
    edges_to_include = edge_weights[:max_edges_to_plot]

    active_nodes = set()
    for _, i, j, sign_val in edges_to_include:
        G.add_edge(gene_names[i], gene_names[j], weight=sign_val)
        active_nodes.add(gene_names[i])
        active_nodes.add(gene_names[j])

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)

    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, seed=42, k=0.35)
        # Separate positive and negative partial correlations
        pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] > 0]
        neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] < 0]

        # Draw nodes
        node_degrees = dict(G.degree())
        node_sizes = [50 + 25 * node_degrees[n] for n in G.nodes()]
        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_size=node_sizes, node_color="#4C78A8", alpha=0.85
        )

        # Draw positive edges (blue) and negative edges (red)
        if pos_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=pos_edges, ax=ax, edge_color="#2b5c8f", alpha=0.5, width=1.0
            )
        if neg_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=neg_edges, ax=ax, edge_color="#e45756", alpha=0.5, width=1.0, style="dashed"
            )

        # Draw labels for top hub genes
        sorted_hubs = sorted(node_degrees.items(), key=lambda x: x[1], reverse=True)[:15]
        hub_labels = {n: n for n, _ in sorted_hubs}
        nx.draw_networkx_labels(G, pos, labels=hub_labels, font_size=8, font_family="sans-serif", ax=ax)

    ax.set_title(
        f"{title}\n({len(active_nodes)} active genes, {len(edges_to_include)} strongest partial correlation edges)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Network figure saved to: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Solve Graphical Lasso (easy convex precision matrix recovery)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/X_std.npy",
        help="Path to preprocessed X_std.npy (default: data/processed/X_std.npy)",
    )
    parser.add_argument(
        "--lambda-grid",
        type=float,
        nargs="+",
        default=[0.75, 0.80, 0.85, 0.90],
        help="Regularization parameter grid (default: 0.75 0.80 0.85 0.90)",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Maximum coordinate descent iterations (default: 100)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/theta_easy.npy",
        help="Output path for Theta_easy matrix (default: results/theta_easy.npy)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Generate network visualization figure (default: True)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input data not found at: {args.input}")
        print("Please run `python src/load_data.py` first to generate preprocessed data.")
        sys.exit(1)

    X_std = np.load(args.input)
    Theta_easy, lambda_star, info = solve_easy(
        X_std=X_std,
        lambda_grid=args.lambda_grid,
        cv=args.cv,
        max_iter=args.max_iter,
    )

    # Save Theta_easy
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, Theta_easy)
    print(f"\nSaved recovered Theta_easy matrix to: {args.out}")

    # Generate network plot if gene annotations exist
    genes_path = os.path.join(os.path.dirname(args.input), "selected_genes.npy")
    gene_names = None
    if os.path.exists(genes_path):
        try:
            gene_names = np.load(genes_path, allow_pickle=True)
        except Exception:
            gene_names = None

    if args.plot:
        plot_path = os.path.join(
            os.path.dirname(args.out), "figures", "network_easy.png"
        )
        plot_network_graph(Theta_easy, gene_names=gene_names, out_path=plot_path)


if __name__ == "__main__":
    main()
