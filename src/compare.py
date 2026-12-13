"""
src/compare.py - Structural comparison, outlier sensitivity test, and figure generation.

Implements Step 6 ("price of realism" analysis) of Complete_Implementation_Guide.md:
1. edge_jaccard / edge_overlap_details: compares recovered edge sets of Theta_easy vs Theta_hard.
2. outlier_sensitivity: injects a synthetic extreme patient (X_std[0] * outlier_scale),
   re-solves both models, and measures relative Frobenius shift ||Theta_after - Theta_before||_F / ||Theta_before||_F.
3. Generates required figures in results/figures/:
   - network_easy.png
   - network_hard.png (nodes colored by pathway/co-expression group)
   - convergence_hard.png (monotonically non-decreasing outer EM objective curve)
   - outlier_sensitivity.png (easy vs hard stability comparison bar chart)
   - weights_vs_tumor_type.png (per-patient trust weights u_i across cancer subtypes)

Can be run standalone:
    python3 src/compare.py --data data/processed/X_std.npy --theta-easy results/theta_easy.npy --theta-hard results/theta_hard.npy
"""

import os
import sys
import json
import argparse
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

try:
    from src.utils import matrix_change, make_symmetric
    from src.easy_model import solve_easy
    from src.hard_model import solve_hard
    from src.pathway_groups import build_pathway_groups, per_group_lambda
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import matrix_change, make_symmetric
    from src.easy_model import solve_easy
    from src.hard_model import solve_hard
    from src.pathway_groups import build_pathway_groups, per_group_lambda


def _extract_edge_set(Theta: np.ndarray, atol: float = 1e-4) -> set[tuple[int, int]]:
    """Return set of undirected off-diagonal edges (i < j) with |Theta_ij| > atol."""
    p = Theta.shape[0]
    iu, ju = np.triu_indices(p, k=1)
    mask = np.abs(Theta[iu, ju]) > atol
    return {(int(i), int(j)) for i, j in zip(iu[mask], ju[mask])}


def edge_jaccard(Theta_a: np.ndarray, Theta_b: np.ndarray, atol: float = 1e-4) -> float:
    """
    Compute Jaccard overlap between edge sets of two precision matrices.
    """
    edges_a = _extract_edge_set(Theta_a, atol=atol)
    edges_b = _extract_edge_set(Theta_b, atol=atol)
    union = edges_a | edges_b
    if not union:
        return 1.0
    return float(len(edges_a & edges_b) / len(union))


def edge_overlap_details(
    Theta_easy: np.ndarray,
    Theta_hard: np.ndarray,
    atol: float = 1e-4,
) -> dict:
    """
    Compute detailed edge overlap counts between easy and hard networks.
    """
    edges_e = _extract_edge_set(Theta_easy, atol=atol)
    edges_h = _extract_edge_set(Theta_hard, atol=atol)
    shared = edges_e & edges_h
    union = edges_e | edges_h
    jaccard = float(len(shared) / len(union)) if union else 1.0
    return {
        "edge_jaccard_overlap": round(jaccard, 4),
        "shared_edges": int(len(shared)),
        "edges_only_in_easy": int(len(edges_e - edges_h)),
        "edges_only_in_hard": int(len(edges_h - edges_e)),
    }


def outlier_sensitivity(
    X_std: np.ndarray,
    solve_fn,
    outlier_scale: float = 10.0,
    theta_before: np.ndarray = None,
) -> float:
    """
    Measure matrix stability under a single synthetic extreme patient outlier.

    Injects X_std[0] * outlier_scale, re-solves, and returns relative Frobenius change.
    """
    X_perturbed = np.vstack([X_std, X_std[0] * outlier_scale])
    Theta_clean = theta_before if theta_before is not None else solve_fn(X_std)
    Theta_pert = solve_fn(X_perturbed)
    return float(matrix_change(Theta_pert, Theta_clean))


def draw_network(
    Theta: np.ndarray,
    gene_names: np.ndarray,
    out_path: str,
    groups: dict[str, np.ndarray] = None,
    atol: float = 1e-4,
    max_edges_to_plot: int = 250,
    title: str = "Recovered Precision Gene Network",
) -> str:
    """
    Render a sparse gene network graph using NetworkX and save to out_path.
    Colors nodes by pathway/cluster group when groups is provided.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    p = Theta.shape[0]
    if gene_names is None or len(gene_names) != p:
        gene_names = np.array([f"g_{i}" for i in range(p)])

    # Map gene index -> group ID for coloring
    gene_to_gid: dict[int, int] = {}
    if groups:
        for gid, (_, idx_arr) in enumerate(groups.items()):
            for idx in idx_arr:
                gene_to_gid[int(idx)] = gid

    # Collect edges sorted by |Theta_ij| descending
    iu, ju = np.triu_indices(p, k=1)
    vals = np.abs(Theta[iu, ju])
    active_mask = vals > atol
    edge_list = [
        (float(vals[k]), int(iu[k]), int(ju[k]), float(Theta[iu[k], ju[k]]))
        for k in np.where(active_mask)[0]
    ]
    edge_list.sort(key=lambda x: x[0], reverse=True)
    edges_to_draw = edge_list[:max_edges_to_plot]

    G = nx.Graph()
    node_idx_map: dict[str, int] = {}
    for _, i, j, weight in edges_to_draw:
        u_name, v_name = str(gene_names[i]), str(gene_names[j])
        G.add_edge(u_name, v_name, weight=weight)
        node_idx_map[u_name] = i
        node_idx_map[v_name] = j

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, seed=42, k=0.35)
        degrees = dict(G.degree())
        node_sizes = [55 + 25 * degrees[n] for n in G.nodes()]

        if groups:
            cmap = plt.get_cmap("tab20")
            node_colors = [cmap(gene_to_gid.get(node_idx_map[n], 0) % 20) for n in G.nodes()]
        else:
            node_colors = "#4C78A8"

        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_size=node_sizes, node_color=node_colors, alpha=0.88
        )

        pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] > 0]
        neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] < 0]
        if pos_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=pos_edges, ax=ax, edge_color="#2b5c8f", alpha=0.5, width=1.0
            )
        if neg_edges:
            nx.draw_networkx_edges(
                G, pos, edgelist=neg_edges, ax=ax, edge_color="#e45756", alpha=0.5, width=1.0, style="dashed"
            )

        top_hubs = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:15]
        nx.draw_networkx_labels(
            G, pos, labels={n: n for n, _ in top_hubs}, font_size=8, ax=ax
        )

    total_active = len(edge_list)
    ax.set_title(
        f"{title}\n({len(G.nodes)} connected genes, {len(edges_to_draw)} of {total_active} edges shown)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_convergence(history: list[float], out_path: str) -> str:
    """
    Plot outer-loop EM objective value vs. iteration for the hard model.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    iters = list(range(len(history)))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    ax.plot(iters, history, marker="o", linewidth=2.0, markersize=5, color="#2b5c8f")
    ax.set_xlabel("Outer EM Iteration", fontsize=11)
    ax.set_ylabel("Penalized t-Log-Likelihood Objective", fontsize=11)
    ax.set_title("Hard Model Convergence (EM + Proximal Gradient)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_outlier_sensitivity(
    sens_easy: float,
    sens_hard: float,
    out_path: str,
) -> str:
    """
    Plot bar chart comparing precision matrix drift under synthetic outlier injection.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    models = ["Easy Model\n(Gaussian + L1)", "Hard Model\n(Multivariate-t + Group Lasso)"]
    values = [sens_easy, sens_hard]
    colors = ["#e45756", "#4C78A8"]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=180)
    bars = ax.bar(models, values, color=colors, width=0.5, edgecolor="#333333", linewidth=0.8)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.03,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylabel("Relative Frobenius Shift  ||Θ_after - Θ_before|| / ||Θ_before||", fontsize=10)
    ax.set_title("Outlier-Injection Sensitivity (10x Synthetic Patient)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.22 if max(values) > 0 else 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_weights_by_tumor_type(
    weights: np.ndarray,
    labels: np.ndarray,
    out_path: str,
) -> str:
    """
    Plot per-patient trust weights u_i grouped by TCGA cancer subtype.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    unique_labels = sorted(set(str(lbl) for lbl in labels))
    grouped_weights = [weights[np.array([str(x) == lbl for x in labels])] for lbl in unique_labels]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    bp = ax.boxplot(grouped_weights, tick_labels=unique_labels, patch_artist=True)
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xlabel("Tumor Subtype", fontsize=11)
    ax.set_ylabel("Patient Trust Weight  u_i = (ν + p) / (ν + x_iᵀΘx_i)", fontsize=10)
    ax.set_title("Hard Model Patient Weights by Cancer Subtype", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_comparison(
    Theta_easy: np.ndarray,
    Theta_hard: np.ndarray,
    X_std: np.ndarray,
    gene_names: np.ndarray,
    groups: dict[str, np.ndarray],
    lambda_g: dict[str, float],
    nu: float = 4.0,
    out_dir: str = "results/figures/",
    lambda_star: float = 0.80,
    l1_reg: float = 0.76,
    history: list[float] = None,
    weights: np.ndarray = None,
    labels: np.ndarray = None,
    outlier_scale: float = 10.0,
) -> dict:
    """
    Run full structural + robustness comparison and export figures.
    """
    os.makedirs(out_dir, exist_ok=True)

    print("\n--- Running Comparison & Price-of-Realism Analysis ---")

    # 1. Edge overlap / Jaccard
    overlap = edge_overlap_details(Theta_easy, Theta_hard, atol=1e-4)
    print(
        f"Edge Overlap: Jaccard = {overlap['edge_jaccard_overlap']:.4f} "
        f"(shared={overlap['shared_edges']}, only_easy={overlap['edges_only_in_easy']}, "
        f"only_hard={overlap['edges_only_in_hard']})"
    )

    # 2. Outlier sensitivity test
    def _easy_closure(X_in: np.ndarray) -> np.ndarray:
        T_e, _, _ = solve_easy(X_in, lambda_grid=[lambda_star], assume_centered=True)
        return T_e

    def _hard_closure(X_in: np.ndarray) -> np.ndarray:
        T_h, _, _ = solve_hard(
            X_in,
            groups=groups,
            lambda_g=lambda_g,
            nu=nu,
            theta_init=None,
            max_outer_iters=30,
            l1_reg=l1_reg,
            show_progress=False,
        )
        return T_h

    print(f"Testing outlier sensitivity ({outlier_scale}x synthetic patient)...")
    X_pert = np.vstack([X_std, X_std[0] * outlier_scale])
    Theta_easy_pert = _easy_closure(X_pert)
    sens_easy = float(matrix_change(Theta_easy_pert, Theta_easy))

    Theta_hard_pert, weights_pert, _ = solve_hard(
        X_pert,
        groups=groups,
        lambda_g=lambda_g,
        nu=nu,
        theta_init=None,
        max_outer_iters=30,
        l1_reg=l1_reg,
        show_progress=False,
    )
    sens_hard = float(matrix_change(Theta_hard_pert, Theta_hard))

    print(
        f"Outlier Sensitivity: easy = {sens_easy:.4f}, hard = {sens_hard:.4f} "
        f"(synthetic outlier weight u_pert = {weights_pert[-1]:.4f} vs median {np.median(weights_pert):.4f})"
    )

    # 3. Figures
    fig_easy = draw_network(
        Theta_easy,
        gene_names,
        out_path=os.path.join(out_dir, "network_easy.png"),
        groups=None,
        title=f"Easy Model Network (Graphical Lasso, λ={lambda_star})",
    )
    fig_hard = draw_network(
        Theta_hard,
        gene_names,
        out_path=os.path.join(out_dir, "network_hard.png"),
        groups=groups,
        title=f"Hard Model Network (Multivariate-t ν={nu} + Group Lasso)",
    )
    fig_sens = plot_outlier_sensitivity(
        sens_easy, sens_hard, out_path=os.path.join(out_dir, "outlier_sensitivity.png")
    )

    generated_figures = {
        "network_easy": fig_easy,
        "network_hard": fig_hard,
        "outlier_sensitivity": fig_sens,
    }

    if history is not None and len(history) > 0:
        fig_conv = plot_convergence(
            history, out_path=os.path.join(out_dir, "convergence_hard.png")
        )
        generated_figures["convergence_hard"] = fig_conv

    if weights is not None and labels is not None and len(weights) == len(labels):
        fig_wts = plot_weights_by_tumor_type(
            weights, labels, out_path=os.path.join(out_dir, "weights_vs_tumor_type.png")
        )
        generated_figures["weights_vs_tumor_type"] = fig_wts

    print(f"Saved comparison figures to: {out_dir}")

    return {
        "edge_jaccard_overlap": overlap["edge_jaccard_overlap"],
        "shared_edges": overlap["shared_edges"],
        "edges_only_in_easy": overlap["edges_only_in_easy"],
        "edges_only_in_hard": overlap["edges_only_in_hard"],
        "outlier_sensitivity_easy": round(sens_easy, 4),
        "outlier_sensitivity_hard": round(sens_hard, 4),
        "robustness_gain_ratio": round(sens_easy / max(sens_hard, 1e-12), 2),
        "synthetic_outlier_weight_u": round(float(weights_pert[-1]), 4),
        "median_patient_weight_u": round(float(np.median(weights_pert)), 4),
        "figures": generated_figures,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare solved easy and hard precision matrices."
    )
    parser.add_argument("--data", default="data/processed/X_std.npy")
    parser.add_argument("--genes", default="data/processed/selected_genes.npy")
    parser.add_argument("--labels", default="data/processed/labels.npy")
    parser.add_argument("--theta-easy", default="results/theta_easy.npy")
    parser.add_argument("--theta-hard", default="results/theta_hard.npy")
    parser.add_argument("--weights", default="results/weights_hard.npy")
    parser.add_argument("--lambda-star", type=float, default=0.80)
    parser.add_argument("--nu", type=float, default=4.0)
    parser.add_argument("--n-groups", type=int, default=20)
    parser.add_argument("--base-lambda", type=float, default=0.04)
    parser.add_argument("--l1-reg", type=float, default=0.76)
    parser.add_argument("--out-dir", default="results/figures/")

    args = parser.parse_args()
    X_std = np.load(args.data)
    Theta_easy = np.load(args.theta_easy)
    Theta_hard = np.load(args.theta_hard)
    gene_names = np.load(args.genes, allow_pickle=True)
    labels = np.load(args.labels, allow_pickle=True) if os.path.exists(args.labels) else None
    weights = np.load(args.weights) if os.path.exists(args.weights) else None

    groups = build_pathway_groups(gene_names=gene_names, X_std=X_std, n_groups=args.n_groups)
    lambda_g = per_group_lambda(groups, base_lambda=args.base_lambda)

    comp = run_comparison(
        Theta_easy=Theta_easy,
        Theta_hard=Theta_hard,
        X_std=X_std,
        gene_names=gene_names,
        groups=groups,
        lambda_g=lambda_g,
        nu=args.nu,
        out_dir=args.out_dir,
        lambda_star=args.lambda_star,
        l1_reg=args.l1_reg,
        weights=weights,
        labels=labels,
    )
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
