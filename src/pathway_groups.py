"""
src/pathway_groups.py - Construct pathway / co-expression gene groups for the hard model.

Implements Step 4a of Complete_Implementation_Guide.md:
1. build_pathway_groups_coexpression: K-Means clustering on gene co-expression
   correlation matrix (fallback proxy when MSigDB .gmt is unavailable).
2. build_pathway_groups_msigdb: Parses an MSigDB .gmt gene-set file and maps
   pathway gene lists onto the filtered gene subset, assigning unmatched genes
   to singleton groups (which reduces group-lasso to plain L1 for those genes).
3. per_group_lambda: Computes size-scaled penalty weights lambda_g = base_lambda * sqrt(|g|).

Can be run standalone:
    python3 src/pathway_groups.py --input data/processed/X_std.npy --n-groups 20
"""

import os
import sys
import argparse
import numpy as np
from sklearn.cluster import KMeans


def build_pathway_groups_coexpression(
    X_std: np.ndarray,
    gene_names: np.ndarray = None,
    n_groups: int = 20,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """
    Cluster genes by co-expression correlation into proxy pathway groups.

    Parameters
    ----------
    X_std : np.ndarray of shape (n_samples, n_genes)
        Standardized gene expression matrix.
    gene_names : np.ndarray of shape (n_genes,), optional
        Filtered gene names (kept for API symmetry with msigdb mode).
    n_groups : int, default=20
        Number of KMeans clusters.
    random_state : int, default=42
        Random seed for deterministic clustering.

    Returns
    -------
    groups : dict[str, np.ndarray]
        Mapping from cluster name -> 0-based gene index array.
    """
    p = X_std.shape[1]
    effective_groups = min(n_groups, p)
    corr = np.nan_to_num(np.corrcoef(X_std.T), nan=0.0)
    cluster_ids = KMeans(
        n_clusters=effective_groups,
        n_init=10,
        random_state=random_state,
    ).fit_predict(corr)

    return {
        f"cluster_{g}": np.where(cluster_ids == g)[0]
        for g in range(effective_groups)
        if np.any(cluster_ids == g)
    }


def build_pathway_groups_msigdb(
    gene_names: np.ndarray,
    gmt_path: str,
) -> dict[str, np.ndarray]:
    """
    Parse an MSigDB .gmt file and map pathway sets onto the filtered gene list.

    Genes with no pathway match are placed into singleton groups so the
    group-lasso penalty degrades smoothly to L1 for unannotated genes.
    """
    if not os.path.exists(gmt_path):
        raise FileNotFoundError(f"MSigDB GMT file not found: {gmt_path}")

    gene_to_idx = {str(name): idx for idx, name in enumerate(gene_names)}
    groups: dict[str, np.ndarray] = {}
    covered_indices: set[int] = set()

    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pathway_name = parts[0]
            pathway_genes = parts[2:]
            matched = sorted({gene_to_idx[g] for g in pathway_genes if g in gene_to_idx})
            if matched:
                groups[pathway_name] = np.array(matched, dtype=int)
                covered_indices.update(matched)

    for idx, name in enumerate(gene_names):
        if idx not in covered_indices:
            groups[f"singleton_{name}"] = np.array([idx], dtype=int)

    return groups


def build_pathway_groups(
    gene_names: np.ndarray,
    X_std: np.ndarray = None,
    source: str = "coexpression",
    gmt_path: str = None,
    n_groups: int = 20,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """
    Build gene groups using MSigDB pathways (if provided) or co-expression fallback.
    """
    if source == "msigdb" or (source == "msigdb_hallmark" and gmt_path):
        if gmt_path and os.path.exists(gmt_path):
            print(f"Building pathway groups from MSigDB GMT file: {gmt_path}")
            return build_pathway_groups_msigdb(gene_names, gmt_path)
        print(
            "Notice: MSigDB GMT file not provided/found; falling back to "
            "co-expression KMeans clustering proxy for pathway groups."
        )

    if X_std is None:
        raise ValueError("X_std is required when building co-expression pathway groups.")

    print(f"Building {n_groups} co-expression gene clusters (KMeans proxy)...")
    return build_pathway_groups_coexpression(
        X_std=X_std,
        gene_names=gene_names,
        n_groups=n_groups,
        random_state=random_state,
    )


def per_group_lambda(
    groups: dict[str, np.ndarray],
    base_lambda: float = 0.04,
) -> dict[str, float]:
    """
    Compute size-normalized per-group penalty weights: lambda_g = base_lambda * sqrt(|g|).
    """
    return {
        g: float(base_lambda * np.sqrt(len(idx)))
        for g, idx in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build and inspect pathway / co-expression gene groups."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/X_std.npy",
        help="Path to standardized X_std.npy",
    )
    parser.add_argument(
        "--genes",
        type=str,
        default="data/processed/selected_genes.npy",
        help="Path to selected_genes.npy",
    )
    parser.add_argument(
        "--n-groups",
        type=int,
        default=20,
        help="Number of co-expression clusters (default: 20)",
    )
    parser.add_argument(
        "--base-lambda",
        type=float,
        default=0.04,
        help="Base group penalty multiplier (default: 0.04)",
    )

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

    groups = build_pathway_groups(
        gene_names=gene_names,
        X_std=X_std,
        source="coexpression",
        n_groups=args.n_groups,
    )
    lambda_g = per_group_lambda(groups, base_lambda=args.base_lambda)

    sizes = [len(idx) for idx in groups.values()]
    print(f"\nBuilt {len(groups)} groups (min size={min(sizes)}, max size={max(sizes)}, mean={np.mean(sizes):.1f})")
    print(f"lambda_g range: [{min(lambda_g.values()):.4f}, {max(lambda_g.values()):.4f}]")


if __name__ == "__main__":
    main()
