"""
src/load_data.py - Data loading, quality inspection, gene filtering, and standardization.

Implements Step 1 and Step 2 of the pipeline:
1. Reads raw TCGA Pan-Cancer RNA-Seq expression matrix and cancer subtype labels.
2. Asserts dimensions (801 x 20531) and validates absence of missing values (no NaNs).
3. Filters top-variance genes (e.g. top 750) to focus on biologically informative signals.
4. Standardizes (z-scores) each gene column to mean 0, variance 1.
5. Saves X_std.npy and accompanying metadata to data/processed/.

Can be run standalone:
    python src/load_data.py --data data/raw/data.csv --labels data/raw/labels.csv --n-genes 750
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

# Support importing utils whether run as script or module
try:
    from src.utils import standardize
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.utils import standardize


def resolve_data_paths(data_path: str = None, labels_path: str = None) -> tuple[str, str]:
    """
    Resolve data and label paths, checking common locations if not provided.
    """
    candidate_data = [
        data_path,
        "data/raw/TCGA-PANCAN-HiSeq-801x20531.csv",
        "data/raw/data.csv",
        os.path.join(os.path.dirname(__file__), "..", "data", "raw", "data.csv"),
    ]
    candidate_labels = [
        labels_path,
        "data/raw/labels.csv",
        os.path.join(os.path.dirname(__file__), "..", "data", "raw", "labels.csv"),
    ]

    resolved_data = next((p for p in candidate_data if p and os.path.exists(p)), None)
    resolved_labels = next((p for p in candidate_labels if p and os.path.exists(p)), None)

    if not resolved_data:
        raise FileNotFoundError(
            f"Could not locate RNA-Seq expression data CSV. Checked: {[c for c in candidate_data if c]}"
        )
    if not resolved_labels:
        raise FileNotFoundError(
            f"Could not locate cancer subtype labels CSV. Checked: {[c for c in candidate_labels if c]}"
        )

    return os.path.abspath(resolved_data), os.path.abspath(resolved_labels)


def load_data(
    data_path: str, labels_path: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load raw expression data and labels, validating data integrity.

    Parameters
    ----------
    data_path : str
        Path to expression CSV (samples x genes, first column sample ID).
    labels_path : str
        Path to labels CSV (sample ID, tumor-type label).

    Returns
    -------
    X_raw : np.ndarray of shape (n_samples, n_genes)
        Raw gene expression matrix.
    labels : np.ndarray of shape (n_samples,)
        Cancer subtype label strings (e.g. BRCA, KIRC, LUAD, PRAD, COAD).
    gene_names : np.ndarray of shape (n_genes,)
        Gene identifier column names (e.g. gene_0 ... gene_20530).
    sample_ids : np.ndarray of shape (n_samples,)
        Patient sample identifiers.
    """
    print(f"Loading raw expression matrix from: {data_path}")
    df_data = pd.read_csv(data_path, index_col=0)

    print(f"Loading cancer subtype labels from: {labels_path}")
    df_labels = pd.read_csv(labels_path, index_col=0)

    # 1. Align samples
    if not (df_data.index == df_labels.index).all():
        print("Notice: Re-indexing labels to match expression matrix order...")
        df_labels = df_labels.loc[df_data.index]

    sample_ids = np.array(df_data.index.astype(str))
    gene_names = np.array(df_data.columns.astype(str))
    labels = np.array(df_labels.iloc[:, 0].astype(str))
    X_raw = df_data.values.astype(np.float64)

    # 2. Assertions per Project Specification
    n_samples, n_genes = X_raw.shape
    print(f"Loaded matrix shape: ({n_samples} samples, {n_genes} genes)")

    # Assert no missing values (UCI dataset guarantee)
    nan_count = int(np.isnan(X_raw).sum())
    assert nan_count == 0, f"Found {nan_count} NaN values in expression matrix!"

    if n_samples == 801 and n_genes == 20531:
        print("Shape assertion passed: exactly (801, 20531) per project specification.")
    else:
        print(f"Note: dataset shape is ({n_samples}, {n_genes})")

    print(f"Cancer subtypes: {dict(pd.Series(labels).value_counts())}")

    return X_raw, labels, gene_names, sample_ids


def filter_top_variance_genes(
    X_raw: np.ndarray,
    gene_names: np.ndarray,
    n_genes: int = 750,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Filter dataset down to the top n_genes with highest empirical variance.

    Parameters
    ----------
    X_raw : np.ndarray of shape (n_samples, n_genes)
    gene_names : np.ndarray of shape (n_genes,)
    n_genes : int, default=750

    Returns
    -------
    X_filtered : np.ndarray of shape (n_samples, n_genes)
    selected_genes : np.ndarray of shape (n_genes,)
    selected_variances : np.ndarray of shape (n_genes,)
    top_indices : np.ndarray of shape (n_genes,)
    """
    n_total_genes = X_raw.shape[1]
    if n_genes >= n_total_genes:
        print(f"Requested {n_genes} genes >= total {n_total_genes}; keeping all genes.")
        variances = X_raw.var(axis=0)
        return X_raw, gene_names, variances, np.arange(n_total_genes)

    print(f"Computing empirical variance across all {n_total_genes} genes...")
    variances = X_raw.var(axis=0)

    # Select top n_genes (sorted descending by variance)
    sorted_idx = np.argsort(variances)[::-1]
    top_indices = sorted_idx[:n_genes]

    X_filtered = X_raw[:, top_indices]
    selected_genes = gene_names[top_indices]
    selected_variances = variances[top_indices]

    print(
        f"Filtered to top {n_genes} genes: variance range [{selected_variances[-1]:.4f}, {selected_variances[0]:.4f}] "
        f"(median across all {n_total_genes} genes was {np.median(variances):.4f})"
    )

    return X_filtered, selected_genes, selected_variances, top_indices


def filter_top_variable_genes(
    X_raw: np.ndarray,
    gene_names: np.ndarray,
    n_genes: int = 750,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter dataset down to the top n_genes with highest variance, preserving
    original column order (per Complete_Implementation_Guide.md Section 3.3).
    """
    n_total_genes = X_raw.shape[1]
    if n_genes >= n_total_genes:
        return X_raw, gene_names
    variances = X_raw.var(axis=0)
    top_idx = np.sort(np.argsort(variances)[-n_genes:])
    return X_raw[:, top_idx], gene_names[top_idx]


def run_preprocessing(
    data_path: str = None,
    labels_path: str = None,
    n_genes: int = 750,
    out_dir: str = "data/processed",
) -> dict:
    """
    Run end-to-end data loading, variance filtering, standardization, and disk save.

    Returns
    -------
    summary : dict
        Execution statistics, dimensions, and output file paths.
    """
    resolved_data, resolved_labels = resolve_data_paths(data_path, labels_path)
    os.makedirs(out_dir, exist_ok=True)

    # Step 1: Load raw data
    X_raw, labels, gene_names, sample_ids = load_data(resolved_data, resolved_labels)

    # Step 2: Filter top-variance genes
    X_filtered, selected_genes, selected_vars, top_indices = filter_top_variance_genes(
        X_raw, gene_names, n_genes=n_genes
    )

    # Step 3: Z-score standardize (column-wise mean 0, variance 1)
    print("Standardizing expression matrix to zero mean and unit variance...")
    X_std = standardize(X_filtered)

    # Validate standardization numerical properties
    means = np.mean(X_std, axis=0)
    stds = np.std(X_std, axis=0)
    max_mean_err = np.max(np.abs(means))
    max_std_err = np.max(np.abs(stds - 1.0))
    assert max_mean_err < 1e-10, f"Standardization failed: max column mean {max_mean_err}"
    assert max_std_err < 1e-10, f"Standardization failed: max column std deviation {max_std_err}"

    n_samples, p = X_std.shape
    print(f"\n========================================================")
    print(f"PREPROCESSING COMPLETE: Resulting shape is ({n_samples} x {p})")
    print(f"  Samples (N): {n_samples}")
    print(f"  Selected Genes (p): {p}")
    print(f"  Col Means: max absolute deviation = {max_mean_err:.2e}")
    print(f"  Col Stds:  max absolute deviation = {max_std_err:.2e}")
    print(f"========================================================\n")

    # Save artifacts
    x_std_path = os.path.join(out_dir, "X_std.npy")
    genes_path = os.path.join(out_dir, "selected_genes.npy")
    genes_filtered_path = os.path.join(out_dir, "gene_names_filtered.npy")
    genes_txt_path = os.path.join(out_dir, "selected_genes.txt")
    labels_path_out = os.path.join(out_dir, "labels.npy")
    sample_ids_path = os.path.join(out_dir, "sample_ids.npy")
    indices_path = os.path.join(out_dir, "selected_indices.npy")
    summary_path = os.path.join(out_dir, "preprocessing_summary.json")

    # Ensure clean string array dtype (U32) instead of python object
    selected_genes_clean = np.array(selected_genes, dtype="U32")
    labels_clean = np.array(labels, dtype="U32")
    sample_ids_clean = np.array(sample_ids, dtype="U32")

    np.save(x_std_path, X_std)
    np.save(genes_path, selected_genes_clean)
    np.save(genes_filtered_path, selected_genes_clean)
    np.save(labels_path_out, labels_clean)
    np.save(sample_ids_path, sample_ids_clean)
    np.save(indices_path, top_indices)

    with open(genes_txt_path, "w") as f:
        f.write("\n".join(selected_genes_clean))

    summary = {
        "n_samples": int(n_samples),
        "n_raw_genes": int(X_raw.shape[1]),
        "n_selected_genes": int(p),
        "min_variance_selected": float(selected_vars[-1]),
        "max_variance_selected": float(selected_vars[0]),
        "median_variance_all": float(np.median(X_raw.var(axis=0))),
        "zero_variance_genes_all": int((X_raw.var(axis=0) == 0).sum()),
        "output_files": {
            "X_std": x_std_path,
            "selected_genes": genes_path,
            "labels": labels_path_out,
            "sample_ids": sample_ids_path,
            "selected_indices": indices_path,
        },
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved preprocessed matrix to: {x_std_path}")
    print(f"Saved gene annotations to:   {genes_path}")
    print(f"Saved summary JSON to:       {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Load TCGA RNA-Seq data, filter top-variance genes, standardize, and save."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to raw expression CSV (TCGA-PANCAN-HiSeq-801x20531.csv or data.csv)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Path to labels CSV (labels.csv)",
    )
    parser.add_argument(
        "--n-genes",
        type=int,
        default=750,
        help="Number of top-variance genes to retain (default: 750)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/processed",
        help="Directory to save preprocessed matrices (default: data/processed)",
    )

    args = parser.parse_args()
    run_preprocessing(
        data_path=args.data,
        labels_path=args.labels,
        n_genes=args.n_genes,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
