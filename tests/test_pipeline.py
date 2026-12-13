"""
tests/test_pipeline.py - Comprehensive unit and integration tests for data loading,
preprocessing, Graphical Lasso solving, and mathematical verification.
"""

import os
import numpy as np
import pytest

from src.utils import (
    standardize,
    compute_covariance,
    sample_covariance,
    is_symmetric,
    make_symmetric,
    is_pd,
    is_positive_definite,
    project_to_pd_cone,
    matrix_change,
    min_eigenvalue,
    matrix_logdet,
    count_nonzero_edges,
    compute_graph_stats,
)
from src.load_data import (
    load_data,
    filter_top_variance_genes,
    filter_top_variable_genes,
    resolve_data_paths,
)
from src.easy_model import solve_easy
from src.pathway_groups import (
    build_pathway_groups_coexpression,
    build_pathway_groups_msigdb,
    per_group_lambda,
)
from src.hard_model import solve_hard, _hard_objective
from src.verify import (
    compute_easy_objective,
    check_kkt_stationarity,
    verify_solution,
    verify_easy,
    verify_hard,
)
from src.compare import (
    edge_jaccard,
    edge_overlap_details,
    outlier_sensitivity,
)


class TestUtils:
    def test_standardize_basic(self):
        np.random.seed(42)
        X = np.random.randn(50, 10) * 5.0 + 10.0
        X_std = standardize(X)
        assert np.allclose(X_std.mean(axis=0), 0.0, atol=1e-10)
        assert np.allclose(X_std.std(axis=0), 1.0, atol=1e-10)

    def test_standardize_constant_column(self):
        # Column with zero variance should not produce NaN or Inf
        X = np.ones((20, 5))
        X[:, 1] = np.random.randn(20)
        X_std = standardize(X)
        assert not np.isnan(X_std).any()
        assert not np.isinf(X_std).any()

    def test_covariance_properties(self):
        np.random.seed(42)
        X = np.random.randn(100, 15)
        S = compute_covariance(X, assume_centered=False)
        assert S.shape == (15, 15)
        assert is_symmetric(S)
        # Covariance of random matrix should be positive semidefinite
        eigs = np.linalg.eigvalsh(S)
        assert eigs.min() >= -1e-10

    def test_is_pd(self):
        # Identity matrix is strictly positive definite
        I = np.eye(5)
        assert is_pd(I)
        assert min_eigenvalue(I) == pytest.approx(1.0)

        # Matrix with negative eigenvalue is not PD
        neg_mat = np.diag([2.0, 1.0, -0.5])
        assert not is_pd(neg_mat)

        # Asymmetric matrix should fail is_pd
        asym = np.array([[1.0, 2.0], [0.0, 1.0]])
        assert not is_pd(asym)

    def test_matrix_logdet(self):
        p = 4
        # logdet of 2*I is p * log(2)
        A = 2.0 * np.eye(p)
        expected = p * np.log(2.0)
        assert matrix_logdet(A) == pytest.approx(expected)

        # Non-PD matrix should raise ValueError
        bad_mat = np.diag([1.0, -1.0])
        with pytest.raises(ValueError):
            matrix_logdet(bad_mat)

    def test_count_nonzero_edges(self):
        Theta = np.eye(4)
        # Only diagonal is non-zero: off-diagonal edges must be 0
        assert count_nonzero_edges(Theta) == 0

        # Add 2 undirected edges: (0, 1) and (2, 3)
        Theta[0, 1] = Theta[1, 0] = 0.5
        Theta[2, 3] = Theta[3, 2] = -0.3
        assert count_nonzero_edges(Theta) == 2

        stats = compute_graph_stats(Theta)
        assert stats["n_nodes"] == 4
        assert stats["n_nonzero_edges"] == 2
        assert stats["total_possible_edges"] == 6


class TestDataLoadingAndPreprocessing:
    def test_resolve_data_paths(self):
        d_path, l_path = resolve_data_paths()
        assert os.path.exists(d_path)
        assert os.path.exists(l_path)

    def test_filter_top_variance_genes(self):
        # 10 samples, 20 genes with strictly increasing deterministic variance
        base = np.linspace(-1.0, 1.0, 10)
        X = np.zeros((10, 20))
        for j in range(20):
            X[:, j] = base * (j + 1.0)  # variance is strictly proportional to (j+1)^2

        gene_names = np.array([f"gene_{i}" for i in range(20)])
        X_filt, sel_genes, sel_vars, indices = filter_top_variance_genes(X, gene_names, n_genes=5)

        assert X_filt.shape == (10, 5)
        assert len(sel_genes) == 5
        # The top 5 should have the highest variances (index 19 down to 15)
        assert indices[0] == 19
        assert set(indices) == {19, 18, 17, 16, 15}
        assert (np.diff(sel_vars) <= 0).all()  # monotonic descending


class TestEasyModelAndVerification:
    def test_solve_easy_synthetic(self):
        np.random.seed(42)
        n, p = 100, 20
        # Generate Gaussian synthetic data with sparse ground truth
        X = np.random.randn(n, p)
        X_std = standardize(X)

        Theta_easy, lam_star, info = solve_easy(
            X_std,
            lambda_grid=[0.2, 0.4],
            cv=3,
            max_iter=50,
        )

        assert Theta_easy.shape == (p, p)
        assert is_symmetric(Theta_easy)
        assert is_pd(Theta_easy)
        assert info["min_eigenvalue"] > 0
        assert lam_star in [0.2, 0.4]

    def test_verify_solution(self):
        np.random.seed(42)
        n, p = 60, 15
        X = standardize(np.random.randn(n, p))
        S = compute_covariance(X)

        Theta, lam, _ = solve_easy(X, lambda_grid=[0.3], cv=2)

        verif = verify_solution(Theta, S=S, lam=lam, kind="easy", verbose=False)

        assert verif["is_symmetric"] is True
        assert verif["is_positive_definite"] is True
        assert verif["min_eigenvalue"] > 0
        assert "objective_value_full_l1" in verif
        assert "kkt_relative_frobenius_residual" in verif
        assert verif["kkt_relative_frobenius_residual"] < 0.05

    def test_project_to_pd_cone_and_matrix_change(self):
        neg = np.diag([2.0, -0.5, 1.0])
        proj = project_to_pd_cone(neg, min_eig=1e-4)
        assert is_positive_definite(proj)
        assert min_eigenvalue(proj) >= 1e-4 - 1e-10
        assert matrix_change(np.eye(3), np.eye(3)) == 0.0


class TestPathwayGroups:
    def test_coexpression_groups_partition_and_lambda(self):
        np.random.seed(7)
        X = standardize(np.random.randn(40, 12))
        genes = np.array([f"gene_{i}" for i in range(12)])
        groups = build_pathway_groups_coexpression(X, genes, n_groups=4)
        lam_g = per_group_lambda(groups, base_lambda=0.05)

        all_indices = sorted(int(i) for idx in groups.values() for i in idx)
        assert all_indices == list(range(12))
        assert set(groups.keys()) == set(lam_g.keys())
        for g, idx in groups.items():
            assert lam_g[g] == pytest.approx(0.05 * np.sqrt(len(idx)))

    def test_msigdb_gmt_parsing(self, tmp_path):
        gmt = tmp_path / "hallmark.gmt"
        gmt.write_text("PATH_A\turl\tg0\tg1\tg99\nPATH_B\turl\tg2\n")
        genes = np.array(["g0", "g1", "g2", "g3"])
        groups = build_pathway_groups_msigdb(genes, str(gmt))
        assert list(groups["PATH_A"]) == [0, 1]
        assert list(groups["PATH_B"]) == [2]
        assert list(groups["singleton_g3"]) == [3]


class TestHardModelAndVerification:
    def test_solve_hard_monotonic_and_pd(self):
        np.random.seed(42)
        n, p = 80, 16
        X = standardize(np.random.randn(n, p))
        genes = np.array([f"gene_{i}" for i in range(p)])

        Theta_easy, lam, _ = solve_easy(X, lambda_grid=[0.25], cv=2)
        groups = build_pathway_groups_coexpression(X, genes, n_groups=4)
        lam_g = per_group_lambda(groups, base_lambda=0.04)

        Theta_hard, weights, history = solve_hard(
            X,
            groups=groups,
            lambda_g=lam_g,
            nu=4.0,
            theta_init=Theta_easy,
            max_outer_iters=15,
            l1_reg=0.30,
            show_progress=False,
        )

        assert Theta_hard.shape == (p, p)
        assert weights.shape == (n,)
        assert np.all(weights > 0)
        assert is_symmetric(Theta_hard)
        assert is_positive_definite(Theta_hard)
        # Monotonically non-decreasing objective across outer iterations
        for i in range(len(history) - 1):
            assert history[i + 1] >= history[i] - 1e-6

        easy_m = verify_easy(Theta_easy, sample_covariance(X), lam)
        hard_m = verify_hard(Theta_hard, X, 4.0, groups, lam_g, l1_reg=0.30, verbose=False)
        assert easy_m["is_positive_definite"]
        assert hard_m["is_positive_definite"]
        assert "n_active_groups" in hard_m

    def test_hard_downweights_outlier(self):
        np.random.seed(0)
        n, p = 60, 12
        X = standardize(np.random.randn(n, p))
        X_pert = np.vstack([X, X[0] * 10.0])
        genes = np.array([f"g_{i}" for i in range(p)])
        groups = build_pathway_groups_coexpression(X_pert, genes, n_groups=3)
        lam_g = per_group_lambda(groups, base_lambda=0.03)

        _, weights, _ = solve_hard(
            X_pert,
            groups=groups,
            lambda_g=lam_g,
            nu=4.0,
            max_outer_iters=10,
            l1_reg=0.30,
            show_progress=False,
        )
        # Synthetic outlier (last sample) must receive far smaller trust weight than median
        assert weights[-1] < 0.2 * np.median(weights)


class TestComparison:
    def test_edge_jaccard_and_outlier_sensitivity(self):
        A = np.eye(4)
        A[0, 1] = A[1, 0] = 0.5
        A[2, 3] = A[3, 2] = 0.5

        B = np.eye(4)
        B[0, 1] = B[1, 0] = 0.5

        assert edge_jaccard(A, A) == pytest.approx(1.0)
        assert edge_jaccard(A, B) == pytest.approx(0.5)
        details = edge_overlap_details(A, B)
        assert details["shared_edges"] == 1
        assert details["edges_only_in_easy"] == 1
        assert details["edges_only_in_hard"] == 0

        np.random.seed(1)
        X = standardize(np.random.randn(40, 8))
        sens = outlier_sensitivity(
            X,
            solve_fn=lambda X_in: solve_easy(X_in, lambda_grid=[0.3], cv=2)[0],
            outlier_scale=10.0,
        )
        assert sens > 0.0
