from itertools import combinations
import numpy as np


def _expected_overlap(ki: int, kj: int, d: int) -> float:
    return (ki * kj) / d


def kuncheva_stability(subsets: list[set], d: int) -> float:
    """Kuncheva index (2007). Requires equal subset sizes k = |s_i| and 0 < k < d."""
    m = len(subsets)
    if m < 2:
        return 0.0
    sizes = {len(s) for s in subsets}
    if len(sizes) != 1:
        raise ValueError("Kuncheva index requires all subsets to have the same size.")
    k = next(iter(sizes))
    if k == 0 or k == d:
        return 0.0

    exp_r = (k * k) / d
    denom = k - exp_r
    if denom == 0:
        return 0.0

    vals = [
        (len(si & sj) - exp_r) / denom
        for si, sj in combinations(subsets, 2)
    ]
    return float(np.mean(vals))


def lustgarten_stability(subsets: list[set], d: int) -> float:
    """Lustgarten index (2009) for variable subset sizes."""
    m = len(subsets)
    if m < 2:
        return 0.0

    vals = []
    for si, sj in combinations(subsets, 2):
        ki, kj = len(si), len(sj)
        if ki == 0 or kj == 0 or ki == d or kj == d:
            vals.append(0.0)
            continue
        rij = len(si & sj)
        exp_r = _expected_overlap(ki, kj, d)
        denom = min(ki, kj) - max(0, ki + kj - d)
        vals.append(0.0 if denom == 0 else (rij - exp_r) / denom)
    return float(np.mean(vals))


def wald_stability(subsets: list[set], d: int) -> float:
    """Wald index (2013) for variable subset sizes."""
    m = len(subsets)
    if m < 2:
        return 0.0

    vals = []
    for si, sj in combinations(subsets, 2):
        ki, kj = len(si), len(sj)
        if ki == 0 or kj == 0:
            vals.append(0.0)
            continue
        rij = len(si & sj)
        exp_r = _expected_overlap(ki, kj, d)
        denom = min(ki, kj) - exp_r
        vals.append(0.0 if denom == 0 else (rij - exp_r) / denom)
    return float(np.mean(vals))


def npog_stability(subsets: list[set], d: int) -> float:
    """Normalized Percentage of Overlapping Genes (nPOG) averaged over ordered pairs."""
    m = len(subsets)
    if m < 2:
        return 0.0

    vals = []
    for i, si in enumerate(subsets):
        ki = len(si)
        if ki == 0:
            continue
        for j, sj in enumerate(subsets):
            if i == j:
                continue
            kj = len(sj)
            rij = len(si & sj)
            exp_r = _expected_overlap(ki, kj, d)
            denom = ki - exp_r
            vals.append(0.0 if denom == 0 else (rij - exp_r) / denom)
    return float(np.mean(vals)) if vals else 0.0


def npogr_stability(
    subsets: list[set],
    d: int,
    sim_matrix: np.ndarray,
    threshold: float = 0.5,
    n_mc: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """
    nPOGR (Zhang et al., 2009): extends nPOG by counting correlated/similar
    features outside the exact intersection using a d x d similarity/correlation matrix.
    Expected correlated overlap is estimated via Monte Carlo random sampling of size kj.
    """
    m = len(subsets)
    if m < 2:
        return 0.0
    if rng is None:
        rng = np.random.default_rng(42)

    all_idx = np.arange(d)

    def _corr_extra(si: set[int], sj: set[int]) -> float:
        unshared_i = list(si - sj)
        unshared_j = list(sj - si)
        if not unshared_i or not unshared_j:
            return 0.0
        sub = sim_matrix[np.ix_(unshared_i, unshared_j)]
        # Max correlation for each feature in si \ sj against sj \ si
        return float(np.sum(np.max(sub, axis=1) >= threshold))

    vals = []
    for i, si in enumerate(subsets):
        ki = len(si)
        if ki == 0:
            continue
        for j, sj in enumerate(subsets):
            if i == j:
                continue
            kj = len(sj)
            rij = len(si & sj)
            o_ij = rij + _corr_extra(si, sj)

            mc_vals = []
            for _ in range(n_mc):
                rand_j = set(rng.choice(all_idx, size=kj, replace=False).tolist())
                r_rand = len(si & rand_j)
                mc_vals.append(r_rand + _corr_extra(si, rand_j))

            exp_o = float(np.mean(mc_vals))
            denom = ki - exp_o
            vals.append(0.0 if denom <= 0 else (o_ij - exp_o) / denom)

    return float(np.mean(vals)) if vals else 0.0


def nogueira_stability(subsets: list[set], d: int) -> float:
    """Nogueira et al. (2017/2018) unified stability estimator."""
    m = len(subsets)
    if m < 2 or d <= 0:
        return 0.0

    # Binary selection matrix Z of shape (M, d)
    z = np.zeros((m, d), dtype=float)
    for idx, s in enumerate(subsets):
        z[idx, list(s)] = 1.0

    # Sample variance of each feature across M runs (unbiased estimator with M - 1)
    s2_f = np.var(z, axis=0, ddof=1)
    k_bar = float(np.mean(np.sum(z, axis=1)))
    expected_var = (k_bar / d) * (1.0 - (k_bar / d))

    if expected_var == 0:
        return 1.0
    return float(1.0 - (np.mean(s2_f) / expected_var))


# Example usage
if __name__ == "__main__":
    # d: total number of features in the dataset.
    d = 100
    # subsets: a list/sequence of M feature sets (e.g., [{0, 3, 7}, {0, 2, 7}, ...]).
    subsets = [
        {0, 1, 3, 4},
        {0, 1, 2, 3, 5},
        {0, 1, 2, 6},
        {0, 1, 2, 4, 8},
    ]
    corr = np.eye(d)
    corr[4, 5] = corr[5, 4] = 0.85

    # print("Kuncheva: ", round(kuncheva_stability(selected_sets, d_features), 4))
    print("Lustgarten:", round(lustgarten_stability(subsets, d), 4))
    print("Wald:     ", round(wald_stability(subsets, d), 4))
    print("nPOG:     ", round(npog_stability(subsets, d), 4))
    print("nPOGR:    ", round(npogr_stability(subsets, d, corr), 4))
    print("Nogueira: ", round(nogueira_stability(subsets, d), 4))
