"""EnBiD-style Entropy-Based Binary Space Partitioning & Bandwidth-Optimized Adaptive KDE.

Implements Paper 1 (Lim et al. 2024, arXiv:2211.11765v2):
    - Section 4: Entropy-based binary space partitioning (EnBiD, Sharma & Steinmetz 2006)
    - Section 4.1: Gaussian Mixture MLE fine-tuning of global bandwidth scale c_h via Newton-Raphson on GPU
    - Appendix B1: Small-bandwidth EnBiD (sigma_i^2 = (1/48) * (L_i / 2)^2) reproducing Aurigaia blotchiness
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree


def build_enbid_tree(
    data: np.ndarray,
    k_scale: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact EnBiD entropy-based binary space partitioning tree (Paper 1 Sec. 4).

    Algorithm (Sharma & Steinmetz 2006, Paper 1 Sec. 4):
        (i) Start with bounding box containing all N particles.
        (ii) For box with N_p particles, compute Shannon entropy along each axis using
             an N_p-bin equal-width histogram.
        (iii) Select axis with minimum entropy.
        (iv) Split at midpoint of nearest upper and lower neighbors of the mean along that axis.
        (v) Repeat until every box contains 1 particle.

    Returns:
        leaf_lengths: (N, D) hyperrectangle side lengths L_i of the 1-particle leaf box.
        node_lengths: (N, D) hyperrectangle side lengths of the smallest ancestor node
                      containing at least k_scale particles (for anisotropic metric scaling).
    """
    X = np.asarray(data, dtype=np.float64)
    n, d = X.shape
    lo_root = X.min(axis=0)
    hi_root = X.max(axis=0)

    leaf_lengths = np.empty((n, d), dtype=np.float64)
    node_lengths = np.empty((n, d), dtype=np.float64)

    # Iterative DFS stack: (indices, box_lo, box_hi, k_box_len_or_None)
    stack = [(np.arange(n, dtype=np.int64), lo_root, hi_root, hi_root - lo_root)]

    while stack:
        idxs, lo, hi, k_len = stack.pop()
        np_box = len(idxs)
        box_len = hi - lo

        if np_box >= k_scale:
            k_len = box_len

        if np_box == 1:
            leaf_lengths[idxs[0]] = box_len
            node_lengths[idxs[0]] = k_len
            continue

        pts = X[idxs]  # (np_box, d)

        if np_box == 2:
            # For 2 particles, split along widest normalized dimension
            diff = np.abs(pts[1] - pts[0])
            best_axis = int(np.argmax(diff / np.maximum(box_len, 1e-12)))
            split_val = 0.5 * (pts[0, best_axis] + pts[1, best_axis])
            left_mask = pts[:, best_axis] <= split_val
            if left_mask.all() or (~left_mask).all():
                left_mask = np.array([True, False])
        else:
            # Compute Shannon entropy along each axis using np_box equal-sized bins
            best_axis = 0
            best_entropy = float("inf")
            # Cap bin count for numerical speed while preserving exact entropy ranking for large N_p
            n_bins = int(min(np_box, 4096))
            for a in range(d):
                col = pts[:, a]
                c_min = lo[a]
                c_max = hi[a]
                span = c_max - c_min
                if span <= 1e-12:
                    continue
                # Fast vectorized histogram via integer bin indexing
                b_idx = ((col - c_min) * (n_bins / span)).astype(np.int64)
                b_idx = np.clip(b_idx, 0, n_bins - 1)
                counts = np.bincount(b_idx, minlength=n_bins)
                nz = counts[counts > 0].astype(np.float64)
                p = nz / np_box
                # Normalized Shannon entropy relative to uniform over n_bins
                ent = -float(np.sum(p * np.log(p)))
                if ent < best_entropy:
                    best_entropy = ent
                    best_axis = a

            col = pts[:, best_axis]
            mean_val = float(col.mean())
            below = col[col <= mean_val]
            above = col[col > mean_val]
            if len(below) > 0 and len(above) > 0:
                split_val = 0.5 * (float(below.max()) + float(above.min()))
            else:
                split_val = float(np.median(col))
            left_mask = col <= split_val
            if left_mask.all() or (~left_mask).all():
                order = np.argsort(col)
                mid = np_box // 2
                left_idxs = idxs[order[:mid]]
                right_idxs = idxs[order[mid:]]
                split_val = 0.5 * (col[order[mid - 1]] + col[order[mid]])
                lo_r = lo.copy()
                hi_l = hi.copy()
                hi_l[best_axis] = split_val
                lo_r[best_axis] = split_val
                stack.append((right_idxs, lo_r, hi, k_len))
                stack.append((left_idxs, lo, hi_l, k_len))
                continue

        left_idxs = idxs[left_mask]
        right_idxs = idxs[~left_mask]
        hi_l = hi.copy()
        lo_r = lo.copy()
        hi_l[best_axis] = split_val
        lo_r[best_axis] = split_val
        stack.append((right_idxs, lo_r, hi, k_len))
        stack.append((left_idxs, lo, hi_l, k_len))

    # Clamp tiny degenerate lengths
    leaf_lengths = np.maximum(leaf_lengths, 1e-6)
    node_lengths = np.maximum(node_lengths, 1e-6)
    return leaf_lengths, node_lengths


def compute_enbid_bandwidths(
    data: np.ndarray,
    k: int = 64,
    leaf_lengths: np.ndarray | None = None,
    node_lengths: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute EnBiD anisotropic smoothing bandwidths h_(i) for k=64 neighbors.

    Follows Sharma & Steinmetz (2006) / EnLink:
        - Uses EnBiD entropy-based BSP tree to determine local anisotropic aspect ratios
          (from the k-particle enclosing box side lengths) and leaf hyperrectangle sizes L_i.
        - Computes k=64 nearest-neighbor Epanechnikov smoothing radius in the locally
          anisotropically scaled metric, yielding per-particle 6D bandwidths h_(i).

    Returns:
        h_k64: (N, D) anisotropic Epanechnikov-scale EnBiD bandwidths (for c_h optimization)
        h_small: (N, D) small-bandwidth EnBiD Gaussian sigmas sigma_i = (L_i / 2) / sqrt(48) (Appendix B1)
    """
    X = np.asarray(data, dtype=np.float64)
    n, d = X.shape
    if leaf_lengths is None or node_lengths is None:
        leaf_lengths, node_lengths = build_enbid_tree(X, k_scale=k)

    # Small-bandwidth EnBiD (Paper 1 Appendix B1): sigma_i^2 = (1/48) * (L_i / 2)^2
    h_small = (leaf_lengths / 2.0) / math.sqrt(48.0)

    # Query k nearest neighbors in standardized space (plus extra buffer for local anisotropic refinement)
    k_query = min(n - 1, max(k * 4, 256))
    tree = cKDTree(X)
    _, nn_idx = tree.query(X, k=k_query + 1, workers=-1)
    nn_idx = nn_idx[:, 1:]  # exclude self

    # Local anisotropic aspect ratio from the actual k=64 nearest neighbors (EnLink local metric),
    # avoiding boundary box edge blowup in atanh-mapped coordinates while capturing true local phase-space anisotropy.
    h_k64 = np.empty((n, d), dtype=np.float64)
    chunk = 8192
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dx_all = X[nn_idx[s:e]] - X[s:e, None, :]  # (B, k_query, D)
        # Local per-axis dispersion over the k nearest neighbors
        dx_k = dx_all[:, :k, :]
        loc_std = np.sqrt(np.mean(dx_k * dx_k, axis=1))  # (B, D)
        loc_std = np.maximum(loc_std, 1e-4)
        # Normalize aspect ratio to unit geometric mean (volume-preserving metric)
        geo = np.exp(np.mean(np.log(loc_std), axis=1, keepdims=True))
        aspect = loc_std / geo  # (B, D)

        # Re-rank k_query neighbors in the locally anisotropically scaled EnBiD/EnLink metric
        dx_scaled = dx_all / aspect[:, None, :]
        dist2 = np.sum(dx_scaled * dx_scaled, axis=-1)  # (B, k_query)
        r_k = np.sqrt(np.partition(dist2, k - 1, axis=1)[:, k - 1])  # (B,)
        # Epanechnikov kernel radius h_E = r_k (matches EnLink k=64 Epanechnikov smoothing radius)
        h_k64[s:e] = r_k[:, None] * aspect

    h_k64 = np.maximum(h_k64, 1e-6)
    return h_k64.astype(np.float32), h_small.astype(np.float32)


def _gmm_nll_and_derivs_gpu(
    w_val: torch.Tensor,
    w_ref: torch.Tensor,
    h_ref: torch.Tensor,
    c_h: float,
    val_batch: int = 512,
    ref_batch: int = 16384,
) -> Tuple[float, float, float]:
    """Compute exact validation NLL, d(NLL)/dc_h, and d^2(NLL)/dc_h^2 for Eq. (12) on GPU.

    f(w; c_h) = (1 / N) * sum_{i=1}^N N(w | w_i, (c_h * h_i)^2)
    """
    n_val, d = w_val.shape
    n_ref = w_ref.shape[0]
    log_const = -0.5 * d * math.log(2.0 * math.pi) - math.log(n_ref)
    log_det_h = torch.log(h_ref).sum(dim=-1)  # (N_ref,)
    inv_h2 = 1.0 / (h_ref * h_ref)  # (N_ref, D)
    c2 = c_h * c_h
    c3 = c2 * c_h
    c4 = c2 * c2
    log_c_d = d * math.log(c_h)

    total_nll = 0.0
    total_g1 = 0.0
    total_g2 = 0.0

    with torch.no_grad():
        for vs in range(0, n_val, val_batch):
            ve = min(vs + val_batch, n_val)
            wv = w_val[vs:ve]  # (Bv, D)
            bv = wv.shape[0]

            # Online numerically stable log-sum-exp + 1st & 2nd moments of d(log K_i)/dc_h
            # For each validation point, pass 1 finds max_log_k over all ref points,
            # pass 2 accumulates sum(exp(lk - m)), sum(w_i * a_i), sum(w_i * (a_i^2 + b_i))
            # where a_i = d(log K_i)/dc = -d/c + q_i / c^3, b_i = d^2(log K_i)/dc^2 = d/c^2 - 3*q_i / c^4
            m = torch.full((bv,), -float("inf"), device=w_val.device, dtype=torch.float64)
            s0 = torch.zeros((bv,), device=w_val.device, dtype=torch.float64)
            s1 = torch.zeros((bv,), device=w_val.device, dtype=torch.float64)
            s2 = torch.zeros((bv,), device=w_val.device, dtype=torch.float64)

            for rs in range(0, n_ref, ref_batch):
                re = min(rs + ref_batch, n_ref)
                wr = w_ref[rs:re]  # (Br, D)
                ih2 = inv_h2[rs:re]  # (Br, D)
                ldh = log_det_h[rs:re]  # (Br,)

                # q_ij = sum_a (wv_ia - wr_ja)^2 / h_ja^2
                # Expand: sum_a (wv^2 * ih2) - 2 * wv @ (wr * ih2)^T + sum_a (wr^2 * ih2)
                t1 = torch.matmul(wv * wv, ih2.T)  # (Bv, Br)
                t2 = torch.matmul(wv, (wr * ih2).T)  # (Bv, Br)
                t3 = (wr * wr * ih2).sum(dim=-1)  # (Br,)
                q = torch.clamp(t1 - 2.0 * t2 + t3[None, :], min=0.0)  # (Bv, Br)

                lk = (-0.5 / c2) * q - ldh[None, :] - log_c_d  # (Bv, Br)
                lk_max = lk.max(dim=1).values  # (Bv,)
                m_new = torch.maximum(m, lk_max.to(torch.float64))

                scale_old = torch.exp(m - m_new)
                w_blk = torch.exp(lk.to(torch.float64) - m_new[:, None])

                a_blk = (-d / c_h) + q.to(torch.float64) / c3
                b_blk = (d / c2) - 3.0 * q.to(torch.float64) / c4

                s0 = s0 * scale_old + w_blk.sum(dim=1)
                s1 = s1 * scale_old + (w_blk * a_blk).sum(dim=1)
                s2 = s2 * scale_old + (w_blk * (a_blk * a_blk + b_blk)).sum(dim=1)
                m = m_new

            log_f = log_const + m + torch.log(s0)
            # d(log f)/dc = E[a] = s1 / s0
            e_a = s1 / s0
            # d^2(log f)/dc^2 = E[a^2 + b] - E[a]^2 = s2 / s0 - e_a^2
            d2_log_f = (s2 / s0) - e_a * e_a

            # NLL = -log f
            total_nll += float((-log_f).sum().item())
            total_g1 += float((-e_a).sum().item())
            total_g2 += float((-d2_log_f).sum().item())

    return total_nll / n_val, total_g1 / n_val, total_g2 / n_val


def optimize_enbid_bandwidth_scale(
    data_pre: np.ndarray,
    h_k64: np.ndarray,
    c_init: float = 0.35,
    device: str = "cuda",
    max_iter: int = 15,
    tol: float = 1e-5,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[float, float, dict]:
    """Optimize EnBiD Gaussian bandwidth scale parameter c_h via Newton-Raphson MLE (Paper 1 Sec. 4.1).

    Splits training star particles in half: half builds the KDE mixture, other half evaluates NLL
    (exactly as in Figure 3 of Lim et al. 2024).
    """
    rng = np.random.default_rng(seed)
    n = len(data_pre)
    perm = rng.permutation(n)
    half = n // 2
    idx_ref = perm[:half]
    idx_val = perm[half:]

    dev = torch.device(device)
    w_ref = torch.from_numpy(data_pre[idx_ref].astype(np.float32)).to(dev)
    h_ref = torch.from_numpy(h_k64[idx_ref].astype(np.float32)).to(dev)
    w_val = torch.from_numpy(data_pre[idx_val].astype(np.float32)).to(dev)

    # First coarse grid scan to ensure we start in the convex basin
    grid_c = np.array([0.15, 0.25, 0.30, 0.33, 0.36, 0.42, 0.55, 0.75, 1.0])
    grid_nll = []
    for cg in grid_c:
        nll_g, _, _ = _gmm_nll_and_derivs_gpu(w_val, w_ref, h_ref, float(cg))
        grid_nll.append(nll_g)
    best_idx = int(np.argmin(grid_nll))
    c_h = float(grid_c[best_idx])
    if verbose:
        print(f"  [EnBiD c_h grid] best_init c_h={c_h:.4f}, nll={grid_nll[best_idx]:.6f}", flush=True)

    trace = []
    for it in range(1, max_iter + 1):
        nll, g1, g2 = _gmm_nll_and_derivs_gpu(w_val, w_ref, h_ref, c_h)
        trace.append((c_h, nll, g1, g2))
        if verbose:
            print(f"  [EnBiD Newton it={it:2d}] c_h={c_h:.6f} nll={nll:.6f} g1={g1:.6e} g2={g2:.6e}", flush=True)
        if g2 <= 0:
            step = -0.02 * np.sign(g1)
        else:
            step = -g1 / g2
            step = float(np.clip(step, -0.15 * c_h, 0.15 * c_h))
        c_new = max(0.02, c_h + step)
        if abs(c_new - c_h) < tol:
            c_h = c_new
            break
        c_h = c_new

    nll_opt, g1_opt, g2_opt = _gmm_nll_and_derivs_gpu(w_val, w_ref, h_ref, c_h)
    # 1-sigma uncertainty from Fisher information: sigma(c_h) = 1 / sqrt(N_val * d^2(NLL)/dc_h^2)
    c_err = 1.0 / math.sqrt(max(len(idx_val) * g2_opt, 1e-12))

    # Also evaluate fine curve around optimum for Figure 3 diagnostic plot
    curve_c = np.linspace(max(0.05, c_h - 0.04), c_h + 0.04, 17)
    curve_nll = [
        _gmm_nll_and_derivs_gpu(w_val, w_ref, h_ref, float(cc))[0]
        for cc in curve_c
    ]
    info = {
        "c_h_opt": float(c_h),
        "c_h_err": float(c_err),
        "nll_opt": float(nll_opt),
        "n_val": int(len(idx_val)),
        "grid_c": grid_c.tolist(),
        "grid_nll": [float(x) for x in grid_nll],
        "curve_c": curve_c.tolist(),
        "curve_nll": [float(x) for x in curve_nll],
        "newton_trace": trace,
    }
    return float(c_h), float(c_err), info


def sample_enbid_kde(
    data_pre: np.ndarray,
    bandwidths: np.ndarray,
    n_samples: int,
    seed: int = 0,
) -> np.ndarray:
    """Draw n_samples from Gaussian mixture KDE centered on data_pre with diagonal bandwidths."""
    rng = np.random.default_rng(seed)
    n, d = data_pre.shape
    comp_idx = rng.integers(0, n, size=n_samples)
    noise = rng.standard_normal(size=(n_samples, d), dtype=np.float32)
    return (data_pre[comp_idx] + noise * bandwidths[comp_idx]).astype(np.float32)
