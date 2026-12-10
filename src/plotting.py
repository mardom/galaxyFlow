"""Publication-quality diagnostic plots reproducing key figures from both GalaxyFlow papers."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
    }
)


def plot_enbid_bandwidth_curve(info: dict, out_path: str) -> None:
    """Reproduce Paper 1 Figure 3: Validation NLL vs EnBiD bandwidth scale parameter c_h."""
    c_vals = np.asarray(info["curve_c"])
    nlls = np.asarray(info["curve_nll"])
    c_opt = info["c_h_opt"]
    c_err = info["c_h_err"]

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(c_vals, nlls, "k-", lw=2.0, label="Gaussian kernel NLL")
    ax.axvspan(c_opt - 2 * c_err, c_opt + 2 * c_err, color="yellow", alpha=0.5, label=r"$2\sigma$ CI")
    ax.axvspan(c_opt - c_err, c_opt + c_err, color="limegreen", alpha=0.6, label=r"$1\sigma$ CI")
    ax.axvline(0.332, color="black", ls="--", lw=1.2, label="Rule-of-thumb ratio (0.332)")
    ax.axvline(c_opt, color="darkgreen", ls=":", lw=1.2, label=f"Best-fit $c_h = {c_opt:.4f} \\pm {c_err:.4f}$")
    ax.set_xlabel(r"Bandwidth scale parameter $c_h$")
    ax.set_ylabel(f"Negative log-likelihood / {info['n_val']:,}")
    ax.set_title("h277 EnBiD Bandwidth Scale Optimization (Paper 1 Fig. 3)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_v1_marginals_and_pulls(
    test_rv: np.ndarray,
    cnf_rv: np.ndarray,
    enbid_rv: np.ndarray,
    out_path: str,
) -> None:
    """Reproduce Paper 1 Figure 7: 1D Galactocentric marginals + pull distributions."""
    labels = [
        r"$x$ (kpc)",
        r"$y$ (kpc)",
        r"$z$ (kpc)",
        r"$v_x$ (km/s)",
        r"$v_y$ (km/s)",
        r"$v_z$ (km/s)",
    ]
    units = [r"$\mathrm{kpc}^{-1}$"] * 3 + [r"$(\mathrm{km/s})^{-1}$"] * 3
    ranges = [
        (-11.8, -4.4),
        (-3.7, 3.7),
        (-3.7, 3.7),
        (-420, 420),
        (-420, 420),
        (-420, 420),
    ]

    fig = plt.figure(figsize=(13.5, 8.2))
    outer = fig.add_gridspec(2, 3, wspace=0.28, hspace=0.30)

    n_test = len(test_rv)
    n_cnf = len(cnf_rv)
    n_enb = len(enbid_rv)

    for idx in range(6):
        r, c = divmod(idx, 3)
        sub = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1.2], hspace=0.05)
        ax = fig.add_subplot(sub[0])
        ax_pull = fig.add_subplot(sub[1], sharex=ax)

        lo, hi = ranges[idx]
        edges = np.linspace(lo, hi, 45)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bw = edges[1] - edges[0]

        h_t, _ = np.histogram(test_rv[:, idx], bins=edges)
        h_c, _ = np.histogram(cnf_rv[:, idx], bins=edges)
        h_e, _ = np.histogram(enbid_rv[:, idx], bins=edges)

        d_t = h_t / (n_test * bw)
        e_t = np.sqrt(np.maximum(h_t, 1.0)) / (n_test * bw)
        d_c = h_c / (n_cnf * bw)
        e_c = np.sqrt(np.maximum(h_c, 1.0)) / (n_cnf * bw)
        d_e = h_e / (n_enb * bw)
        e_e = np.sqrt(np.maximum(h_e, 1.0)) / (n_enb * bw)

        ax.errorbar(centers, d_t, yerr=e_t, fmt="k+", ms=4, lw=0.9, label="Test star particles", zorder=5)
        ax.step(centers, d_c, where="mid", color="crimson", lw=1.4, label="CNF (GalaxyFlow)")
        ax.step(centers, d_e, where="mid", color="royalblue", ls="--", lw=1.4, label="Optimized EnBiD")
        ax.set_yscale("log")
        ax.set_ylabel(f"Density ({units[idx]})")
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.grid(alpha=0.2)
        if idx == 0:
            ax.legend(frameon=True, fontsize=8)

        # Pull = (star_particles - upsampled) / sigma_combined
        mask = h_t >= 5
        pull_c = (d_t[mask] - d_c[mask]) / np.sqrt(e_t[mask] ** 2 + e_c[mask] ** 2)
        pull_e = (d_t[mask] - d_e[mask]) / np.sqrt(e_t[mask] ** 2 + e_e[mask] ** 2)
        ax_pull.axhline(0.0, color="gray", lw=0.8)
        ax_pull.axhspan(-1, 1, color="gray", alpha=0.12)
        ax_pull.plot(centers[mask], np.clip(pull_c, -4.8, 4.8), "o", color="crimson", ms=2.5, alpha=0.85)
        ax_pull.plot(centers[mask], np.clip(pull_e, -4.8, 4.8), "s", color="royalblue", ms=2.5, alpha=0.75)
        ax_pull.set_ylim(-5, 5)
        ax_pull.set_ylabel("Pull")
        ax_pull.set_xlabel(labels[idx])
        ax_pull.grid(alpha=0.2)

    fig.suptitle("GalaxyFlow 1.0 (h277 Solar Neighborhood): 1D Marginals & Pulls (Paper 1 Fig. 7)", y=0.98)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v1_proper_motion_comparison(
    patch_small_enbid: Tuple[np.ndarray, np.ndarray],
    patch_opt_enbid: Tuple[np.ndarray, np.ndarray],
    patch_cnf: Tuple[np.ndarray, np.ndarray],
    patch_progenitors: Tuple[np.ndarray, np.ndarray],
    out_path: str,
) -> None:
    """Compare proper motion smoothness across Small-BW EnBiD, Optimized EnBiD, and CNF (Paper 1 Figs. 4 & B1)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), sharex=True, sharey=True)
    panels = [
        ("Small-BW EnBiD (blotchy, App. B)", patch_small_enbid, "Greens"),
        ("Optimized EnBiD ($c_h$ MLE)", patch_opt_enbid, "Blues"),
        ("GalaxyFlow 1.0 (CNF)", patch_cnf, "Reds"),
    ]
    bins = [np.linspace(-50, 30, 120), np.linspace(-50, 30, 120)]
    norm = mcolors.LogNorm(vmin=1e-5, vmax=5e-3)

    for ax, (title, (pma, pmd), cmap) in zip(axes, panels):
        h, xe, ye = np.histogram2d(pma, pmd, bins=bins, density=True)
        im = ax.pcolormesh(xe, ye, h.T, cmap=cmap, norm=norm, shading="auto")
        if "Small-BW" in title:
            ax.scatter(
                patch_progenitors[0],
                patch_progenitors[1],
                s=3,
                c="black",
                alpha=0.55,
                label="Progenitor star particles",
            )
            ax.legend(loc="lower left", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(r"$\mu_\alpha^*$ (mas/yr)")
        ax.set_xlim(-50, 30)
        ax.set_ylim(-50, 30)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Density")

    axes[0].set_ylabel(r"$\mu_\delta$ (mas/yr)")
    fig.suptitle(
        r"h277 Proper Motions in $15^\circ$ Patch at $(\alpha,\delta)=(167.47^\circ,-4.2^\circ)$ (Paper 1 Figs. 4 & B1)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v1_icrs_corner(
    cnf_icrs: np.ndarray,
    prog_icrs: np.ndarray,
    out_path: str,
) -> None:
    """Reproduce Paper 1 Figure C1: 6D ICRS corner plot for CNF-upsampled h277 patch + progenitor particles."""
    labels = [
        r"$\alpha$ (deg)",
        r"$\delta$ (deg)",
        r"$d$ (kpc)",
        r"$\mu_\alpha^*$ (mas/yr)",
        r"$\mu_\delta$ (mas/yr)",
        r"$RV$ (km/s)",
    ]
    lims = [
        (152, 183),
        (-20, 12),
        (0.0, 3.55),
        (-50, 30),
        (-50, 30),
        (-250, 450),
    ]
    d = 6
    fig, axes = plt.subplots(d, d, figsize=(11.5, 11.5))
    norm = mcolors.LogNorm(vmin=1e-6, vmax=1e-2)

    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(lims[i][0], lims[i][1], 60)
                ax.hist(cnf_icrs[:, i], bins=bins, density=True, color="firebrick", alpha=0.85)
                ax.set_xlim(lims[i])
                ax.set_yticks([])
            else:
                bx = np.linspace(lims[j][0], lims[j][1], 80)
                by = np.linspace(lims[i][0], lims[i][1], 80)
                h, xe, ye = np.histogram2d(cnf_icrs[:, j], cnf_icrs[:, i], bins=[bx, by])
                h_rel = h / max(len(cnf_icrs), 1)
                ax.pcolormesh(xe, ye, h_rel.T, cmap="Reds", norm=norm, shading="auto")
                ax.scatter(prog_icrs[:, j], prog_icrs[:, i], s=1.0, c="black", alpha=0.45, rasterized=True)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])

            if i == d - 1:
                ax.set_xlabel(labels[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i])
            elif j > 0:
                ax.set_yticklabels([])

    fig.suptitle(
        f"h277 Upsampled by CNF in $15^\\circ$ Patch ({len(prog_icrs)} progenitor particles -> {len(cnf_icrs):,} stars; Paper 1 Fig. C1)",
        y=0.995,
    )
    fig.tight_layout(h_pad=0.15, w_pad=0.15)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v1_classifier_posteriors(
    res_opt: dict,
    res_small: Optional[dict],
    out_path: str,
) -> None:
    """Reproduce Paper 1 Figures 8 & B2: Classifier posterior distributions + test star particles."""
    ncols = 2 if res_small is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 4.6))
    if ncols == 1:
        axes = [axes]

    entries = [("Optimized EnBiD vs. CNF (Paper 1 Fig. 8 / Table C1)", res_opt)]
    if res_small is not None:
        entries.append(("Small-BW EnBiD vs. CNF (Paper 1 Fig. B2)", res_small))

    bins = np.linspace(0.0, 1.0, 51)
    centers = 0.5 * (bins[:-1] + bins[1:])
    bw = bins[1] - bins[0]

    for ax, (title, res) in zip(axes, entries):
        y_val = res["y_val"]
        p_cnf_val = res["probs_val"][:, 1]
        p_cnf_test = res["probs_test"][:, 1]

        ax.hist(p_cnf_val[y_val == 0], bins=bins, density=True, alpha=0.55, color="seagreen", label=res["names"][0])
        ax.hist(p_cnf_val[y_val == 1], bins=bins, density=True, alpha=0.55, color="darkorange", label=res["names"][1])

        ht, _ = np.histogram(p_cnf_test, bins=bins)
        dt = ht / (len(p_cnf_test) * bw)
        et = np.sqrt(np.maximum(ht, 1.0)) / (len(p_cnf_test) * bw)
        mask = ht > 0
        ax.errorbar(centers[mask], dt[mask], yerr=et[mask], fmt="k+", ms=5, lw=1.0, label="Test star particles")

        lp = res["log_posteriors"]
        n0, n1 = res["names"]
        txt = (
            f"AUC = {res['val_auc']:.4f}\n"
            f"LP({n0}) = {lp[n0]:.4f}\n"
            f"LP({n1}) = {lp[n1]:.4f}"
        )
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.set_yscale("log")
        ax.set_xlabel(r"$p(\mathrm{CNF} \mid \vec{r}, \vec{v})$")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_v2_9d_marginals(
    real_x: np.ndarray,
    gen_x: np.ndarray,
    out_path: str,
) -> None:
    """Reproduce Paper 2 Figure 7: 1D marginals of all 9 CFM features + ratio & Poisson error band."""
    # Order matches Paper 2 Fig. 7:
    # Row 0: x, y, z
    # Row 1: vx, vy, vz
    # Row 2: age, [M/H], [Fe/H]
    col_order = [0, 1, 2, 3, 4, 5, 6, 8, 7]
    labels = [
        r"$x$ (kpc)",
        r"$y$ (kpc)",
        r"$z$ (kpc)",
        r"$v_x$ (km/s)",
        r"$v_y$ (km/s)",
        r"$v_z$ (km/s)",
        r"age (Gyr)",
        r"$[\mathrm{M/H}]$",
        r"$[\mathrm{Fe/H}]$",
    ]
    # Axis ranges matching Paper 2 Fig. 7
    ranges = [
        (-30, 30),
        (-30, 30),
        (-10, 10),
        (-350, 350),
        (-350, 350),
        (-350, 350),
        (0.0, 14.0),
        (-2.5, 0.5),
        (-3.5, 0.5),
    ]

    fig = plt.figure(figsize=(12.5, 10.5))
    outer = fig.add_gridspec(3, 3, wspace=0.26, hspace=0.34)
    n_r = len(real_x)
    n_g = len(gen_x)

    for k in range(9):
        row, col = divmod(k, 3)
        sub = outer[row, col].subgridspec(2, 1, height_ratios=[3.0, 1.3], hspace=0.05)
        ax = fig.add_subplot(sub[0])
        ax_rat = fig.add_subplot(sub[1], sharex=ax)

        fidx = col_order[k]
        lo, hi = ranges[k]
        edges = np.linspace(lo, hi, 81)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bw = edges[1] - edges[0]

        hr, _ = np.histogram(real_x[:, fidx], bins=edges)
        hg, _ = np.histogram(gen_x[:, fidx], bins=edges)
        dr = hr / (n_r * bw)
        dg = hg / (n_g * bw)

        ax.step(centers, dr, where="mid", color="black", lw=1.3, label="Particles")
        ax.step(centers, dg, where="mid", color="firebrick", lw=1.2, alpha=0.9, label="CFM")
        ax.set_yscale("log")
        if col == 0:
            ax.set_ylabel("density")
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.grid(alpha=0.2)
        if k == 0:
            ax.legend(frameon=True, fontsize=8.5)

        mask = (hr > 0) & (hg > 0)
        ratio = np.full_like(centers, np.nan)
        rel_err = np.full_like(centers, np.nan)
        ratio[mask] = dg[mask] / dr[mask]
        rel_err[mask] = np.sqrt(1.0 / hr[mask] + 1.0 / hg[mask])

        ax_rat.axhline(1.0, color="gray", lw=0.8, ls="--")
        ax_rat.fill_between(
            centers[mask],
            1.0 - rel_err[mask],
            1.0 + rel_err[mask],
            color="gray",
            alpha=0.35,
            label="Poisson error",
        )
        ax_rat.step(centers[mask], ratio[mask], where="mid", color="firebrick", lw=1.1)
        ax_rat.set_ylim(0.8, 1.2)
        ax_rat.set_xlabel(labels[k])
        if col == 0:
            ax_rat.set_ylabel("ratio")
        ax_rat.grid(alpha=0.2)

    fig.suptitle(
        f"GalaxyFlow 2.0 on h277: {n_r/1e6:.2f}M Held-Out/All Particles vs {n_g/1e6:.2f}M CFM Samples (Paper 2 Fig. 7)",
        y=0.99,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _age_colored_2d_image(
    u: np.ndarray,
    v: np.ndarray,
    age: np.ndarray,
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    vmin_log: float,
    vmax_log: float,
    age_min: float = 2.0,
    age_max: float = 12.0,
) -> np.ndarray:
    """Create Paper 2 style RGB image: intensity = log density, color = mean age (blue young -> red old)."""
    cnt, _, _ = np.histogram2d(u, v, bins=[u_edges, v_edges])
    age_sum, _, _ = np.histogram2d(u, v, bins=[u_edges, v_edges], weights=age)
    mean_age = np.divide(age_sum, cnt, out=np.full_like(age_sum, 0.5 * (age_min + age_max)), where=cnt > 0)

    # Intensity in [0, 1] from log10(count)
    with np.errstate(divide="ignore"):
        log_c = np.log10(np.maximum(cnt, 1e-12))
    intensity = np.clip((log_c - vmin_log) / (vmax_log - vmin_log), 0.0, 1.0)
    intensity = np.where(cnt > 0, intensity, 0.0)

    # Hue from blue (young) -> warm white -> orange/red (old), inspired by Paper 2 Fig. 2
    t = np.clip((mean_age - age_min) / (age_max - age_min), 0.0, 1.0)
    cmap = plt.get_cmap("RdYlBu_r")
    rgb = cmap(t)[..., :3]
    # Modulate brightness by log-density intensity against black background
    img = rgb * intensity[..., None]
    # Transpose so axis 0 is v (y), axis 1 is u (x)
    return np.transpose(img, (1, 0, 2))


def plot_v2_morphology(
    real_x: np.ndarray,
    gen_x: np.ndarray,
    out_path: str,
    r_sun: Tuple[float, float, float] = (-8.122, 0.0, 0.0208),
) -> None:
    """Reproduce Paper 2 Figure 2: Face-on (x, y) and Edge-on (x, z) density colored by stellar age."""
    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.0], wspace=0.18, hspace=0.14)

    xy_edges = np.linspace(-20, 20, 241)
    z_edges = np.linspace(-5, 5, 81)

    # Equalize sample counts via RANDOM subsampling (AHF_particles is radially ordered!)
    rng = np.random.default_rng(42)
    n_eq = min(len(real_x), len(gen_x))
    r_sub = real_x[rng.permutation(len(real_x))[:n_eq]] if len(real_x) > n_eq else real_x
    g_sub = gen_x[rng.permutation(len(gen_x))[:n_eq]] if len(gen_x) > n_eq else gen_x

    vmax_xy = np.log10(max(n_eq / 400.0, 100.0))
    vmin_xy = max(0.0, vmax_xy - 3.5)

    for col, (title, data) in enumerate([("h277 Star Particles", r_sub), ("h277 GalaxyFlow 2.0 (CFM)", g_sub)]):
        ax_xy = fig.add_subplot(gs[0, col])
        img_xy = _age_colored_2d_image(data[:, 0], data[:, 1], data[:, 6], xy_edges, xy_edges, vmin_xy, vmax_xy)
        ax_xy.imshow(img_xy, origin="lower", extent=[-20, 20, -20, 20], aspect="equal")
        ax_xy.scatter([r_sun[0]], [r_sun[1]], s=22, c="red", zorder=5)
        ax_xy.set_title(title)
        ax_xy.set_ylabel(r"$y$ (kpc)")
        ax_xy.set_xlabel(r"$x$ (kpc)")

        ax_xz = fig.add_subplot(gs[1, col], sharex=ax_xy)
        img_xz = _age_colored_2d_image(data[:, 0], data[:, 2], data[:, 6], xy_edges, z_edges, vmin_xy, vmax_xy)
        ax_xz.imshow(img_xz, origin="lower", extent=[-20, 20, -5, 5], aspect="equal")
        ax_xz.scatter([r_sun[0]], [r_sun[2]], s=22, c="red", zorder=5)
        ax_xz.set_ylabel(r"$z$ (kpc)")
        ax_xz.set_xlabel(r"$x$ (kpc)")

    fig.suptitle("h277 Face-on & Edge-on Stellar Distribution Colored by Mean Age (Paper 2 Fig. 2)", y=0.98)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v2_cylindrical_vel(
    real_x: np.ndarray,
    gen_x: np.ndarray,
    out_path: str,
    r_sun: Tuple[float, float, float] = (-8.122, 0.0, 0.0208),
    radius_kpc: float = 2.0,
    prograde_sign: float = 1.0,
) -> None:
    """Reproduce Paper 2 Figure 4: Galactocentric cylindrical velocities (vR, vphi, vz) within 2 kpc of Sun."""
    from coords import galactocentric_to_cylindrical_vel

    rs = np.asarray(r_sun, dtype=np.float64)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))

    vr_edges = np.linspace(-250, 250, 120)
    vp_edges = np.linspace(-150, 350, 120)
    vz_edges = np.linspace(-230, 230, 120)

    rng = np.random.default_rng(42)
    n_eq = min(len(real_x), len(gen_x))
    r_eq = real_x[rng.permutation(len(real_x))[:n_eq]] if len(real_x) > n_eq else real_x
    g_eq = gen_x[rng.permutation(len(gen_x))[:n_eq]] if len(gen_x) > n_eq else gen_x
    datasets = [
        ("h277 Star Particles (< 2 kpc)", r_eq),
        ("h277 GalaxyFlow 2.0 CFM (< 2 kpc)", g_eq),
    ]

    for row, (row_title, data) in enumerate(datasets):
        d_sun = np.linalg.norm(data[:, 0:3] - rs[None, :], axis=-1)
        m = d_sun <= radius_kpc
        sub = data[m]
        vR, vphi, vz = galactocentric_to_cylindrical_vel(sub[:, 0:3], sub[:, 3:6], prograde_sign=prograde_sign)
        age = sub[:, 6]

        vmax = np.log10(max(len(sub) / 250.0, 20.0))
        vmin = max(0.0, vmax - 2.8)

        specs = [
            (vR, vphi, vr_edges, vp_edges, r"$v_R$ (km/s)", r"$v_\phi$ (km/s)"),
            (vR, vz, vr_edges, vz_edges, r"$v_R$ (km/s)", r"$v_z$ (km/s)"),
            (vphi, vz, vp_edges, vz_edges, r"$v_\phi$ (km/s)", r"$v_z$ (km/s)"),
        ]
        for col, (u, v, ue, ve, xl, yl) in enumerate(specs):
            ax = axes[row, col]
            img = _age_colored_2d_image(u, v, age, ue, ve, vmin, vmax)
            ax.imshow(img, origin="lower", extent=[ue[0], ue[-1], ve[0], ve[-1]], aspect="auto")
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            if col == 1:
                ax.set_title(f"{row_title} (N={len(sub):,})")

    fig.suptitle("h277 Solar-Neighborhood (< 2 kpc) Cylindrical Velocity Distributions (Paper 2 Fig. 4)", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v2_age_metallicity(
    real_x: np.ndarray,
    gen_x: np.ndarray,
    out_path: str,
) -> None:
    """Reproduce Paper 2 Figure 6: [M/H] metallicity vs age (Gyr)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    age_edges = np.linspace(0.0, 14.0, 160)
    mh_edges = np.linspace(-2.5, 0.5, 160)

    rng = np.random.default_rng(42)
    n_eq = min(len(real_x), len(gen_x))
    r_eq = real_x[rng.permutation(len(real_x))[:n_eq]] if len(real_x) > n_eq else real_x
    g_eq = gen_x[rng.permutation(len(gen_x))[:n_eq]] if len(gen_x) > n_eq else gen_x
    vmax = np.log10(max(n_eq / 1000.0, 100.0))
    vmin = max(0.0, vmax - 3.2)

    for ax, (title, data) in zip(
        axes,
        [("h277 Star Particles", r_eq), ("h277 GalaxyFlow 2.0 (CFM)", g_eq)],
    ):
        img = _age_colored_2d_image(data[:, 6], data[:, 8], data[:, 6], age_edges, mh_edges, vmin, vmax)
        ax.imshow(img, origin="lower", extent=[0, 14, -2.5, 0.5], aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("age (Gyr)")
    axes[0].set_ylabel(r"$[\mathrm{M/H}]$")

    fig.suptitle("h277 Age–Metallicity Distribution (Paper 2 Fig. 6)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
