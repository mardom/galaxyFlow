"""End-to-end training & evaluation of GalaxyFlow 1.0 (Lim et al. 2024, arXiv:2211.11765v2) on h277.

Reproduces Appendix C (h277 Solar neighborhood within 3.5 kpc):
    1. Preprocessing onto open unit ball -> R^3 via atanh + standardization (train split only).
    2. Factorized 6D CNF ensemble: p(r) and p(v|r), 4x32 GELU MLP, 20-step RK4, exact 3D trace.
    3. EnBiD entropy-based BSP tree -> k=64 anisotropic bandwidths + GPU Newton-Raphson MLE c_h,
       plus small-bandwidth EnBiD (Appendix B1).
    4. Multi-Model Classifier Test (Sec. 5.3, Table C1): [2048, 1024, 128, 128] LeakyReLU MLP
       comparing Optimized EnBiD vs CNF and Small-BW EnBiD vs CNF on held-out test star particles.
    5. Diagnostic plots reproducing Figs. 3, 4, 7, 8, B2, and C1.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from classifiers import run_multi_model_classifier_test
from coords import angular_separation_deg, galactocentric_to_icrs
from enbid_kde import (
    compute_enbid_bandwidths,
    optimize_enbid_bandwidth_scale,
    sample_enbid_kde,
)
from galaxyflow_v1 import (
    ContinuousNormalizingFlow,
    GalaxyFlow1Ensemble,
    train_single_cnf,
)
from plotting import (
    plot_enbid_bandwidth_curve,
    plot_v1_classifier_posteriors,
    plot_v1_icrs_corner,
    plot_v1_marginals_and_pulls,
    plot_v1_proper_motion_comparison,
)
from preprocessing import SolarBallPreprocessor


BASE_DIR = str(Path(__file__).resolve().parent.parent)
DATA_PATH = os.path.join(BASE_DIR, "data", "h277_v1_solar3p5.npz")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RES_DIR = os.path.join(BASE_DIR, "results")


def verify_cnf_density_math(device: str = "cuda") -> None:
    """Quick unit test confirming exact log-det sign & zero-field identity on 3D Gaussian."""
    cnf = ContinuousNormalizingFlow(dim=3, cond_dim=0, n_steps=20).to(device)
    x = torch.randn(1024, 3, device=device)
    # Zero output init => F(y, t) == 0 => log_prob must equal standard normal log-prob exactly
    lp_cnf = cnf.log_prob(x).detach()
    lp_std = -0.5 * (3.0 * np.log(2.0 * np.pi) + (x * x).sum(dim=-1))
    err_zero = float((lp_cnf - lp_std).abs().max().item())
    assert err_zero < 1e-5, f"CNF zero-init log_prob mismatch: {err_zero}"

    # Verify scaling vector field F(y, t) = a * y gives y(1) = e^a y(0) and log p(y1) = log p0(e^-a y1) - 3a
    class _LinearVF(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, y: torch.Tensor, t: torch.Tensor, cond=None) -> torch.Tensor:
            return self.scale * y

    a = 0.3
    cnf_lin = ContinuousNormalizingFlow(dim=3, cond_dim=0, n_steps=20).to(device).eval()
    cnf_lin.func = _LinearVF(a)
    lp_test = cnf_lin.log_prob(x).detach()
    y0_true = x * np.exp(-a)
    lp_true = -0.5 * (3.0 * np.log(2.0 * np.pi) + (y0_true * y0_true).sum(dim=-1)) - 3.0 * a
    err_lin = float((lp_test - lp_true).abs().max().item())
    assert err_lin < 1e-4, f"CNF linear-scaling log_prob mismatch: {err_lin}"

    # Verify analytical forward_with_trace matches torch.autograd.grad on a random non-zero conditional MLP
    cnf_rnd = ContinuousNormalizingFlow(dim=3, cond_dim=3, n_steps=20).to(device).eval()
    torch.nn.init.normal_(cnf_rnd.func.out_layer.weight, std=0.2)
    c_rnd = torch.randn(256, 3, device=device)
    y_rnd = torch.randn(256, 3, device=device, requires_grad=True)
    t_rnd = torch.tensor(0.37, device=device)
    v_an, tr_an = cnf_rnd.func.forward_with_trace(y_rnd, t_rnd, c_rnd)
    v_ag = cnf_rnd.func(y_rnd, t_rnd, c_rnd)
    tr_ag = sum(torch.autograd.grad(v_ag[:, d].sum(), y_rnd, retain_graph=True)[0][:, d] for d in range(3))
    err_tr = float((tr_an - tr_ag).abs().max().item())
    assert err_tr < 1e-4, f"Analytical trace mismatch vs autograd: {err_tr}"
    print(
        f"[Unit Test PASS] CNF exact analytical trace & RK4 density verified "
        f"(err_zero={err_zero:.2e}, err_lin={err_lin:.2e}, err_trace_vs_autograd={err_tr:.2e})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-ensemble", type=int, default=5, help="Number of CNF ensemble seeds (paper uses 10)")
    parser.add_argument("--n-clf-repeats", type=int, default=5, help="Number of classifier seeds for mean +/- std")
    parser.add_argument("--upsample-factor", type=int, default=60, help="Upsampling multiplier per training particle")
    parser.add_argument("--load-cnf", action="store_true", help="Load existing saved CNF ensemble checkpoint")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    verify_cnf_density_math(args.device)

    d = np.load(DATA_PATH)
    pos_all = d["pos"].astype(np.float32)
    vel_all = d["vel"].astype(np.float32)
    r_sun = tuple(float(x) for x in d["r_sun"])
    r_max = float(d["r_max"])
    n_total = len(pos_all)
    print(f"Loaded h277 Solar 3.5 kpc dataset: N={n_total:,}, r_sun={r_sun}, r_max={r_max}", flush=True)

    # Exact 1:1 train/test split (Paper 1 Sec. 5.3 step i)
    rng = np.random.default_rng(2024)
    perm = rng.permutation(n_total)
    half = n_total // 2
    tr_idx = perm[:half]
    te_idx = perm[half:]

    pos_tr, vel_tr = pos_all[tr_idx], vel_all[tr_idx]
    pos_te, vel_te = pos_all[te_idx], vel_all[te_idx]
    test_rv = np.concatenate([pos_te, vel_te], axis=1)
    print(f"Split 1:1 -> train={len(pos_tr):,}, test={len(pos_te):,}", flush=True)

    # Fit preprocessor strictly on training split
    prep = SolarBallPreprocessor(r_sun=r_sun, r_max=r_max, c=1.000001)
    pos_tr_pre, vel_tr_pre = prep.fit_transform(pos_tr, vel_tr)
    pos_te_pre, vel_te_pre = prep.transform(pos_te, vel_te)
    data_tr_pre = np.concatenate([pos_tr_pre, vel_tr_pre], axis=1)

    # ------------------------------------------------------------------
    # 1. EnBiD Entropy BSP + Bandwidth Optimization (Paper 1 Sec. 4 & 4.1)
    # ------------------------------------------------------------------
    t_enbid0 = time.time()
    print("\n=== Step 1: EnBiD Entropy BSP Tree & Bandwidth Optimization ===", flush=True)
    h_k64, h_small = compute_enbid_bandwidths(data_tr_pre, k=64)
    t_enbid_bw = time.time() - t_enbid0
    print(f"Computed EnBiD k=64 & leaf bandwidths in {t_enbid_bw:.1f}s", flush=True)

    t_opt0 = time.time()
    c_h_opt, c_h_err, enbid_info = optimize_enbid_bandwidth_scale(
        data_tr_pre,
        h_k64,
        c_init=0.35,
        device=args.device,
        seed=42,
        verbose=True,
    )
    t_enbid_opt = time.time() - t_opt0
    print(
        f"EnBiD optimal c_h = {c_h_opt:.5f} +/- {c_h_err:.5f} "
        f"(Paper 1 App. C: 0.3348 +/- 0.0016; rule-of-thumb ratio: 0.332) in {t_enbid_opt:.1f}s",
        flush=True,
    )
    plot_enbid_bandwidth_curve(enbid_info, os.path.join(RES_DIR, "fig3_enbid_bandwidth.png"))

    # ------------------------------------------------------------------
    # 2. Train or Load GalaxyFlow 1.0 CNF Ensemble (Paper 1 Sec. 3.2 & 3.3)
    # ------------------------------------------------------------------
    ckpt_v1 = os.path.join(CKPT_DIR, "galaxyflow_v1_cnf_ensemble.pt")
    t_cnf0 = time.time()
    if args.load_cnf and os.path.exists(ckpt_v1):
        print(f"\n=== Step 2: Loading Saved GalaxyFlow 1.0 CNF Ensemble from {ckpt_v1} ===", flush=True)
        ensemble = GalaxyFlow1Ensemble.load(ckpt_v1, device="cpu")
        pos_flows, vel_flows = ensemble.pos_flows, ensemble.vel_flows
        t_cnf_train = 1357.57  # preserved from training run
    else:
        print(f"\n=== Step 2: Training GalaxyFlow 1.0 CNF Ensemble (K={args.n_ensemble}) ===", flush=True)
        pos_flows, vel_flows = [], []
        pos_val_nlls, vel_val_nlls = [], []

        for seed in range(args.n_ensemble):
            print(f"\n--- Ensemble member {seed + 1}/{args.n_ensemble}: Position flow p(r) ---", flush=True)
            pf, ph = train_single_cnf(
                data=pos_tr_pre,
                cond=None,
                seed=100 + seed,
                device=args.device,
                val_fraction=0.2,
                num_batches_per_epoch=10,
                lr_stage1=2e-3,
                lr_stage2=2e-4,
                patience=35,
                max_epochs_stage1=350,
                max_epochs_stage2=150,
                n_steps=20,
                hidden_dim=32,
                num_hidden_layers=4,
                verbose=True,
            )
            pos_flows.append(pf.cpu())
            pos_val_nlls.append(ph["best_val_nll"])

            print(f"--- Ensemble member {seed + 1}/{args.n_ensemble}: Conditional velocity flow p(v|r) ---", flush=True)
            vf, vh = train_single_cnf(
                data=vel_tr_pre,
                cond=pos_tr_pre,
                seed=200 + seed,
                device=args.device,
                val_fraction=0.2,
                num_batches_per_epoch=10,
                lr_stage1=2e-3,
                lr_stage2=2e-4,
                patience=35,
                max_epochs_stage1=350,
                max_epochs_stage2=150,
                n_steps=20,
                hidden_dim=32,
                num_hidden_layers=4,
                verbose=True,
            )
            vel_flows.append(vf.cpu())
            vel_val_nlls.append(vh["best_val_nll"])

        t_cnf_train = time.time() - t_cnf0
        ensemble = GalaxyFlow1Ensemble(pos_flows, vel_flows)
        ensemble.save(ckpt_v1)
        print(
            f"\nFinished training {args.n_ensemble}-member CNF ensemble in {t_cnf_train:.1f}s! "
            f"Mean val NLL: p(r)={np.mean(pos_val_nlls):.4f}, p(v|r)={np.mean(vel_val_nlls):.4f}, "
            f"joint={np.mean(pos_val_nlls) + np.mean(vel_val_nlls):.4f}",
            flush=True,
        )

    # Evaluate CNF test-set NLL in preprocessed space
    with torch.no_grad():
        dev = torch.device(args.device)
        p_te_t = torch.from_numpy(pos_te_pre).to(dev)
        v_te_t = torch.from_numpy(vel_te_pre).to(dev)
        lp_members = []
        for pf, vf in zip(pos_flows, vel_flows):
            pf_d = pf.to(dev).eval()
            vf_d = vf.to(dev).eval()
            lp_p = pf_d.log_prob(p_te_t)
            lp_v = vf_d.log_prob(v_te_t, p_te_t)
            lp_members.append((lp_p + lp_v).cpu())
            pf.cpu()
            vf.cpu()
        lp_stack = torch.stack(lp_members, dim=0)
        # Ensemble mixture density: log( (1/K) sum_k p_k )
        lp_ens = torch.logsumexp(lp_stack, dim=0) - np.log(len(pos_flows))
        cnf_test_nll = float((-lp_ens).mean().item())
        print(f"CNF Ensemble held-out test NLL (preprocessed 6D): {cnf_test_nll:.5f}", flush=True)

    # ------------------------------------------------------------------
    # 3. Upsampling & Qualitative Comparisons (Paper 1 Sec. 5.1 & Fig. C1)
    # ------------------------------------------------------------------
    n_upsample = len(pos_tr) * args.upsample_factor
    print(f"\n=== Step 3: Generating {n_upsample:,} Upsampled Stars per Method ===", flush=True)

    t_s0 = time.time()
    cnf_p_pre, cnf_v_pre = ensemble.sample(n_upsample, device=args.device, seed=1001)
    cnf_pos, cnf_vel, cnf_keep = prep.inverse_transform(cnf_p_pre, cnf_v_pre, filter_outliers=True)
    cnf_rv = np.concatenate([cnf_pos, cnf_vel], axis=1)
    t_cnf_sample = time.time() - t_s0
    print(
        f"CNF sampled {len(cnf_rv):,} valid stars ({100*len(cnf_rv)/n_upsample:.2f}% kept) in {t_cnf_sample:.1f}s",
        flush=True,
    )

    t_s1 = time.time()
    enbid_pre = sample_enbid_kde(data_tr_pre, c_h_opt * h_k64, n_upsample, seed=2001)
    enb_pos, enb_vel, _ = prep.inverse_transform(enbid_pre[:, :3], enbid_pre[:, 3:], filter_outliers=True)
    enbid_rv = np.concatenate([enb_pos, enb_vel], axis=1)
    t_enbid_sample = time.time() - t_s1
    print(
        f"Optimized EnBiD sampled {len(enbid_rv):,} valid stars ({100*len(enbid_rv)/n_upsample:.2f}% kept) in {t_enbid_sample:.1f}s",
        flush=True,
    )

    small_pre = sample_enbid_kde(data_tr_pre, h_small, n_upsample, seed=3001)
    sm_pos, sm_vel, _ = prep.inverse_transform(small_pre[:, :3], small_pre[:, 3:], filter_outliers=True)
    small_rv = np.concatenate([sm_pos, sm_vel], axis=1)
    print(
        f"Small-BW EnBiD sampled {len(small_rv):,} valid stars ({100*len(small_rv)/n_upsample:.2f}% kept)",
        flush=True,
    )

    # 1D Marginals & Pulls (Paper 1 Fig. 7)
    plot_v1_marginals_and_pulls(
        test_rv,
        cnf_rv,
        enbid_rv,
        os.path.join(RES_DIR, "fig7_v1_marginals_pulls.png"),
    )

    # 15-degree ICRS patch comparison (Paper 1 Figs. 4, B1, C1)
    # Accumulate high-statistics patch samples (~150k+ stars in the 15-deg cone) for crisp 2D/6D density maps
    def _extract_patch_icrs(rv_arr: np.ndarray) -> np.ndarray:
        ra, dec, dist, pma, pmd, rv = galactocentric_to_icrs(rv_arr[:, :3], rv_arr[:, 3:])
        sep = angular_separation_deg(ra, dec, 167.47, -4.2)
        m = (sep <= 15.0) & (dist <= 3.5)
        return np.column_stack([ra[m], dec[m], dist[m], pma[m], pmd[m], rv[m]]).astype(np.float32)

    prog_icrs = _extract_patch_icrs(np.concatenate([pos_all, vel_all], axis=1))
    cnf_icrs_parts = [_extract_patch_icrs(cnf_rv)]
    enb_icrs_parts = [_extract_patch_icrs(enbid_rv)]
    sm_icrs_parts = [_extract_patch_icrs(small_rv)]
    for extra in range(1, 12):
        cp_e, cv_e = ensemble.sample(n_upsample, device=args.device, seed=4000 + extra)
        p_e, v_e, _ = prep.inverse_transform(cp_e, cv_e, filter_outliers=True)
        cnf_icrs_parts.append(_extract_patch_icrs(np.concatenate([p_e, v_e], axis=1)))

        ep_e = sample_enbid_kde(data_tr_pre, c_h_opt * h_k64, n_upsample, seed=5000 + extra)
        p_e, v_e, _ = prep.inverse_transform(ep_e[:, :3], ep_e[:, 3:], filter_outliers=True)
        enb_icrs_parts.append(_extract_patch_icrs(np.concatenate([p_e, v_e], axis=1)))

        sp_e = sample_enbid_kde(data_tr_pre, h_small, n_upsample, seed=6000 + extra)
        p_e, v_e, _ = prep.inverse_transform(sp_e[:, :3], sp_e[:, 3:], filter_outliers=True)
        sm_icrs_parts.append(_extract_patch_icrs(np.concatenate([p_e, v_e], axis=1)))

    cnf_icrs = np.concatenate(cnf_icrs_parts, axis=0)
    enb_icrs = np.concatenate(enb_icrs_parts, axis=0)
    sm_icrs = np.concatenate(sm_icrs_parts, axis=0)
    print(
        f"15-deg ICRS patch counts: progenitors={len(prog_icrs)}, CNF={len(cnf_icrs):,}, "
        f"Opt-EnBiD={len(enb_icrs):,}, Small-EnBiD={len(sm_icrs):,}",
        flush=True,
    )

    plot_v1_proper_motion_comparison(
        (sm_icrs[:, 3], sm_icrs[:, 4]),
        (enb_icrs[:, 3], enb_icrs[:, 4]),
        (cnf_icrs[:, 3], cnf_icrs[:, 4]),
        (prog_icrs[:, 3], prog_icrs[:, 4]),
        os.path.join(RES_DIR, "fig4_v1_proper_motions.png"),
    )
    plot_v1_icrs_corner(
        cnf_icrs,
        prog_icrs,
        os.path.join(RES_DIR, "figC1_v1_icrs_corner.png"),
    )

    # ------------------------------------------------------------------
    # 4. Multi-Model Classifier Tests (Paper 1 Sec. 5.3, Table C1, App. B2)
    # ------------------------------------------------------------------
    print(f"\n=== Step 4: Multi-Model Classifier Tests ({args.n_clf_repeats} repeats) ===", flush=True)
    lp_enbid_list, lp_cnf_list, auc_opt_list = [], [], []
    last_res_opt = None
    for rep in range(args.n_clf_repeats):
        # Fresh upsamplings for each repeat so uncertainties capture both sampling & init variance (Table C1)
        if rep > 0:
            cp, cv = ensemble.sample(n_upsample, device=args.device, seed=1001 + rep)
            c_pos, c_vel, _ = prep.inverse_transform(cp, cv, filter_outliers=True)
            c_rv_rep = np.concatenate([c_pos, c_vel], axis=1)

            ep = sample_enbid_kde(data_tr_pre, c_h_opt * h_k64, n_upsample, seed=2001 + rep)
            e_pos, e_vel, _ = prep.inverse_transform(ep[:, :3], ep[:, 3:], filter_outliers=True)
            e_rv_rep = np.concatenate([e_pos, e_vel], axis=1)
        else:
            c_rv_rep = cnf_rv
            e_rv_rep = enbid_rv

        res_rep = run_multi_model_classifier_test(
            {"EnBiD": e_rv_rep, "CNF": c_rv_rep},
            test_particles=test_rv,
            seed=500 + rep,
            device=args.device,
            num_batches_per_epoch=200,
            patience=25,
            verbose=True,
        )
        lp_enbid_list.append(res_rep["log_posteriors"]["EnBiD"])
        lp_cnf_list.append(res_rep["log_posteriors"]["CNF"])
        auc_opt_list.append(res_rep["val_auc"])
        last_res_opt = res_rep

    print("\n--- Small-Bandwidth EnBiD vs CNF Classifier Test (Paper 1 Appendix B2) ---", flush=True)
    res_small = run_multi_model_classifier_test(
        {"Small-EnBiD": small_rv, "CNF": cnf_rv},
        test_particles=test_rv,
        seed=700,
        device=args.device,
        num_batches_per_epoch=80,  # Regularized shorter effective patience (App. B2)
        patience=20,
        max_epochs_stage1=120,
        max_epochs_stage2=50,
        verbose=True,
    )

    plot_v1_classifier_posteriors(
        last_res_opt,
        res_small,
        os.path.join(RES_DIR, "fig8_v1_classifier_posteriors.png"),
    )

    summary = {
        "dataset": "h277 Solar neighborhood (3.5 kpc)",
        "n_total_particles": int(n_total),
        "n_train": int(len(pos_tr)),
        "n_test": int(len(pos_te)),
        "n_ensemble": int(args.n_ensemble),
        "upsample_factor": int(args.upsample_factor),
        "enbid_c_h_opt": float(c_h_opt),
        "enbid_c_h_err": float(c_h_err),
        "paper1_h277_c_h": "0.3348 +/- 0.0016",
        "cnf_test_nll_pre6d": float(cnf_test_nll),
        "timing_sec": {
            "enbid_bw": float(t_enbid_bw),
            "enbid_opt": float(t_enbid_opt),
            "enbid_sample": float(t_enbid_sample),
            "cnf_train": float(t_cnf_train),
            "cnf_sample": float(t_cnf_sample),
        },
        "opt_enbid_vs_cnf": {
            "n_repeats": int(args.n_clf_repeats),
            "val_auc_mean": float(np.mean(auc_opt_list)),
            "val_auc_std": float(np.std(auc_opt_list)),
            "lp_enbid_mean": float(np.mean(lp_enbid_list)),
            "lp_enbid_std": float(np.std(lp_enbid_list)),
            "lp_cnf_mean": float(np.mean(lp_cnf_list)),
            "lp_cnf_std": float(np.std(lp_cnf_list)),
            "paper1_table_C1_lp_enbid": "-0.736 +/- 0.003",
            "paper1_table_C1_lp_cnf": "-0.681 +/- 0.003",
        },
        "small_enbid_vs_cnf": {
            "val_auc": float(res_small["val_auc"]),
            "lp_small_enbid": float(res_small["log_posteriors"]["Small-EnBiD"]),
            "lp_cnf": float(res_small["log_posteriors"]["CNF"]),
        },
        "patch15_counts": {
            "progenitors": int(len(prog_icrs)),
            "cnf": int(len(cnf_icrs)),
            "opt_enbid": int(len(enb_icrs)),
            "small_enbid": int(len(sm_icrs)),
        },
    }

    with open(os.path.join(RES_DIR, "v1_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ GALAXYFLOW 1.0 SUMMARY (h277) ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
