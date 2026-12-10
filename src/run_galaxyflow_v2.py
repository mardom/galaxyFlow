"""End-to-end training & evaluation of GalaxyFlow 2.0 (ClearPotential 2026, arXiv:2612.13932v1) on h277.

Reproduces Section 3.1, Section 3.2, and Figures 2, 4, 6, 7:
    1. Full h277 galaxy (~7.35M star particles), 9D vector (x, y, z, vx, vy, vz, age, [Fe/H], [M/H]).
    2. 90% train / 10% validation split, strict fit-on-train preprocessing:
       - x -> asinh(r / 1 kpc) * x_hat
       - [Fe/H] -> log10(0.45 - [Fe/H])
       - age -> uniform timestep smearing -> empirical CDF -> N(0, 1) (inverse floors to grid)
       - zero mean, unit variance standardization across all 9 features.
    3. Conditional Flow Matching (CFM): 4-block ResNet (3x512 SiLU per block), 16 time Fourier features,
       64 age Fourier frequencies, AdamW lr=3e-4 with cosine annealing, batch size 16,384.
    4. Fixed-step RK4 sampling (dt=0.01, 100 steps) + inverse preprocessing.
    5. Quantitative validation:
       - Two-sample Residual MLP Classifier Test on all 5 feature subsets (target ROC AUC ~ 0.500 +/- 0.001)
       - 1D marginal Wasserstein/KS distances & bin ratio statistics across all 9 features
       - Publication-quality plots matching Figs. 2, 4, 6, and 7.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

from classifiers import run_two_sample_classifier_test
from galaxyflow_v2 import GalaxyFlow2CFM, train_galaxyflow2_cfm
from plotting import (
    plot_v2_9d_marginals,
    plot_v2_age_metallicity,
    plot_v2_cylindrical_vel,
    plot_v2_morphology,
)
from preprocessing import GalaxyFlow2Preprocessor


BASE_DIR = str(Path(__file__).resolve().parent.parent)
DATA_PATH = os.path.join(BASE_DIR, "data", "h277_v2_full.npz")
SHARDS_GLOB = os.path.join(BASE_DIR, "data", "h277_v2_shards", "h277_v2_part_*.npz")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RES_DIR = os.path.join(BASE_DIR, "results")


def load_h277_v2_dataset() -> tuple[np.ndarray, list[str]]:
    """Load full h277 9D dataset from single npz or automatically reassemble GitHub-sized shards."""
    if os.path.exists(DATA_PATH):
        d = np.load(DATA_PATH)
        return d["X"].astype(np.float32), [str(s) for s in d["feature_names"]]
    shard_paths = sorted(glob.glob(SHARDS_GLOB))
    if not shard_paths:
        raise FileNotFoundError(
            f"Neither {DATA_PATH} nor shards matching {SHARDS_GLOB} found. "
            "Run scripts/download_h277.sh and src/extract_h277.py first."
        )
    xs = []
    fnames = None
    for sp in shard_paths:
        sd = np.load(sp)
        xs.append(sd["X"].astype(np.float32))
        if fnames is None:
            fnames = [str(s) for s in sd["feature_names"]]
    return np.concatenate(xs, axis=0), fnames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=350, help="Number of CFM training epochs")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-samples", type=int, default=10_000_000, help="Number of synthetic stars to generate")
    parser.add_argument("--clf-samples", type=int, default=500_000, help="Samples per class for two-sample classifier")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    X_all, feature_names = load_h277_v2_dataset()
    n_total = len(X_all)
    print(f"Loaded h277 full galaxy dataset: N={n_total:,}, features={feature_names}", flush=True)

    # Exact 90% train / 10% validation split (Paper 2 Sec. 3.1)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    n_val = int(0.10 * n_total)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr_raw = X_all[tr_idx]
    X_val_raw = X_all[val_idx]
    print(f"Split 90/10 -> train={len(X_tr_raw):,}, val={len(X_val_raw):,}", flush=True)

    # Strict fit-on-train preprocessing (Paper 2 Sec. 3.1)
    t_p0 = time.time()
    prep = GalaxyFlow2Preprocessor(feh_c=0.45, smear_age=True, cdf_knots=16384)
    X_tr_pre = prep.fit_transform(X_tr_raw, seed=args.seed)
    X_val_pre = prep.transform(X_val_raw, seed=args.seed + 10)
    print(
        f"Preprocessed 9D features in {time.time() - t_p0:.1f}s "
        f"(feh_c={prep.feh_c:.3f}, age_grid_size={len(prep.age_grid):,}, "
        f"median_dt={prep.age_step_median*1000:.3f} Myr)",
        flush=True,
    )

    # Sanity check invertibility of preprocessor on validation subset
    roundtrip = prep.inverse_transform(X_val_pre[:50000], floor_age=True)
    max_pos_err = float(np.abs(roundtrip[:, :3] - X_val_raw[:50000, :3]).max())
    max_vel_err = float(np.abs(roundtrip[:, 3:6] - X_val_raw[:50000, 3:6]).max())
    med_age_err = float(np.median(np.abs(roundtrip[:, 6] - X_val_raw[:50000, 6])))
    max_feh_err = float(np.abs(roundtrip[:, 7] - X_val_raw[:50000, 7]).max())
    print(
        f"[Preprocessor Roundtrip Check] max_pos_err={max_pos_err:.2e} kpc, "
        f"max_vel_err={max_vel_err:.2e} km/s, med_age_err={med_age_err:.2e} Gyr, max_feh_err={max_feh_err:.2e}",
        flush=True,
    )

    # Save preprocessor state
    np.savez(os.path.join(CKPT_DIR, "galaxyflow_v2_preprocessor.npz"), **prep.state_dict())

    # ------------------------------------------------------------------
    # Train GalaxyFlow 2.0 CFM model
    # ------------------------------------------------------------------
    print(
        f"\n=== Training GalaxyFlow 2.0 CFM (epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}) ===",
        flush=True,
    )
    ckpt_path = os.path.join(CKPT_DIR, "galaxyflow_v2_cfm.pt")
    t_tr0 = time.time()
    model, history = train_galaxyflow2_cfm(
        x_train=X_tr_pre,
        x_val=X_val_pre,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        width=512,
        num_blocks=4,
        time_fourier_freqs=16,
        age_fourier_freqs=64,
        seed=args.seed,
        device=args.device,
        checkpoint_path=ckpt_path,
        use_bf16=True,
        verbose=True,
    )
    t_train = time.time() - t_tr0
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Finished CFM training ({n_params:,} params) in {t_train:.1f}s "
        f"(final train_mse={history['train_loss'][-1]:.6f}, best val_mse={min(history['val_loss']):.6f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Sample synthetic stars using fixed-step RK4 (dt = 0.01)
    # ------------------------------------------------------------------
    print(f"\n=== Sampling {args.n_samples:,} Synthetic Stars with RK4 (dt=0.01, 100 steps) ===", flush=True)
    t_s0 = time.time()
    Z_gen = model.sample(
        n_samples=args.n_samples,
        dt=0.01,
        batch_size=131072,
        device=torch.device(args.device),
        seed=args.seed + 100,
        use_amp=True,
    )
    t_ode = time.time() - t_s0
    us_per_star = (t_ode / args.n_samples) * 1e6
    X_gen = prep.inverse_transform(Z_gen, floor_age=True)
    print(
        f"Generated {len(X_gen):,} stars in {t_ode:.2f}s ({us_per_star:.2f} us/star; "
        f"Paper 2 A100 ref: ~80 us/star)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Quantitative evaluation 1: Marginal distribution metrics (all 9 features)
    # ------------------------------------------------------------------
    print("\n=== Quantitative Marginal Comparison (Held-Out Validation vs CFM) ===", flush=True)
    marginal_stats = {}
    rng_eval = np.random.default_rng(999)
    g_eval = X_gen[rng_eval.permutation(len(X_gen))[: len(X_val_raw)]]
    for i, fname in enumerate(feature_names):
        r_col = X_val_raw[:, i].astype(np.float64)
        g_col = g_eval[:, i].astype(np.float64)
        ks_stat, _ = ks_2samp(r_col[:200000], g_col[:200000])
        w1 = float(wasserstein_distance(r_col[:200000], g_col[:200000]))
        marginal_stats[fname] = {
            "real_mean": float(r_col.mean()),
            "gen_mean": float(g_col.mean()),
            "real_std": float(r_col.std()),
            "gen_std": float(g_col.std()),
            "real_q10_q50_q90": [float(x) for x in np.percentile(r_col, [10, 50, 90])],
            "gen_q10_q50_q90": [float(x) for x in np.percentile(g_col, [10, 50, 90])],
            "ks_stat": float(ks_stat),
            "wasserstein_1": w1,
        }
        print(
            f"  {fname:6s}: mean {r_col.mean():8.3f} vs {g_col.mean():8.3f} | "
            f"std {r_col.std():7.3f} vs {g_col.std():7.3f} | KS={ks_stat:.4f} | W1={w1:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Quantitative evaluation 2: Paper 2 Sec. 3.2 Two-Sample Classifier Test
    # ------------------------------------------------------------------
    print("\n=== Paper 2 Sec. 3.2 Two-Sample Residual MLP Classifier Tests (Held-Out Val vs CFM) ===", flush=True)
    subsets = [
        ("positions_only", [0, 1, 2]),
        ("velocities_only", [3, 4, 5]),
        ("age_metallicities", [6, 7, 8]),
        ("pos_and_vel_6D", [0, 1, 2, 3, 4, 5]),
        ("all_9_features", [0, 1, 2, 3, 4, 5, 6, 7, 8]),
    ]
    n_clf = min(args.clf_samples, len(X_val_raw), len(X_gen))
    # Evaluate classifier in transformed physical/standardized feature space (using held-out val set!)
    # Note: we also pass raw physical features (with asinh radius so extreme halo outliers don't skew MLP scaling)
    X_val_clf = X_val_raw[:n_clf].copy()
    X_gen_clf = g_eval[:n_clf].copy()

    clf_results = {}
    for label, idxs in subsets:
        res = run_two_sample_classifier_test(
            real_data=X_val_clf,
            gen_data=X_gen_clf,
            feature_indices=idxs,
            label=label,
            seed=args.seed + 300,
            device=args.device,
            epochs=40,
            batch_size=8192,
            lr=1e-3,
            verbose=True,
        )
        clf_results[label] = res

    # Also evaluate classifier on preprocessed coordinates (matching Paper 2's smooth training coordinates)
    print("\n--- Two-Sample Classifier Check in Preprocessed Space (Val vs Raw Flow Output) ---", flush=True)
    clf_pre_all = run_two_sample_classifier_test(
        real_data=X_val_pre[:n_clf],
        gen_data=Z_gen[:n_clf],
        feature_indices=list(range(9)),
        label="all_9_preprocessed",
        seed=args.seed + 400,
        device=args.device,
        epochs=40,
        batch_size=8192,
        lr=1e-3,
        verbose=True,
    )
    clf_results["all_9_preprocessed"] = clf_pre_all

    # ------------------------------------------------------------------
    # Publication Plots (Paper 2 Figs. 2, 4, 6, 7)
    # ------------------------------------------------------------------
    print("\n=== Generating Paper 2 Comparison Figures (Figs. 2, 4, 6, 7) ===", flush=True)
    plot_v2_9d_marginals(
        X_all,
        X_gen,
        os.path.join(RES_DIR, "fig7_v2_9d_marginals.png"),
    )
    plot_v2_morphology(
        X_all,
        X_gen,
        os.path.join(RES_DIR, "fig2_v2_morphology.png"),
    )
    plot_v2_cylindrical_vel(
        X_all,
        X_gen,
        os.path.join(RES_DIR, "fig4_v2_cylindrical_vel.png"),
        prograde_sign=1.0,
    )
    plot_v2_age_metallicity(
        X_all,
        X_gen,
        os.path.join(RES_DIR, "fig6_v2_age_metallicity.png"),
    )

    summary = {
        "dataset": "h277 full galaxy z=0 (snapshot 00512)",
        "n_total_particles": int(n_total),
        "n_train": int(len(X_tr_raw)),
        "n_val": int(len(X_val_raw)),
        "n_generated": int(len(X_gen)),
        "model_params": int(n_params),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "train_time_sec": float(t_train),
        "sample_time_sec": float(t_ode),
        "us_per_star_ode": float(us_per_star),
        "final_train_mse": float(history["train_loss"][-1]),
        "best_val_mse": float(min(history["val_loss"])),
        "marginal_stats": marginal_stats,
        "two_sample_classifier_aucs": clf_results,
        "paper2_target_auc": "0.500 +/- 0.001",
    }

    with open(os.path.join(RES_DIR, "v2_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ GALAXYFLOW 2.0 SUMMARY (h277) ================", flush=True)
    print(
        json.dumps(
            {
                "n_total_particles": summary["n_total_particles"],
                "train_time_sec": round(t_train, 1),
                "us_per_star_ode": round(us_per_star, 2),
                "best_val_mse": round(summary["best_val_mse"], 6),
                "aucs": {k: f"{v['auc']:.4f} +/- {v['auc_std']:.4f}" for k, v in clf_results.items()},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
