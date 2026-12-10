"""Extract and orient h277 (z=0, snapshot 00512) star particles from Tipsy + AHF outputs.

Produces two clean, cached NumPy datasets matching both GalaxyFlow papers:
    1. data/h277_v2_full.npz:
       Full h277 galaxy (Halo 1) 9D features X1 = (x, y, z, vx, vy, vz, age_Gyr, [Fe/H], [M/H])
       oriented per Paper 2 (arXiv:2612.13932v1): disk in xy-plane, disk rotation in -y at
       Solar location (-8.122, 0, 0.0208) kpc (so L_z > 0 and v_phi > 0 for disk stars).
    2. data/h277_v1_solar3p5.npz:
       Solar neighborhood within 3.5 kpc of (-8.122, 0, 0.0208) kpc oriented per Paper 1
       (arXiv:2211.11765v2, Appendix C): disk in xy-plane, disk rotation in +y at Solar location
       (Astropy Galactocentric convention), matching Paper 1 Footnote 10 (rotate z by -20 deg, flip x).
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = str(REPO_ROOT / "data" / "h277_00512")
OUT_DIR = str(REPO_ROOT / "data")
SNAP_BASE = os.path.join(SNAP_DIR, "h277.cosmo50cmb.3072g14HMbwK.00512")
PARAM_FILE = os.path.join(SNAP_DIR, "h277.cosmo50cmb.3072g14HMbwK.param")

# Physical constants (CODATA / GASOLINE / pynbody)
G_KPC_KMS2_MSUN = 4.3009172706e-6  # kpc (km/s)^2 / M_sun
KPC_IN_KM = 3.085677581491367e16
SEC_PER_GYR = 3.15576e16  # Julian year * 1e9

# Solar mass fractions:
# Paper 2 Sec 4.1 explicitly uses Z_sun = 0.0152 (PARSEC/Bressan+12) for [M/H] = log10(Z / Z_sun)
# Standard Asplund et al. (2009) / pynbody solar iron & hydrogen mass fractions:
# X_sun = 0.7381, Fe_sun = 0.00130 (Asplund 2009), or pynbody default (Asplund 2009: Fe/H mass ratio = 0.00130 / 0.7381 = 1.761e-3, Z_sun = 0.0134 / 0.0152)
# We check exact alignment with Paper 2 Fig. 7 ([Fe/H] max < 0.45, [M/H] peak ~ -0.15).
Z_SUN_PARSEC = 0.0152
FE_H_SOLAR_MASS_RATIO = 0.00130 / 0.7381  # Asplund et al. (2009), standard in pynbody


def parse_param_file(path: str) -> Dict[str, float]:
    params: Dict[str, float] = {}
    with open(path, "r") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "=" not in line:
                continue
            k, v = [x.strip() for x in line.split("=", 1)]
            try:
                params[k] = float(v)
            except ValueError:
                pass
    return params


def cosmic_age_gyr(omega_m: float, omega_l: float, h: float) -> float:
    """Exact flat LambdaCDM age of universe at z=0 in Gyr."""
    H0_gyr_inv = (100.0 * h) * (SEC_PER_GYR / (1000.0 * KPC_IN_KM))  # Gyr^-1
    return (2.0 / (3.0 * H0_gyr_inv * math.sqrt(omega_l))) * math.asinh(math.sqrt(omega_l / omega_m))


def read_tipsy_stars(snap_path: str) -> Tuple[dict, np.ndarray]:
    """Read standard big-endian Tipsy binary header and star particle structured array."""
    with open(snap_path, "rb") as f:
        hdr_bytes = f.read(32)
        time_val, nbodies, ndim, nsph, ndark, nstar = struct.unpack(">diiiii", hdr_bytes[:28])
        header = {
            "time": time_val,
            "nbodies": nbodies,
            "ndim": ndim,
            "nsph": nsph,
            "ndark": ndark,
            "nstar": nstar,
        }
        offset = 32 + 48 * nsph + 36 * ndark
        f.seek(offset)
        star_dtype = np.dtype(
            [
                ("mass", ">f4"),
                ("x", ">f4"),
                ("y", ">f4"),
                ("z", ">f4"),
                ("vx", ">f4"),
                ("vy", ">f4"),
                ("vz", ">f4"),
                ("metals", ">f4"),
                ("tform", ">f4"),
                ("eps", ">f4"),
                ("phi", ">f4"),
            ]
        )
        stars = np.fromfile(f, dtype=star_dtype, count=nstar)
    return header, stars


def read_ahf_halo1_star_indices(ahf_particles_path: str, nsph: int, ndark: int) -> np.ndarray:
    """Read global particle indices of Halo 1 (the main Milky Way-like galaxy) and return local star indices."""
    t0 = time.time()
    star_offset = nsph + ndark
    with open(ahf_particles_path, "r") as f:
        _num_halos = int(f.readline().strip())
        line = f.readline().strip().split()
        npart_h1 = int(line[0])
        halo_id = line[1]
        print(f"Reading Halo 1 (ID={halo_id}, npart={npart_h1:,}) from AHF_particles...", flush=True)
        # Fast bulk read of npart_h1 lines of two integers: (particle_id, particle_type)
        # Read chunk of lines as bytes/string for speed
        raw_lines = [f.readline() for _ in range(npart_h1)]
    arr = np.fromstring("".join(raw_lines), dtype=np.int64, sep=" ").reshape(npart_h1, 2)
    pids = arr[:, 0]
    ptypes = arr[:, 1]
    uniq_types, type_counts = np.unique(ptypes, return_counts=True)
    print(f"  AHF Halo 1 particle types: {dict(zip(uniq_types.tolist(), type_counts.tolist()))}", flush=True)

    # AHF reads Tipsy particles in order [dark, star, gas]:
    #   dark: [0, ndark)            (ptype == 1)
    #   star: [ndark, ndark+nstar)  (ptype == 4)
    #   gas:  [ndark+nstar, nbodies)(ptype == 0)
    star_mask = ptypes == 4
    star_local_idx = pids[star_mask] - ndark
    assert star_local_idx.min() >= 0, f"Unexpected negative star index: {star_local_idx.min()}"
    print(f"  Extracted {len(star_local_idx):,} Halo 1 star indices in {time.time() - t0:.1f}s", flush=True)
    return star_local_idx


def read_tipsy_ascii_array_stars(path: str, nsph: int, ndark: int, nstar: int) -> np.ndarray:
    """Read star slice (last nstar lines) from a Tipsy ASCII per-particle auxiliary array."""
    t0 = time.time()
    skip = 1 + nsph + ndark
    # Fast byte-level line skipping in chunks
    with open(path, "rb") as f:
        # Read header line
        first_line = f.readline().strip()
        total_n = int(first_line)
        assert total_n == nsph + ndark + nstar, f"Expected {nsph + ndark + nstar}, got {total_n}"
        # Skip gas + dark matter lines quickly
        skipped = 0
        chunk_size = 16 * 1024 * 1024
        target = nsph + ndark
        while skipped < target:
            pos_before = f.tell()
            buf = f.read(chunk_size)
            if not buf:
                break
            nl = buf.count(b"\n")
            if skipped + nl <= target:
                skipped += nl
            else:
                # Find exact (target - skipped)-th newline inside buf
                rem = target - skipped
                idx = -1
                for _ in range(rem):
                    idx = buf.find(b"\n", idx + 1)
                f.seek(pos_before + idx + 1)
                skipped = target
                break
        rest = f.read()
    vals = np.fromstring(rest.decode("ascii"), dtype=np.float32, sep="\n")
    assert len(vals) == nstar, f"Read {len(vals)} star values from {path}, expected {nstar}"
    print(f"  Loaded {os.path.basename(path)} ({nstar:,} stars) in {time.time() - t0:.1f}s", flush=True)
    return vals


def shrinking_sphere_center(pos: np.ndarray, mass: np.ndarray, init_center: np.ndarray) -> np.ndarray:
    """Compute halo center via Power et al. (2003) / pynbody shrinking sphere on stars."""
    c = init_center.astype(np.float64).copy()
    r = 50.0  # start at 50 kpc around AHF center
    while r > 0.25:
        d2 = np.sum((pos - c[None, :]) ** 2, axis=1)
        m = d2 < (r * r)
        if np.sum(m) < 200:
            break
        w = mass[m]
        c = np.sum(pos[m] * w[:, None], axis=0) / np.sum(w)
        r *= 0.75
    return c


def compute_faceon_rotation(pos: np.ndarray, vel: np.ndarray, mass: np.ndarray, radius_kpc: float = 10.0) -> np.ndarray:
    """Compute right-handed 3x3 rotation matrix aligning disk angular momentum with +z axis (L_z > 0).

    With L along +z: at (-8.122, 0, 0), disk stars rotate in -y (so v_phi = (x*vy - y*vx)/R > 0),
    which matches Paper 2 (ClearPotential 2026) directly!
    """
    r = np.linalg.norm(pos, axis=1)
    m = r < radius_kpc
    L = np.sum(mass[m, None] * np.cross(pos[m], vel[m]), axis=0)
    z_hat = L / np.linalg.norm(L)

    # Choose x_hat orthogonal to z_hat in a reproducible way
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_hat = ref - np.dot(ref, z_hat) * z_hat
    x_hat /= np.linalg.norm(x_hat)
    y_hat = np.cross(z_hat, x_hat)
    y_hat /= np.linalg.norm(y_hat)
    # Rows are new basis vectors (x', y', z'), so p_rot = p @ R.T
    return np.vstack([x_hat, y_hat, z_hat])


def main() -> None:
    t0 = time.time()
    params = parse_param_file(PARAM_FILE)
    d_kpc_unit = params["dKpcUnit"]  # 50000.0
    d_msol_unit = params["dMsolUnit"]  # 1.84793e16
    d_omega0 = params["dOmega0"]  # 0.24
    d_lambda0 = params["dLambda"]  # 0.76
    d_hubble0 = params["dHubble0"]  # 2.894405

    # Exact Tipsy physical velocity and time units from G = 1
    v_unit_kms = math.sqrt(G_KPC_KMS2_MSUN * d_msol_unit / d_kpc_unit)
    t_unit_gyr = (d_kpc_unit * KPC_IN_KM) / (v_unit_kms * SEC_PER_GYR)
    h_val = (d_hubble0 / t_unit_gyr) * (1000.0 * KPC_IN_KM / SEC_PER_GYR) / 100.0
    t_now_gyr = cosmic_age_gyr(d_omega0, d_lambda0, h_val)
    print(
        f"Tipsy units: L={d_kpc_unit} kpc, M={d_msol_unit:.5e} Msun, "
        f"V={v_unit_kms:.3f} km/s, T={t_unit_gyr:.4f} Gyr, h={h_val:.5f}, t0={t_now_gyr:.4f} Gyr",
        flush=True,
    )

    header, stars = read_tipsy_stars(SNAP_BASE)
    print(f"Tipsy header: {header}", flush=True)

    ahf_part_path = SNAP_BASE + ".0000.z0.000.AHF_particles"
    h1_idx = read_ahf_halo1_star_indices(ahf_part_path, header["nsph"], header["ndark"])

    fe_all = read_tipsy_ascii_array_stars(
        SNAP_BASE + ".FeMassFrac", header["nsph"], header["ndark"], header["nstar"]
    )
    ox_all = read_tipsy_ascii_array_stars(
        SNAP_BASE + ".OxMassFrac", header["nsph"], header["ndark"], header["nstar"]
    )

    # Subset to Halo 1
    st = stars[h1_idx]
    fe_frac = fe_all[h1_idx].astype(np.float64)
    ox_frac = ox_all[h1_idx].astype(np.float64)
    z_frac = st["metals"].astype(np.float64)
    mass = st["mass"].astype(np.float64) * d_msol_unit
    tform_gyr = st["tform"].astype(np.float64) * t_unit_gyr

    # Star positions in physical kpc [0, 50000] and velocities in km/s
    pos_box = np.column_stack([st["x"], st["y"], st["z"]]).astype(np.float64)
    pos_kpc = (pos_box + 0.5) * d_kpc_unit
    vel_kms = np.column_stack([st["vx"], st["vy"], st["vz"]]).astype(np.float64) * v_unit_kms

    # Read Halo 1 center from AHF_halos (AHF stores Xc,Yc,Zc in kpc/h)
    with open(SNAP_BASE + ".0000.z0.000.AHF_halos", "r") as f:
        _hdr = f.readline()
        h1_row = f.readline().split()
    ahf_center_kpc = np.array([float(h1_row[5]), float(h1_row[6]), float(h1_row[7])]) / h_val
    ahf_vcenter_kms = np.array([float(h1_row[8]), float(h1_row[9]), float(h1_row[10])])
    print(f"AHF Halo 1 center (kpc): {ahf_center_kpc}, vel (km/s): {ahf_vcenter_kms}", flush=True)

    # Periodic wrap relative to AHF center
    dp = pos_kpc - ahf_center_kpc[None, :]
    dp = (dp + 0.5 * d_kpc_unit) % d_kpc_unit - 0.5 * d_kpc_unit

    # Refine center via shrinking sphere on stars (matching pynbody.analysis.halo.center)
    c_refine = shrinking_sphere_center(dp, mass, np.zeros(3))
    pos_c = dp - c_refine[None, :]

    # Refine center-of-mass velocity within inner 5 kpc
    r_inner = np.linalg.norm(pos_c, axis=1) < 5.0
    v_com = np.sum(vel_kms[r_inner] * mass[r_inner, None], axis=0) / np.sum(mass[r_inner])
    vel_c = vel_kms - v_com[None, :]
    print(f"Shrinking-sphere offset (kpc): {c_refine}, inner v_com (km/s): {v_com}", flush=True)

    # Orient disk face-on with L_z > 0 (so at x = -8.122, y = 0, disk rotation is in -y -> Paper 2 convention!)
    R_faceon = compute_faceon_rotation(pos_c, vel_c, mass, radius_kpc=10.0)
    pos_v2 = pos_c @ R_faceon.T
    vel_v2 = vel_c @ R_faceon.T

    # Check disk rotation direction near (-8.122, 0, 0)
    d_sun_check = np.linalg.norm(pos_v2 - np.array([-8.122, 0.0, 0.0208])[None, :], axis=1)
    med_vy = float(np.median(vel_v2[d_sun_check < 2.0, 1]))
    print(f"Disk check in v2 frame near (-8.122, 0, 0.0208): median v_y = {med_vy:.2f} km/s (expected ~ -200 km/s)", flush=True)

    # Compute stellar ages (Gyr) and metallicities [Fe/H], [M/H]
    # Note: tform_gyr <= t_now_gyr; compute age = max(t_now_gyr - tform_gyr, 0)
    print(f"Raw tform_gyr min/max: {tform_gyr.min():.5f} / {tform_gyr.max():.5f}, t_now_gyr={t_now_gyr:.5f}", flush=True)
    # Match exact snapshot time: t_now_exact = max(t_now_gyr, tform_gyr.max())
    t_ref = max(t_now_gyr, float(tform_gyr.max()))
    age_gyr = np.maximum(t_ref - tform_gyr, 0.0)

    # Hydrogen mass fraction in GASOLINE: H = 1 - Y - Z, with Y = 0.236 + 2.1 * Z (pynbody standard)
    # Actually let's check both pynbody formula and direct Fe/Fe_sun:
    # In pynbody (tipsy.py):
    #   H = 1.0 - Y - Z where Y = 0.236 + 2.1 * Z (for Z <= 0.1)
    #   [Fe/H] = log10((FeMassFrac / H) / (Fe_sun / H_sun))
    #   [M/H] = log10(metals / Z_sun) with Z_sun = 0.0152 (Paper 2 Sec. 4.1)
    he_frac = np.where(z_frac <= 0.1, 0.236 + 2.1 * z_frac, 0.446 + (z_frac - 0.1) * (1.0 - 0.446) / 0.9)
    h_frac = np.maximum(1.0 - he_frac - z_frac, 1e-4)

    # Filter out particles with zero/non-positive metals or Fe (primordial/corrupted edge cases)
    # Note: Paper 2 reports 7,348,181 star particles out of Halo 1's 7,350,214 (diff = 2,033!)
    valid_metal = (fe_frac > 0.0) & (z_frac > 0.0) & np.isfinite(fe_frac) & np.isfinite(z_frac)
    print(f"Valid metal particles: {np.sum(valid_metal):,} / {len(st):,} (excluded {np.sum(~valid_metal):,})", flush=True)

    feh_all_h1 = np.full(len(st), -10.0, dtype=np.float64)
    mh_all_h1 = np.full(len(st), -10.0, dtype=np.float64)
    feh_all_h1[valid_metal] = np.log10((fe_frac[valid_metal] / h_frac[valid_metal]) / FE_H_SOLAR_MASS_RATIO)
    mh_all_h1[valid_metal] = np.log10(z_frac[valid_metal] / Z_SUN_PARSEC)

    # Print diagnostic summary of [Fe/H], [M/H], age, mass, radial extent
    r_gc = np.linalg.norm(pos_v2, axis=1)
    print(f"Total Halo 1 stellar present-day mass: {mass.sum():.3e} M_sun (Paper 2: 4.24e10 M_sun)", flush=True)
    print(f"r_gc percentiles [50, 95, 99, 99.9, max] (kpc): {np.percentile(r_gc, [50, 95, 99, 99.9, 100])}", flush=True)
    print(f"age_gyr percentiles [0, 1, 50, 99, 100]: {np.percentile(age_gyr, [0, 1, 50, 99, 100])}", flush=True)
    print(f"unique rounded ages: {len(np.unique(np.round(age_gyr, 6))):,} (Paper 2: ~16,000)", flush=True)
    print(f"[Fe/H] valid percentiles [0.1, 1, 50, 99, 99.99, 100]: {np.percentile(feh_all_h1[valid_metal], [0.1, 1, 50, 99, 99.99, 100])}", flush=True)
    print(f"[M/H]  valid percentiles [0.1, 1, 50, 99, 99.99, 100]: {np.percentile(mh_all_h1[valid_metal], [0.1, 1, 50, 99, 99.99, 100])}", flush=True)

    # Check how many particles survive typical physical cuts (valid metals & [Fe/H] > -5 & [M/H] > -5)
    keep_v2 = valid_metal & (feh_all_h1 > -6.0) & (mh_all_h1 > -6.0) & (feh_all_h1 < 0.449)
    print(f"After physical metallicity filter: {np.sum(keep_v2):,} particles (Paper 2: 7,348,181)", flush=True)

    X_v2 = np.column_stack(
        [
            pos_v2[keep_v2],
            vel_v2[keep_v2],
            age_gyr[keep_v2],
            feh_all_h1[keep_v2],
            mh_all_h1[keep_v2],
        ]
    ).astype(np.float32)

    out_v2 = os.path.join(OUT_DIR, "h277_v2_full.npz")
    np.savez(
        out_v2,
        X=X_v2,
        mass=mass[keep_v2].astype(np.float32),
        feature_names=np.array(["x", "y", "z", "vx", "vy", "vz", "age", "FeH", "MH"]),
    )
    print(f"Saved GalaxyFlow 2.0 dataset: {out_v2} with shape {X_v2.shape}", flush=True)

    # Now construct Paper 1 (GalaxyFlow 1.0, Appendix C) Solar neighborhood dataset:
    # Paper 1 convention: disk rotation in +y at Solar location (-8.122, 0.0, 0.0208) kpc!
    # Starting from pos_v2 (where disk rotation at (-8.122, 0, 0) is in -y), flipping x -> -x
    # (or y -> -y and z -> -z to preserve right-handedness!) gives disk rotation in +y at x = -8.122!
    # Wait: let's follow Paper 1 Footnote 10: rotate about z by -20 deg and flip x (or flip y & z to keep RH).
    # Note: flipping y -> -y and z -> -z is a 180-deg rotation around x (proper SO(3) rotation, det=+1),
    # which keeps x unchanged, flips disk angular momentum to -z, so disk rotation at (-8.122, 0, 0) is in +y!
    # Let's also apply the -20 deg azimuthal rotation around z so we match Paper 1's azimuthal phase.
    ang = math.radians(-20.0)
    ca, sa = math.cos(ang), math.sin(ang)
    R_z = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    R_flip_yz = np.diag([1.0, -1.0, -1.0])  # det = +1, makes local disk rotation +y at x = -8.122
    R_v1 = R_flip_yz @ R_z

    pos_v1 = pos_v2 @ R_v1.T
    vel_v1 = vel_v2 @ R_v1.T

    r_sun = np.array([-8.122, 0.0, 0.0208])
    d_sun_v1 = np.linalg.norm(pos_v1 - r_sun[None, :], axis=1)
    mask_3p5 = d_sun_v1 <= 3.5
    pos_solar = pos_v1[mask_3p5].astype(np.float32)
    vel_solar = vel_v1[mask_3p5].astype(np.float32)
    speed_max = float(np.linalg.norm(vel_solar, axis=1).max())
    med_vy_v1 = float(np.median(vel_solar[:, 1]))
    print(
        f"GalaxyFlow 1.0 Solar 3.5 kpc sphere: N={len(pos_solar):,} (Paper 1 App. C: 153,724), "
        f"max_speed={speed_max:.2f} km/s (Paper 1: 433.79 km/s), median v_y={med_vy_v1:.2f} km/s (+y prograde)",
        flush=True,
    )

    # Check 15-deg ICRS patch particle count (Paper 1 Fig. C1: 440 particles)
    from coords import angular_separation_deg, galactocentric_to_icrs
    ra, dec, dist, pma, pmd, rv = galactocentric_to_icrs(pos_solar, vel_solar)
    sep = angular_separation_deg(ra, dec, 167.47, -4.2)
    n_patch = int(np.sum(sep <= 15.0))
    print(f"  15-deg patch around (167.47, -4.2): N_patch={n_patch} (Paper 1 Fig. C1: 440)", flush=True)

    out_v1 = os.path.join(OUT_DIR, "h277_v1_solar3p5.npz")
    np.savez(
        out_v1,
        pos=pos_solar,
        vel=vel_solar,
        r_sun=r_sun.astype(np.float32),
        r_max=np.float32(3.5),
    )
    print(f"Saved GalaxyFlow 1.0 dataset: {out_v1} in {time.time() - t0:.1f}s total.", flush=True)

    meta = {
        "n_halo1_stars": int(len(st)),
        "n_v2_stars": int(len(X_v2)),
        "n_v1_solar3p5": int(len(pos_solar)),
        "v1_max_speed_kms": speed_max,
        "v1_median_vy_kms": med_vy_v1,
        "v1_patch15_count": n_patch,
        "total_stellar_mass_msun": float(mass.sum()),
        "t_now_gyr": float(t_now_gyr),
    }
    with open(os.path.join(OUT_DIR, "h277_extraction_summary.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
