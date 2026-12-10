"""Astronomical coordinate transformations for GalaxyFlow 1.0 & 2.0 comparisons.

Handles:
    1. Galactocentric Cartesian -> ICRS (ra, dec, dist, pm_ra_cosdec, pm_dec, rv)
       matching Paper 1 (Lim et al. 2024, Figs. 4, 5, 6, C1) using exact Astropy v4.0 conventions
       (implemented directly in fast vectorized NumPy so it works on millions of stars in <1s).
    2. Galactocentric Cartesian -> Galactocentric cylindrical (R, phi, z, v_R, v_phi, v_z)
       matching Paper 2 (ClearPotential 2026, Fig. 4).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# Exact Astropy v4.0 Galactocentric <-> ICRS rotation constants (ICRS J2000):
# Galactic Center in ICRS: ra_gc = 266.4051 deg, dec_gc = -28.936175 deg, roll = 58.5986320306 deg
# Sun position in Galactocentric: (-8.122, 0.0, 0.0208) kpc
# Sun velocity in Galactocentric (Astropy default, disk rotation in +y): (12.9, 245.6, 7.78) km/s
KMS_PER_KPC_MASYR = 4.740470463533348  # km/s per (kpc * mas/yr)


def _galactocentric_to_icrs_matrix(
    ra_gc_deg: float = 266.4051,
    dec_gc_deg: float = -28.936175,
    roll_deg: float = 58.5986320306,
    r_sun_kpc: float = 8.122,
    z_sun_kpc: float = 0.0208,
) -> np.ndarray:
    """Compute exact 3x3 orthogonal matrix R mapping Galactocentric vectors -> ICRS vectors."""
    ra = math.radians(ra_gc_deg)
    dec = math.radians(dec_gc_deg)
    eta = math.radians(roll_deg)

    # Rotation matrices matching Astropy Galactocentric frame definition
    r1 = np.array(
        [
            [math.cos(ra), math.sin(ra), 0.0],
            [-math.sin(ra), math.cos(ra), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r2 = np.array(
        [
            [math.cos(dec), 0.0, math.sin(dec)],
            [0.0, 1.0, 0.0],
            [-math.sin(dec), 0.0, math.cos(dec)],
        ]
    )
    r3 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(eta), math.sin(eta)],
            [0.0, -math.sin(eta), math.cos(eta)],
        ]
    )
    # Tilt for z_sun above galactic plane
    theta = math.asin(z_sun_kpc / r_sun_kpc)
    h_tilt = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ]
    )
    # Matrix from ICRS to Galactocentric is H_tilt @ R3 @ R2 @ R1; transpose maps Galactocentric -> ICRS
    m_icrs_to_gc = h_tilt @ r3 @ r2 @ r1
    return m_icrs_to_gc.T


_R_GC_TO_ICRS = _galactocentric_to_icrs_matrix()


def galactocentric_to_icrs(
    pos_kpc: np.ndarray,
    vel_kms: np.ndarray,
    r_sun: Tuple[float, float, float] = (-8.122, 0.0, 0.0208),
    v_sun: Tuple[float, float, float] = (12.9, 245.6, 7.78),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert Galactocentric (x,y,z) [kpc] & (vx,vy,vz) [km/s] to ICRS observables.

    Assumes Paper 1 / Astropy orientation where disk rotation at Sun is in +y.
    Returns:
        ra_deg, dec_deg, dist_kpc, pm_ra_cosdec_masyr, pm_dec_masyr, rv_kms
    """
    r_s = np.asarray(r_sun, dtype=np.float64)
    v_s = np.asarray(v_sun, dtype=np.float64)

    # Heliocentric Cartesian in Galactocentric basis
    dr_gc = pos_kpc.astype(np.float64) - r_s[None, :]
    dv_gc = vel_kms.astype(np.float64) - v_s[None, :]

    # Rotate to ICRS equatorial Cartesian
    dr = dr_gc @ _R_GC_TO_ICRS.T
    dv = dv_gc @ _R_GC_TO_ICRS.T

    x, y, z = dr[:, 0], dr[:, 1], dr[:, 2]
    vx, vy, vz = dv[:, 0], dv[:, 1], dv[:, 2]

    dist = np.sqrt(x * x + y * y + z * z)
    dist_safe = np.maximum(dist, 1e-12)
    ra = np.arctan2(y, x) % (2.0 * math.pi)
    dec = np.arcsin(np.clip(z / dist_safe, -1.0, 1.0))

    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)

    # Orthonormal spherical triad (r_hat, ra_hat, dec_hat)
    rv = (cos_dec * cos_ra) * vx + (cos_dec * sin_ra) * vy + sin_dec * vz
    v_ra = -sin_ra * vx + cos_ra * vy
    v_dec = (-sin_dec * cos_ra) * vx + (-sin_dec * sin_ra) * vy + cos_dec * vz

    pm_ra_cosdec = v_ra / (KMS_PER_KPC_MASYR * dist_safe)
    pm_dec = v_dec / (KMS_PER_KPC_MASYR * dist_safe)

    return (
        np.degrees(ra),
        np.degrees(dec),
        dist,
        pm_ra_cosdec,
        pm_dec,
        rv,
    )


def angular_separation_deg(
    ra1_deg: np.ndarray,
    dec1_deg: np.ndarray,
    ra2_deg: float,
    dec2_deg: float,
) -> np.ndarray:
    """Great-circle angular separation in degrees."""
    ra1 = np.radians(ra1_deg)
    dec1 = np.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)
    cos_sep = np.sin(dec1) * math.sin(dec2) + np.cos(dec1) * math.cos(dec2) * np.cos(ra1 - ra2)
    return np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))


def galactocentric_to_cylindrical_vel(
    pos_kpc: np.ndarray,
    vel_kms: np.ndarray,
    prograde_sign: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Galactocentric cylindrical velocities (v_R, v_phi, v_z).

    If disk rotation is in -y at x < 0 (Paper 2 convention, L_z > 0), prograde_sign=+1 gives
    v_phi = (x*vy - y*vx)/R > 0 for prograde disk stars.
    If disk rotation is in +y at x < 0 (Paper 1 convention, L_z < 0), set prograde_sign=-1.
    """
    x = pos_kpc[:, 0].astype(np.float64)
    y = pos_kpc[:, 1].astype(np.float64)
    vx = vel_kms[:, 0].astype(np.float64)
    vy = vel_kms[:, 1].astype(np.float64)
    vz = vel_kms[:, 2].astype(np.float64)
    R = np.maximum(np.sqrt(x * x + y * y), 1e-12)
    v_R = (x * vx + y * vy) / R
    v_phi = prograde_sign * (x * vy - y * vx) / R
    return v_R, v_phi, vz
