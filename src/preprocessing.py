"""Preprocessing pipelines for GalaxyFlow 1.0 (Lim et al. 2024) and GalaxyFlow 2.0 (ClearPotential 2026)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.special import ndtr, ndtri


class SolarBallPreprocessor:
    """Preprocessor for GalaxyFlow 1.0 (arXiv:2211.11765v2, Section 3.3).

    Transforms 3D positions within a sphere of radius r_max centered on r_sun
    to unconstrained Euclidean space via:
        1. Center & scale to unit ball: u = (r - r_sun) / (r_max * c)
        2. Radial expansion: w = (u / |u|) * atanh(|u|)
        3. Component-wise standardization using training-set mean & std.
    Velocities are standardized component-wise using training-set mean & std.
    """

    def __init__(
        self,
        r_sun: Tuple[float, float, float] = (-8.122, 0.0, 0.0208),
        r_max: float = 3.5,
        c: float = 1.000001,
    ) -> None:
        self.r_sun = np.asarray(r_sun, dtype=np.float64)
        self.r_max = float(r_max)
        self.c = float(c)
        self.pos_mean: Optional[np.ndarray] = None
        self.pos_std: Optional[np.ndarray] = None
        self.vel_mean: Optional[np.ndarray] = None
        self.vel_std: Optional[np.ndarray] = None
        self.v_max_train: Optional[float] = None

    def _ball_to_euclidean(self, pos: np.ndarray) -> np.ndarray:
        u = (pos.astype(np.float64) - self.r_sun[None, :]) / (self.r_max * self.c)
        norm = np.linalg.norm(u, axis=-1, keepdims=True)
        # Guard numerical boundary strictly inside (-1, 1)
        norm_safe = np.clip(norm, 0.0, 1.0 - 1e-12)
        # Smooth scale factor atanh(|u|)/|u| -> 1 as |u| -> 0
        scale = np.where(norm_safe > 1e-8, np.arctanh(norm_safe) / np.maximum(norm_safe, 1e-8), 1.0 + norm_safe**2 / 3.0)
        return u * scale

    def _euclidean_to_ball(self, w: np.ndarray) -> np.ndarray:
        w = w.astype(np.float64)
        norm = np.linalg.norm(w, axis=-1, keepdims=True)
        scale = np.where(norm > 1e-8, np.tanh(norm) / np.maximum(norm, 1e-8), 1.0 - norm**2 / 3.0)
        u = w * scale
        return u * (self.r_max * self.c) + self.r_sun[None, :]

    def fit(self, pos: np.ndarray, vel: np.ndarray) -> "SolarBallPreprocessor":
        """Fit standardization statistics strictly on the training split."""
        w = self._ball_to_euclidean(pos)
        self.pos_mean = w.mean(axis=0)
        self.pos_std = w.std(axis=0)
        vel64 = vel.astype(np.float64)
        self.vel_mean = vel64.mean(axis=0)
        self.vel_std = vel64.std(axis=0)
        self.v_max_train = float(np.linalg.norm(vel64, axis=-1).max())
        return self

    def transform(self, pos: np.ndarray, vel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.pos_mean is not None and self.pos_std is not None
        assert self.vel_mean is not None and self.vel_std is not None
        w = self._ball_to_euclidean(pos)
        pos_pre = (w - self.pos_mean[None, :]) / self.pos_std[None, :]
        vel_pre = (vel.astype(np.float64) - self.vel_mean[None, :]) / self.vel_std[None, :]
        return pos_pre.astype(np.float32), vel_pre.astype(np.float32)

    def fit_transform(self, pos: np.ndarray, vel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(pos, vel)
        return self.transform(pos, vel)

    def inverse_transform(
        self,
        pos_pre: np.ndarray,
        vel_pre: np.ndarray,
        filter_outliers: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Invert preprocessing and optionally filter out-of-domain samples (Sec. 3.3 step iv)."""
        assert self.pos_mean is not None and self.pos_std is not None
        assert self.vel_mean is not None and self.vel_std is not None
        w = pos_pre.astype(np.float64) * self.pos_std[None, :] + self.pos_mean[None, :]
        pos = self._euclidean_to_ball(w)
        vel = vel_pre.astype(np.float64) * self.vel_std[None, :] + self.vel_mean[None, :]

        dist = np.linalg.norm(pos - self.r_sun[None, :], axis=-1)
        speed = np.linalg.norm(vel, axis=-1)
        if filter_outliers and self.v_max_train is not None:
            mask = (dist <= self.r_max) & (speed <= self.v_max_train)
        else:
            mask = np.ones(len(pos), dtype=bool)
        return pos[mask].astype(np.float32), vel[mask].astype(np.float32), mask

    def state_dict(self) -> dict:
        return {
            "r_sun": self.r_sun,
            "r_max": self.r_max,
            "c": self.c,
            "pos_mean": self.pos_mean,
            "pos_std": self.pos_std,
            "vel_mean": self.vel_mean,
            "vel_std": self.vel_std,
            "v_max_train": self.v_max_train,
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "SolarBallPreprocessor":
        obj = cls(r_sun=tuple(d["r_sun"]), r_max=float(d["r_max"]), c=float(d["c"]))
        obj.pos_mean = np.asarray(d["pos_mean"], dtype=np.float64)
        obj.pos_std = np.asarray(d["pos_std"], dtype=np.float64)
        obj.vel_mean = np.asarray(d["vel_mean"], dtype=np.float64)
        obj.vel_std = np.asarray(d["vel_std"], dtype=np.float64)
        obj.v_max_train = float(d["v_max_train"])
        return obj


class GalaxyFlow2Preprocessor:
    """Preprocessor for GalaxyFlow 2.0 (arXiv:2612.13932v1, Section 3.1).

    9D feature vector: X1 = (x, y, z, vx, vy, vz, age, [Fe/H], [M/H])
    Transformations:
        - Positions: x -> asinh(r / 1 kpc) * (x / r)
        - [Fe/H]: log10(c - [Fe/H]), with c = 0.45 for h277 (auto-adjusted if max([Fe/H]) >= c)
        - Age tau: uniform smearing over simulation timestep grid -> empirical CDF -> N(0, 1);
                   inverse maps N(0, 1) -> U(0, 1) -> inverse empirical CDF -> floor to grid
        - All 9 features standardized to zero mean and unit std on the training set.
    """

    def __init__(
        self,
        feh_c: float = 0.45,
        smear_age: bool = True,
        cdf_knots: int = 8192,
        cdf_eps: float = 1e-6,
    ) -> None:
        self.feh_c = float(feh_c)
        self.smear_age = bool(smear_age)
        self.cdf_knots = int(cdf_knots)
        self.cdf_eps = float(cdf_eps)

        self.age_grid: Optional[np.ndarray] = None
        self.age_step_median: float = 0.00084  # ~0.84 Myr default for h277
        self.cdf_x: Optional[np.ndarray] = None
        self.cdf_u: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    @staticmethod
    def _pos_forward(pos: np.ndarray) -> np.ndarray:
        pos64 = pos.astype(np.float64)
        r = np.linalg.norm(pos64, axis=-1, keepdims=True)
        scale = np.where(r > 1e-8, np.arcsinh(r) / np.maximum(r, 1e-8), 1.0 - r**2 / 6.0)
        return pos64 * scale

    @staticmethod
    def _pos_inverse(pos_t: np.ndarray) -> np.ndarray:
        pos64 = pos_t.astype(np.float64)
        s = np.linalg.norm(pos64, axis=-1, keepdims=True)
        # Guard against extreme overflow in sinh
        s_clip = np.clip(s, 0.0, 20.0)
        scale = np.where(s_clip > 1e-8, np.sinh(s_clip) / np.maximum(s_clip, 1e-8), 1.0 + s_clip**2 / 6.0)
        return pos64 * scale

    def _smear_ages(self, ages: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ages64 = ages.astype(np.float64)
        if not self.smear_age or self.age_grid is None or len(self.age_grid) < 2:
            return ages64
        # Map each age to its grid index and smear uniformly up to the next grid step
        idx = np.searchsorted(self.age_grid, ages64, side="right") - 1
        idx = np.clip(idx, 0, len(self.age_grid) - 1)
        deltas = np.empty_like(ages64)
        last = idx == (len(self.age_grid) - 1)
        deltas[~last] = self.age_grid[idx[~last] + 1] - self.age_grid[idx[~last]]
        deltas[last] = self.age_step_median
        # Cap huge gaps in very early universe so smearing only spans typical timestep scale
        deltas = np.minimum(deltas, 5.0 * self.age_step_median)
        return ages64 + rng.uniform(0.0, 1.0, size=ages64.shape) * deltas

    def _age_to_gauss(self, smeared_ages: np.ndarray) -> np.ndarray:
        assert self.cdf_x is not None and self.cdf_u is not None
        u = np.interp(smeared_ages, self.cdf_x, self.cdf_u, left=self.cdf_eps, right=1.0 - self.cdf_eps)
        u = np.clip(u, self.cdf_eps, 1.0 - self.cdf_eps)
        return ndtri(u)

    def _gauss_to_age(self, z_age: np.ndarray, floor_to_grid: bool = True) -> np.ndarray:
        assert self.cdf_x is not None and self.cdf_u is not None
        u = ndtr(z_age.astype(np.float64))
        u = np.clip(u, self.cdf_eps, 1.0 - self.cdf_eps)
        age = np.interp(u, self.cdf_u, self.cdf_x)
        if floor_to_grid and self.smear_age and self.age_grid is not None and len(self.age_grid) > 1:
            idx = np.searchsorted(self.age_grid, age, side="right") - 1
            idx = np.clip(idx, 0, len(self.age_grid) - 1)
            age = self.age_grid[idx]
        return age

    def fit(self, X: np.ndarray, seed: int = 42) -> "GalaxyFlow2Preprocessor":
        """Fit preprocessing strictly on the training split."""
        rng = np.random.default_rng(seed)
        X64 = X.astype(np.float64)

        # Verify feh_c strictly exceeds max([Fe/H]) in training data
        max_feh = float(X64[:, 7].max())
        if max_feh >= self.feh_c - 1e-4:
            self.feh_c = max_feh + 0.05

        # Extract discrete age grid from training set
        if self.smear_age:
            uniq = np.unique(np.round(X64[:, 6], 8))
            self.age_grid = uniq
            if len(uniq) > 1:
                self.age_step_median = float(np.median(np.diff(uniq)))
        smeared = self._smear_ages(X64[:, 6], rng)

        # Build strictly monotone empirical CDF knot table
        sorted_ages = np.sort(smeared)
        n = len(sorted_ages)
        qs = np.linspace(0.0, 1.0, self.cdf_knots)
        idx = np.clip((qs * (n - 1)).astype(np.int64), 0, n - 1)
        cdf_x = sorted_ages[idx]
        # Ensure strict monotonicity for invertible interpolation
        cdf_u = np.linspace(self.cdf_eps, 1.0 - self.cdf_eps, self.cdf_knots)
        # Deduplicate flat spots while keeping endpoints
        keep = np.ones(len(cdf_x), dtype=bool)
        keep[1:-1] = np.diff(cdf_x[:-1]) > 0
        self.cdf_x = cdf_x[keep]
        self.cdf_u = cdf_u[keep]

        Y = self._nonlinear_forward(X64, rng=rng)
        self.mean = Y.mean(axis=0)
        self.std = Y.std(axis=0)
        self.std = np.where(self.std < 1e-12, 1.0, self.std)
        return self

    def _nonlinear_forward(self, X64: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        Y = np.empty_like(X64, dtype=np.float64)
        Y[:, 0:3] = self._pos_forward(X64[:, 0:3])
        Y[:, 3:6] = X64[:, 3:6]
        smeared_age = self._smear_ages(X64[:, 6], rng)
        Y[:, 6] = self._age_to_gauss(smeared_age)
        diff_feh = np.maximum(self.feh_c - X64[:, 7], 1e-6)
        Y[:, 7] = np.log10(diff_feh)
        Y[:, 8] = X64[:, 8]
        return Y

    def transform(self, X: np.ndarray, seed: int = 123) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        rng = np.random.default_rng(seed)
        Y = self._nonlinear_forward(X.astype(np.float64), rng=rng)
        Z = (Y - self.mean[None, :]) / self.std[None, :]
        return Z.astype(np.float32)

    def fit_transform(self, X: np.ndarray, seed: int = 42) -> np.ndarray:
        self.fit(X, seed=seed)
        return self.transform(X, seed=seed + 1)

    def inverse_transform(self, Z: np.ndarray, floor_age: bool = True) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        Y = Z.astype(np.float64) * self.std[None, :] + self.mean[None, :]
        X = np.empty_like(Y, dtype=np.float64)
        X[:, 0:3] = self._pos_inverse(Y[:, 0:3])
        X[:, 3:6] = Y[:, 3:6]
        X[:, 6] = self._gauss_to_age(Y[:, 6], floor_to_grid=floor_age)
        X[:, 7] = self.feh_c - np.power(10.0, np.clip(Y[:, 7], -6.0, 2.0))
        X[:, 8] = Y[:, 8]
        return X.astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "feh_c": self.feh_c,
            "smear_age": self.smear_age,
            "cdf_knots": self.cdf_knots,
            "cdf_eps": self.cdf_eps,
            "age_grid": self.age_grid,
            "age_step_median": self.age_step_median,
            "cdf_x": self.cdf_x,
            "cdf_u": self.cdf_u,
            "mean": self.mean,
            "std": self.std,
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "GalaxyFlow2Preprocessor":
        obj = cls(
            feh_c=float(d["feh_c"]),
            smear_age=bool(d["smear_age"]),
            cdf_knots=int(d["cdf_knots"]),
            cdf_eps=float(d["cdf_eps"]),
        )
        obj.age_grid = d["age_grid"]
        obj.age_step_median = float(d["age_step_median"])
        obj.cdf_x = np.asarray(d["cdf_x"], dtype=np.float64)
        obj.cdf_u = np.asarray(d["cdf_u"], dtype=np.float64)
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.std = np.asarray(d["std"], dtype=np.float64)
        return obj
