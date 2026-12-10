"""GalaxyFlow 2.0: Conditional Flow Matching (CFM) in PyTorch (ClearPotential 2026, arXiv:2612.13932v1).

Implements Section 3.1 & 3.2:
    - 9D feature vector X1 = (x, y, z, vx, vy, vz, age, [Fe/H], [M/H])
    - Linear conditional path: X_t = (1 - t) * X_0 + t * X_1, u_t = X_1 - X_0
    - Loss: L_CFM(theta) = E[ || F_theta(X_t, t) - (X_1 - X_0) ||_2^2 ]
    - ResNet architecture:
        * 16 Fourier features for flow time t
        * 64 Fourier frequencies for stellar age feature (index 6)
        * Linear embedding to width 512
        * 4 residual blocks, each with 3 hidden layers of width 512 and SiLU activations
        * Linear output head to R^9
    - AdamW (lr=3e-4, weight_decay=0.0) + CosineAnnealingLR, batch size 16,384, 90%/10% split
    - Fixed-step 4th-order Runge-Kutta (RK4) sampling with dt = 0.01 (100 steps)
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """Sinusoidal Fourier feature mapping for scalar inputs (flow time t or stellar age)."""

    def __init__(
        self,
        num_frequencies: int,
        min_freq: float = 1.0,
        max_freq: float = 16.0,
        log_spaced: bool = True,
    ) -> None:
        super().__init__()
        if log_spaced:
            freqs = torch.logspace(
                math.log10(min_freq),
                math.log10(max_freq),
                num_frequencies,
                dtype=torch.float32,
            )
        else:
            freqs = torch.linspace(min_freq, max_freq, num_frequencies, dtype=torch.float32)
        self.register_buffer("freqs", freqs * math.pi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1) -> (B, 2 * num_frequencies)
        angles = x * self.freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResNetBlock3Layer(nn.Module):
    """Residual block with 3 hidden layers of width W and SiLU activations (Paper 2 Sec. 3.1)."""

    def __init__(self, width: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        # Small residual branch init keeps early trajectories well-conditioned
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(self.norm(h))


class GalaxyFlow2CFM(nn.Module):
    """Vector field F_theta(X_t, t) for 9D Conditional Flow Matching (Paper 2 Sec. 3.1)."""

    def __init__(
        self,
        dim: int = 9,
        width: int = 512,
        num_blocks: int = 4,
        time_fourier_freqs: int = 16,
        age_fourier_freqs: int = 64,
        age_index: int = 6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.age_index = age_index

        self.time_ff = FourierFeatures(
            num_frequencies=time_fourier_freqs,
            min_freq=1.0,
            max_freq=32.0,
            log_spaced=True,
        )
        self.age_ff = FourierFeatures(
            num_frequencies=age_fourier_freqs,
            min_freq=0.25,
            max_freq=64.0,
            log_spaced=True,
        )

        in_dim = dim + 1 + 2 * time_fourier_freqs + 2 * age_fourier_freqs
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResNetBlock3Layer(width) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(width, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t_col = t.expand(x_t.shape[0], 1)
        elif t.ndim == 1:
            t_col = t.unsqueeze(-1)
        else:
            t_col = t
        age_col = x_t[:, self.age_index : self.age_index + 1]
        feats = torch.cat(
            [
                x_t,
                t_col,
                self.time_ff(t_col),
                self.age_ff(age_col),
            ],
            dim=-1,
        )
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        dt: float = 0.01,
        batch_size: int = 131072,
        device: Optional[torch.device] = None,
        seed: int = 0,
        use_amp: bool = True,
    ) -> np.ndarray:
        """Integrate X_1 = X_0 + int_0^1 F_theta(X_t, t) dt with fixed-step RK4 (dt=0.01)."""
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        n_steps = int(round(1.0 / dt))
        step = 1.0 / n_steps
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
            if (use_amp and device.type == "cuda")
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )

        out_chunks: List[np.ndarray] = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            b = end - start
            x = torch.randn((b, self.dim), generator=gen, device=device, dtype=torch.float32)
            t = 0.0
            for _ in range(n_steps):
                t0 = torch.tensor(t, device=device, dtype=torch.float32)
                tm = torch.tensor(t + 0.5 * step, device=device, dtype=torch.float32)
                t1 = torch.tensor(t + step, device=device, dtype=torch.float32)
                with amp_ctx:
                    k1 = self.forward(x, t0).float()
                    k2 = self.forward(x + 0.5 * step * k1, tm).float()
                    k3 = self.forward(x + 0.5 * step * k2, tm).float()
                    k4 = self.forward(x + step * k3, t1).float()
                x = x + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                t += step
            out_chunks.append(x.cpu().numpy())
        return np.concatenate(out_chunks, axis=0)


def train_galaxyflow2_cfm(
    x_train: np.ndarray,
    x_val: np.ndarray,
    epochs: int = 400,
    batch_size: int = 16384,
    lr: float = 3e-4,
    width: int = 512,
    num_blocks: int = 4,
    time_fourier_freqs: int = 16,
    age_fourier_freqs: int = 64,
    seed: int = 42,
    device: str = "cuda",
    checkpoint_path: Optional[str] = None,
    use_bf16: bool = True,
    verbose: bool = True,
) -> Tuple[GalaxyFlow2CFM, Dict[str, list]]:
    """Train GalaxyFlow 2.0 CFM model on GPU (Paper 2 Sec. 3.1)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(device)

    # Keep entire dataset resident on GPU when it easily fits (7.35M x 9 x 4B ~ 265 MB << 24 GB VRAM!)
    tr_tensor = torch.from_numpy(x_train.astype(np.float32)).to(dev)
    val_tensor = torch.from_numpy(x_val.astype(np.float32)).to(dev)

    model = GalaxyFlow2CFM(
        dim=x_train.shape[1],
        width=width,
        num_blocks=num_blocks,
        time_fourier_freqs=time_fourier_freqs,
        age_fourier_freqs=age_fourier_freqs,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    n_tr = tr_tensor.shape[0]
    n_val = val_tensor.shape[0]
    amp_enabled = use_bf16 and dev.type == "cuda"

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: Dict[str, list] = {"epoch": [], "train_loss": [], "val_loss": [], "lr": [], "elapsed_s": []}
    t_start = time.time()

    # Fixed validation evaluation noise for low-variance validation tracking
    val_gen = torch.Generator(device=dev)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        tr_loss_sum = 0.0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            x1 = tr_tensor[idx]
            b = x1.shape[0]
            x0 = torch.randn_like(x1)
            t = torch.rand((b, 1), device=dev, dtype=torch.float32)
            xt = (1.0 - t) * x0 + t * x1
            target = x1 - x0

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred = model(xt, t)
                loss = ((pred - target) ** 2).mean()
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * b

        scheduler.step()
        tr_loss = tr_loss_sum / n_tr

        # Validation evaluation
        model.eval()
        val_gen.manual_seed(12345)
        val_loss_sum = 0.0
        with torch.no_grad():
            for s in range(0, n_val, batch_size):
                x1 = val_tensor[s : s + batch_size]
                b = x1.shape[0]
                x0 = torch.randn(x1.shape, generator=val_gen, device=dev, dtype=torch.float32)
                t = torch.rand((b, 1), generator=val_gen, device=dev, dtype=torch.float32)
                xt = (1.0 - t) * x0 + t * x1
                target = x1 - x0
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    pred = model(xt, t)
                    vloss = ((pred - target) ** 2).mean()
                val_loss_sum += float(vloss.item()) * b
        val_loss = val_loss_sum / n_val

        elapsed = time.time() - t_start
        cur_lr = float(optimizer.param_groups[0]["lr"])
        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(cur_lr)
        history["elapsed_s"].append(elapsed)

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None and (ep % 25 == 0 or ep == epochs):
                torch.save(best_state, checkpoint_path)

        if verbose and (ep == 1 or ep % 20 == 0 or ep == epochs):
            print(
                f"  [CFM ep={ep:4d}/{epochs}] train_mse={tr_loss:.6f} val_mse={val_loss:.6f} "
                f"best={best_val:.6f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    if checkpoint_path is not None:
        torch.save(best_state, checkpoint_path)
    return model, history
