"""1D convolutional autoencoder for single beats (PyTorch).

    beat (C, L) -> Conv1d x3 (stride 2) -> Linear -> latent code (default 16 numbers)
                -> Linear -> ConvTranspose1d x3 (stride 2) -> Conv1d -> reconstruction (C, L)

Trained with MSE on ALL beats of the training patients, with no labels. Because normal beats
are the vast majority, the network learns to reproduce them well; a beat it cannot reproduce
(unusual shape, or unusual rhythm when the rhythm channels are used) gets a large reconstruction
error, which is the anomaly score. Early stopping watches the loss on held-out patients.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import beat_error


class Conv1dAE(nn.Module):
    def __init__(self, channels: int = 1, length: int = 175, latent: int = 16, base: int = 16):
        super().__init__()
        self.channels, self.length, self.latent, self.base = channels, length, latent, base
        c1, c2, c3 = base, 2 * base, 4 * base
        self.enc = nn.Sequential(
            nn.Conv1d(channels, c1, 7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(c1, c2, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(c2, c3, 5, stride=2, padding=2), nn.ReLU(),
        )
        with torch.no_grad():
            self._enc_len = self.enc(torch.zeros(1, channels, length)).shape[-1]
        self._c3 = c3
        flat = c3 * self._enc_len
        self.to_latent = nn.Linear(flat, latent)
        self.from_latent = nn.Linear(latent, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(c3, c2, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(c2, c1, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose1d(c1, c1, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(c1, channels, 3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.enc(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(-1, self._c3, self._enc_len)
        out = self.dec(h)
        if out.shape[-1] >= self.length:
            return out[..., : self.length]
        return F.interpolate(out, size=self.length, mode="linear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def per_beat_loss(x: torch.Tensor, recon: torch.Tensor, rr_weight: float = 1.0) -> torch.Tensor:
    """Same quantity as ``data.beat_error`` (waveform MSE + rr_weight * rhythm-channel MSE)."""
    d = (x - recon) ** 2
    loss = d[:, 0, :].mean(dim=1)
    if d.shape[1] > 1:
        loss = loss + rr_weight * d[:, 1:, :].mean(dim=(1, 2))
    return loss


def _device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


@torch.no_grad()
def _mean_loss(model, x, rr_weight, batch_size, device) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(x), batch_size):
        b = x[i : i + batch_size].to(device)
        total += per_beat_loss(b, model(b), rr_weight).sum().item()
    return total / len(x)


def fit_autoencoder(x_train, x_val, latent: int = 16, base: int = 16, epochs: int = 30,
                    batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 1e-5,
                    patience: int = 5, rr_weight: float = 1.0, seed: int = 0, device=None,
                    log=None, noise: float = 0.0, init_model: "Conv1dAE | None" = None):
    """Train on ``x_train`` (n, C, L); stop when the loss on ``x_val`` stops improving.

    Returns ``(model, history)``; the model holds the weights of the best validation epoch and
    ``history`` is a dict with ``train`` and ``val`` loss per epoch (for the learning curve).

    ``noise``: std of Gaussian noise added to the waveform channel of the INPUT during training
    (denoising autoencoder; the target stays clean), which narrows the gap between training and
    new patients. ``init_model``: start from the weights of another model (fine-tuning).
    """
    dev = _device(device)
    torch.manual_seed(seed)
    xt = torch.as_tensor(np.asarray(x_train, dtype=np.float32))
    xv = torch.as_tensor(np.asarray(x_val, dtype=np.float32))
    model = Conv1dAE(xt.shape[1], xt.shape[2], latent, base).to(dev)
    if init_model is not None:
        model.load_state_dict(init_model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    hist = {"train": [], "val": []}
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        run = 0.0
        for i in range(0, len(xt), batch_size):
            b = xt[perm[i : i + batch_size]].to(dev)
            inp = b
            if noise > 0:
                inp = b.clone()
                inp[:, :1] = inp[:, :1] + noise * torch.randn_like(inp[:, :1])
            loss = per_beat_loss(b, model(inp), rr_weight).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item() * len(b)
        tr, va = run / len(xt), _mean_loss(model, xv, rr_weight, batch_size, dev)
        hist["train"].append(tr)
        hist["val"].append(va)
        if log:
            log(f"    epoch {ep:2d}  train {tr:.4f}  val {va:.4f}")
        if va < best - 1e-6:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


@torch.no_grad()
def reconstruct(model: Conv1dAE, x, batch_size: int = 2048, device=None) -> np.ndarray:
    dev = next(model.parameters()).device if device is None else _device(device)
    model.eval()
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32))
    out = [model(xt[i : i + batch_size].to(dev)).cpu().numpy() for i in range(0, len(xt), batch_size)]
    return np.concatenate(out) if out else np.empty_like(np.asarray(x, dtype=np.float32))


@torch.no_grad()
def encode(model: Conv1dAE, x, batch_size: int = 2048) -> np.ndarray:
    """Latent codes (n, latent) of the beats."""
    dev = next(model.parameters()).device
    model.eval()
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return np.concatenate([model.encode(xt[i : i + batch_size].to(dev)).cpu().numpy()
                           for i in range(0, len(xt), batch_size)])


def score_autoencoder(model: Conv1dAE, x, rr_weight: float = 1.0) -> np.ndarray:
    """Per-beat reconstruction error = anomaly score."""
    return beat_error(x, reconstruct(model, x), rr_weight)


def save_model(model: Conv1dAE, path) -> None:
    torch.save({"state": model.state_dict(), "channels": model.channels, "length": model.length,
                "latent": model.latent, "base": model.base}, path)


def load_model(path, device=None) -> Conv1dAE:
    ck = torch.load(path, map_location=_device(device), weights_only=True)
    m = Conv1dAE(ck["channels"], ck["length"], ck["latent"], ck["base"])
    m.load_state_dict(ck["state"])
    return m.to(_device(device)).eval()
