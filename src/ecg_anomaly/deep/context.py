"""The networks of the research mode: their input, training and data of healthy people.

Used by scripts/build_deep_detector.py (the saved weights of the app), scripts/check_deep_fit.py
and the experiments in scripts/research. Training needs PyTorch.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from ..data import AAMI_MAP, EcgRecord, load_record
from ..demo.core import NORM, WINDOW
from ..evaluation.experiment import make_variants
from ..features import FEATURE_SETS
from ..features.dataset import ensure_sparsity_columns, list_records, record_table
from ..preprocessing import preprocess
from .autoencoder import Conv1dAE
from .data import rhythm_channels

FS = 250.0
DEMO_RECORD = "16265"
HALF = 300                          # samples at 250 Hz on each side of the R peak: 1.2 s
LENGTH = HALF                       # window length after keeping every second sample
CENTRE = slice(150 - 31, 150 + 56)  # 0.25 s before to 0.45 s after the R peak, at 125 Hz


def load_slice(name: str, data_dir, start_h: float, hours: float) -> EcgRecord:
    """``hours`` of one record from ``start_h``, resampled to 250 Hz, with its beat annotations."""
    import wfdb

    path = str(Path(data_dir) / name)
    head = wfdb.rdheader(path)
    fs, length = float(head.fs), head.sig_len
    n = min(int(hours * 3600 * fs), length)
    a = min(int(start_h * 3600 * fs), length - n)
    rec = wfdb.rdrecord(path, sampfrom=a, sampto=a + n, channels=[0])
    ann = wfdb.rdann(path, "atr", sampfrom=a, sampto=a + n, shift_samps=True)
    symbols, samples = np.asarray(ann.symbol), np.asarray(ann.sample, dtype=int)
    keep = np.isin(symbols, list(AAMI_MAP))
    symbols, samples = symbols[keep], samples[keep]
    ratio = Fraction(FS / fs).limit_denominator(1000)
    sig = resample_poly(np.nan_to_num(rec.p_signal[:, 0]), ratio.numerator, ratio.denominator)
    samples = np.clip(np.round(samples * FS / fs).astype(int), 0, len(sig) - 1)
    return EcgRecord(name, FS, sig, rec.sig_name[0], samples, symbols)


def records_of(folder, names=None, hours=None):
    names = names or list_records(folder)
    for name in names:
        rec = load_record(name, folder, target_fs=250.0)
        if hours:
            n = int(hours * 3600 * rec.fs)
            keep = rec.ann_samples < n
            rec.signal = rec.signal[:n]
            rec.ann_samples, rec.ann_symbols = rec.ann_samples[keep], rec.ann_symbols[keep]
        yield rec


def windows(signal, samples):
    """2.4 s around every R peak at 125 Hz, each with zero mean and unit variance."""
    y = np.pad(signal, HALF, mode="edge")
    idx = samples[:, None] + np.arange(0, 2 * HALF, 2)[None, :]
    w = y[idx].astype(np.float32)
    w -= w.mean(1, keepdims=True)
    return w / np.maximum(w.std(1, keepdims=True), 1e-6)


def build_set(records):
    """``records``: EcgRecord objects. Returns the beat table and the network input (n, 3, 300)."""
    tables, waves, shapes = [], [], []
    for rec in records:
        table, beats = record_table(rec)
        shapes.append(beats.astype(np.float32))
        waves.append(windows(preprocess(rec.signal, rec.fs), table["sample"].to_numpy()))
        tables.append(table)
        print(f"    {rec.name}: {len(table)} beats", flush=True)
    table = pd.concat(tables, ignore_index=True)
    wave = np.concatenate(waves)
    ratios = rhythm_channels(table, 1.0)[:, :, None] * np.ones((1, 1, LENGTH), np.float32)
    x = np.concatenate([wave[:, None, :], ratios.astype(np.float32)], axis=1)
    beats = np.concatenate(shapes)                     # the short z-scored beats, for the features
    return ensure_sparsity_columns(table, beats), x


def features(table):
    cols = FEATURE_SETS["all"]
    x = make_variants(table.reset_index(drop=True), [NORM], WINDOW)[NORM][cols].to_numpy(float)
    return np.clip(np.nan_to_num(x), -10, 10).astype(np.float32)


def hide(x):
    x = x.clone()
    x[:, 0, CENTRE] = 0.0
    return x


def loss_of(model, batch, masked):
    if masked:
        return ((model(hide(batch))[:, 0, CENTRE] - batch[:, 0, CENTRE]) ** 2).mean()
    d = (model(batch) - batch) ** 2
    return d[:, 0].mean() + d[:, 1:].mean()


def train(x_train, x_val, latent, masked, epochs, seed=0):
    torch.manual_seed(seed)
    model = Conv1dAE(3, LENGTH, latent)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-5)
    xt, xv = torch.from_numpy(x_train), torch.from_numpy(x_val)
    best, state, wait = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt)).split(512):
            opt.zero_grad()
            loss_of(model, xt[idx], masked).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = np.mean([loss_of(model, b, masked).item() for b in xv.split(1024)])
        print(f"    epoch {epoch + 1}: {val:.4f}", flush=True)
        if val < best - 1e-5:
            best, state, wait = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait == 6:
                break
    model.load_state_dict(state)
    return model


def feature_autoencoder(train, val, size, epochs=80, seed=0):
    torch.manual_seed(seed)
    n = train.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(n, 20), torch.nn.GELU(), torch.nn.Linear(20, size),
                              torch.nn.Linear(size, 20), torch.nn.GELU(), torch.nn.Linear(20, n))
    opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5)
    t, v = torch.as_tensor(train), torch.as_tensor(val)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        for idx in torch.randperm(len(t)).split(512):
            opt.zero_grad()
            torch.nn.functional.smooth_l1_loss(net(t[idx]), t[idx]).backward()
            opt.step()
        with torch.no_grad():
            loss = torch.nn.functional.smooth_l1_loss(net(v), v).item()
        if loss < best - 1e-5:
            best, state, wait = loss, {k: w.clone() for k, w in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait == 8:
                break
    net.load_state_dict(state)

    def error(x):
        with torch.no_grad():
            r = net(torch.as_tensor(x)).numpy()
        return ((x - r) ** 2).mean(1)

    error.net = net
    return error
