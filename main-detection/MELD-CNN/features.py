"""MELD-CNN features: causal MMD/Energy of 20 ms descriptors + lagged-reference MMD -> [130, 32] sequences.

Pipeline (all causal: a value at endpoint e uses samples before e only)
1. Descriptors on 200-sample windows, hop 100, from the configured warm-up time (0.025 s):
   level channels (Ipv Vpv Vdc Iabc If Vabc Vf) -> (mean, std); phases (ia..vc) -> (RMS, mean).
2. Source F0 bank (from 3 s on): median/MAD scaling, kernel bandwidths, maxima of every score.
3. Context h compares descriptor windows in [e-2h, e-h) and [e-h, e):
   Gaussian MMD (h = .2 .5 1 2 s) 13x4 = 52, Energy distance (h = .04 .08 .16 s) 13x3 = 39.
4. Lag channels: Gaussian MMD of [e-h, e) vs [e-lag-h, e-lag), (h, lag) = (1,2) (1,4) (1,6) s: 39 scores.
   The older window never reaches before start_seconds.
5. log1p(MMD / source-F0 max), z-score on source train (std floor, clip), invalid -> 0.
   Internal validity masks are used only for masking/zero-filling and are NOT fed to the CNN.
6. 32 consecutive endpoints (10 ms apart) end at each evaluation window's right edge; all 32 must exist.
Default channel order: [52 Gaussian | 39 Energy | 39 Lag] (130 channels; configurable component subset).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ['Ipv', 'Vpv', 'Vdc', 'ia', 'ib', 'ic', 'va', 'vb', 'vc', 'Iabc', 'If', 'Vabc', 'Vf']
LEVEL_CHANNELS = {'Ipv', 'Vpv', 'Vdc', 'Iabc', 'If', 'Vabc', 'Vf'}
COMPONENTS = ('gaussian', 'energy', 'lag')
SCORE_KINDS = ('meld', 'simple_diff', 'zero_pattern')
N_LAG = 3


def selected_score_kind(cfg):
    """Score statistic family: 'meld' (default), 'simple_diff' (mean+std L2^2), or 'zero_pattern' (noise+zero-fill)."""
    kind = cfg.get('features', {}).get('score_kind', 'meld')
    if kind not in SCORE_KINDS:
        raise ValueError(f'unknown score_kind: {kind!r}; choose from {list(SCORE_KINDS)}')
    return kind


def selected_components(cfg):
    """Canonical non-empty subset of ('gaussian', 'energy', 'lag') selected in cfg."""
    raw = cfg.get('features', {}).get('components', COMPONENTS)
    if isinstance(raw, str):
        raw = [raw]
    requested = list(raw)
    invalid = [name for name in requested if name not in COMPONENTS]
    if invalid:
        raise ValueError(f'unknown feature components: {invalid}; choose from {list(COMPONENTS)}')
    chosen = tuple(name for name in COMPONENTS if name in requested)
    if not chosen:
        raise ValueError(f'at least one feature component is required from {list(COMPONENTS)}')
    return chosen


def channel_group_sizes(cfg):
    """Number of scales per sensor variable for each active feature component."""
    opts = cfg['features']
    sizes = {
        'gaussian': len(opts['gaussian_contexts_seconds']),
        'energy': len(opts['energy_contexts_seconds']),
        'lag': len(cfg['lags']),
    }
    return tuple(sizes[name] for name in selected_components(cfg))


def dropout_layout(cfg, drop_lag=False):
    """Return (drop_group_sizes, trailing_channels) for variable-level feature_dropout.

    By default (drop_lag=False), active adjacent groups ('gaussian', 'energy') are
    dropped together per sensor while lagged discrepancy channels remain intact,
    protecting slow-drift PI faults once the 10 clock masks are removed. Set
    drop_lag=True to drop across all active groups including 'lag'.
    """
    opts = cfg['features']
    sizes = {
        'gaussian': len(opts['gaussian_contexts_seconds']),
        'energy': len(opts['energy_contexts_seconds']),
        'lag': len(cfg['lags']),
    }
    comps = selected_components(cfg)
    drop_sizes = tuple(sizes[c] for c in comps if drop_lag or c != 'lag')
    keep_sizes = tuple(sizes[c] for c in comps if not drop_lag and c == 'lag')
    return drop_sizes, len(VARIABLES) * sum(keep_sizes)


@dataclass
class Recording:
    name: str
    values: np.ndarray
    times: np.ndarray
    segments: np.ndarray


def read_recording(path, cfg):
    path = Path(path)
    frame = pd.read_csv(path)
    times = frame.Time.to_numpy(dtype=np.float64)
    values = frame[VARIABLES].to_numpy(dtype=np.float64)
    dt = np.diff(times)
    period = 1 / cfg['sample_rate_hz']
    if (len(times) < 2 or not np.isfinite(times).all() or (dt <= 0).any()
            or abs(np.median(dt) / period - 1) > .01 or not np.isfinite(values).all()):
        raise ValueError(f'{path}: require finite data and increasing 10 kHz timestamps')
    segments = np.r_[0, np.cumsum(dt > 2 * period)].astype(np.int64)
    return Recording(path.stem, values, times, segments)


def crop(rec, start, end=None):
    """Recording from start to optional exclusive end, with times reset to 0."""
    keep = rec.times >= start
    if end is not None:
        keep &= rec.times < end
    if not keep.any():
        raise ValueError(f'{rec.name}: empty crop for start={start}, end={end}')
    times, segments = rec.times[keep], rec.segments[keep]
    return Recording(rec.name, rec.values[keep], times - times[0], segments - segments[0])


# ----------------------------------------------------------------------------- kernels (from mmd_onset/detector.py)
def squared_distances(x):
    result = np.zeros((len(x), len(x)), dtype=float)
    for column in x.T:
        difference = column[:, None] - column[None, :]
        result += difference * difference
    return result


def bandwidth(x, max_points, floor):
    """Median pairwise distance of up to `max_points` evenly spaced rows."""
    count = min(len(x), max_points)
    subset = x[np.linspace(0, len(x) - 1, count, dtype=int)]
    values = squared_distances(subset)[np.triu_indices(count, 1)]
    base = float(np.sqrt(np.median(values))) if len(values) else 0.
    return max(base, floor)


def gaussian_kernel(x, base, factors, distances=None):
    if distances is None:
        distances = squared_distances(x)
    kernel = np.zeros_like(distances)
    for factor in factors:
        kernel += np.exp(-distances / (2. * (base * factor) ** 2)) / len(factors)
    return kernel


def energy_kernel(x, distances=None):
    if distances is None:
        distances = squared_distances(x)
    return -np.sqrt(distances)


# ----------------------------------------------------------------------------- descriptors and MMD
def descriptors(rec, cfg, minimum_time=None):
    """ends [n] (sample index after the window), values [n,13,2], segment [n]."""
    opts = cfg['features']
    width, hop = opts['descriptor_samples'], opts['hop_samples']
    starts = np.arange(0, len(rec.times) - width + 1, hop, dtype=np.int64)
    keep = rec.segments[starts] == rec.segments[starts + width - 1]
    elapsed = rec.times - rec.times[0]
    min_time = cfg['warmup_seconds'] if minimum_time is None else minimum_time
    keep &= elapsed[starts] >= min_time
    starts = starts[keep]
    if not len(starts):
        raise ValueError(f'{rec.name}: no complete descriptor windows')
    raw = rec.values[starts[:, None] + np.arange(width)]  # [n, width, 13]
    out = np.empty((len(starts), 13, 2))
    for j, channel in enumerate(VARIABLES):
        x = raw[:, :, j]
        if channel in LEVEL_CHANNELS:
            out[:, j] = np.column_stack([x.mean(1), x.std(1)])
        else:
            out[:, j] = np.column_stack([np.sqrt(np.mean(x * x, 1)), x.mean(1)])
    return starts + width, out, rec.segments[starts]


def _bounds(ends, width, h):
    starts = ends - width
    a = np.searchsorted(starts, ends - 2 * h, side='left')
    b = np.searchsorted(starts, ends - h - width, side='right')
    c = np.searchsorted(starts, ends - h, side='left')
    d = np.searchsorted(starts, ends - width, side='right')
    return a, b, c, d, (ends - 2 * h >= starts[0]) & (b - a >= 2) & (d - c >= 2)


def _lag_bounds(ends, width, h, lag):
    starts = ends - width
    a = np.searchsorted(starts, ends - lag - h, side='left')
    b = np.searchsorted(starts, ends - lag - width, side='right')
    c = np.searchsorted(starts, ends - h, side='left')
    d = np.searchsorted(starts, ends - width, side='right')
    return a, b, c, d, (ends - lag - h >= starts[0]) & (b - a >= 2) & (d - c >= 2)


def _kernel_integral(kernel):
    """Build one 2D prefix-sum table and non-PSD tolerance for all contexts using this kernel."""
    if not np.isfinite(kernel).all():
        raise ValueError('non-finite kernel matrix')
    max_abs = float(np.max(np.abs(kernel))) if kernel.size else 0.0
    tolerance = 1e-8 * max(1.0, max_abs)
    return np.pad(kernel.cumsum(0).cumsum(1), ((1, 0), (1, 0))), tolerance


def _integral_scores(integral, bounds, tolerance=1e-8):
    """Exact V-statistic MMD^2 between descriptor index ranges [a,b) and [c,d)."""
    a, b, c, d, valid = bounds
    out = np.zeros(len(valid))
    if not valid.any():
        return out
    a, b, c, d = [x[valid] for x in (a, b, c, d)]

    def rect(a, b, c, d):
        return integral[b, d] - integral[a, d] - integral[b, c] + integral[a, c]
    nl, nr = b - a, d - c
    score = rect(a, b, a, b) / nl ** 2 + rect(c, d, c, d) / nr ** 2 - 2.0 * rect(a, b, c, d) / (nl * nr)
    if not np.isfinite(score).all() or np.any(score < -tolerance):
        raise ValueError(f'invalid MMD^2 score (min={float(np.min(score)):.3e}, tol={tolerance:.3e})')
    out[valid] = np.maximum(score, 0.0)
    return out


def _kernel_scores(kernel, bounds):
    """Exact V-statistic MMD^2 between descriptor index ranges [a,b) and [c,d)."""
    integral, tolerance = _kernel_integral(kernel)
    return _integral_scores(integral, bounds, tolerance)


def _simple_diff_integral(x):
    """1D prefix sums of x and x^2 in float64 for O(n) mean+std squared-difference scores."""
    arr = np.asarray(x, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError('non-finite descriptor values')
    zeros = np.zeros((1, arr.shape[1]), dtype=np.float64)
    return np.vstack([zeros, np.cumsum(arr, axis=0)]), np.vstack([zeros, np.cumsum(arr * arr, axis=0)])


def _simple_diff_scores(s1, s2, bounds):
    """Squared L2 difference of window means and stds between [a,b) and [c,d): ||mu_R-mu_L||^2 + ||sd_R-sd_L||^2."""
    a, b, c, d, valid = bounds
    out = np.zeros(len(valid), dtype=np.float64)
    if not valid.any():
        return out
    a, b, c, d = [idx[valid] for idx in (a, b, c, d)]
    nl = (b - a)[:, None].astype(np.float64)
    nr = (d - c)[:, None].astype(np.float64)
    ml = (s1[b] - s1[a]) / nl
    mr = (s1[d] - s1[c]) / nr
    vl = np.maximum((s2[b] - s2[a]) / nl - ml * ml, 0.0)
    vr = np.maximum((s2[d] - s2[c]) / nr - mr * mr, 0.0)
    score = np.sum((mr - ml) ** 2, axis=1) + np.sum((np.sqrt(vr) - np.sqrt(vl)) ** 2, axis=1)
    out[valid] = np.maximum(score, 0.0)
    return out


def _all_profiles(rec, ends, desc, seg, bank, cfg, start_seconds=None):
    """Single-pass base (Gaussian + Energy, or simple_diff) and lagged profiles in unified elapsed coordinates."""
    opts = cfg['features']
    score_kind = selected_score_kind(cfg)
    fs, width = cfg['sample_rate_hz'], opts['descriptor_samples']
    contexts = opts['gaussian_contexts_seconds'] + opts['energy_contexts_seconds']
    n_gauss = len(opts['gaussian_contexts_seconds'])
    n_energy = len(opts['energy_contexts_seconds'])
    n_lag = len(cfg['lags'])
    n_vars = len(VARIABLES)
    if start_seconds is None:
        start_seconds = cfg['start_seconds']
    elapsed = rec.times - rec.times[0]
    first_allowed = int(np.searchsorted(elapsed, start_seconds))
    raw = np.zeros((len(ends), n_vars * (n_gauss + n_energy)))
    masks = np.zeros((len(ends), n_gauss + n_energy), dtype=bool)
    lraw = np.zeros((len(ends), n_vars * n_lag))
    lmask = np.zeros((len(ends), n_lag), dtype=bool)
    center, scale, bands = (np.asarray(bank[k]) for k in ('center', 'scale', 'bandwidth'))
    for segment in np.unique(seg):
        sel = np.flatnonzero(seg == segment)
        e = ends[sel]
        bounds = [_bounds(e, width, int(round(h * fs))) for h in contexts]
        masks[sel] = np.column_stack([bd[-1] for bd in bounds])
        lag_bounds = []
        for h, lag in cfg['lags']:
            h_n, lag_n = int(round(h * fs)), int(round(lag * fs))
            a, b, c, d, valid = _lag_bounds(e, width, h_n, lag_n)
            lag_bounds.append((a, b, c, d, valid & (e - lag_n - h_n >= first_allowed)))
        lmask[sel] = np.column_stack([bd[-1] for bd in lag_bounds])
        for j in range(n_vars):
            x = (desc[sel, j] - center[j]) / scale[j]
            if score_kind == 'simple_diff':
                s1, s2 = _simple_diff_integral(x)
                for k in range(n_gauss):
                    raw[sel, j * n_gauss + k] = _simple_diff_scores(s1, s2, bounds[k])
                for k, bd in enumerate(lag_bounds):
                    lraw[sel, j * n_lag + k] = _simple_diff_scores(s1, s2, bd)
                for k in range(n_energy):
                    raw[sel, n_vars * n_gauss + j * n_energy + k] = _simple_diff_scores(
                        s1, s2, bounds[n_gauss + k]
                    )
            else:
                distances = squared_distances(x)
                g_int, g_tol = _kernel_integral(gaussian_kernel(x, bands[j], opts['bandwidth_factors'], distances))
                for k in range(n_gauss):
                    raw[sel, j * n_gauss + k] = _integral_scores(g_int, bounds[k], g_tol)
                for k, bd in enumerate(lag_bounds):
                    lraw[sel, j * n_lag + k] = _integral_scores(g_int, bd, g_tol)
                e_int, e_tol = _kernel_integral(energy_kernel(x, distances))
                for k in range(n_energy):
                    raw[sel, n_vars * n_gauss + j * n_energy + k] = _integral_scores(
                        e_int, bounds[n_gauss + k], e_tol
                    )
    return raw, masks, lraw, lmask


def raw_profiles(ends, desc, seg, bank, cfg):
    """Base adjacent discrepancy profiles (Gaussian + Energy MMD, or simple_diff) and shared validity masks."""
    opts = cfg['features']
    score_kind = selected_score_kind(cfg)
    contexts = opts['gaussian_contexts_seconds'] + opts['energy_contexts_seconds']
    n_gauss = len(opts['gaussian_contexts_seconds'])
    n_energy = len(opts['energy_contexts_seconds'])
    n_vars = len(VARIABLES)
    raw = np.zeros((len(ends), n_vars * (n_gauss + n_energy)))
    masks = np.zeros((len(ends), n_gauss + n_energy), dtype=bool)
    center, scale, bands = (np.asarray(bank[k]) for k in ('center', 'scale', 'bandwidth'))
    for segment in np.unique(seg):
        sel = np.flatnonzero(seg == segment)
        bounds = [_bounds(ends[sel], opts['descriptor_samples'], int(round(h * cfg['sample_rate_hz'])))
                  for h in contexts]
        masks[sel] = np.column_stack([b[-1] for b in bounds])
        for j in range(n_vars):
            x = (desc[sel, j] - center[j]) / scale[j]
            if score_kind == 'simple_diff':
                s1, s2 = _simple_diff_integral(x)
                for k in range(n_gauss):
                    raw[sel, j * n_gauss + k] = _simple_diff_scores(s1, s2, bounds[k])
                for k in range(n_energy):
                    raw[sel, n_vars * n_gauss + j * n_energy + k] = _simple_diff_scores(
                        s1, s2, bounds[n_gauss + k]
                    )
            else:
                distances = squared_distances(x)
                g_int, g_tol = _kernel_integral(gaussian_kernel(x, bands[j], opts['bandwidth_factors'], distances))
                for k in range(n_gauss):
                    raw[sel, j * n_gauss + k] = _integral_scores(g_int, bounds[k], g_tol)
                e_int, e_tol = _kernel_integral(energy_kernel(x, distances))
                for k in range(n_energy):
                    raw[sel, n_vars * n_gauss + j * n_energy + k] = _integral_scores(
                        e_int, bounds[n_gauss + k], e_tol
                    )
    return raw, masks


def lag_raw(rec, bank, cfg, start_seconds):
    """Lagged discrepancy [n, 13*n_lag] (column j*n_lag+k) and validity [n, n_lag]; older window starts >= start_seconds."""
    ends, desc, seg = descriptors(rec, cfg)
    score_kind = selected_score_kind(cfg)
    fs, width = cfg['sample_rate_hz'], cfg['features']['descriptor_samples']
    n_lag = len(cfg['lags'])
    n_vars = len(VARIABLES)
    elapsed = rec.times - rec.times[0]
    first_allowed = int(np.searchsorted(elapsed, start_seconds))
    center, scale, bands = (np.asarray(bank[k]) for k in ('center', 'scale', 'bandwidth'))
    raw = np.zeros((len(ends), n_vars * n_lag))
    masks = np.zeros((len(ends), n_lag), dtype=bool)
    for segment in np.unique(seg):
        sel = np.flatnonzero(seg == segment)
        e = ends[sel]
        bounds = []
        for h, lag in cfg['lags']:
            h_n, lag_n = int(round(h * fs)), int(round(lag * fs))
            a, b, c, d, valid = _lag_bounds(e, width, h_n, lag_n)
            bounds.append((a, b, c, d, valid & (e - lag_n - h_n >= first_allowed)))
        masks[sel] = np.column_stack([bd[-1] for bd in bounds])
        for j in range(n_vars):
            x = (desc[sel, j] - center[j]) / scale[j]
            if score_kind == 'simple_diff':
                s1, s2 = _simple_diff_integral(x)
                for k, bd in enumerate(bounds):
                    raw[sel, j * n_lag + k] = _simple_diff_scores(s1, s2, bd)
            else:
                g_int, g_tol = _kernel_integral(
                    gaussian_kernel(x, bands[j], cfg['features']['bandwidth_factors'])
                )
                for k, bd in enumerate(bounds):
                    raw[sel, j * n_lag + k] = _integral_scores(g_int, bd, g_tol)
    return ends, raw, masks, seg


def expanded_masks(masks, n_gauss=4):
    """[..., n_gauss + n_energy] -> [..., 13*(n_gauss + n_energy)]: context validity shared by all 13 variables."""
    n_vars = len(VARIABLES)
    return np.concatenate([np.tile(masks[..., :n_gauss], (1, n_vars)),
                           np.tile(masks[..., n_gauss:], (1, n_vars))], axis=-1)


# ----------------------------------------------------------------------------- source-only calibration
def fit_bank(reference, cfg):
    """Scales, bandwidths and score maxima from the SOURCE F0 recording, elapsed >= startup_seconds."""
    opts, t0 = cfg['features'], cfg['startup_seconds']
    n_gauss = len(opts['gaussian_contexts_seconds'])
    ends, desc, seg = descriptors(reference, cfg, t0)
    center = np.median(desc, axis=0)
    elapsed = reference.times - reference.times[0]
    amplitude = np.median(np.abs(reference.values[elapsed >= t0]), axis=0)
    floor = np.maximum(opts['relative_floor'] * amplitude,
                       [opts['voltage_floor'] if c in ('Vpv', 'Vdc', 'Vabc') else opts['absolute_floor']
                        for c in VARIABLES])
    scale = np.maximum(1.4826 * np.median(np.abs(desc - center), axis=0), floor[:, None])
    bands = [bandwidth((desc[:, j] - center[j]) / scale[j], opts['max_reference_points'], opts['bandwidth_floor'])
             for j in range(len(VARIABLES))]
    bank = dict(reference=reference.name, center=center.tolist(), scale=scale.tolist(), bandwidth=bands)
    raw, masks = raw_profiles(ends, desc, seg, bank, cfg)
    valid = expanded_masks(masks, n_gauss)
    bank['maxima'] = np.maximum([raw[valid[:, j], j].max() for j in range(raw.shape[1])], opts['mmd_floor']).tolist()
    _, lraw, lmask, _ = lag_raw(reference, bank, cfg, t0)  # calibrate the lag channels after start-up too
    lvalid = np.tile(lmask, (1, len(VARIABLES)))
    bank['lag_maxima'] = np.maximum([lraw[lvalid[:, c], c].max() for c in range(lraw.shape[1])],
                                    opts['mmd_floor']).tolist()
    return bank


# ----------------------------------------------------------------------------- windows and sequences
def window_metadata(rec, cfg, onset=None):
    """Evaluation windows (200 samples, stride 200) with elapsed centre >= start_seconds.
    label = 1 from the onset on (None = all normal); near_onset marks |centre - onset| < guard."""
    width = cfg['evaluation_window_samples']
    starts = np.arange(0, len(rec.times) - width + 1, cfg['evaluation_stride_samples'], dtype=np.int64)
    centers, right = starts + width // 2, starts + width - 1
    elapsed = rec.times - rec.times[0]
    keep = (elapsed[centers] >= cfg['start_seconds']) & (rec.segments[starts] == rec.segments[right])
    t = rec.times[centers[keep]]
    label = np.zeros(len(t), dtype=np.int64) if onset is None else (t >= onset).astype(np.int64)
    near = np.zeros(len(t), dtype=bool) if onset is None else np.abs(t - onset) < cfg['onset_guard_seconds']
    return pd.DataFrame(dict(recording=rec.name, right_sample_index=right[keep], center_time=t,
                             label=label, near_onset=near))


def _grid(ends, segments, endpoints, length):
    """Indices of the `length` descriptors ending at each endpoint; rows without a full history are dropped."""
    idx = np.searchsorted(ends, endpoints)
    safe = np.minimum(idx, len(ends) - 1)
    keep = (idx < len(ends)) & (ends[safe] == endpoints) & (idx >= length - 1)
    keep &= segments[safe] == segments[np.maximum(0, safe - length + 1)]
    return safe[keep, None] - np.arange(length - 1, -1, -1), keep


def raw_sequences(rec, bank, cfg, onset=None):
    """Unscaled base [N,91+7,T] and lag [N,39+3,T] sequences (carrying internal masks) plus window metadata."""
    ends, desc, seg = descriptors(rec, cfg)
    raw, masks, lraw, lmask = _all_profiles(rec, ends, desc, seg, bank, cfg, cfg['start_seconds'])
    base = np.concatenate([np.log1p(raw / np.asarray(bank['maxima'])), masks], 1).astype(np.float32)
    lag = np.concatenate([np.log1p(lraw / np.asarray(bank['lag_maxima'])), lmask], 1).astype(np.float32)
    meta = window_metadata(rec, cfg, onset)
    grid, keep = _grid(ends, seg, meta.right_sample_index.to_numpy() + 1, cfg['features']['sequence_length'])
    meta = meta.loc[keep].reset_index(drop=True)
    return base[grid].transpose(0, 2, 1).copy(), lag[grid].transpose(0, 2, 1).copy(), meta


def _masked_moments(x, valid):
    """Masked mean and population std over axes (0, 2), returning (0, 1) where count == 0."""
    count = valid.sum((0, 2))
    has_valid = count > 0
    safe_count = np.where(has_valid, count, 1)
    mean = np.where(has_valid, (x * valid).sum((0, 2), dtype=np.float64) / safe_count, 0.0)
    var = np.where(
        has_valid,
        (((x.astype(np.float64) - mean[None, :, None]) ** 2) * valid).sum((0, 2)) / safe_count,
        1.0,
    )
    return mean, np.sqrt(var)


def _base_valid(base, n_gauss=4, n_energy=3):
    n_scores = len(VARIABLES) * (n_gauss + n_energy)
    return expanded_masks(base[:, n_scores:].transpose(0, 2, 1), n_gauss).transpose(0, 2, 1) > 0


def _lag_valid(lag, n_lag=N_LAG):
    n_scores = len(VARIABLES) * n_lag
    return np.tile(lag[:, n_scores:] > 0, (1, len(VARIABLES), 1))


def fit_scaler(base, lag, cfg=None):
    """Source-train mean/std of every score, valid entries only."""
    if cfg is not None:
        n_gauss = len(cfg['features']['gaussian_contexts_seconds'])
        n_energy = len(cfg['features']['energy_contexts_seconds'])
        n_lag = len(cfg['lags'])
    else:
        n_gauss, n_energy, n_lag = 4, 3, N_LAG
    n_base = len(VARIABLES) * (n_gauss + n_energy)
    n_lag_scores = len(VARIABLES) * n_lag
    bm, bs = _masked_moments(base[:, :n_base], _base_valid(base, n_gauss, n_energy))
    lm, ls = _masked_moments(lag[:, :n_lag_scores], _lag_valid(lag, n_lag))
    return dict(base_mean=bm.tolist(), base_std=bs.tolist(), lag_mean=lm.tolist(), lag_std=ls.tolist())


def _z(x, mean, std, valid, cfg):
    std = np.maximum(std, cfg['features']['std_floor'])
    z = np.clip((x - np.asarray(mean)[None, :, None]) / std[None, :, None], -cfg['features']['clip'], cfg['features']['clip'])
    return np.where(valid, z, 0)


def assemble(base, lag, scaler, cfg, rng=None):
    """Scaled score tensor [N, C, T] for active components in ('gaussian', 'energy', 'lag') (130ch default, no masks).

    When cfg['features']['score_kind'] == 'zero_pattern', preserves the exact missing-history 0.0
    zero-fill pattern while replacing every valid entry with clipped i.i.d. N(0, 1) noise.
    """
    opts = cfg['features']
    score_kind = selected_score_kind(cfg)
    n_gauss = len(opts['gaussian_contexts_seconds'])
    n_energy = len(opts['energy_contexts_seconds'])
    n_lag = len(cfg['lags'])
    n_vars = len(VARIABLES)
    n_gauss_ch = n_vars * n_gauss
    n_base_ch = n_vars * (n_gauss + n_energy)
    n_lag_ch = n_vars * n_lag
    b_valid = _base_valid(base, n_gauss, n_energy)
    l_valid = _lag_valid(lag, n_lag)
    if score_kind == 'zero_pattern':
        gen = np.random.default_rng() if rng is None else rng
        clip = float(opts['clip'])
        b = np.where(b_valid, np.clip(gen.standard_normal(b_valid.shape), -clip, clip), 0.0)
        lg = np.where(l_valid, np.clip(gen.standard_normal(l_valid.shape), -clip, clip), 0.0)
    else:
        b = _z(base[:, :n_base_ch], scaler['base_mean'], np.asarray(scaler['base_std']), b_valid, cfg)
        lg = _z(lag[:, :n_lag_ch], scaler['lag_mean'], np.asarray(scaler['lag_std']), l_valid, cfg)
    active = selected_components(cfg)
    parts = []
    if 'gaussian' in active:
        parts.append(b[:, :n_gauss_ch])
    if 'energy' in active:
        parts.append(b[:, n_gauss_ch:n_base_ch])
    if 'lag' in active:
        parts.append(lg)
    return np.concatenate(parts, 1).astype(np.float32)
