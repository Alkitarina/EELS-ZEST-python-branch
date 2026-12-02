"""Eight-neighbour spectral consistency diagnostics from EELS-ZEST."""

import numpy as np
from .numeric import EPS


def peak_centers(profiles):
    flat = profiles.reshape(-1, profiles.shape[-1])
    out = np.full(len(flat), np.nan)
    for i, v in enumerate(flat):
        if not np.isfinite(v).any():
            continue
        w = np.nan_to_num(v - np.nanmin(v))
        if not w.max():
            continue
        k = int(w.argmax())
        idx = np.arange(max(0, k - 1), min(len(w), k + 2))
        out[i] = np.dot(idx, w[idx]) / w[idx].sum()
    return out.reshape(profiles.shape[:2])


def evaluate(m, att, signal, s):
    t = np.asarray(m["T_raw"], dtype=float)
    shape = t.shape
    fields = (
        "neighbor_loss",
        "spectrum_neighbor_loss",
        "temperature_neighbor_z",
        "attention_peak_delta",
        "signal_peak_delta",
    )
    out = {k: np.full(shape, np.nan) for k in fields}
    warning = np.zeros(shape, np.uint16)
    bad = (~np.isfinite(t)) & (m["fit_status"] != 0)
    warning[bad] = 8
    interface = np.zeros(shape, bool)
    local = np.full(shape, np.nan)
    scores = m["attention"]
    peaks = (peak_centers(att), peak_centers(signal))
    for y, x in np.argwhere(np.isfinite(t)):
        p = (y, x)
        y0 = max(0, y - 1)
        x0 = max(0, x - 1)
        tile = np.s_[y0 : y + 2, x0 : x + 2]
        keep = np.isfinite(t[tile])
        keep[y - y0, x - x0] = False
        if keep.sum() < 2:
            continue
        v = t[tile][keep]
        av = scores[tile][keep]
        center = scores[p]
        if not np.isfinite(center):
            center = np.median(av[np.isfinite(av)]) if np.isfinite(av).any() else 0
        delta = [np.abs(np.where(np.isfinite(av), av, center) - center)]
        pats = []
        shifts = []
        for cube, pk in zip((att, signal), peaks):
            diff = np.sqrt(np.mean((cube[tile][keep] - cube[p]) ** 2, axis=1))
            pats.append(np.nan_to_num(diff))
            shifts.append(
                np.nan_to_num(abs(pk[tile][keep] - pk[p])) / max(cube.shape[-1] - 1, 1)
            )
        delta.extend(
            [
                s["spatial_interface_attention_weight"] * pats[0],
                0.5 * pats[1],
                s["spatial_peak_shift_weight"] * shifts[0],
                s["spatial_signal_peak_shift_weight"] * shifts[1],
            ]
        )
        distance = np.maximum.reduce(delta)
        edge = np.exp(-distance / max(s["spatial_edge_sigma"], EPS))
        trusted = edge >= 0.25
        ref = v[trusted] if trusted.sum() >= 2 else v
        med = local[p] = np.median(ref)
        z = out["temperature_neighbor_z"][p] = abs(t[p] - med) / max(
            1.4826 * np.median(abs(ref - med)), s["spatial_T_floor_K"], EPS
        )
        strength = edge.mean()
        out["neighbor_loss"][p] = s["spatial_neighbor_weight"] * z * strength
        out["spectrum_neighbor_loss"][p] = s[
            "spatial_spectrum_smooth_weight"
        ] * np.mean(pats[1] * edge)
        out["attention_peak_delta"][p], out["signal_peak_delta"][p] = (
            max(shifts[0]),
            max(shifts[1]),
        )
        if max(distance) > s["spatial_edge_sigma"]:
            interface[p] = True
            warning[p] |= 2
        if z > s["spatial_bad_pixel_z"] and strength > 0.35:
            bad[p] = True
            warning[p] |= 1
        if (
            abs(t[p] - med) >= s["spatial_refit_min_temp_delta_K"]
            and max(pat.mean() for pat in pats)
            <= s["spatial_refit_low_profile_delta_max"]
            and max(max(d) for d in shifts) <= s["spatial_refit_peak_shift_max"]
            and strength > 0.3
        ):
            warning[p] |= 16
        if s["spatial_bad_R2_enabled"] and np.isfinite(m["R2"][p]) and strength > 0.25:
            nearby = m["R2"][tile].copy()
            nearby[y - y0, x - x0] = np.nan
            med_r2 = np.nanmedian(nearby) if np.isfinite(nearby).any() else np.nan
            if (
                m["R2"][p] < s["spatial_bad_R2_abs_threshold"]
                or med_r2 - m["R2"][p] >= s["spatial_bad_R2_local_drop"]
            ):
                warning[p] |= 32
        if (
            m["reliability"][p] < s["spatial_reliability_floor"]
            or m["R2"][p] < 0.98
            or m["NRMSE"][p] > 0.03
        ):
            warning[p] |= 4
    repaired = t.copy()
    if s["spatial_repair_isolated"]:
        for y, x in np.argwhere(bad & np.isfinite(local)):
            if bad[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].sum() - 1 <= 1:
                repaired[y, x] = local[y, x]
    return dict(
        out,
        T_repaired=repaired,
        warning=warning,
        bad_pixel=bad,
        spectral_interface=interface,
    )
