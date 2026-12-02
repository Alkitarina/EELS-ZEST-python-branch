"""MATLAB contiguous positive-slope origin fits for mirrored and sparse intensities."""

import numpy as np
from .numeric import col, EPS, KB, mov, noise, bands
from .settings import defaults


def best_line(x, y, w, s):
    x, y, w = map(col, (x, y, w))
    keep = np.flatnonzero(np.isfinite(x + y + w) & (x > 0) & (y > 0) & (w > 0))
    keep = keep[np.argsort(x[keep], kind="stable")]
    if len(keep) < 2:
        return {}
    x, y, w = x[keep], y[keep], w[keep]
    w = w / max(w)
    length = min(len(x), int(s["stage2_ratio_best_line_min_points"]))
    span = (
        0
        if length < s["stage2_ratio_best_line_min_points"]
        else s["stage2_ratio_best_line_min_span_meV"]
    )
    nedge = min(length, int(s["stage2_ratio_best_line_edge_points"]))
    sums = np.vstack(
        [
            np.r_[0, np.cumsum(v)]
            for v in (w * x * y, w * x * x, w * y * y, x * y, x * x, y * y, w)
        ]
    )
    best = -np.inf
    answer = {}
    for i in range(len(x) - length + 1):
        ends = np.arange(i + length, len(x) + 1)
        xy, xx, yy, xy0, xx0, yy0, ws = sums[:, ends] - sums[:, i, None]
        slope = xy / np.maximum(xx, EPS)
        temp = 1 / np.maximum(KB * slope, EPS)
        r2 = np.minimum(
            1 - (yy - 2 * slope * xy + slope * slope * xx) / np.maximum(yy, EPS),
            1 - (yy0 - 2 * slope * xy0 + slope * slope * xx0) / np.maximum(yy0, EPS),
        )
        width = x[ends - 1] - x[i]
        tail = ends[:, None] - np.arange(1, nedge + 1)
        residual = y[tail] - slope[:, None] * x[tail]
        ok = (
            (width >= span)
            & (temp >= s["T_soft_bounds"][0])
            & (temp <= s["T_soft_bounds"][1])
        )
        ok &= (
            np.median(residual, axis=1)
            <= s["stage2_ratio_best_line_right_edge_median_residual_max"]
        )
        ok &= (
            residual.max(axis=1)
            <= s["stage2_ratio_best_line_right_edge_max_residual_max"]
        )
        if not ok.any():
            continue
        score = (
            np.clip(r2, 0, 1) ** 4
            * (0.55 + 0.45 * np.minimum(1, (ends - i) / (2 * length)))
            * (
                0.55
                + 0.45 * np.minimum(1, width / s["stage2_ratio_best_line_ref_span_meV"])
            )
            * (
                0.65
                + 0.35
                * np.minimum(1, ws / s.get("stage2_ratio_cost_weight_sum_ref", 0.35))
            )
        )
        j = int(np.argmax(np.where(ok, score, -np.inf)))
        if score[j] > best:
            best = score[j]
            answer = dict(
                T_K=temp[j],
                R2=r2[j],
                slope=slope[j],
                indices=keep[i : ends[j]],
                energy_range=[x[i], x[ends[j] - 1]],
            )
    if not answer and s.get("stage2_ratio_best_line_allow_all_fallback"):
        slope = np.dot(w * x, y) / max(np.dot(w, x * x), EPS)
        res = y - slope * x
        answer = dict(
            T_K=1 / (KB * slope),
            R2=min(
                1 - np.dot(w, res * res) / max(np.dot(w, y * y), EPS),
                1 - np.dot(res, res) / max(np.dot(y, y), EPS),
            ),
            slope=slope,
            indices=keep,
            energy_range=[x[0], x[-1]],
        )
    return answer


def mirrored(r, fit):
    e = col(r["ene_corrected"])
    raw = col(r["raw_data_norm"])
    st = r.get("stage2", {})
    s = defaults()
    signal = mov(raw - col(fit["zlp_norm"]) - col(fit.get("bg_norm", 0)), 3, "median")
    pos = e[e > 0]
    neg = -e[e < 0]
    if not len(pos) or not len(neg):
        return None
    low = max(min(pos), min(neg), max(4, r.get("settings", {}).get("em_min_meV", 8)))
    high = min(max(pos), max(neg))
    win = st.get(
        "window_meV",
        r.get("settings", {}).get(
            "stage2_attention_window_meV", [low, max(low + 20, 220)]
        ),
    )
    bounds = np.sort(abs(col(win)))
    x = (
        pos[(pos >= max(low, bounds[0])) & (pos <= min(high, bounds[-1]))]
        if len(bounds) >= 2
        else []
    )
    if len(x) < 3:
        x = pos[(pos >= low) & (pos <= high)]
    loss = np.interp(x, e, signal)
    gain = np.interp(-x, e, signal)
    floor = max(
        EPS,
        0.25 * noise(signal, (abs(e) >= low) & (abs(e) <= high)),
        1e-8 * max(abs(raw)),
    )
    ok = (loss > floor) & (gain > floor)
    if sum(ok) < 2:
        ok = (loss > EPS) & (gain > EPS)
    x, loss, gain = x[ok], loss[ok], gain[ok]
    if len(x) < 2:
        return None
    w = np.sqrt(loss * gain)
    att = st.get("attention", {}).get("feature_score")
    if att is not None and np.size(att) == len(e):
        w *= np.maximum(
            0.15,
            np.sqrt(
                np.maximum(0, np.interp(x, e, att))
                * np.maximum(0, np.interp(-x, e, att))
            ),
        )
    y = np.log(loss / gain)
    return x, y, best_line(x, y, w, s)


def hard_pairs(r, em, ps, pa):
    s = defaults()
    st = r.get("stage2", {})
    att = st.get("attention", {})
    intervals = np.asarray(att.get("bands_meV", []))
    gap = 3.0
    if np.size(att.get("active_mask", [])) == len(r["ene_corrected"]):
        intervals = np.asarray(
            bands(col(r["ene_corrected"]), np.asarray(att["active_mask"], bool))
        )
    if not intervals.size and np.size(st.get("fit_mask", [])) == len(
        r["ene_corrected"]
    ):
        intervals = np.asarray(
            bands(col(r["ene_corrected"]), np.asarray(st["fit_mask"], bool))
        )
        gap = 0.5
    if intervals.size:
        merged = []
        for a, b in sorted(intervals.reshape(-1, 2).tolist()):
            if merged and a - merged[-1][1] <= gap:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        intervals = np.asarray(merged)
    keep = np.ones(len(em), bool)
    both = np.zeros(len(em), bool)
    if intervals.size:
        intervals = intervals.reshape(-1, 2)

        def included(x):
            return np.any(
                (x[:, None] >= intervals[:, 0]) & (x[:, None] <= intervals[:, 1]),
                axis=1,
            )

        pos, neg = included(em), included(-em)
        keep, both = pos | neg, pos & neg
    elif np.size(st.get("EM_hard", [])):
        keep = np.isin(em, col(st["EM_hard"]))
        both = keep
    ok = keep & (em > 0) & (ps > 0) & (pa > 0) & np.isfinite(ps + pa)
    if sum(ok) < 2:
        return None
    x = em[ok]
    y = np.log(ps[ok] / pa[ok])
    w = np.sqrt(ps[ok] * pa[ok])
    w /= max(w)
    w[both[ok]] = np.minimum(1, 1.5 * w[both[ok]])
    line = best_line(x, y, w, s)
    if not line:
        return None
    residual = y - line["slope"] * x
    ref = residual[line["indices"]]
    sigma = 1.4826 * np.median(abs(ref - np.median(ref))) or np.mean(ref**2) ** 0.5
    selected = np.zeros(len(x), bool)
    selected[line["indices"]] = True
    keep = (
        selected
        | (abs(residual) <= max(1.25, 2.8 * sigma))
        | (w > s.get("stage2_pm_ratio_plot_flyer_weight_fraction", 0.3))
    )
    return x[keep], y[keep], line
