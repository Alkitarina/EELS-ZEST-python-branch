"""Relative spectral weights and FWHM window, translated from EELS-ZEST 2.2."""

import numpy as np
from scipy.special import expit
from .numeric import mov


def fwhm_window(e, y, settings):
    s = settings.copy()
    policy = dict(
        method="fwhm_fallback_static",
        reason="unresolved_half_height",
        fwhm_meV=np.nan,
        guard_start_meV=s["zlp_signal_guard_start_meV"],
        core_downweight_width_meV=s["core_downweight_width"],
    )
    s["zlp_region_policy"] = policy
    if len(e) < 7 or not np.isfinite(e).all() or np.any(np.diff(e) <= 0):
        return s
    search = np.flatnonzero(
        np.isfinite(y) & (abs(e) <= s["adaptive_zlp_region_search_meV"])
    )
    if len(search) < 5:
        return s
    smooth = mov(y, 3, "median")
    peak = search[np.argmax(smooth[search])]
    floor = np.min(smooth[search])
    if smooth[peak] <= floor:
        return s
    level = (smooth[peak] + floor) / 2
    left = right = peak
    while left > search[0] and smooth[left] > level and np.isfinite(smooth[left - 1]):
        left -= 1
    while (
        right < search[-1] and smooth[right] > level and np.isfinite(smooth[right + 1])
    ):
        right += 1
    if left == peak or right == peak or max(smooth[left], smooth[right]) > level:
        return s
    xl = np.interp(level, smooth[left : left + 2], e[left : left + 2])
    xr = np.interp(
        level, smooth[right - 1 : right + 1][::-1], e[right - 1 : right + 1][::-1]
    )
    if not np.isfinite(xr - xl) or xr <= xl:
        return s
    half = max(e[peak] - xl, xr - e[peak])
    low = max(s["zlp_fwhm_min_halfwidth_meV"], np.median(np.diff(e)))
    high = s["zlp_fwhm_max_halfwidth_meV"]
    if high < low or min(s["zlp_fwhm_guard_factor"], s["zlp_fwhm_core_factor"]) <= 0:
        raise ValueError("FWHM factors and bounds are invalid")
    guard = np.clip(s["zlp_fwhm_guard_factor"] * half, low, high)
    core = np.clip(s["zlp_fwhm_core_factor"] * half, low, high)
    s.update(
        zlp_signal_guard_start_meV=guard,
        zlp_lowfreq_guard_start_meV=guard,
        stage1_zlp_core_anchor_width_meV=core,
    )
    if s["adaptive_zlp_region_adjust_weights"]:
        s["core_downweight_width"] = core
    policy.update(
        method="fwhm",
        reason="",
        peak_center_meV=e[peak],
        fwhm_meV=xr - xl,
        half_height_crossings_meV=[xl, xr],
        core_half_width_meV=half,
        guard_start_meV=guard,
        core_downweight_width_meV=s["core_downweight_width"],
    )
    return s


def balance(base, profile):
    if not np.all(
        np.isfinite(profile) & (profile > 0) & np.isfinite(base) & (base > 0)
    ):
        raise ValueError("Spectral weights must be finite and positive")
    if np.all(profile == 1):
        return np.ones_like(base)
    ratio = profile / np.average(profile, weights=base)
    alpha = 1.0
    if ratio.min() < 0.25:
        alpha = 0.75 / (1 - ratio.min())
    if ratio.max() > 4:
        alpha = min(alpha, 3 / (ratio.max() - 1))
    return 1 + alpha * (ratio - 1)


def regional(e, core, high, tail, s, stage):
    prefix = f"stage{stage}_"
    shoulder = (1 - core) * (1 - high) * (1 - tail)
    vibration = (1 - core) * high * (1 - tail)
    far = (1 - core) * tail
    keys = (
        ("shoulder", "vibration", "tail")
        if stage == 1
        else ("lowfreq", "highfreq", "tail")
    )
    region = np.zeros_like(e)
    for mask, key in zip((shoulder, vibration, far), keys):
        region += mask * np.log(s.get(prefix + key + "_weight_ratio", 1))
    if stage == 2:
        region += (
            (1 - core) * expit(-e / 4) * np.log(s.get("stage2_gain_weight_ratio", 1))
        )
    return np.exp(region)
