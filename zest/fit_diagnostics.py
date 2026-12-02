"""Derive the MATLAB loss budget and energy-dependent interval on demand."""

import numpy as np
from scipy.special import expit
from .numeric import col, EPS, KB, mov, noise
from .stage1 import guard_profile
from .settings import defaults


def complete(r):
    if "confidence_interval" in r and "loss_breakdown" in r and "zlp_components" in r:
        return r
    r = dict(r)
    fit = r["stage1"]
    s = defaults(r.get("settings", {}))
    e = col(r["ene_corrected"])
    a = abs(e)
    y = col(r["raw_data_norm"])
    norm = r["norm_val"]
    model = col(r["fitted_spectrum_norm"])
    st = r.get("stage2", {})
    second = st.get("status") == "ok"
    if "zlp_component_norm" in fit:
        r.setdefault("zlp_components", np.asarray(fit["zlp_component_norm"]) * norm)
    if "confidence_interval" not in r:
        residual = (y - model) * norm
        win = max(5, min(len(e), int(s["ci_window_points"]))) | 1
        sigma = np.maximum(
            1.4826 * mov(abs(residual - mov(residual, win, "median")), win, "median"),
            max(EPS, s["ci_min_noise_fraction"] * np.nanmax(abs(y * norm))),
        )
        level = s["ci_level"]
        z = (
            2.576
            if level >= 0.99
            else 1.96
            if level >= 0.95
            else 1.645
            if level >= 0.9
            else 1.0
        )
        half = z * sigma
        lower = model * norm - half
        upper = model * norm + half
        ci = dict(
            level=level,
            energy=e,
            sigma=sigma,
            half_width=half,
            fit_lower=lower,
            fit_upper=upper,
        )
        if second:
            ci.update(stage2_sigma=sigma, stage2_lower=lower, stage2_upper=upper)
        r["confidence_interval"] = ci
    if "loss_breakdown" in r:
        return r
    core = s["core_downweight_width"]
    em = s["em_min_meV"]
    high = s["highfreq_start_meV"]
    tail = max(s["tail_overshoot_start_meV"], s["stage2_far_tail_downweight_start_meV"])
    w = np.maximum(col(r.get("weights_used", np.ones_like(e))), EPS)
    if (
        s["stage2_far_tail_loss_budget_downweight_enabled"]
        and s["stage2_far_tail_downweight_enabled"]
    ):
        scale = np.clip(s["stage2_far_tail_weight_scale"], 0.02, 1)
        if "attention" in st and s["stage2_attention_tail_enabled"]:
            att = st["attention"]
            tm = (a >= max(s["stage2_attention_tail_min_abs_meV"], high)) | np.asarray(
                att.get("tail_mask", np.zeros(len(a))), bool
            )
            release = expit(
                (
                    col(att.get("signal_score", np.zeros(len(a))))
                    - s["stage2_attention_tail_signal_threshold"]
                )
                / max(s["stage2_attention_tail_soft_width"], EPS)
            )
            w[tm] *= scale + (1 - scale) * release[tm]
        else:
            w *= scale + (1 - scale) * expit(
                (s["stage2_far_tail_downweight_start_meV"] - a)
                / max(s["stage2_far_tail_downweight_width_meV"], EPS)
            )
    rw = w * (y - model) ** 2
    values = [
        np.nansum(rw[mask])
        for mask in (
            a < core,
            (a >= core) & (a < em),
            (e <= -em) & (a < high),
            (e >= em) & (a < high),
            (a >= high) & (a < tail),
            a >= tail,
        )
    ]
    data_sse = sum(values)
    guards = []
    profile = guard_profile(e, y, s)
    for prefix in ("zlp_signal_guard", "zlp_lowfreq_guard"):
        lo = s[prefix + "_start_meV"]
        hi = s[prefix + "_end_meV"]
        mask = (a >= lo) & (a <= hi)
        if not s[prefix + "_enabled"] or mask.sum() < 3:
            guards.append(0.0)
            continue
        step = max(s[prefix + "_taper_meV"], EPS)
        pos = a[mask]
        weight = expit((pos - lo) / step) * expit((hi - pos) / step)
        if prefix == "zlp_signal_guard":
            floor = np.clip(s[prefix + "_tail_floor"], 0, 1)
            weight *= profile[mask] * (
                floor
                + (1 - floor)
                * expit(
                    (s[prefix + "_tail_release_start_meV"] - pos)
                    / max(s[prefix + "_tail_release_width_meV"], EPS)
                )
            )
        else:
            weight *= 0.35 + 0.65 * profile[mask]
        guards.append(
            s[prefix + "_weight"]
            * np.sum((weight * col(r["zlp_only"])[mask] / norm) ** 2)
        )
    reg = max(
        0,
        np.nansum(col(fit.get("optimizer_residual", []))[len(e) :] ** 2) - sum(guards),
    )
    be = (
        0
        if second
        else s["lambda_be_soft"]
        * np.nansum(
            (
                col(r["PM_antistokes"])
                - col(r["PM_stokes"])
                * np.exp(-col(r["EM_final"]) / max(KB * r["T_soft"], EPS))
            )
            ** 2
        )
    )
    mask = a >= s["tail_overshoot_start_meV"]
    over = np.nan
    if mask.sum() >= 5:
        margin = max(
            s["tail_overshoot_abs_margin"],
            s["tail_overshoot_noise_sigma"] * noise(y, mask),
            s["tail_overshoot_rel_margin"] * max(abs(y[mask])),
        )
        over = max(model[mask] - y[mask] - margin)
    names = [
        "zlp_core",
        "near_shoulder",
        "anti_signal",
        "stokes_signal",
        "high_frequency",
        "far_tail",
        "regularization",
        "zlp_signal_guard",
        "zlp_lowfreq_guard",
        "hard_BE_consistency" if second else "soft_BE",
        "tail_overshoot",
    ]
    values = np.asarray(
        [
            *values,
            reg,
            *guards,
            be,
            np.clip(s["stage2_far_tail_loss_budget_scale"], 0, 1) * max(over, 0) ** 2,
        ]
    )
    frac = values / max(np.nansum(values), EPS)
    r["loss_breakdown"] = dict(
        names=names,
        values=values,
        fraction=frac,
        dominant=names[np.nanargmax(frac)],
        data_sse=data_sse,
        regularization_sse=reg,
        zlp_signal_guard_sse=guards[0],
        zlp_lowfreq_guard_sse=guards[1],
        soft_BE_sse=be,
        tail_overshoot_score=over,
    )
    return r
