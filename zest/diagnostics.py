"""Spectrum diagnostics exposed by the MATLAB workbench."""

import numpy as np
from .numeric import col


def spectrum_diagnostics(r):
    from .fit_diagnostics import complete

    r = complete(r)
    e = col(r["ene_corrected"])
    raw = col(r["raw_data_norm"])
    second = r.get("stage2", {})
    arrays = {"energy": e}
    plots = []

    def curve(group, name, x, key, values):
        if values is None:
            return
        y = np.atleast_1d(values).ravel()
        if y.size and y.size == np.size(arrays[x]):
            arrays[key] = y
            plots.append(dict(kind="curve", group=group, name=name, x=x, y=key))

    curve("拟合", "实测谱", "energy", "raw", raw)
    curve("拟合", "总拟合", "energy", "fit", r["fitted_spectrum_norm"])
    first = r.get("stage1", {})
    active = second if second.get("status") == "ok" else first
    for key, label in (
        ("zlp_norm", "零损峰"),
        ("bg_norm", "背景"),
        ("vib_norm", "振动信号"),
        ("vib_hard_norm", "Hard-BE 分量"),
        ("vib_soft_norm", "软约束分量"),
    ):
        curve("拟合分量", label, "energy", key, active.get(key))
    parts = np.asarray(r.get("zlp_components", []))
    if parts.size and parts.size % len(e) == 0:
        if parts.ndim == 2 and parts.shape[1] == len(e):
            parts = parts.T
        for j, part in enumerate(parts.reshape(len(e), -1).T):
            curve(
                "零损峰分量",
                f"ZLP {j + 1}",
                "energy",
                f"zlp_{j + 1}",
                part / r["norm_val"],
            )
    ci = r.get("confidence_interval", {})
    curve("残差与置信区间", "残差", "energy", "residual", r["residual_norm"])
    if "half_width" in ci:
        curve(
            "残差与置信区间",
            "区间上界",
            "energy",
            "ci_upper",
            col(ci["half_width"]) / r["norm_val"],
        )
        curve(
            "残差与置信区间",
            "区间下界",
            "energy",
            "ci_lower",
            -col(ci["half_width"]) / r["norm_val"],
        )
    from .ratio import mirrored, hard_pairs

    def ratio_plot(group, key, data):
        if data is None:
            return
        x, y, line = data
        axis = key + "_energy"
        arrays[axis] = x
        curve(group, "镜像强度对", axis, key + "_ratio", y)
        if line:
            curve(
                group,
                f"原点拟合 · {line['T_K']:.2f} K · R² {line['R2']:.4f}",
                axis,
                key + "_line",
                line["slope"] * x,
            )
            arrays[key + "_T_K"] = line["T_K"]
            arrays[key + "_R2"] = line["R2"]

    ratio_plot("谱强度 ln(loss/gain)", "mirror", mirrored(r, active))
    em = col(active.get("EM_final", first.get("EM", r.get("EM_final", []))))
    ps, pa = (col(active.get(k, r.get(k, []))) for k in ("PM_stokes", "PM_antistokes"))
    if em.size and em.size == ps.size == pa.size:
        arrays["signed_EM"] = np.r_[-em[::-1], em]
        curve(
            "稀疏源强度",
            "Stokes / anti-Stokes",
            "signed_EM",
            "signed_PM",
            np.r_[pa[::-1], ps],
        )
        ratio_plot("Hard-BE 对数比", "hard", hard_pairs(r, em, ps, pa))
    attention = second.get("attention", {})
    for key in ("feature_score", "fit_alpha", "weight", "joint_weight_profile"):
        curve("Attention", key, "energy", "attention_" + key, attention.get(key))
    budget = r.get("loss_breakdown", {})
    if "fraction" in budget:
        arrays["loss_terms"] = np.asarray(budget["names"], dtype=str).ravel()
        curve("损失分项", "损失占比", "loss_terms", "loss_fraction", budget["fraction"])
    for key in ("vib_norm", "zlp_norm"):
        if key in active:
            spec = col(active[key])
            log = np.full(spec.shape, np.nan)
            log[spec > 0] = np.log10(spec[spec > 0])
            curve("信号与 ZLP 对数强度", key, "energy", "log10_" + key, log)
    return arrays, plots
