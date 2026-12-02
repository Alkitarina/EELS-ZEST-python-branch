"""Signal transfer, scattering-temperature correction and Richardson–Lucy deconvolution."""

import numpy as np
from scipy.signal import convolve
from .numeric import EPS, KB, col, smooth_mask


def pdos_cutoff(document, sigma, floor):
    try:
        phonon = document["phonon"]
        energy = col(phonon["dos_frequencies"]) / 8.065543937
        dos = np.maximum(col(phonon["ph_dos"]), 0)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(
            "PDOS JSON 需要 phonon.dos_frequencies 和 phonon.ph_dos"
        ) from exc
    if len(energy) != len(dos) or sigma < 0 or not 0 <= floor < 1:
        raise ValueError("无效 PDOS 数据、展宽或相对阈值")
    good = np.isfinite(energy) & np.isfinite(dos) & (energy >= 0)
    e, idx = np.unique(energy[good], return_index=True)
    if len(e) < 3:
        raise ValueError("PDOS 至少需要三个有效能量")
    step = np.median(np.diff(e))
    grid = np.arange(e[0], e[-1] + step * 1e-9, step)
    values = np.interp(grid, e, dos[good][idx])
    if sigma > 0:
        half = max(1, int(np.ceil(5 * sigma / step)))
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * step / sigma) ** 2)
        values = convolve(values, kernel / kernel.sum(), mode="same")
    support = grid[values > floor * max(values)]
    if not len(support):
        raise ValueError("未找到高于阈值的 PDOS")
    return np.ceil(2 * max(support)) / 2


def sparse(r, stage):
    second = r.get("stage2", {})
    if stage == "current":
        stage = "stage2" if second.get("status") == "ok" else "stage1"
    if stage == "stage2":
        if second.get("status") != "ok":
            raise ValueError("像素缺少 Stage 2")
        em, ps, pa, kernel = (
            second[k] for k in ("EM_final", "PM_stokes", "PM_antistokes", "zlp_norm")
        )
    else:
        first = r["stage1"]
        em = first.get("EM", r.get("stage1_EM_final", r["EM_final"]))
        ps = first.get("PM_stokes", r.get("stage1_PM_stokes", r["PM_stokes"]))
        pa = first.get(
            "PM_antistokes", r.get("stage1_PM_antistokes", r["PM_antistokes"])
        )
        kernel = first["zlp_norm"]
    k = np.maximum(np.nan_to_num(col(kernel)), 0)
    if k.sum() <= 0:
        raise ValueError("像素缺少有效拟合零损峰")
    return col(r["ene_corrected"]), col(em), col(ps), col(pa), k / k.sum()


def reconstruct(r, stage, cutoff, tail):
    e, em, ps, pa, k = sparse(r, stage)
    if cutoff == "attention":
        second = r.get("stage2", {})
        support = col(second.get("EM_hard", []))
        if not len(support):
            support = abs(col(second.get("attention", {}).get("bands_meV", [])))
        valid = support[np.isfinite(support) & (support > 0)]
        if not valid.size:
            raise ValueError("缺少 hard-attention 截止依据")
        cutoff = valid.max() + max(0, tail)
    keep = em <= cutoff
    from .backend import Backend
    from .stage1 import shift_matrix

    b = Backend()
    signal = (
        shift_matrix(e, k, em[keep], b) @ ps[keep]
        + shift_matrix(e, k, -em[keep], b) @ pa[keep]
    )
    return e, signal * r["norm_val"], k, cutoff


def rl_pairs(e, latent, em, ps, pa, s):
    from .calibration import spaced

    mass = np.maximum(np.maximum(ps, pa), 0)
    in_window = (
        (em >= s["rl_deconv_min_energy_meV"])
        & (em <= s["rl_deconv_max_energy_meV"])
        & np.isfinite(mass)
    )
    if not in_window.any() or mass[in_window].max() <= 0:
        return {}
    keep = in_window & (mass >= 0.02 * mass[in_window].max())
    x = np.unique(em[keep])
    x = spaced(x, np.interp(x, em, mass), 60, 0.8) if len(x) > 60 else x
    st = np.maximum(0, np.interp(x, e, latent, left=0, right=0))
    anti = np.maximum(0, np.interp(-x, e, latent, left=0, right=0))
    out = dict(EM_meV=x, latent_stokes=st, latent_antistokes=anti)
    y = np.log(np.maximum(st, EPS) / np.maximum(anti, EPS))
    w = np.sqrt(st * anti)
    from .ratio import best_line

    result = best_line(x, y, w, s)
    if result:
        out.update(
            latent_ratio_T_K=result["T_K"],
            latent_ratio_R2=result["R2"],
            latent_ratio_num_points=len(result["indices"]),
            latent_ratio_EM_range_meV=result["energy_range"],
        )
    return out


def rl(e, target, kernel, s, check):
    e = col(e)
    target = col(target)
    kernel = col(kernel)
    mask = (
        (abs(e) >= s["rl_deconv_min_energy_meV"])
        & (abs(e) <= s["rl_deconv_max_energy_meV"])
        & np.isfinite(target)
    )
    if np.count_nonzero(mask) < 16:
        raise ValueError("RL 有效通道少于 16 个")
    de = np.median(np.diff(e))
    if (
        de <= 0
        or min(s["rl_deconv_kernel_width_scale"], s["rl_deconv_iterations"]) <= 0
    ):
        raise ValueError("无效的 RL 核宽度、迭代次数或能量步长")
    taper = smooth_mask(mask, e, max(0, s["rl_deconv_edge_taper_meV"]))
    positive = np.maximum(np.nan_to_num(target), 0) * taper
    peak = positive[mask].max()
    if peak <= 0:
        raise ValueError("扣背景后的输入没有正信号")
    floor = max(s["rl_deconv_floor_fraction"], 0) * peak
    positive = np.maximum(positive, floor * (taper > 0.01))
    half = (len(e) - 1) // 2
    lag = np.arange(-half, half + 1) * de
    psf = np.maximum(
        np.interp(lag / s["rl_deconv_kernel_width_scale"], e, kernel, left=0, right=0),
        0,
    )
    if psf.sum() <= 0:
        raise ValueError("RL 核积分为零")
    psf /= psf.sum()
    latent = np.maximum(positive, floor) * taper
    sigma = s["rl_deconv_latent_smooth_sigma_meV"]
    if sigma > 0:
        h = max(1, int(np.ceil(4 * sigma / de)))
        smooth = np.exp(-0.5 * (np.arange(-h, h + 1) * de / sigma) ** 2)
        smooth /= smooth.sum()
    for _ in range(max(1, round(s["rl_deconv_iterations"]))):
        check()
        estimate = np.maximum(convolve(latent, psf, mode="same"), max(floor, EPS))
        corr = convolve(positive / estimate, psf[::-1], mode="same")
        latent *= np.maximum(np.nan_to_num(corr), 0)
        if sigma > 0:
            latent = convolve(latent, smooth, mode="same")
        latent *= taper
    recon = convolve(latent, psf, mode="same")
    if s["rl_deconv_final_scale"]:
        scale = np.dot(recon[mask], target[mask]) / max(
            np.dot(recon[mask], recon[mask]), EPS
        )
        if np.isfinite(scale) and scale > 0:
            recon *= scale
            latent *= scale
    scale = (
        np.percentile(abs(target[mask]), 85, method="hazen")
        or max(abs(target[mask]))
        or 1
    )
    w = s["rl_deconv_data_weight_floor"] + (
        1 - s["rl_deconv_data_weight_floor"]
    ) * np.minimum(abs(target[mask]) / scale, 1)
    sse = np.dot(w, (target[mask] - recon[mask]) ** 2)
    sst = np.dot(w, target[mask] ** 2)
    return dict(
        latent=latent,
        reconstruction=recon,
        target=target,
        residual=target - recon,
        kernel=psf,
        lag=lag,
        R2=1 - sse / max(sst, EPS),
        NRMSE=np.sqrt(sse / max(sst, EPS)),
    )


def sta(cube, e, temperature, check):
    keep = e > 0
    if not keep.any():
        raise ValueError("STA 需要正能量通道")
    output = np.empty((*cube.shape[:2], int(keep.sum())))
    loss = e[keep]
    for y in range(len(cube)):
        check()
        t = np.asarray(temperature[y], float)[:, None]
        t = np.where(np.isfinite(t) & (t > 0), t, np.nan)
        output[y] = cube[y][:, keep] * (0.5 * loss) * (-np.expm1(-loss / (KB * t)))
    return output, loss
