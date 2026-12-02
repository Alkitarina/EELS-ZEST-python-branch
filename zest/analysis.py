"""Data, peak, deconvolution and sparse-source tools on the current Web dataset."""

import csv
import json
import zipfile
from pathlib import Path
import numpy as np
from scipy.io import savemat
from matio import save_to_mat
from matio.utils import MatlabOpaque
from . import peakfit, phonon_analysis
from .signal_analysis import pdos_cutoff, reconstruct, rl, rl_pairs, sparse, sta
from .numeric import col, EPS, clean_json, mov
from .settings import defaults
from .storage import save_json


def region(shape, r):
    y0, x0, y1, x1 = r or (0, 0, shape[0] - 1, shape[1] - 1)
    if not (0 <= y0 <= y1 < shape[0] and 0 <= x0 <= x1 < shape[1]):
        raise ValueError("ROI 超出数据范围")
    return y0, x0, y1, x1


def window(e, bounds):
    bounds = sorted(bounds)
    mask = (e >= bounds[0]) & (e <= bounds[1])
    return mask if mask.any() else np.ones(len(e), bool)


def fit_temperature(r):
    second = r.get("stage2", {})
    return float(r.get("T_soft", np.nan)), float(second.get("T_fit", np.nan))


def transferred(d, req, pixels, context, check, progress, folder):
    options = req.options
    stage = options.get("stage", "current")
    cut = options.get("cutoff", "all")
    if cut == "pdos":
        cut = pdos_cutoff(
            options.get("pdos"),
            float(options.get("sigma", 2)),
            float(options.get("floor", 0.005)),
        )
    elif cut == "all":
        cut = np.inf
    elif cut != "attention":
        cut = float(cut)
        if not cut > 0:
            raise ValueError("截止能量必须大于零")
    shape = d["cube"].shape[:2]
    with_context = req.operation == "rl" and "fitted_zlp_kernel_cube" in context
    entries = np.ndindex(shape) if with_context else pixels
    size = np.prod(shape) if with_context else len(pixels)
    energy = None
    maps = {
        k: np.full(shape, np.nan)
        for k in ("T_stage1", "T_stage2", "cutoff_meV", "RL_R2", "RL_NRMSE")
    }
    if with_context:
        maps.update(
            {k: context[k].copy() for k in ("T_stage1", "T_stage2") if k in context}
        )
    success = np.zeros(shape, bool)
    failures = {}
    s = defaults(options.get("rl_settings", {}))
    for i, item in enumerate(entries):
        check()
        p = item if with_context else item[0]
        r = None if with_context else item[1]
        if not with_context and (not r or "error" in r):
            continue
        try:
            if r is not None:
                maps["T_stage1"][p], maps["T_stage2"][p] = fit_temperature(r)
            if req.operation == "transfer":
                e, out, k, limit = reconstruct(
                    r, stage, cut, float(options.get("tail", 20))
                )
                maps["cutoff_meV"][p] = limit
            else:
                if with_context:
                    e = d["energy"]
                    raw = d["cube"][p]
                    k = context["fitted_zlp_kernel_cube"][p]
                    norm = np.nansum(abs(raw))
                    if not np.isfinite(norm) or norm <= EPS:
                        raise ValueError("无有效信号")
                    target = raw / norm
                else:
                    e = col(r["ene_corrected"])
                    norm = float(r["norm_val"])
                    fit = (
                        r["stage2"]
                        if r.get("stage2", {}).get("status") == "ok"
                        else r["stage1"]
                    )
                    k = col(fit["zlp_norm"])
                    target = (
                        col(r["raw_data_norm"]) - k - np.asarray(fit.get("bg_norm", 0))
                    )
                detail = rl(e, target, k, s, check)
                out = detail["latent"] * norm
                maps["RL_R2"][p] = detail["R2"]
                maps["RL_NRMSE"][p] = detail["NRMSE"]
                pairs = {}
                if r is not None:
                    _, em, ps, pa, _ = sparse(r, "current")
                    pairs = rl_pairs(e, detail["latent"], em, ps, pa, s)
                    for key in ("latent_stokes", "latent_antistokes"):
                        if key in pairs:
                            pairs[key] *= norm
                # Save individual diagnostics for later pixel selection without refitting.
                np.savez_compressed(
                    folder / f"rl_{p[0]}_{p[1]}.npz",
                    energy=e,
                    raw=target * norm,
                    reconstruction=detail["reconstruction"] * norm,
                    residual=detail["residual"] * norm,
                    latent=out,
                    lag=detail["lag"],
                    psf=detail["kernel"],
                    **pairs,
                )
            if energy is None:
                energy = e.copy()
                output = np.full((*shape, len(e)), np.nan)
                kernels = np.full_like(output, np.nan)
            output[p] = np.interp(energy, e, out, left=np.nan, right=np.nan)
            kk = np.interp(energy, e, k, left=0, right=0)
            kernels[p] = kk / max(np.nansum(kk), EPS)
            success[p] = True
        except (KeyError, ValueError) as exc:
            failures[str(exc)] = failures.get(str(exc), 0) + 1
        progress(
            i + 1,
            int(size),
            "RL 反卷积" if req.operation == "rl" else "截断稀疏源并重卷积",
        )
    if not success.any():
        raise ValueError("没有可用像素：" + str(failures))
    return (
        output,
        energy,
        dict(
            fitted_zlp_kernel_cube=kernels,
            **maps,
            stage2_valid_mask=np.isfinite(maps["T_stage2"]) & (maps["T_stage2"] > 0),
        ),
        success,
        failures,
    )


def run(d, req, folder, source, context, check, progress, publish):
    op = req.operation
    options = req.options
    e = d["energy"]
    cube = d["cube"]
    shape = cube.shape[:2]
    bounds = region(shape, req.roi)
    y0, x0, y1, x1 = bounds
    roi = cube[y0 : y1 + 1, x0 : x1 + 1]
    mask = window(e, req.window)
    arrays = {}
    plots = []

    def curve(name, x, y):
        plots.append(dict(name=name, kind="curve", x=x, y=y))

    def image(name, key, component=None):
        plots.append(dict(name=name, kind="map", key=key, component=component))

    derived = None
    derived_energy = e
    derived_context = {}
    meta = dict(
        operation=op,
        options=options,
        dataset_id=d["id"],
        source_job_id=req.source_job_id,
        roi_yx_one_based=[y0 + 1, x0 + 1, y1 + 1, x1 + 1],
        energy_window_meV=req.window,
    )
    if op in ("energy_map", "line", "spectrum"):
        arrays["energy"] = e[mask]
        if op == "energy_map":
            arrays["intensity"] = np.nansum(cube[:, :, mask], axis=2)
            image("能窗积分图", "intensity")
        elif op == "line":
            arrays["line_profile"] = np.nansum(cube[:, :, mask], axis=0).T
            arrays["x_pixel"] = np.arange(1, shape[1] + 1)
            plots.append(
                dict(
                    name="X 线剖面",
                    kind="map",
                    key="line_profile",
                    x="x_pixel",
                    y="energy",
                )
            )
        else:
            arrays["energy"] = e
            arrays["roi_cube"] = roi
            arrays["spectrum"] = np.nansum(arrays["roi_cube"], axis=(0, 1))
            curve("区域积分谱", "energy", "spectrum")
    elif op == "stack":
        selections = options.get("selections", [])
        if not selections or len(selections) > 256:
            raise ValueError("请选择 1–256 条点谱或区域谱")
        arrays["energy"] = e.copy()
        for j, item in enumerate(selections):
            a, b, c, f = region(shape, item["roi"])
            # Rectangular selections use integrated intensity in MATLAB Stack.
            key = f"spectrum_{j + 1}"
            arrays[key] = np.nansum(cube[a : c + 1, b : f + 1], axis=(0, 1))
            curve(str(item.get("name") or key), "energy", key)
    elif op == "bin":
        from . import spatial

        by, bx, be = map(int, options.get("bins", [1, 1, 1]))
        if min(by, bx, be) < 1 or max(by, bx) > 64 or be > 32:
            raise ValueError("空间分箱须为 1–64，能量分箱须为 1–32")
        ny, nx = (int(np.ceil(n / b)) for n, b in zip(shape, (by, bx)))
        spatial_cube = np.empty((ny, nx, len(e)))
        for y in range(ny):
            check()
            for x in range(nx):
                tile = cube[y * by : (y + 1) * by, x * bx : (x + 1) * bx]
                spatial_cube[y, x] = np.nanmean(tile, axis=(0, 1))
        derived = np.stack(
            [
                np.nanmean(spatial_cube[:, :, i : i + be], axis=2)
                for i in range(0, len(e), be)
            ],
            axis=2,
        )
        derived_energy = np.array([e[i : i + be].mean() for i in range(0, len(e), be)])
        axes = {}
        calibration = d["info"].get("spatial_calibration") or spatial.from_metadata(
            {}, shape
        )
        for key, b in (("y", by), ("x", bx)):
            axis = calibration[key]
            axes[key + "_axis"] = [
                np.mean(axis["values"][i : i + b])
                for i in range(0, len(axis["values"]), b)
            ]
            axes[key + "_unit"] = axis["unit"]
        meta["spatial_calibration"] = spatial.from_metadata(axes, derived.shape)
    elif op == "e2":
        if np.count_nonzero(e > 0) < 2:
            raise ValueError("正能量通道不足")
        derived_energy = e[e > 0]
        derived = cube[:, :, e > 0] * derived_energy**2
    elif op == "sta":
        mode = options.get("temperature", "manual")
        if mode not in ("manual", "stage1", "stage2"):
            raise ValueError("未知温度来源")
        t = np.full(shape, np.nan)
        fallback = np.zeros(shape, bool)
        if mode == "manual":
            kelvin = float(options.get("kelvin", 300))
            if not np.isfinite(kelvin) or kelvin <= 0:
                raise ValueError("温度须为有限正值")
            t[:] = kelvin
        else:
            first = context.get("T_stage1", np.full(shape, np.nan)).copy()
            second = context.get("T_stage2", np.full(shape, np.nan)).copy()
            if source is not None:
                for p, r in source:
                    check()
                    if r and "error" not in r:
                        first[p], second[p] = fit_temperature(r)
            t = first
            if mode == "stage2":
                valid = np.isfinite(second) & (second > 0)
                fallback = ~valid & np.isfinite(first) & (first > 0)
                t = np.where(valid, second, first)
        if not np.any(np.isfinite(t) & (t > 0)):
            raise ValueError("没有可用温度图")
        derived, derived_energy = sta(cube, e, t, check)
        arrays.update(temperature=t, fallback=fallback)
        image("STA 温度 / K", "temperature")
    elif op in ("transfer", "rl"):
        if source is None and not (op == "rl" and "fitted_zlp_kernel_cube" in context):
            raise ValueError("请选择拟合结果或含拟合核的转换数据")
        derived, derived_energy, derived_context, success, failures = transferred(
            d, req, source, context, check, progress, folder
        )
        arrays.update(
            success=success, **{k: v for k, v in derived_context.items() if v.ndim == 2}
        )
        meta["failed_pixels"] = failures
        image("成功像素", "success")
        if op == "rl":
            image("RL 加权 R²", "RL_R2")
            image("RL 加权 NRMSE", "RL_NRMSE")
        else:
            image("稀疏源截止 / meV", "cutoff_meV")
    elif op == "peak":
        arrays = peakfit.batch(
            cube, e, bounds, req.window, options, folder, req.workers, check, progress
        )
        image("拟合 NRMSE", "NRMSE")
        image("成功像素", "success")
        for j in range(arrays["amplitude"].shape[2]):
            for key in ("amplitude", "position_meV", "fwhm_meV", "area", "eta"):
                image(f"峰 {j + 1} · {key}", key, j)
        if "spectrum" in arrays:
            curve("输入谱", "energy", "spectrum")
            curve("拟合总谱", "energy", "fit_spectrum")
            for j, part in enumerate(arrays.pop("components")):
                key = f"peak_{j + 1}"
                arrays[key] = part
                curve(f"峰 {j + 1}", "energy", key)
    elif op == "phonon":
        if source is None:
            raise ValueError("请选择拟合结果")
        arrays = phonon_analysis.analyze(
            shape, source, {**options, "window": req.window}, check, progress
        )
        curve("平均源强度", "axis_meV", "mean_PM")
        image("能窗积分", "integral")
        if options.get("smooth_display", True) and len(arrays["mean_PM"]) > 7:
            arrays["display_mean"] = mov(arrays["mean_PM"], 7)
            curve("平均源强度（显示平滑）", "axis_meV", "display_mean")
        if "labels_map" in arrays:
            image("强度聚类", "labels_map")
        for key in ("H", "cluster_spectra"):
            if key in arrays:
                for j, row in enumerate(arrays[key]):
                    name = f"{key}_{j + 1}"
                    arrays[name] = row
                    curve(name, "axis_meV", name)
        if "nmf_maps" in arrays:
            for j in range(arrays["nmf_maps"].shape[2]):
                image(f"NMF 分量 {j + 1}", "nmf_maps", j)
    elif op == "fit_export":
        if source is None:
            raise ValueError("请选择拟合结果")
        from .result_mat import write, for_matlab

        if options.get("scope", "cube") == "pixel":
            r = source.get((y0, x0))
            if not r or "error" in r:
                raise ValueError("所选像素没有成功拟合")
            savemat(
                folder / "fit.mat",
                {"result": for_matlab(r)},
                do_compression=True,
                long_field_names=True,
                oned_as="column",
            )
            for step in ("stage1", "stage2"):
                try:
                    _, em, ps, pa, _ = sparse(r, step)
                except (KeyError, ValueError):
                    continue
                arrays[step + "_EM_meV"] = em
                arrays[step + "_PM_stokes"] = ps
                arrays[step + "_PM_antistokes"] = pa
                np.savetxt(
                    folder / (step + "_EM_PM.csv"),
                    np.column_stack((em, ps, pa)),
                    delimiter=",",
                    header="EM_meV,PM_stokes,PM_antistokes",
                    comments="",
                )
        else:
            write(
                folder / "fit.mat",
                source,
                cube.shape,
                source.settings(),
                source.stored_maps(),
                check,
            )
    elif op == "export":
        info = dict(d["info"])
        metadata = {
            k: info[k]
            for k in ("history", "import_counts", "spatial_calibration")
            if k in info
        }
        info["eels_zest_web_metadata_json"] = json.dumps(
            clean_json(metadata), ensure_ascii=False, separators=(",", ":")
        )
        for key in ("x", "y"):
            axis = info.get("spatial_calibration", {}).get(key, {})
            if axis.get("scale") is not None:
                info.update(
                    {
                        key + "scale": axis["scale"],
                        key + "_unit": axis["unit"],
                        key + "_origin": axis["origin"],
                    }
                )
        if context:
            info["eels_zest_fit_context"] = {
                "map_size": shape,
                **{
                    b: context[a]
                    for a, b in (
                        ("T_stage1", "T_stage1_soft"),
                        ("T_stage2", "T_stage2_fit"),
                        ("stage2_valid_mask", "stage2_valid_mask"),
                    )
                    if a in context
                },
            }
            if "fitted_zlp_kernel_cube" in context:
                info["fitted_zlp_kernel_cube"] = context["fitted_zlp_kernel_cube"]
        info.update({k: np.array([]) for k, v in info.items() if v is None})
        payload = {"data": cube, "ene": e[:, None], "info": mat_fields(info)}
        save_to_mat(folder / "data.mat", {"data": MatlabOpaque(payload, "EELS")})
        arrays["energy"] = e
        arrays["spectrum"] = np.nansum(cube, axis=(0, 1))
        curve("全图积分谱", "energy", "spectrum")
    elif op == "diagnostic":
        if source is None:
            raise ValueError("请选择拟合结果")
        p = (y0, x0)
        r = source.get(p)
        if not r or "error" in r:
            raise ValueError("所选像素无拟合结果")
        from .diagnostics import spectrum_diagnostics

        arrays, plots = spectrum_diagnostics(r)
    if derived is not None:
        check()
        if op in ("e2", "sta"):
            derived_context = {
                k: (v[:, :, e > 0] if v.ndim == 3 else v) for k, v in context.items()
            }
        arrays["energy"] = derived_energy
        arrays["spectrum"] = np.nansum(derived, axis=(0, 1))
        curve("处理后积分谱", "energy", "spectrum")
    # Keep large axes, cubes and maps on disk; the UI fetches only its selected view.
    np.savez_compressed(folder / "analysis.npz", **arrays)
    savemat(folder / "analysis.mat", arrays, do_compression=True, long_field_names=True)
    save_json(folder / "analysis.json", dict(meta, plots=plots))
    if op == "phonon":
        savemat(
            folder / "phonon_window.mat",
            dict(
                axis_meV=arrays["window_meV"],
                pm_cube=arrays["window_cube"],
                mean_PM=arrays["mean_PM"][
                    np.isin(arrays["axis_meV"], arrays["window_meV"])
                ],
                window_meV=req.window,
                source=options.get("stage", "current"),
            ),
            do_compression=True,
        )
        win = arrays["window_cube"]
        with (folder / "window.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Y", "X", *arrays["window_meV"]])
            for y, x in np.argwhere(arrays["valid_mask"]):
                writer.writerow([y + 1, x + 1, *win[y, x]])
    for plot in plots:
        if plot["kind"] == "curve":
            np.savetxt(
                folder / (plot["y"] + ".csv"),
                np.column_stack((arrays[plot["x"]], arrays[plot["y"]])),
                delimiter=",",
                fmt="%s",
                header=plot["x"] + "," + plot["y"],
                comments="",
            )
    with zipfile.ZipFile(
        folder / "result.writing.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        if plots:
            archive.write(
                Path(__file__).resolve().parents[1] / "tools/render_analysis_figure.m",
                "render_analysis_figure.m",
            )
        for file in sorted(folder.iterdir()):
            if file.suffix in (".mat", ".npz", ".csv") or file.name == "analysis.json":
                archive.write(file, file.name)
    check()
    output = (
        publish(derived, derived_energy, derived_context, meta)
        if derived is not None
        else None
    )
    (folder / "result.writing.zip").replace(folder / "result.zip")
    return dict(plots=plots, output_dataset_id=output)


def mat_fields(v):
    """MATLAB properties cannot store None or lists of Python dictionaries."""
    if isinstance(v, dict):
        return {k: mat_fields(x) for k, x in v.items() if k.isidentifier()}
    if isinstance(v, (list, tuple)):
        if (
            v
            and all(isinstance(x, dict) for x in v)
            and v[0]
            and all(x.keys() == v[0].keys() for x in v)
        ):
            keys = [k for k in v[0] if k.isidentifier()]
            arr = np.empty((1, len(v)), dtype=[(k, object) for k in keys])
            for j, item in enumerate(v):
                for k in keys:
                    arr[k][0, j] = mat_fields(item[k])
            return arr
        if any(isinstance(x, dict) for x in v):
            return np.asarray([mat_fields(x) for x in v], dtype=object)
        return np.asarray(v) if v else np.empty(0)
    return np.empty(0) if v is None else v
