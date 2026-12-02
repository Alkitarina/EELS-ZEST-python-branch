"""Reference-temperature calibration, using independent spectra and the raw Stage 2 valley."""

import csv
import json
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.io import savemat
from . import stage1, stage2
from .backend import Backend, Cancelled
from .numeric import EPS, clean_json
from .parallel import ComputePool
from .settings import defaults
from .storage import save_json
from .tuning_search import search

CATALOG = json.loads(Path(__file__).with_name("tuning_catalog.json").read_text())
PREFIX_SWITCHES = {
    "stage1_zlp_fartail_": "stage1_zlp_core_fartail_enabled",
    "stage1_zlp_core_": "stage1_zlp_core_fartail_enabled",
    "stage1_zlp_gain_tail_": "stage1_zlp_gain_tail_prior_enabled",
    "stage1_zlp_gain_asym_": "stage1_zlp_gain_asym_shape_prior_enabled",
    "zlp_signal_guard_": "zlp_signal_guard_enabled",
    "zlp_lowfreq_guard_": "zlp_lowfreq_guard_enabled",
    "em_lowfreq_dense_": "em_lowfreq_dense_enabled",
    "stage2_soft_dense_": "stage2_soft_dense_em_enabled",
    "stage2_attention_": "stage2_attention_enabled",
    "stage2_far_tail_": "stage2_far_tail_downweight_enabled",
    "stage2_zlp_refine_": "stage2_zlp_refine_enabled",
    "zlp_fwhm_": "adaptive_zlp_region_enabled",
}


def inactive(name, s):
    for prefix, switch in PREFIX_SWITCHES.items():
        if name.startswith(prefix) and not s[switch]:
            return switch
    if name.startswith("zlp_fwhm_") and s["adaptive_zlp_region_method"] != "fwhm":
        return "adaptive_zlp_region_method=fwhm"
    if (
        name
        in (
            "stage1_zlp_gain_width_boost",
            "stage1_zlp_loss_width_scale",
            "stage1_zlp_gain_shape_heavy_factor",
            "stage1_zlp_loss_shape_light_factor",
        )
        and not s["stage1_zlp_gain_heavy_init_enabled"]
    ):
        return "stage1_zlp_gain_heavy_init_enabled"
    if (
        name in ("stage1_zlp_gain_asym_width_ratio", "stage1_zlp_gain_asym_shape_ratio")
        and s["stage1_zlp_gain_asym_shape_prior_weight"] <= 0
    ):
        return "stage1_zlp_gain_asym_shape_prior_weight > 0"
    if (
        name == "stage1_zlp_gain_tail_prior_ratio"
        and s["stage1_zlp_gain_tail_prior_weight"] <= 0
    ):
        return "stage1_zlp_gain_tail_prior_weight > 0"
    if name.startswith("stage2_zlp_refine_"):
        stem = name.removesuffix("_meV").removesuffix("_bound").removesuffix("_l2")
        if not s.get(stem + "_enabled", True):
            return stem + "_enabled"
    if name.startswith("stage2_hard_be_pair") and (
        np.size(s["stage2_fixed_hard_be_window_meV"])
        or not s["stage2_attention_hardbe_only_enabled"]
    ):
        return "attention hard-BE selection"
    if (
        "far_tail_loss_budget" in name
        and not s["stage2_far_tail_loss_budget_downweight_enabled"]
    ):
        return "stage2_far_tail_loss_budget_downweight_enabled"
    return ""


def selection(names, s):
    by_name = {p["name"]: p for p in CATALOG}
    if not names or len(set(names)) != len(names) or set(names) - by_name.keys():
        raise ValueError("请选择不重复的已注册参数")
    for name in names:
        p = by_name[name]
        reason = inactive(name, s)
        if reason or not p["lower"] <= s[name] <= p["upper"]:
            raise ValueError(f"{name} 无法搜索：{reason or '初值超出参数范围'}")
    return [by_name[n] for n in names]


def split(cube, ntrain, nheld, seed, roi=None):
    ny, nx = cube.shape[:2]
    y0, x0, y1, x1 = roi if roi is not None else (0, 0, ny - 1, nx - 1)
    if not (0 <= y0 <= y1 < ny and 0 <= x0 <= x1 < nx):
        raise ValueError("参考区域超出数据范围")
    points = [
        (y, x)
        for x in range(x0, x1 + 1)
        for y in range(y0, y1 + 1)
        if np.isfinite(cube[y, x]).all() and np.any(cube[y, x])
    ]
    if not points:
        raise ValueError("没有有限且非空的参考谱")
    if len(points) < ntrain + nheld:
        nheld = min(nheld, len(points) // 5)
        ntrain = min(ntrain, len(points) - nheld)
    order = np.random.default_rng(seed).permutation(len(points))[: ntrain + nheld]
    selected = [points[i] for i in order]
    return selected[:ntrain], selected[ntrain:]


def valley(profile, truth):
    t, c = np.asarray(profile["T_grid"]), np.asarray(profile["cost_raw"])
    valid = np.isfinite(t) & np.isfinite(c)
    order = np.argsort(t[valid], kind="stable")
    t, c = t[valid][order], c[valid][order]
    if (
        len(t) < 3
        or not t[0] <= truth <= t[-1]
        or np.ptp(c) <= 1e-10 * max(abs(c).max(), np.finfo(float).tiny)
    ):
        raise ValueError("温度代价曲线平坦或未覆盖参考温度")
    j = np.argmin(c)
    tied = t[c <= c[j] + np.ptp(c) * 1e-9]
    return dict(
        valley_T_K=t[j],
        error_K=abs(t[j] - truth),
        minimum_width_K=np.ptp(tied),
        tied_worst_error_K=max(abs(tied - truth)),
        boundary_minimum=j in (0, len(t) - 1),
    )


def fit_reference(energy, spectrum, coord, settings, backend, known_T_K, save_snapshot):
    backend.check()
    y, x = coord
    try:
        first = stage1.solve(energy, spectrum, settings, backend)
        fit = stage2.promote(first, settings, backend)
        outcome = valley(fit["stage2"]["temperature_profile"], known_T_K)
        residual = float(fit["metrics"]["NRMSE"])
        if not np.isfinite(residual) or residual < 0:
            raise ValueError("无效 NRMSE")
        snapshot = None
        if save_snapshot:
            snapshot = {
                k: fit[k]
                for k in (
                    "ene_corrected",
                    "raw_data",
                    "zlp_only",
                    "fitted_spectrum",
                    "residual",
                    "theta",
                    "metrics",
                )
            }
            snapshot.update(
                fit_weights=fit["stage2"]["attention"].get(
                    "data_weight_policy", {}
                ),
                stage1_weights=first["weights_used"],
                raw_valley=fit["stage2"]["temperature_profile"],
            )
        return dict(
            outcome,
            y=y + 1,
            x=x + 1,
            NRMSE=residual,
            reported_T_K=fit["T_fit"],
            snapshot=snapshot,
            status="ok",
            zlp_region_policy=first.get("zlp_region_policy"),
            temperature_profile=fit["stage2"]["temperature_profile"],
        )
    except Cancelled:
        raise
    except (ValueError, RuntimeError, KeyError, np.linalg.LinAlgError) as exc:
        return dict(y=y + 1, x=x + 1, status="fit_failed", error=str(exc))


def run(d, req, folder, cancel, progress, *, backend=None):
    s = defaults(req.settings)
    s.update(initial_theta=[], stage1_hierarchy_context={}, run_stage2=False)
    if s["web_model_version"] != "2.2.0":
        raise ValueError("调参需要 v2.2 模型")
    names = req.parameters
    catalog = selection(names, s)
    exported_split = d["info"].get("reference_split")
    if exported_split:
        if req.roi is not None:
            raise ValueError("已分组的参考文件不能重新按 ROI 切分")
        ntrain, nheld = exported_split
        train = [(i, 0) for i in range(ntrain)]
        held = [(ntrain + i, 0) for i in range(nheld)]
    else:
        train, held = split(
            d["cube"], req.training_points, req.heldout_points, req.seed, req.roi
        )
    if len(train) > 1 or "stage1_em_step_scale" in names:
        s["datacube_stage1_auto_sparse_pm_enabled"] = False
    if "stage1_em_step_scale" in names:
        s["stage1_fixed_EM"] = []
    if not min(s["stage2_T_grid"]) <= req.known_T_K <= max(s["stage2_T_grid"]):
        raise ValueError("参考温度必须在扫描范围内")
    if backend is None:
        backend = Backend(getattr(req, "device", "cpu"), cancel)
    backend.check()
    workers = 1 if backend.device == "gpu" else min(req.workers, max(len(train), len(held)))
    records = []
    snapshots = {}
    best_loss = np.inf
    base_residual = None
    energy = d["energy"]

    initial = np.array([s[k] for k in names], float)
    if workers > 1:
        progress(0, req.max_evaluations, f"正在启动 {workers} 个参考谱工作进程")
        selected = train + held
        spectra = np.stack([d["cube"][coord] for coord in selected])
        offsets = {coord: i for i, coord in enumerate(selected)}
        pool_context = ComputePool(spectra, energy, workers, backend)
    else:
        pool_context = nullcontext(None)

    with pool_context as pool:

        def fit_points(coords, config, label):
            count = len(coords)
            if not count:
                return []

            def notify(done):
                progress(len(records), req.max_evaluations, f"{label} · 参考谱 {done}/{count}")

            notify(0)
            if pool is None:
                points = []
                for coord in coords:
                    point = fit_reference(
                        energy, d["cube"][coord], coord, config,
                        backend, req.known_T_K, coord == train[0],
                    )
                    points.append(point)
                    notify(len(points))
                return points

            tasks = (
                (index, offsets[coord], coord, config, req.known_T_K, coord == train[0])
                for index, coord in enumerate(coords)
            )
            points = [None] * count
            for done, (index, point) in enumerate(pool.reference_points(tasks), start=1):
                # Losses, baseline ratios and exports must keep the original sampling order.
                points[index] = point
                notify(done)
            return points

        def evaluate(values, group):
            nonlocal base_residual, best_loss
            config = dict(s, **dict(zip(names, values)))
            points = fit_points(train, config, f"评估候选 {len(records) + 1} · {group}")
            failed = sum(p["status"] != "ok" for p in points)
            if not records:
                base_residual = [p.get("NRMSE", np.nan) for p in points]
            for p, base in zip(points, base_residual):
                if p["status"] == "ok":
                    p["fit_ratio"] = p["NRMSE"] / max(base, EPS)
                    if p["fit_ratio"] > req.residual_ratio:
                        p["status"] = "fit_regression"
            eligible = all(p["status"] == "ok" for p in points)
            loss = None if failed else np.mean([p["error_K"] for p in points])
            score = 1e6 + failed if failed else loss
            snapshot = points[0].get("snapshot")
            if not records:
                snapshots["baseline"] = snapshot
            if eligible and score < best_loss:
                best_loss = score
                snapshots["best"] = snapshot
            for point_outcome in points:
                point_outcome.pop("snapshot", None)
            row = dict(
                evaluation=len(records) + 1,
                group=group,
                parameters=dict(zip(names, values)),
                mae_K=loss,
                search_score=score,
                eligible=eligible,
                points=points,
            )
            records.append(row)
            # Retain a durable history even if stopped during a later candidate.
            with (folder / "candidates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(clean_json(row), allow_nan=False) + "\n")
            for p in points:
                p.pop("temperature_profile", None)
            return score, eligible

        best = search(
            catalog,
            initial,
            req.algorithm,
            req.max_evaluations,
            req.search_radius,
            req.annealing_temperature,
            req.swarm_size,
            evaluate,
        )
        chosen = dict(s, **dict(zip(names, best)))
        progress(len(records), req.max_evaluations, "独立留出验证")
        before = fit_points(held, s, "留出验证 · 基线")
        after = fit_points(held, chosen, "留出验证 · 最优策略")
        backend.check()
    valid_errors = [p["error_K"] for p in after if p["status"] == "ok"]
    report = dict(
        schema="web-reference-tuning-v1",
        known_T_K=req.known_T_K,
        algorithm=req.algorithm,
        workers=workers,
        device=backend.device,
        worker_pids=pool.worker_pids if pool is not None else [],
        gpu_operations=backend.gpu_operations,
        seed=req.seed,
        training_yx=train,
        heldout_yx=held,
        coordinate_base=0,
        baseline_mae_K=records[0]["mae_K"],
        best_mae_K=min(r["mae_K"] for r in records if r["eligible"]),
        heldout_mae_K=np.mean(valid_errors)
        if held and len(valid_errors) == len(held)
        else None,
        heldout_before=before,
        heldout_after=after,
        candidates=len(records),
        budget=req.max_evaluations,
        residual_ratio=req.residual_ratio,
    )
    strategy = dict(
        schema="eels-fit-strategy-v1",
        settings=chosen,
        parameter_names=names,
        reference_temperature_K=req.known_T_K,
        validation_status="heldout" if held else "no_heldout",
    )
    from .tuning_benchmark import observation

    strategy.update(
        reference_features=observation(energy, d["cube"][train[0]], chosen),
        reference_fit=snapshots.get("best") or {},
    )
    save_json(folder / "fit_snapshots.json", snapshots)
    save_json(folder / "report.json", report)
    save_json(folder / "strategy.json", strategy)
    from .analysis import mat_fields

    savemat(
        folder / "fit_strategy.mat",
        mat_fields(dict(strategy=strategy, tuned_settings=chosen)),
        long_field_names=True,
    )
    with (folder / "points.csv").open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "evaluation",
                "role",
                "y",
                "x",
                "valley_T_K",
                "error_K",
                "NRMSE",
                "fit_ratio",
                "status",
            ]
        )
        for i, role, points in [
            (r["evaluation"], "train", r["points"]) for r in records
        ] + [(0, "heldout_baseline", before), (None, "heldout_best", after)]:
            for p in points:
                out.writerow(
                    [
                        i,
                        role,
                        *[
                            p.get(k)
                            for k in (
                                "y",
                                "x",
                                "valley_T_K",
                                "error_K",
                                "NRMSE",
                                "fit_ratio",
                                "status",
                            )
                        ],
                    ]
                )
    from .tuning_benchmark import export

    export(folder, d, train, held, s, catalog, records, req)
    inventory = {p["name"]: dict(p, inactive=inactive(p["name"], s)) for p in CATALOG}
    save_json(
        folder / "parameter_inventory.json",
        [dict(name=k, value=v, search=inventory.get(k)) for k, v in s.items()],
    )
    with zipfile.ZipFile(folder / "result.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in (
            "report.json",
            "strategy.json",
            "fit_strategy.mat",
            "candidates.jsonl",
            "points.csv",
            "fit_snapshots.json",
            "benchmark.npz",
            "observations.json",
            "manifest.json",
            "parameter_inventory.json",
        ):
            z.write(folder / name, name)
    return clean_json(report)
