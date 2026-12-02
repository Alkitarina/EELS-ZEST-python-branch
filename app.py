"""EELS-ZEST local web workbench. Run through start_web.ps1 or uvicorn."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from threading import Event, Lock
from typing import Literal
import copy
import gzip
import json
import os
import time
import traceback
import uuid
import zipfile

# Process-local BLAS settings keep interactive jobs from oversubscribing this
# workstation. They do not change the objective or parallelize pixels.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.io import savemat, loadmat
from io import BytesIO
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from threadpoolctl import threadpool_limits

from zest import __version__, data, pipeline, maps, spatial, counts, tuning
from zest.tuning_search import schedule
from zest.backend import Backend, Cancelled, hardware
from zest.numeric import clean_json
from zest.settings import defaults
from zest.storage import save_json, save_pixel, load_pixel, restore
from zest.parallel import default_workers, MAX_WORKERS, AUTO_BLOCKS_PER_WORKER, AUTO_BLOCKS_OFFSET
from zest.partition import PARTITION_MODES, validate_partition
from zest.timing import PhaseTimer
from zest.cache import BoundedCache

ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("ZEST_PARALLEL_RUNTIME", ROOT / "runtime")).resolve()
LEGACY_RUNTIME = (ROOT.parent / "eels-zest-web" / "runtime").resolve()
if RUNTIME == LEGACY_RUNTIME or LEGACY_RUNTIME in RUNTIME.parents:
    raise RuntimeError("并行版必须使用独立 runtime，不能写入原版运行目录")
for folder in ("datasets", "jobs", "uploads"):
    (RUNTIME / folder).mkdir(parents=True, exist_ok=True)
# Optional local data; no private dataset is distributed with this repository.
REFERENCE = Path(
    os.environ.get("ZEST_REFERENCE_PATH", ROOT / "reference" / "example_data.mat")
).expanduser().resolve()
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zest-compute")
DATASETS = BoundedCache(3, 512 * 1024**2,
                        lambda d: d["cube"].nbytes + d["energy"].nbytes)
INTENSITIES = BoundedCache(8, 32 * 1024**2, lambda a: a.nbytes)
JOBS = {}
GUARD = Lock()
CAPABILITIES = {}
HARDWARE_GUARD = Lock()


def recommended_workers():
    return default_workers(CAPABILITIES.get("physical_cores") or CAPABILITIES.get("logical_cpus"))


def refresh_hardware():
    global CAPABILITIES
    with HARDWARE_GUARD:
        CAPABILITIES = hardware()


class ImportRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class PreprocessRequest(BaseModel):
    dataset_id: str
    device: Literal["cpu", "gpu"] = "cpu"
    align: bool = True
    rank: int = Field(default=12, ge=0, le=512)
    smooth_points: int = Field(default=1, ge=1, le=101)


class TuneRequest(BaseModel):
    dataset_id: str
    device: Literal["cpu", "gpu"] = "cpu"
    known_T_K: float = Field(gt=0, allow_inf_nan=False)
    parameters: list[str] = Field(min_length=1, max_length=87)
    algorithm: Literal["grouped_sa","grouped_pso","pso","gp","hybrid"] = "grouped_sa"
    max_evaluations: int = Field(500,ge=1,le=2000)
    residual_ratio: float = Field(2,ge=1,allow_inf_nan=False)
    search_radius: float = Field(.12,ge=.025,le=.5)
    annealing_temperature: float = Field(.1,gt=0,allow_inf_nan=False)
    swarm_size: int = Field(12,ge=2,le=2000)
    workers: int = Field(default_factory=recommended_workers,ge=1,le=MAX_WORKERS)
    training_points: int = Field(32,ge=1)
    heldout_points: int = Field(8,ge=0)
    seed: int = Field(2206,ge=0)
    roi: tuple[int,int,int,int] | None = None
    settings: dict = Field(default_factory=dict)


class AnalysisRequest(BaseModel):
    dataset_id: str
    operation: Literal["energy_map","line","spectrum","stack","bin","e2","sta","transfer","rl","peak","phonon","export","fit_export","diagnostic"]
    device: Literal["cpu"] = "cpu"
    roi: tuple[int,int,int,int] | None = None
    window: tuple[float,float] = (-250,250)
    options: dict = Field(default_factory=dict)
    workers: int = Field(default_factory=recommended_workers,ge=1,le=MAX_WORKERS)
    source_job_id: str | None = None


class FitRequest(BaseModel):
    dataset_id: str
    device: Literal["cpu", "gpu"] = "cpu"
    execution_mode: Literal["serial", "stripes"] = "stripes"
    parallel_workers: int = Field(default_factory=recommended_workers, ge=1, le=MAX_WORKERS, strict=True)
    stripe_count: int = Field(default=0, ge=0, le=10000, strict=True)
    partition_mode: Literal["balanced", "vertical", "horizontal", "grid"] = "balanced"
    grid_rows: int = Field(default=1, ge=1, le=10000, strict=True)
    grid_columns: int = Field(default=1, ge=1, le=10000, strict=True)
    scope: Literal["pixel", "roi", "all"] = "pixel"
    pixel: tuple[int, int] = (0, 0)
    roi: tuple[int, int, int, int] | None = None
    stage: Literal["stage1", "both", "stage2"] = "both"
    source_job_id: str | None = None
    settings: dict = Field(default_factory=dict)


def public_dataset(d):
    e = d["energy"]
    return clean_json(
        dict(
            id=d["id"],
            **d["info"],
            energy_min=e[0],
            energy_max=e[-1],
            energy_step=np.median(np.diff(e)),
            pixels=np.prod(d["cube"].shape[:2]),
        )
    )


def register_dataset(cube, energy, info, context=None):
    uid = uuid.uuid4().hex[:12]
    info = dict(info)
    context = info.pop("_fit_context", {}) if context is None else context
    if context:
        np.savez_compressed(RUNTIME / "datasets" / f"{uid}.context.npz", **context)
    info["input_counts"] = counts.dataset(cube, energy)
    if not info.get("parent_id"):
        info.setdefault("import_counts", info["input_counts"])
    d = dict(id=uid, cube=cube, energy=energy, info=info)
    np.savez_compressed(RUNTIME / "datasets" / f"{uid}.npz", data=cube, ene=energy)
    save_json(RUNTIME / "datasets" / f"{uid}.json", dict(id=uid, info=info))
    DATASETS.put(uid, d)
    return d


def get_dataset(uid):
    if not uid.isalnum():
        raise HTTPException(404, "数据集不存在")

    def load():
        path = RUNTIME / "datasets" / f"{uid}.json"
        if not path.exists():
            raise HTTPException(404, "数据集不存在，请重新导入")
        meta = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            return dict(id=uid, cube=f["data"], energy=f["ene"], info=meta["info"])

    return DATASETS.get_or_load(uid, load)


def get_job(uid):
    if uid not in JOBS:
        raise HTTPException(404, "任务不存在")
    return JOBS[uid]


def job_path(job):
    return RUNTIME / "jobs" / job["id"]


def public_job(job):
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    elapsed = (
        time.time() - job["started_at"]
        if job["status"] == "running"
        else job.get("elapsed_seconds", 0)
    )
    out["elapsed_seconds"] = elapsed
    out["execution"] = job.get("_state", {}).get("execution", job.get("execution", {}))
    if job.get("_timer") is not None:
        out["timings"] = job["_timer"].snapshot()
    out["download_ready"] = (job_path(job) / "result.zip").exists()
    return clean_json(out)


def persist_job(job):
    save_json(job_path(job) / "job.json", public_job(job))


def update_job(job, phase, done, total, message):
    job.update(phase=phase, done=int(done), total=int(total), message=message)
    now = time.time()
    if now - job.get("_last_log", 0) > 1 or done == total:
        job["events"] = (job["events"] + [dict(time=now, message=message)])[-80:]
        job["_last_log"] = now
    if now - job.get("_last_save", 0) > 3:
        persist_job(job)
        job["_last_save"] = now


def job_phase(job, key):
    timer = job.get("_timer")
    return timer.phase(key) if timer is not None else nullcontext()


def checkpoint(job, i, r, timing_phase="checkpoint"):
    if r is None:
        return
    coords = job.get("coords", [])
    y, x = coords[i] if i < len(coords) else (0, 0)
    counts.attach(r, job.get("_counts_context"), y, x)
    if i < len(coords):
        y, x = coords[i]
        r.setdefault("pixel_y", y + 1)
        r.setdefault("pixel_x", x + 1)
        if job.get("spatial_calibration"):
            r["spatial_position"] = spatial.position(job["spatial_calibration"], y, x)
    if timing_phase == "checkpoint" and job.get("save_resume") and "error" not in r:
        from zest.resume import save_first
        phase = "stage2" if r.get("stage2",{}).get("status") == "ok" else "stage1"
        if job["request"]["stage"] != "stage2" or phase == "stage2":
            save_first(job_path(job)/"resume",phase,i,r)
    with job_phase(job, timing_phase):
        written = save_pixel(job_path(job) / "pixels" / f"{i:06d}.json.gz", r,
                             skip_unchanged=timing_phase == "export_pixels")
    stats = job.setdefault("storage", {"pixel_writes": 0, "unchanged_exports": 0})
    stats["pixel_writes" if written else "unchanged_exports"] += 1
    job.setdefault("_completed_indices", set()).add(i)
    job["completed_pixels"] = len(job["_completed_indices"])


def pixel_result(job, y, x):
    coords = [tuple(p) for p in job.get("coords", [])]
    try:
        i = coords.index((y, x))
    except ValueError:
        return None
    state = job.get("_state", {})
    if i < len(state.get("results", [])):
        r = state["results"][i]
        if r is not None:
            return r
    path = job_path(job) / "pixels" / f"{i:06d}.json.gz"
    return load_pixel(path) if path.exists() else None


def dataset_context(uid):
    path = RUNTIME / "datasets" / f"{uid}.context.npz"
    if not path.exists():
        return {}
    with np.load(path,allow_pickle=False) as values:
        return {k:values[k] for k in values.files}


class FitPixels:
    def __init__(self,job):
        self.job=job
        self.index={tuple(p):i for i,p in enumerate(job["coords"])}

    def stored_maps(self):
        path=job_path(self.job)/"maps.npz"
        if not path.exists(): return {}
        from zest.result_mat import MAP_KEYS
        with np.load(path,allow_pickle=False) as arrays:
            return {k:arrays[k] for k in MAP_KEYS.values() if k in arrays}

    def settings(self):
        path=job_path(self.job)/"settings.json"
        return restore(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}

    def __len__(self):
        return len(self.index)

    def get(self,p):
        i=self.index.get(p)
        if i is None:
            return None
        path=job_path(self.job)/"pixels"/f"{i:06d}.json.gz"
        return load_pixel(path) if path.exists() else None

    def __iter__(self):
        for p in self.index:
            yield p,self.get(p)


def completed_entries(state):
    return [(i, state["coords"][i], r)
            for i, r in enumerate(state.get("results", [])) if r is not None]


def finalize(job, state):
    timer = job.get("_timer") or PhaseTimer()
    job["_timer"] = timer
    with timer.phase("export_metadata"):
        entries = completed_entries(state)
        if not entries:
            return
        coordinates = [p for _, p, _ in entries]
        results = [r for _, _, r in entries]
        folder = job_path(job)
        calibration = job.get("spatial_calibration") or spatial.from_metadata({}, state["shape"])
        count_document, count_arrays, job["counts_summary"] = counts.export(
            entries, state["shape"], job.get("_counts_context")
        )
    # A completed pipeline already built the final maps. Partial/cancelled
    # pipelines have no final maps and must build from their saved slots here.
    if not state.get("maps"):
        job["message"] = "正在生成结果图…"
        with timer.phase("maps"):
            state["maps"] = maps.build(
                state["shape"], coordinates, results, state["settings"], state.get("hierarchy")
            )
    mp = state["maps"]
    job["message"] = "正在导出 MAT / NPZ 图…"
    with timer.phase("export_maps"):
        exported_maps = {**mp, **spatial.export_arrays(calibration, entries), **count_arrays}
        np.savez_compressed(folder / "maps.npz", **exported_maps)
        savemat(folder / "maps.mat", exported_maps, do_compression=True, long_field_names=True)
    with timer.phase("export_metadata"):
        save_json(folder / "settings.json", state["settings"], scientific=True)
        save_json(folder / "hierarchy.json", state.get("hierarchy", {}), scientific=True)
        save_json(folder / "spatial_calibration.json", spatial.export_metadata(calibration, entries))
        save_json(folder / "counts.json", count_document)
        execution = state.get("execution", {})
        for stripe in execution.get("stripes", []):
            if stripe["status"] != "completed":
                stripe["status"] = job.get("_final_status", "interrupted")
    for done, (i, _, r) in enumerate(entries, 1):
        job["message"] = f"最终保存像素结果 · {done}/{len(entries)}"
        checkpoint(job, i, r, timing_phase="export_pixels")
    with timer.phase("export_metadata"):
        failures = [
            dict(y=r.get("pixel_y"), x=r.get("pixel_x"),
                 error=r.get("error", r.get("stage2", {}).get("error")))
            for r in results if "error" in r or r.get("stage2", {}).get("status") == "error"
        ]
        job.update(
            failed_pixels=len(failures), gpu_operations=state.get("gpu_operations", 0),
            valid_temperatures=int(np.count_nonzero(mp["T_valid_mask"])),
            inferred_temperatures=int(np.count_nonzero(mp["T_inferred_mask"])),
            map_names=list(mp),
            hierarchy_status=state.get("hierarchy", {}).get("status", "disabled"),
        )
        if len(failures) == len(results) and job.get("_final_status") == "completed":
            job.update(_final_status="failed", _final_message="所有像素均有计算阶段失败，请查看错误记录")
        elif failures and job.get("_final_status") == "completed":
            job.update(_final_status="completed_with_errors",
                       _final_message=f"计算完成，{len(failures)} 个像素存在错误")
    # Measure all payload compression before writing the final timing snapshot.
    # The last small metadata append/atomic commit is outside the measured span.
    job["message"] = "正在压缩结果 ZIP…"
    temp = folder / "result.writing.zip"
    with timer.phase("archive"):
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("settings.json", "hierarchy.json", "maps.npz", "maps.mat",
                         "spatial_calibration.json", "counts.json"):
                z.write(folder / name, name)
            for path in sorted((folder / "pixels").glob("*.json.gz")):
                # Pixel files are already gzip-compressed; avoid compressing twice.
                z.write(path, "pixels/" + path.name, compress_type=zipfile.ZIP_STORED)
    job["timings"] = timer.finish()
    summary_job = public_job(job)
    summary_job.update(
        status=job.get("_final_status", job["status"]),
        phase=job.get("_final_status", job["status"]),
        message=job.get("_final_message", job["message"]), download_ready=True,
    )
    save_json(folder / "summary.json", dict(
        job=summary_job, failures=failures,
        numerical_note="Python 移植验证版：保留模型与目标函数，SciPy/CUDA 求解轨迹不同，温度结果尚不能视为与 MATLAB 等价。GPU 为混合执行，并非全流程 CUDA。",
    ))
    save_json(folder / "execution.json", execution)
    save_json(folder / "timings.json", job["timings"])
    with zipfile.ZipFile(temp, "a", zipfile.ZIP_DEFLATED) as z:
        for name in ("summary.json", "execution.json", "timings.json"):
            z.write(folder / name, name)
    temp.replace(folder / "result.zip")


def execute(job, request, dataset=None):
    job.update(status="running", started_at=time.time())
    timer = job["_timer"] = PhaseTimer()
    persist_job(job)
    state = job["_state"]
    b = None
    try:
        with timer.phase("prepare"):
            d = dataset if dataset is not None else get_dataset(request.dataset_id)
            job["_counts_context"] = counts.context(d["cube"], d["energy"], d["info"])
            job["spatial_calibration"] = copy.deepcopy(
                d["info"].get("spatial_calibration") or spatial.from_metadata({}, d["cube"].shape)
            )
            b = Backend(request.device, job["_cancel"].is_set)
        with threadpool_limits(limits=2):
            if job["kind"] == "tune":
                with timer.phase("tune"):
                    job["tuning_report"] = tuning.run(d,request,job_path(job),job["_cancel"].is_set,
                        lambda done,total,msg: update_job(job,"tune",done,total,msg), backend=b)
            elif job["kind"] == "analysis":
                from zest import analysis
                source = FitPixels(get_job(request.source_job_id)) if request.source_job_id else None
                def publish(cube,energy,context,meta):
                    info=dict(d["info"],parent_id=d["id"],shape=list(cube.shape),
                              name=d["info"]["name"]+" · "+request.operation,
                              history=[*d["info"].get("history",[]),meta])
                    if "spatial_calibration" in meta:
                        info["spatial_calibration"]=meta["spatial_calibration"]
                    if cube.shape[:2] != d["cube"].shape[:2]:
                        info["import_counts"]=None
                    return register_dataset(cube,energy,info,context)["id"]
                with timer.phase("analysis"):
                    report=analysis.run(d,request,job_path(job),source,dataset_context(d["id"]),b.check,
                        lambda done,total,msg:update_job(job,"analysis",done,total,msg),publish)
                job.update(analysis_report=report,output_dataset_id=report.get("output_dataset_id"))
            elif job["kind"] == "preprocess":
                with timer.phase("preprocess"):
                    cube, history = data.preprocess(
                        d["cube"],
                        d["energy"],
                        b,
                        request.align,
                        request.rank,
                        request.smooth_points,
                        lambda msg: update_job(job, "preprocess", 0, 1, msg),
                        timer=timer,
                    )
                b.check()
                info = dict(d["info"])
                info["history"] = info.get("history", []) + [history]
                info["name"] = d["info"]["name"] + " · 已预处理"
                info["parent_id"] = d["id"]
                with timer.phase("dataset_save"):
                    output = register_dataset(cube, d["energy"], info, dataset_context(d["id"]) if not request.align else {k:v for k,v in dataset_context(d["id"]).items() if v.ndim==2})
                job.update(
                    output_dataset_id=output["id"], gpu_operations=b.gpu_operations
                )
            else:
                with timer.phase("prepare"):
                    if request.stage == "stage2":
                        old = get_job(request.source_job_id)
                        coords = [tuple(p) for p in old["coords"]]
                        state["results"] = [
                            copy.deepcopy(pixel_result(old, *p)) for p in coords
                        ]
                        if any(r is None for r in state["results"]):
                            raise ValueError("源任务尚有未完成的像素")
                        oldstate = old.get("_state", {})
                        saved = restore(
                            json.loads(
                                (job_path(old) / "settings.json").read_text(
                                    encoding="utf-8"
                                )
                            )
                        )
                        s = defaults({**saved, **request.settings, "run_stage2": True})
                        hp = job_path(old) / "hierarchy.json"
                        state["hierarchy"] = copy.deepcopy(
                            oldstate.get("hierarchy")
                            or (
                                restore(json.loads(hp.read_text(encoding="utf-8")))
                                if hp.exists()
                                else {}
                            )
                        )
                    else:
                        coords = pipeline.coordinates(
                            d["cube"].shape, request.scope, request.pixel, request.roi
                        )
                        s = defaults(
                            {**request.settings, "run_stage2": request.stage == "both"}
                        )
                    if job.get("resume_from"):
                        state["resume_dir"] = str(job_path(get_job(job["resume_from"]))/"resume")
                    job["coords"] = coords
                    job["total_pixels"] = len(coords)
                    persist_job(job)
                pipeline.run(
                    d["cube"],
                    d["energy"],
                    coords,
                    s,
                    b,
                    state,
                    lambda phase, done, total, msg: update_job(
                        job, phase, done, total, msg
                    ),
                    lambda i, r: checkpoint(job, i, r),
                    request.stage == "stage2",
                    execution_mode=request.execution_mode,
                    workers=request.parallel_workers,
                    stripe_count=request.stripe_count,
                    partition_mode=request.partition_mode,
                    grid_rows=request.grid_rows,
                    grid_columns=request.grid_columns,
                    timer=timer,
                )
        job.update(
            status="completed",
            message="计算完成",
            done=job.get("total", 1),
            phase="completed",
        )
    except Cancelled:
        job.update(
            status="cancelled",
            message=("参考调参已停止，已完成候选的评估保存在任务目录"
                     if job["kind"] == "tune" else "任务已停止，已完成像素已保存"),
            phase="cancelled",
        )
    except Exception as exc:
        job.update(status="failed", message=str(exc), error=str(exc), phase="failed")
        (job_path(job) / "error.log").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
    finally:
        job["elapsed_seconds"] = time.time() - job["started_at"]
        if b is not None:
            state["gpu_operations"] = b.gpu_operations
        outcome = job["status"]
        message = job["message"]
        job["_final_status"] = outcome
        job["_final_message"] = message
        for stripe in state.get("execution", {}).get("stripes", []):
            if stripe["status"] != "completed":
                stripe["status"] = outcome
        export_ok = True
        try:
            if job["kind"] == "fit":
                job.update(
                    status="running",
                    phase="export",
                    message="正在保存完整结果与生成下载文件…",
                )
                persist_job(job)
                finalize(job, state)
        except Exception as exc:
            export_ok = False
            job.update(
                _final_status="failed",
                _final_message="计算结果保留在 runtime，导出失败",
                error="导出失败: " + str(exc),
                message="计算结果保留在 runtime，导出失败",
            )
            (job_path(job) / "error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        job["timings"] = timer.finish()
        save_json(job_path(job) / "timings.json", job["timings"])
        job["status"] = job.pop("_final_status")
        job["phase"] = job["status"]
        job["message"] = job.pop("_final_message", message)
        job["elapsed_seconds"] = time.time() - job["started_at"]
        job["execution"] = state.get("execution", {})
        persist_job(job)
        if export_ok:
            # Pixel lookup and Stage 2 already support reloading from disk.
            # Keep failed exports in RAM in case a checkpoint was not saved.
            job["_state"] = {}
            job["_completed_indices"] = set()
            job["_timer"] = None
            job.pop("_counts_context", None)


def submit(kind, request, dataset=None, resume_from=None):
    d = dataset if dataset is not None else get_dataset(request.dataset_id)
    if request.device == "gpu" and not CAPABILITIES.get("gpu"):
        raise HTTPException(400, CAPABILITIES.get("gpu_error") or "CUDA GPU 不可用")
    with GUARD:
        if any(j["status"] in ("queued", "running") for j in JOBS.values()):
            raise HTTPException(409, "已有计算正在进行，请等待或停止当前任务")
        uid = uuid.uuid4().hex[:12]
        job = dict(
            id=uid,
            kind=kind,
            dataset_id=request.dataset_id,
            device=request.device,
            status="queued",
            phase="queued",
            message="准备计算",
            created_at=time.time(),
            started_at=time.time(),
            done=0,
            total=1,
            completed_pixels=0,
            events=[],
            request=request.model_dump(),
            model_version="2.2.0", resume_from=resume_from,
            save_resume=kind=="fit" and bool(request.settings.get("datacube_checkpoint_enabled", False)),
            _cancel=Event(),
            _state={},
        )
        JOBS[uid] = job
        job_path(job).mkdir(parents=True, exist_ok=True)
        persist_job(job)
        # The queued/running task owns this reference even if the LRU evicts it.
        # In particular, an oversized cube is not reloaded at every boundary.
        POOL.submit(execute, job, request, d)
    return public_job(job)


def restore_job(path):
    """Reconcile an unclean exit with checkpoints, never resume silently."""
    job = json.loads(path.read_text(encoding="utf-8"))
    if job["status"] in ("running", "queued"):
        job.update(
            interrupted_phase=job.get("phase"), status="interrupted",
            phase="interrupted", message="服务已重启，上次任务已中断；已保存像素可查看，未完成计算不会自动续跑",
        )
        if job["kind"] == "fit":
            job["completed_pixels"] = sum(
                1 for p in (path.parent / "pixels").glob("*.json.gz")
                if p.name.removesuffix(".json.gz").isdigit()
            )
        if job.get("timings"):
            job["timings"].update(active_phase=None, complete=False)
        for stripe in job.get("execution", {}).get("stripes", []):
            if stripe["status"] != "completed":
                stripe["status"] = "interrupted"
        # Persist once, so future launches do not report the task as running.
        save_json(path, job)
    job.update(_cancel=Event(), _state={})
    return job


@asynccontextmanager
async def lifespan(app):
    refresh_hardware()
    for path in (RUNTIME / "jobs").glob("*/job.json"):
        try:
            job = restore_job(path)
            JOBS[job["id"]] = job
        except (ValueError, KeyError):
            continue
    yield
    for j in JOBS.values():
        j["_cancel"].set()
    POOL.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title="EELS-ZEST Parallel Workbench", version=__version__, lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
)


@app.middleware("http")
async def local_origins(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin:
        from urllib.parse import urlsplit

        if urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "只允许本机工作台发起操作"}, status_code=403)
    return await call_next(request)


@app.exception_handler(ValueError)
async def value_error(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.get("/api/health")
def health():
    return dict(app="eels-zest-parallel", status="ok", version=__version__, hardware=CAPABILITIES)


@app.get("/api/config")
def config():
    capabilities = CAPABILITIES
    return clean_json(
        dict(
            hardware=capabilities,
            reference_available=REFERENCE.is_file(),
            reference_path=str(REFERENCE),
            defaults=defaults(),
            version=__version__,
            execution_modes=["stripes", "serial"],
            tuning_devices=["cpu", "gpu"] if capabilities.get("gpu") else ["cpu"],
            parallel_workers=default_workers(capabilities.get("physical_cores") or capabilities.get("logical_cpus")),
            max_parallel_workers=MAX_WORKERS,
            logical_cpus=capabilities.get("logical_cpus", 1),
            stripe_count=0,
            auto_stripes_per_worker=AUTO_BLOCKS_PER_WORKER,
            auto_stripes_offset=AUTO_BLOCKS_OFFSET,
            partition_modes=list(PARTITION_MODES),
            partition_mode="balanced",
            grid_rows=1,
            grid_columns=1,
            runtime=str(RUNTIME),
        )
    )


@app.post("/api/hardware/refresh")
def detect_hardware():
    refresh_hardware()
    return config()


@app.get("/api/datasets")
def list_datasets():
    result = []
    for p in sorted(
        (RUNTIME / "datasets").glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        meta = json.loads(p.read_text(encoding="utf-8"))
        result.append(dict(id=meta["id"], **meta["info"]))
    return result


@app.post("/api/import")
def import_path(body: ImportRequest):
    cube, energy, info = data.load(body.path.strip().strip('"'))
    return public_dataset(register_dataset(cube, energy, info))


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), result: bool = False):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".mat", ".npz", ".dm3") or (result and suffix != ".mat"):
        raise HTTPException(400, "请选择 MAT、DM3 或 NPZ 数据，拟合结果请选择 MAT")
    dest = RUNTIME / "uploads" / (uuid.uuid4().hex + suffix)
    size = 0
    try:
        with dest.open("wb") as f:
            while block := await file.read(1024 * 1024):
                size += len(block)
                if size > 2 * 1024**3:
                    raise HTTPException(413, "单文件上限为 2 GiB")
                f.write(block)
        # Heavy import runs outside the async event loop.
        from starlette.concurrency import run_in_threadpool

        if result:
            return await run_in_threadpool(import_result, dest, Path(file.filename).name)
        cube, e, info = await run_in_threadpool(data.load, dest)
        info.update(
            name=Path(file.filename or "upload").name,
            source="浏览器上传: " + Path(file.filename or "").name,
        )
        d = await run_in_threadpool(register_dataset, cube, e, info)
        return public_dataset(d)
    finally:
        await file.close()
        if dest.exists():
            dest.unlink()


@app.get("/api/datasets/{uid}")
def dataset_info(uid: str):
    return public_dataset(get_dataset(uid))


@app.get("/api/datasets/{uid}/preview")
def preview(uid: str, y: int = 0, x: int = 0):
    d = get_dataset(uid)
    pipeline.coordinates(d["cube"].shape, "pixel", (y, x))
    # Registered datasets are immutable and every import/preprocess has a new ID.
    intensity = INTENSITIES.get_or_load(uid, lambda: np.nansum(d["cube"], axis=-1))
    return clean_json(
        dict(
            dataset=public_dataset(d),
            intensity=intensity,
            energy=d["energy"],
            spectrum=d["cube"][y, x],
            pixel=[y, x],
        )
    )


@app.post("/api/preprocess")
def preprocess(body: PreprocessRequest):
    d = get_dataset(body.dataset_id)
    if body.rank > min(d["cube"].shape[0] * d["cube"].shape[1], d["cube"].shape[2]):
        raise ValueError("SVD rank 不能超过矩阵最小维度")
    return submit("preprocess", body, d)


def validate_settings(changes, energy):
    unknown = set(changes) - set(defaults())
    if unknown:
        raise ValueError("未知参数: " + ", ".join(sorted(unknown)))
    # Expose only transcribed solver paths; unsupported MATLAB-only modes must
    # never silently masquerade as an implemented option.
    for key in ("nonlinear_inner_solver", "inner_solver", "stage2_scan_inner_solver"):
        if key in changes and changes[key] not in (
            "auto",
            "lsqlin",
            "lsqnonneg",
            "quadprog",
        ):
            raise ValueError(
                f"{key}: 本版支持 auto / lsqlin / lsqnonneg / quadprog 的对应凸问题"
            )
    s = defaults(changes)
    if s["adaptive_zlp_region_method"] not in ("legacy","fwhm"):
        raise ValueError("请选择 fwhm 或 legacy 保护窗")
    if s["web_model_version"] not in ("2.1.0","2.2.0"):
        raise ValueError("未知模型版本")
    for key in ("stage1_dynamic_weight_scale","stage2_dynamic_weight_scale","zlp_fwhm_guard_factor",
                "zlp_fwhm_core_factor","stage1_initial_width_scale","stage1_be_soft_scale","stage1_em_step_scale",
                "stage2_attention_span_scale","stage2_attention_start_scale",*(p["name"] for p in tuning.CATALOG if p["name"].endswith("_weight_ratio"))):
        if not isinstance(s[key], (float,int)) or not np.isfinite(s[key]) or s[key]<=0:
            raise ValueError(f"{key} 必须是有限正数")
    low, high = s["crop_range"]
    if (
        np.isnan([low, high]).any()
        or low >= high
        or np.count_nonzero((energy >= low) & (energy <= high)) < 12
    ):
        raise ValueError("能量裁剪范围无效，至少需要 12 个通道")
    if not (1 <= s["num_zlp_components"] <= 12):
        raise ValueError("ZLP 分量数应在 1–12 之间")
    grid = np.asarray(s["stage2_T_grid"], dtype=float).ravel()
    if (
        len(grid) < 3
        or len(grid) > 1000
        or np.any(~np.isfinite(grid))
        or np.any(grid <= 0)
    ):
        raise ValueError("温度网格需要 3–1000 个正数")
    return s


@app.post("/api/tuning/catalog")
def tuning_catalog(settings: dict):
    s = defaults(settings)
    return [dict(p, value=s[p["name"]], inactive=tuning.inactive(p["name"],s)) for p in tuning.CATALOG]


@app.post("/api/tuning/inventory")
def tuning_inventory(settings:dict):
    s=defaults(settings)
    selected={p["name"]:p for p in tuning.CATALOG}
    tips=json.loads((ROOT/"zest/settings_advice.json").read_text(encoding="utf-8"))
    rows=[]
    for name,value in s.items():
        p=selected.get(name)
        kind="可搜索" if p else "固定配置"
        reason=tuning.inactive(name,s) if p else ""
        advice=next(tip for keys,tip in tips if not keys or any(k in name for k in keys))
        rows.append(dict(name=name,value=value,kind="依赖未启用" if reason else kind,
                         group=p["group"] if p else "",reason=reason,advice=advice))
    return clean_json(rows)


@app.post("/api/tune")
def tune(body: TuneRequest):
    d = get_dataset(body.dataset_id)
    s = validate_settings(body.settings,d["energy"])
    selected = tuning.selection(body.parameters,s)
    schedule(body.algorithm,[p["group"] for p in selected],body.max_evaluations)
    if body.roi is not None:
        pipeline.coordinates(d["cube"].shape,"roi",roi=body.roi)
    if not min(s["stage2_T_grid"]) <= body.known_T_K <= max(s["stage2_T_grid"]):
        raise ValueError("参考温度必须在温度扫描范围内")
    return submit("tune",body,d)


@app.get("/api/jobs/{uid}/tuning-diagnostics")
def tuning_diagnostics(uid: str):
    job = get_job(uid)
    path = job_path(job)/"fit_snapshots.json"
    if job["kind"] != "tune" or job["status"] != "completed" or not path.is_file():
        raise ValueError("该任务没有已完成的参考谱诊断")
    return FileResponse(path,media_type="application/json")


@app.get("/api/jobs/{uid}/strategy")
def job_strategy(uid: str):
    job = get_job(uid)
    path = job_path(job)/"strategy.json"
    if job["kind"] != "tune" or job["status"] != "completed" or not path.is_file():
        raise ValueError("这项任务没有可用策略")
    return FileResponse(path,media_type="application/json")


@app.post("/api/tuning/import")
def import_strategy(file: UploadFile = File(...)):
    payload = file.file.read(32*1024**2+1)
    if len(payload)>32*1024**2:
        raise ValueError("策略文件超过 32 MiB")
    try:
        if (file.filename or "").lower().endswith(".mat"):
            obj = loadmat(BytesIO(payload),simplify_cells=True,variable_names=["strategy","tuned_settings"])
            obj = obj.get("strategy",dict(settings=obj.get("tuned_settings")))
        else:
            obj = json.loads(payload.decode("utf-8-sig"))
        raw = obj["settings"]
        if not isinstance(raw,dict):
            raise ValueError
    except (TypeError,ValueError,KeyError,OSError,NotImplementedError) as exc:
        raise ValueError("请导入 strategy.json 或 fit_strategy.mat") from exc
    allowed = defaults()
    selected = {k:v for k,v in raw.items() if k in allowed and k not in
                ("run_stage2","initial_theta","stage1_hierarchy_context","web_model_version")}
    if not selected:
        raise ValueError("策略没有可应用的模型参数")
    if isinstance(selected.get("stage1_rounds"),dict):
        selected["stage1_rounds"]=[selected["stage1_rounds"]]
    return clean_json(dict(schema="eels-fit-strategy-v1", settings=selected,
                           parameter_names=np.atleast_1d(obj.get("parameter_names",[]))))


def import_result(path, name):
    from zest.result_mat import read
    cube,energy,pairs,mp=read(path)
    info=dict(name=name,source="MATLAB 拟合结果",shape=list(cube.shape),history=[],
              spatial_calibration=spatial.from_metadata({},cube.shape))
    d=register_dataset(cube,energy,info)
    uid=uuid.uuid4().hex[:12]
    has_second=any(r.get("stage2",{}).get("status")=="ok" for _,r in pairs)
    settings=pairs[0][1].get("settings",{})
    record=dict(id=uid,kind="fit",dataset_id=d["id"],device="cpu",status="completed",phase="completed",
                imported_result=True,message="已载入 MATLAB 拟合结果",events=[],created_at=time.time(),elapsed_seconds=0,
                done=len(pairs),total=len(pairs),coords=[p for p,_ in pairs],completed_pixels=len(pairs),
                total_pixels=len(pairs),request=dict(stage="both" if has_second else "stage1",settings={}),
                map_names=list(mp),_state={},_cancel=Event())
    folder=job_path(record)
    folder.mkdir(parents=True)
    for i,(_,r) in enumerate(pairs):
        save_pixel(folder/"pixels"/f"{i:06d}.json.gz",r)
    np.savez_compressed(folder/"maps.npz",**mp)
    save_json(folder/"settings.json",settings,scientific=True)
    persist_job(record)
    with GUARD:
        JOBS[uid]=record
    return dict(dataset=public_dataset(d),job=public_job(record))


@app.post("/api/analysis")
def analyze(body: AnalysisRequest):
    from zest.analysis import region
    d=get_dataset(body.dataset_id)
    region(d["cube"].shape,body.roi)
    if not np.all(np.isfinite(body.window)) or body.window[0]>=body.window[1]:
        raise ValueError("能窗须为递增的两个有限能量值")
    if body.source_job_id:
        source=get_job(body.source_job_id)
        if source["kind"]!="fit" or source["dataset_id"]!=d["id"] or source["status"] in ("queued","running"):
            raise ValueError("请选择当前数据集已保存的拟合任务")
    return submit("analysis",body,d)


@app.get("/api/jobs/{uid}/analysis")
def analysis_view(uid: str, plot: int | None = None):
    folder=job_path(get_job(uid))
    path=folder/"analysis.json"
    if not path.exists():
        raise HTTPException(404,"分析结果尚未生成")
    meta=json.loads(path.read_text(encoding="utf-8"))
    if plot is None:
        return meta
    if not 0<=plot<len(meta["plots"]):
        raise ValueError("未知图层")
    item=meta["plots"][plot]
    with np.load(folder/"analysis.npz",allow_pickle=False) as values:
        trace={k:values[item[k]] for k in ("x","y") if k in item}
        if item["kind"]=="map":
            a=values[item["key"]]; j=item.get("component")
            trace["z"]=a if j is None else a[:,:,j]
    return clean_json(dict(item,**{"values":trace}))


@app.get("/api/jobs/{uid}/figure")
def native_figure(uid:str,plot:int,format:Literal["fig","tiff"]="fig"):
    import shutil
    import subprocess
    import tempfile
    folder=job_path(get_job(uid))
    path=folder/"analysis.json"
    if not path.is_file(): raise HTTPException(404,"分析结果尚未生成")
    specs=json.loads(path.read_text(encoding="utf-8"))["plots"]
    if not 0<=plot<len(specs): raise ValueError("请选择图层")
    matlab=shutil.which("matlab")
    if not matlab: raise ValueError("本机未检测到 MATLAB。结果包附有 render_analysis_figure.m，可在 MATLAB 上生成图件。")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        output=Path(tmp)/("plot."+format)
        env=dict(os.environ,ZEST_FIG_DIR=str(folder),ZEST_FIG_OUT=str(output),ZEST_FIG_IDX=str(plot+1),ZEST_FIG_FMT=format)
        call="render_analysis_figure(getenv('ZEST_FIG_DIR'),str2double(getenv('ZEST_FIG_IDX')),getenv('ZEST_FIG_FMT'),getenv('ZEST_FIG_OUT'))"
        try:
            subprocess.run([matlab,"-batch",call],cwd=ROOT/"tools",env=env,timeout=180,check=True,
                           capture_output=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except (subprocess.SubprocessError,OSError) as exc:
            raise ValueError("MATLAB 导出失败。结果包内的绘图脚本支持本地重新生成。") from exc
        payload=output.read_bytes()
    return Response(payload,media_type="application/octet-stream",
                    headers={"Content-Disposition":f'attachment; filename="plot-{plot+1}.{format}"'})


@app.get("/api/jobs/{uid}/layer")
def analysis_layer(uid:str,plot:int):
    import tifffile
    folder=job_path(get_job(uid))
    path=folder/"analysis.json"
    if not path.is_file(): raise HTTPException(404,"分析结果尚未生成")
    specs=json.loads(path.read_text(encoding="utf-8"))["plots"]
    if not 0<=plot<len(specs) or specs[plot]["kind"]!="map": raise ValueError("请选择数值图层")
    item=specs[plot]
    with np.load(folder/"analysis.npz",allow_pickle=False) as arrays:
        image=arrays[item["key"]]; component=item.get("component")
        if component is not None: image=image[:,:,component]
        stream=BytesIO()
        tifffile.imwrite(stream,np.asarray(image,dtype=np.float64),photometric="minisblack")
    return Response(stream.getvalue(),media_type="image/tiff",
                    headers={"Content-Disposition":f'attachment; filename="layer-{plot+1}.tif"'})


@app.get("/api/jobs/{uid}/rl")
def rl_diagnostic(uid:str,y:int,x:int):
    path=job_path(get_job(uid))/f"rl_{y}_{x}.npz"
    if not path.is_file():
        raise HTTPException(404,"该位置没有 RL 诊断记录")
    with np.load(path,allow_pickle=False) as values:
        return clean_json(dict(values))


@app.post("/api/fit")
def fit(body: FitRequest):
    d = get_dataset(body.dataset_id)
    validate_settings(body.settings, d["energy"])
    pipeline.coordinates(d["cube"].shape, body.scope, body.pixel, body.roi)
    if body.execution_mode == "stripes" and body.device != "cpu":
        raise ValueError("分块并行使用 CPU；GPU 混合计算请选择串行对照模式")
    if body.execution_mode == "stripes" and body.stage != "stage2":
        validate_partition(body.partition_mode, body.grid_rows, body.grid_columns)
    if body.stage == "stage2":
        if not body.source_job_id:
            raise ValueError("请先选择一个已完成的 Stage 1 任务")
        old = get_job(body.source_job_id)
        if old["dataset_id"] != body.dataset_id:
            raise ValueError("Stage 1 任务来自其他数据集")
        if old["status"] not in ("completed", "completed_with_errors"):
            raise ValueError("请等待 Stage 1 任务完成")
        source_settings = defaults(old["request"].get("settings",{}))
        if not old.get("model_version"):
            path = job_path(old)/"settings.json"
            if path.exists():
                source_settings = defaults(restore(json.loads(path.read_text(encoding="utf-8"))))
        changed = [key for key,value in body.settings.items() if not key.startswith("stage2_")
                   and key not in ("run_stage2","datacube_checkpoint_enabled","datacube_resume_checkpoint")
                   and clean_json(source_settings.get(key)) != clean_json(value)]
        if changed:
            raise ValueError("Stage 1 参数已变更，请重新运行 Stage 1：" + ", ".join(changed))
        if old.get("request", {}).get("stage") != "stage1":
            raise ValueError("请选一个仅运行 Stage 1 的源任务")
    return submit("fit", body, d)


@app.post("/api/jobs/{uid}/resume")
def resume_fit(uid: str):
    old = get_job(uid)
    if old["kind"] != "fit" or old["status"] not in ("interrupted","cancelled","failed"):
        raise ValueError("请选择已中断、取消或失败的拟合任务")
    folder = job_path(old)/"resume"
    if not old.get("save_resume") or not any(folder.glob("*/*.json.gz")):
        raise ValueError("该任务没有保存可恢复的检查点")
    # Reuse the immutable dataset, algorithm, coordinates and block layout.
    return submit("fit",FitRequest(**old["request"]),resume_from=uid)


@app.get("/api/jobs")
def jobs():
    return [
        public_job(j)
        for j in sorted(JOBS.values(), key=lambda j: j["created_at"], reverse=True)
    ]


@app.get("/api/jobs/{uid}")
def job_status(uid: str):
    return public_job(get_job(uid))


@app.post("/api/jobs/{uid}/cancel")
def cancel(uid: str):
    j = get_job(uid)
    if j["status"] in ("running", "queued"):
        j["_cancel"].set()
        j["message"] = "正在停止，将保存已完成像素…"
    return public_job(j)


@app.get("/api/jobs/{uid}/maps")
def job_maps(uid: str):
    j = get_job(uid)
    state = j.get("_state", {})
    if state.get("maps"):
        return clean_json(state["maps"])
    path = job_path(j) / "maps.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            return clean_json({k: f[k] for k in f.files
                               if k not in ("coords", "pixel_indices")
                               and not k.startswith(("spatial_", "counts_"))})
    entries = completed_entries(state)
    if entries:
        return clean_json(
            maps.build(
                state["shape"],
                [p for _, p, _ in entries],
                [r for _, _, r in entries],
                state["settings"],
                state.get("hierarchy"),
            )
        )
    return {}


@app.get("/api/jobs/{uid}/pixel")
def job_pixel(uid: str, y: int, x: int):
    r = pixel_result(get_job(uid), y, x)
    if r is None:
        return dict(available=False)
    if "error" in r:
        return dict(available=True, error=r["error"])
    st = r.get("stage2", {})
    a = st.get("attention", {})
    return clean_json(
        dict(
            available=True,
            spatial_position=r.get("spatial_position"),
            total_counts=r.get("total_counts"),
            count_info=r.get("count_info"),
            energy=r["ene_corrected"],
            raw=r["raw_data_norm"],
            model=r["fitted_spectrum_norm"],
            zlp=r["zlp_only"] / r["norm_val"],
            vibrational=r["vib_only"] / r["norm_val"],
            residual=r["residual_norm"],
            EM=r["EM_final"],
            PM_stokes=r["PM_stokes"],
            PM_antistokes=r["PM_antistokes"],
            metrics=r["metrics"],
            T=r.get("T_fit"),
            T_uncertainty=r.get("T_uncertainty"),
            reliability=st.get("reliability_score"),
            T_grid=st.get("T_grid", []),
            cost_grid=st.get("cost_grid", []),
            cost_smooth=st.get("cost_grid_smooth", []),
            attention=a.get("feature_score", []),
            alpha=st.get("fit_alpha", []),
            hard_idx=st.get("hard_idx", []),
            stage2_status=st.get("status", "not_run"),
            stage2_error=st.get("error"),
            iterations=r.get("iter_history", []),
            hierarchy=r.get("stage1_hierarchy", {}),
            execution=r.get("execution", {}),
        )
    )


@app.get("/api/jobs/{uid}/download")
def download(uid: str):
    path = job_path(get_job(uid)) / "result.zip"
    if not path.exists():
        raise HTTPException(404, "结果尚未生成")
    return FileResponse(
        path, filename=f"EELS-ZEST-{uid}.zip", media_type="application/zip"
    )


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
