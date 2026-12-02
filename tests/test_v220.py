"""v2.2 MATLAB numerical fixture, reference search and persisted strategy workflow."""

from pathlib import Path
import json
import time
import zipfile
from io import BytesIO

import numpy as np
import pytest
from zest import stage1, stage2, tuning
from zest.settings import defaults
from zest.tuning_search import search


def test_matlab22_pixel(reference, matlab_reference_array):
    with np.load(
        matlab_reference_array("matlab_v220_pixel.npz")
    ) as target:
        config = defaults(
            dict(
                stage1_shoulder_weight_ratio=1.35, stage2_attention_weight_strength=0.4
            )
        )
        s = stage1.adaptive(reference["ene"], reference["y"], config)
        assert s["zlp_region_policy"]["fwhm_meV"] == pytest.approx(
            target["fwhm_meV"], abs=1e-12
        )
        np.testing.assert_allclose(
            stage1.weights(reference["ene"], reference["y"], s),
            target["weights"],
            atol=2e-13,
        )
        fit = stage2.solve(reference["r"], config)
        assert fit["T_fit"] == target["T_grid"][target["cost_raw"].argmin()] == 341.25
        common, i, j = np.intersect1d(
            fit["T_grid"], target["T_grid"], return_indices=True
        )
        assert len(common) >= 40
        assert (
            np.linalg.norm(fit["cost_grid"][i] - target["cost_raw"][j])
            / np.linalg.norm(target["cost_raw"][j])
            < 0.001
        )


@pytest.mark.parametrize("method", ["gp", "pso", "grouped_pso", "grouped_sa", "hybrid"])
def test_budget_and_eligibility(method):
    cat = tuning.selection(
        ["zlp_fwhm_guard_factor", "stage2_attention_weight_strength"], defaults()
    )
    initial = np.array([1.25, 0.0])
    calls = []

    def evaluate(x, group):
        calls.append(x.copy())
        return (1.0 if len(calls) == 1 else 0.0), len(calls) == 1

    np.testing.assert_equal(
        search(cat, initial, method, 12, 0.12, 0.1, 4, evaluate), initial
    )
    assert 2 <= len(calls) <= 12


def test_configuration_inventory_and_unbounded_import(client):
    import json

    r = client.post("/api/tuning/inventory", json={})
    assert r.status_code == 200
    rows = {p["name"]: p for p in r.json()}
    assert len(rows) > 300 and rows["lambda_pm_smooth"]["advice"]
    doc = {"settings": {"crop_range": [None, 175.125], "optimization_max_points": None}}
    item = client.post(
        "/api/tuning/import", files={"file": ("s.json", json.dumps(doc))}
    ).json()
    assert item["settings"] == doc["settings"]
    assert defaults(item["settings"])["crop_range"] == [-np.inf, 175.125]


def test_flat_tied_and_failed_valleys():
    with pytest.raises(ValueError):
        tuning.valley(dict(T_grid=[100, 200, 300], cost_raw=[1, 1, 1]), 200)
    v = tuning.valley(dict(T_grid=[100, 200, 300], cost_raw=[1, 0, 0]), 240)
    assert v["valley_T_K"] == 200 and v["error_K"] == 40 and v["minimum_width_K"] == 100
    assert len(tuning.CATALOG) == len({p["name"] for p in tuning.CATALOG}) == 87


def test_tuning_api_export_reimport_and_apply(client, tmp_path):
    e = np.arange(-240.0, 241.0, 2.0)
    zlp = 50000 / (1 + (e / 4) ** 2) ** 1.8
    y = zlp + 15 + 65 * np.exp(-((e - 40) / 6) ** 2) + 16 * np.exp(-((e + 40) / 6) ** 2)
    path = tmp_path / "known-temperature.npz"
    np.savez(path, ene=e, data=np.tile(y, (1, 5, 1)))
    d = client.post("/api/import", json={"path": str(path)}).json()
    config = dict(
        num_zlp_components=2,
        stage1_fixed_EM=[24, 40, 56, 72, 96],
        stage1_rounds=[
            dict(
                name="test", em_step_meV=12, lambda_be_soft=0.001, max_nonlinear_iter=2
            )
        ],
        stage1_hierarchical_enabled=False,
        datacube_stage1_auto_sparse_pm_enabled=False,
        stage2_T_grid=[100, 200, 300, 400, 500, 600],
        stage2_temperature_refine_enabled=False,
    )
    req = dict(
        dataset_id=d["id"],
        known_T_K=300.0,
        parameters=["stage2_attention_weight_strength"],
        training_points=2,
        heldout_points=1,
        workers=2,
        algorithm="gp",
        max_evaluations=2,
        settings=config,
    )

    def finish(response):
        assert response.status_code == 200, response.text
        job = response.json()
        until = time.monotonic() + 120
        while job["status"] in ("running", "queued") and time.monotonic() < until:
            time.sleep(0.15)
            job = client.get("/api/jobs/" + job["id"]).json()
        assert job["status"] == "completed", job
        return job

    job = finish(client.post("/api/tune", json=req))
    report = job["tuning_report"]
    assert report["candidates"] == 2 and len(report["heldout_after"]) == 1
    assert report["device"] == "cpu" and len(set(report["worker_pids"])) == 2
    assert report["workers"] == 2 and report["gpu_operations"] == 0
    assert any("参考谱" in event["message"] for event in job["events"])
    expected_coords = [[y + 1, x + 1] for y, x in report["training_yx"]]
    with zipfile.ZipFile(BytesIO(client.get("/api/jobs/" + job["id"] + "/download").content)) as archive:
        for line in archive.read("candidates.jsonl").splitlines():
            points = json.loads(line)["points"]
            assert [[p["y"], p["x"]] for p in points] == expected_coords
    assert not set(map(tuple, report["training_yx"])) & set(
        map(tuple, report["heldout_yx"])
    )
    base = "/api/jobs/" + job["id"]
    strategy = client.get(base + "/strategy").json()
    with zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as archive:
        result = client.post(
            "/api/tuning/import",
            files={"file": ("fit_strategy.mat", archive.read("fit_strategy.mat"))},
        )
    assert result.status_code == 200, result.text
    imported = result.json()["settings"]
    assert (
        imported["stage2_attention_weight_strength"]
        == strategy["settings"]["stage2_attention_weight_strength"]
    )
    fit = finish(
        client.post(
            "/api/fit", json=dict(dataset_id=d["id"], settings=imported, stage="both")
        )
    )
    assert (
        client.get("/api/jobs/" + fit["id"] + "/pixel?y=0&x=0").json()["stage2_status"]
        == "ok"
    )
    diag = client.get(base + "/tuning-diagnostics").json()
    assert len(diag["best"]["raw_valley"]["T_grid"]) >= 3
    with zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as archive:
        exported = tmp_path / "benchmark.npz"
        exported.write_bytes(archive.read("benchmark.npz"))
    dataset = client.post("/api/import", json={"path": str(exported)}).json()
    assert dataset["reference_split"] == [2, 1] and dataset["known_T_K"] == 300
    assert dataset["shape"] == [3, 1, len(e)]


@pytest.mark.parametrize("mode", ["serial", "stripes"])
def test_resumed_initial_pixels_keep_the_warm_chain(mode, reference, tmp_path):
    from zest import pipeline
    from zest.backend import Backend
    from zest.storage import save_pixel

    e, y = reference["ene"][::8], reference["y"][::8]
    cube = np.tile(y, (2, 2, 1))
    coords = pipeline.coordinates(cube.shape, "all")
    config = defaults(
        dict(
            run_stage2=False,
            stage1_hierarchical_enabled=False,
            datacube_stage1_auto_sparse_pm_enabled=False,
            num_zlp_components=2,
            stage1_rounds=[
                dict(
                    name="test",
                    em_step_meV=12,
                    lambda_be_soft=0.001,
                    max_nonlinear_iter=1,
                )
            ],
            stage1_fixed_EM=[24, 40, 56, 72, 96],
        )
    )
    state = {}
    pipeline.run(
        cube,
        e,
        coords,
        config,
        Backend(),
        state,
        execution_mode=mode,
        workers=2,
        stripe_count=2,
    )
    save_pixel(tmp_path / "stage1" / "000000.json.gz", state["results"][0])
    recovered = dict(resume_dir=str(tmp_path))
    pipeline.run(
        cube,
        e,
        coords,
        config,
        Backend(),
        recovered,
        execution_mode=mode,
        workers=2,
        stripe_count=2,
    )
    for original, new in zip(state["results"], recovered["results"]):
        assert "error" not in new
        np.testing.assert_allclose(
            original["theta"], new["theta"], rtol=1e-10, atol=1e-12
        )
    if mode == "stripes":
        assert recovered["results"][0]["execution"]["resumed"]


def test_reference_tuning_gpu_selection(client, tmp_path):
    gpu_available = "gpu" in client.get("/api/config").json()["tuning_devices"]
    energy = np.arange(-100., 102., 2.)
    signal = 50000 / (1 + (energy / 4) ** 2) ** 1.8 + 15
    signal += 65 * np.exp(-((energy - 40) / 6) ** 2) + 16 * np.exp(-((energy + 40) / 6) ** 2)
    path = tmp_path / "gpu-reference.npz"
    np.savez(path, ene=energy, data=signal[None, None, :])
    uid = client.post("/api/import", json={"path": str(path)}).json()["id"]
    request = dict(dataset_id=uid, device="gpu", workers=4, training_points=1,
                   heldout_points=0, known_T_K=300., max_evaluations=1,
                   parameters=["stage2_attention_weight_strength"],
                   settings=dict(stage1_fixed_EM=[24, 40, 56, 72],
                                 stage2_T_grid=[100, 200, 300, 400, 500],
                                 stage2_temperature_refine_enabled=False))
    response = client.post("/api/tune", json=request)
    if not gpu_available:
        assert response.status_code == 400
        return
    assert response.status_code == 200, response.text
    job = response.json()
    end = time.monotonic() + 120
    while job["status"] in ("queued", "running") and time.monotonic() < end:
        time.sleep(0.1)
        job = client.get("/api/jobs/" + job["id"]).json()
    assert job["status"] == "completed", job.get("error")
    report = job["tuning_report"]
    assert report["workers"] == 1 and report["worker_pids"] == []
    assert report["device"] == "gpu" and report["gpu_operations"] > 0


def test_reference_pool_cancellation_during_candidate(tmp_path):
    from threading import Event
    from types import SimpleNamespace
    from zest.backend import Cancelled

    energy = np.arange(-100., 102., 2.)
    signal = 1000 / (1 + (energy / 6) ** 2) + 8
    data = dict(info={}, cube=np.tile(signal, (1, 12, 1)), energy=energy)
    request = SimpleNamespace(device="cpu", workers=2, training_points=12, heldout_points=0,
                              seed=123, roi=None, known_T_K=300., max_evaluations=1,
                              algorithm="gp", swarm_size=4, search_radius=.1,
                              annealing_temperature=.1, residual_ratio=2,
                              parameters=["stage2_attention_weight_strength"],
                              settings=dict(stage1_fixed_EM=[20, 40, 60],
                                            stage2_T_grid=[200, 300, 400],
                                            stage2_temperature_refine_enabled=False))
    stop = Event()
    def on_progress(done, total, message):
        if "参考谱 1/12" in message:
            stop.set()

    with pytest.raises(Cancelled):
        tuning.run(data, request, tmp_path, stop.is_set, on_progress)
    assert stop.is_set()
    assert not (tmp_path / "candidates.jsonl").exists()
    assert not (tmp_path / "strategy.json").exists()
