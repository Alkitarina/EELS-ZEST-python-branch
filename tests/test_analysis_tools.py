from io import BytesIO
from pathlib import Path
import time
import zipfile
import numpy as np
import pytest
from scipy.io import savemat
from zest.analysis import mat_fields
from zest import peakfit
from zest.signal_analysis import pdos_cutoff, reconstruct, rl
from zest.settings import defaults


def finish(client, uid, op, **options):
    response = client.post(
        "/api/analysis", json=dict(dataset_id=uid, operation=op, **options)
    )
    assert response.status_code == 200, response.text
    job = response.json()
    until = time.monotonic() + 60
    base = "/api/jobs/" + job["id"]
    while job["status"] in ("queued", "running") and time.monotonic() < until:
        time.sleep(0.05)
        job = client.get(base).json()
    assert job["status"] == "completed", (job.get("error"), job["message"])
    return job, base


def test_data_analysis_api(client, tmp_path):
    e = np.arange(-30.0, 51)
    cube = np.arange(6 * len(e), dtype=float).reshape(2, 3, -1)
    path = tmp_path / "test.npz"
    np.savez(path, data=cube, ene=e)
    d = client.post("/api/import", json={"path": str(path)}).json()
    uid = d["id"]
    for op, expected in [
        ("line", cube.sum(axis=0).T),
        ("energy_map", cube.sum(axis=2)),
        ("spectrum", cube.sum(axis=(0, 1))),
    ]:
        job, base = finish(client, uid, op)
        plot = client.get(base + "/analysis?plot=0").json()
        np.testing.assert_allclose(
            plot["values"]["y" if op == "spectrum" else "z"], expected
        )
        if op == "energy_map":
            import tifffile

            np.testing.assert_allclose(
                tifffile.imread(BytesIO(client.get(base + "/layer?plot=0").content)),
                expected,
            )
    _, base = finish(
        client,
        uid,
        "stack",
        options={"selections": [{"roi": [0, 1, 1, 2], "name": "sum"}]},
    )
    np.testing.assert_allclose(
        client.get(base + "/analysis?plot=0").json()["values"]["y"],
        cube[:, 1:].sum(axis=(0, 1)),
    )
    for op in ("bin", "e2", "sta"):
        job, base = finish(client, uid, op, options={"bins": [2, 2, 2]})
        info = client.get("/api/datasets/" + job["output_dataset_id"]).json()
        assert info["shape"] == ([1, 2, 41] if op == "bin" else [2, 3, 50])
    _, base = finish(client, uid, "export")
    with zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as z:
        upload = client.post(
            "/api/upload", files={"file": ("dataset.mat", z.read("data.mat"))}
        )
        assert upload.status_code == 200, upload.text
        assert upload.json()["shape"] == list(cube.shape)


def test_historical_mat_source_and_derived_roundtrip(client, reference):
    stream = BytesIO()
    savemat(
        stream, {"result": mat_fields(reference["expected"])}, long_field_names=True
    )
    response = client.post(
        "/api/upload?result=true", files={"file": ("old.mat", stream.getvalue())}
    )
    assert response.status_code == 200, response.text
    loaded = response.json()
    uid = loaded["dataset"]["id"]
    source = loaded["job"]["id"]
    for op, options in [
        ("diagnostic", {}),
        ("phonon", {"decomposition": "nmf", "k": 1, "grid": [-100, 100], "step": 2}),
        ("phonon", {"decomposition": "cluster", "k": 1}),
        ("fit_export", {}),
        ("transfer", {"cutoff": "attention"}),
    ]:
        job, base = finish(client, uid, op, options=options, source_job_id=source)
        if op == "diagnostic":
            specs = client.get(base + "/analysis").json()["plots"]
            assert len(set(p["group"] for p in specs)) >= 9
            for j, p in enumerate(specs):
                v = client.get(base + f"/analysis?plot={j}").json()["values"]
                assert len(v["x"]) == len(v["y"])
        if op == "fit_export":
            with zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as z:
                imported = client.post(
                    "/api/upload?result=true",
                    files={"file": ("copy.mat", z.read("fit.mat"))},
                )
                assert imported.status_code == 200, imported.text
                pix = client.get(
                    "/api/jobs/" + imported.json()["job"]["id"] + "/pixel?x=0&y=0"
                ).json()
                assert pix["T"] == pytest.approx(reference["expected"]["T_fit"])
    transferred = job["output_dataset_id"]
    _, base = finish(client, transferred, "export")
    with zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as z:
        reimport = client.post(
            "/api/upload", files={"file": ("source.mat", z.read("data.mat"))}
        )
        assert reimport.status_code == 200, reimport.text
    for dataset in (transferred, reimport.json()["id"]):
        _, base = finish(
            client, dataset, "rl", options={"rl_settings": {"rl_deconv_iterations": 3}}
        )
        assert len(client.get(base + "/rl?y=0&x=0").json()["latent"]) == len(
            reference["expected"]["ene_corrected"]
        )
        finish(client, dataset, "sta", options={"temperature": "stage2"})


@pytest.mark.parametrize("method", ["Gaussian", "Lorentzian", "Pseudo-Voigt"])
def test_peak_recovery_and_line(client, method, tmp_path):
    e = np.linspace(-30, 50, 201)
    params = np.array([[2.0, 6, 5, 0.3], [1.2, 25, 7, 0.7]])
    y = peakfit.components(e, params, method).sum(axis=1)
    opts = dict(centers=[6, 25], method=method, starts=2, robust=True, mode="line")
    path = tmp_path / "peaks.npz"
    np.savez(path, data=np.tile(y, (2, 3, 1)), ene=e)
    uid = client.post("/api/import", json={"path": str(path)}).json()["id"]
    _, base = finish(client, uid, "peak", options=opts, window=[-30, 50])
    with (
        zipfile.ZipFile(BytesIO(client.get(base + "/download").content)) as z,
        np.load(BytesIO(z.read("analysis.npz"))) as a,
    ):
        np.testing.assert_allclose(
            a["position_meV"][0], np.tile(params[:, 1], (3, 1)), atol=1e-4
        )
        np.testing.assert_allclose(a["fwhm_meV"][0, 0], params[:, 2], atol=1e-4)
        assert "peaks.csv" in z.namelist()


def test_upstream_rl_sparse_transfer_and_ratio(reference, matlab_reference_array):
    from zest.diagnostics import spectrum_diagnostics
    from zest.signal_analysis import sparse, rl_pairs

    r = reference["expected"]
    f = r["stage2"]
    e, em, ps, pa, k = sparse(r, "stage2")
    s = defaults()
    out = rl(e, r["raw_data_norm"] - f["zlp_norm"] - f["bg_norm"], k, s, lambda: None)
    pairs = rl_pairs(e, out["latent"], em, ps, pa, s)
    native_fields = {
        k: v
        for k, v in r.items()
        if k not in ("confidence_interval", "loss_breakdown", "zlp_components")
    }
    arrays, _ = spectrum_diagnostics(native_fields)
    with np.load(
        matlab_reference_array("matlab_v220_analysis.npz")
    ) as mat:
        np.testing.assert_allclose(out["latent"], mat["latent"], atol=3e-14)
        assert out["NRMSE"] == pytest.approx(mat["nrmse"], abs=2e-12)
        assert pairs["latent_ratio_T_K"] == pytest.approx(mat["T"], abs=2e-9)
        np.testing.assert_allclose(
            reconstruct(r, "stage2", 80, 20)[1], mat["transfer"], atol=1e-9
        )
        for key in ("mirror", "hard"):
            assert arrays[key + "_T_K"] == pytest.approx(mat[key + "_T"], abs=2e-9)
    np.testing.assert_allclose(
        arrays["loss_fraction"], r["loss_breakdown"]["fraction"], atol=5e-11
    )


def test_dm3_calibrated_axes(tmp_path, monkeypatch):
    from zest import data, dm3

    e = np.arange(15) * 0.002 - 0.014
    cube = np.arange(45).reshape(15, 3)
    axes = [
        dict(index_in_array=0, units="eV", offset=e[0], scale=0.002),
        dict(index_in_array=1, units="nm", offset=2.0, scale=-0.5),
    ]
    monkeypatch.setattr(dm3, "file_reader", lambda path: [dict(axes=axes, data=cube)])
    path = tmp_path / "line.dm3"
    path.touch()
    c, axis, info = data.load(path)
    np.testing.assert_allclose(axis, e * 1000)
    np.testing.assert_array_equal(c[0], cube.T)
    assert info["spatial_calibration"]["x"]["values"] == [2, 1.5, 1]


def test_matlab_spatial_diagnostics(matlab_reference_array):
    from zest.neighbour_maps import evaluate

    path = matlab_reference_array("matlab_v220_analysis.npz")
    with np.load(path) as ref:
        t = ref["map_raw"]
        one = np.ones(t.shape)
        r2 = 0.995 * one
        r2[1, 1] = 0.9
        m = dict(
            T_raw=t,
            fit_status=one,
            attention=0.2 * one,
            R2=r2,
            NRMSE=0.008 * one,
            reliability=0.92 * one,
        )
        att = np.tile([0, 1, 0.3, 0.14, 0.01], (*t.shape, 1))
        sig = att.copy()
        sig[-1, -1] = sig[-1, -1, ::-1]
        spatial = evaluate(m, att, sig, defaults())
        for k, v in (
            ("warning", "map_warning"),
            ("T_repaired", "map_repaired"),
            ("neighbor_loss", "map_neighbor_loss"),
        ):
            np.testing.assert_allclose(spatial[k], ref[v], atol=1e-12)


def test_four_neighbour_seed():
    from zest.parallel import adjacent_source

    seeds = {(2, 0): "distant", (1, 2): "right", (2, 1): "down"}
    assert adjacent_source((1, 1), (1, 2), seeds) == (1, 2)
    assert adjacent_source((1, 1), (2, 0), seeds) == (2, 1)
    assert adjacent_source((0, 0), (2, 0), seeds) is None


def test_pdos_cutoff():
    assert (
        pdos_cutoff(
            {
                "phonon": {
                    "dos_frequencies": np.arange(11) * 8.065543937,
                    "ph_dos": [1] * 6 + [0] * 5,
                }
            },
            0,
            0.005,
        )
        == 5
    )
