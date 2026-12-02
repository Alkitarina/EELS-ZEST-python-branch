import copy
import io
import json
import zipfile
from threading import Event

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from zest import data, spatial
from zest.settings import defaults
from zest.storage import load_pixel


@pytest.mark.parametrize("suffix", [".mat", ".npz"])
def test_import_preserves_anisotropic_scale_offset_and_units(tmp_path, suffix):
    path = tmp_path / ("calibrated" + suffix)
    fields = dict(data=np.ones((2, 3, 20)), ene=np.arange(20.),
                  xscale=.25, yscale=.5, x_origin=10., y_origin=-2., spatial_unit="nm")
    if suffix == ".mat":
        savemat(path, dict(eels=dict(data=fields.pop("data"), ene=fields.pop("ene"), info=fields)))
    else:
        np.savez(path, **fields)
    _, _, info = data.load(path)
    calibration = info["spatial_calibration"]
    assert calibration["status"] == "calibrated"
    assert calibration["x"]["values"] == [10., 10.25, 10.5]
    assert calibration["y"]["values"] == [-2., -1.5]
    assert spatial.position(calibration, 1, 2)["x"] == 10.5


def test_explicit_nonuniform_descending_axes_are_preserved(tmp_path):
    path = tmp_path / "axes.npz"
    np.savez(path, data=np.ones((2, 3, 20)), ene=np.arange(20.),
             x_nm=[3., 2., 0.], y_nm=[-1., 1.])
    _, _, info = data.load(path)
    calibration = info["spatial_calibration"]
    assert calibration["x"]["values"] == [3., 2., 0.]
    assert calibration["x"]["scale"] is None
    assert calibration["y"]["scale"] == 2.
    assert calibration["x"]["unit"] == "nm"


def test_missing_metadata_and_generic_unitless_scales_do_not_claim_nm():
    missing = spatial.from_metadata({}, (2, 3))
    assert missing["status"] == "unavailable"
    assert missing["x"]["unit"] == "pixel"
    assert missing["x"]["values"] == [0., 1., 2.]
    scale_only = spatial.from_metadata(dict(xscale=.4, yscale=.4), (2, 3))
    assert scale_only["status"] == "unavailable"
    assert scale_only["x"]["unit"] == "unknown"
    assert scale_only["x"]["values"] == [0., .4, .8]
    partial = spatial.from_metadata(dict(x_nm=[0., .4, .8]), (2, 3))
    assert partial["status"] == "partial"
    assert partial["y"]["unit"] == "pixel"


def test_legacy_eels_scale_uses_documented_convention_and_survives_reload():
    from types import SimpleNamespace
    opaque = SimpleNamespace(classname="EELS", properties=dict(
        info=dict(xscale=np.array([[.4]]), yscale=np.array([[.6]]))))
    metadata = data.unwrap(opaque)
    calibration = spatial.from_metadata(metadata, (2, 3),
                                        legacy_eels=metadata["__matlab_class__"] == "EELS")
    assert calibration["status"] == "calibrated"
    assert calibration["x"]["unit_source"] == "legacy_EELS_nm_convention"
    assert calibration["x"]["origin_source"] == "first_pixel_center_zero"
    restored = spatial.from_metadata(dict(spatial_calibration=calibration), (2, 3))
    assert restored == calibration


@pytest.mark.parametrize("metadata", [dict(xscale=0), dict(yscale=np.nan),
    dict(x_nm=[0, 1]), dict(x_nm=[0, 0, 1]), dict(y_nm=[0, np.inf]),
    dict(xscale=1, x_origin=np.inf), dict(x_nm=[0, 1, 2], x_unit="um")])
def test_invalid_calibration_is_rejected(metadata):
    with pytest.raises(ValueError, match="空间标定"):
        spatial.from_metadata(metadata, (2, 3))


def test_sparse_export_positions_match_pixel_files_and_mat_npz(client, reference):
    import app
    calibration = spatial.from_metadata(dict(x_nm=[10, 11, 12], y_nm=[-3, -1]), (2, 3))
    coords = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    results = [None] * len(coords)
    for i in (1, 4):
        results[i] = copy.deepcopy(reference["r"])
        for k in ("pixel_x", "pixel_y"):
            results[i].pop(k, None)
    state = dict(coords=coords, results=results, shape=(2, 3), settings=defaults())
    job = dict(id="spatialexport", status="cancelled", phase="cancelled", message="cancelled",
               coords=coords, completed_pixels=0, _state=state, _cancel=Event(),
               spatial_calibration=calibration)
    app.JOBS[job["id"]] = job
    for i in (1, 4):
        app.checkpoint(job, i, results[i])
    app.finalize(job, state)
    folder = app.job_path(job)
    assert job["storage"]["unchanged_exports"] == 2
    with zipfile.ZipFile(folder / "result.zip") as archive:
        metadata = json.loads(archive.read("spatial_calibration.json"))
        assert [(p["file"], p["pixel_y"], p["pixel_x"], p["y"], p["x"])
                for p in metadata["pixels"]] == [
                    ("pixels/000001.json.gz", 2, 1, -1., 10.),
                    ("pixels/000004.json.gz", 1, 3, -3., 12.)]
        mat = loadmat(io.BytesIO(archive.read("maps.mat")))
        with np.load(io.BytesIO(archive.read("maps.npz")), allow_pickle=False) as npz:
            for payload in (mat, npz):
                np.testing.assert_array_equal(payload["spatial_positions_yx"], [[-1., 10.], [-3., 12.]])
                np.testing.assert_array_equal(payload["coords"], [[1, 0], [0, 2]])
                np.testing.assert_array_equal(payload["spatial_x"].ravel(), [10, 11, 12])
                assert payload["spatial_x_unit"].item() == "nm"
    saved = load_pixel(folder / "pixels/000004.json.gz")
    assert saved["spatial_position"] == spatial.position(calibration, 0, 2)
    np.testing.assert_array_equal(saved["raw_data"], reference["r"]["raw_data"])
    np.testing.assert_array_equal(saved["zlp_only"], reference["r"]["zlp_only"])
    np.testing.assert_array_equal(saved["vib_only"], reference["r"]["vib_only"])
    state.clear()
    assert all(not name.startswith("spatial_") for name in app.job_maps(job["id"]))
