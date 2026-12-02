import copy
import gzip
import io
import json
import zipfile
from threading import Event

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from zest import counts, data
from zest.settings import defaults


def test_total_is_signed_channel_sum_not_peak_absolute_sum_or_energy_integral():
    result = dict(raw_data=np.array([-2., 3., 7.]), ene_corrected=np.array([0., .1, .7]),
                  zlp_only=[0., 1., 2.], vib_only=[-1., 1., 3.],
                  fitted_spectrum=[-1., 2., 5.], norm_val=7.)
    saved = copy.deepcopy(result)
    out = counts.pixel(result)
    assert out["total_counts"] == 8.
    assert out["count_info"]["zlp_counts"] == 3.
    assert out["count_info"]["vibrational_counts"] == 3.
    assert out["count_info"]["fitted_counts"] == 6.
    assert out["count_info"]["normalization_factor"] == 7.
    assert out["count_info"]["channel_count"] == 3
    for key in saved:
        np.testing.assert_array_equal(result[key], saved[key])


@pytest.mark.parametrize("values,total,finite", [
    ([-2., 5., np.nan, np.inf, -np.inf], 3., 2),
    ([np.nan, np.inf], None, 0), ([0., 0.], 0., 2), ([], None, 0)])
def test_missing_channels_are_reported_and_no_data_is_not_zero(values, total, finite):
    result = counts.pixel(dict(raw_data=values))
    assert result["total_counts"] == total
    assert result["count_info"]["available"] == (total is not None)
    assert result["count_info"]["finite_channel_count"] == finite
    assert result["count_info"]["nonfinite_channel_count"] == len(values) - finite
    assert result["count_info"]["source_totint"] is None


@pytest.mark.parametrize("suffix", [".npz", ".mat"])
def test_import_keeps_recorded_totint_separate_from_recomputed_counts(tmp_path, suffix):
    cube = np.arange(80., dtype=float).reshape(2, 2, 20)
    totint = np.full((2, 2), 123456.)
    path = tmp_path / ("source" + suffix)
    if suffix == ".mat":
        savemat(path, dict(eels=dict(data=cube, ene=np.arange(20.),
                                    info=dict(totint=totint, isnormalized=False))))
    else:
        np.savez(path, data=cube, ene=np.arange(20.), totint=totint, isnormalized=False)
    _, _, info = data.load(path)
    imported = info["import_counts"]
    np.testing.assert_array_equal(imported["source_totint"], totint)
    np.testing.assert_array_equal(imported["full_counts"], cube.sum(axis=-1))
    assert imported["source_isnormalized"] is False


def test_full_counts_keep_unknown_pixels_and_reject_misplaced_totint():
    cube = np.array([[[1., -2., np.nan], [np.nan, np.inf, -np.inf]]])
    snapshot = counts.dataset(cube, [0, 1, 2], dict(totint=np.ones((2, 2))))
    assert snapshot["full_counts"] == [[-1., None]]
    assert snapshot["finite_channel_counts"] == [[2, 0]]
    assert snapshot["source_totint"] is None
    assert snapshot["source_totint_status"] == "shape_mismatch"


def test_cancelled_sparse_export_aggregates_only_completed_pixel_slots(client, reference):
    import app
    cube = np.arange(120., dtype=float).reshape(2, 3, 20)
    imported = counts.dataset(cube, np.arange(20.), dict(totint=np.full((2, 3), 9999.)))
    ctx = counts.context(cube * 2., np.arange(20.), dict(import_counts=imported, history=[dict(svd_rank=1)]))
    coords = [(y, x) for x in range(3) for y in range(2)]
    results = [None] * 6
    for i, raw in ((1, [-2., 5., 7.]), (4, [10., 0., 20.])):
        r = results[i] = copy.deepcopy(reference["r"])
        r.update(raw_data=np.array(raw), zlp_only=np.array([1., 2., 3.]),
                 vib_only=np.array([0., 1., 2.]), fitted_spectrum=np.array([1., 3., 5.]),
                 ene_corrected=np.array([0., 1., 2.]))
    state = dict(coords=coords, results=results, shape=(2, 3), settings=defaults())
    job = dict(id="countssparse", status="cancelled", phase="cancelled", message="cancelled",
               coords=coords, completed_pixels=0, _state=state, _cancel=Event(), _counts_context=ctx)
    app.JOBS[job["id"]] = job
    for i in (1, 4):
        app.checkpoint(job, i, results[i])
    app.finalize(job, state)
    assert job["storage"]["unchanged_exports"] == 2
    with zipfile.ZipFile(app.job_path(job) / "result.zip") as z:
        doc = json.loads(z.read("counts.json"))
        assert doc["total_counts"] == 40.
        assert doc["exported_pixel_count"] == doc["available_pixel_counts"]["total_counts"] == 2
        assert doc["sums"]["source_totint"] == 19998.
        assert [r["result_index"] for r in doc["pixels"]] == [1, 4]
        p = json.loads(gzip.decompress(z.read("pixels/000001.json.gz")))
        assert p["total_counts"] == 10.
        assert p["count_info"]["input_full_counts"] == cube[1, 0].sum() * 2
        assert p["count_info"]["imported_full_counts"] == cube[1, 0].sum()
        assert p["count_info"]["source_totint"] == 9999.
        assert json.loads(z.read("summary.json"))["job"]["counts_summary"]["total_counts"] == 40.
        mat = loadmat(io.BytesIO(z.read("maps.mat")))
        with np.load(io.BytesIO(z.read("maps.npz")), allow_pickle=False) as npz:
            for payload in (mat, npz):
                assert payload["counts_total"][1, 0] == 10.
                assert payload["counts_total"][0, 2] == 30.
                assert np.isnan(payload["counts_total"][0, 0])
                assert np.count_nonzero(payload["counts_available"]) == 2
    state.clear()
    assert all(not k.startswith("counts_") for k in app.job_maps(job["id"]))
