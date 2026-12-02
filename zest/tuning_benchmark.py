"""Label-free spectral observations and candidate actions for benchmark export."""

import hashlib
from pathlib import Path
import numpy as np
from .fit_weights import fwhm_window
from .numeric import mov, EPS
from .storage import save_json


def observation(energy, spectrum, settings):
    e, y = np.asarray(energy), np.asarray(spectrum)
    valid = np.isfinite(e) & np.isfinite(y)
    e, y = e[valid], y[valid]
    policy = fwhm_window(e, y, settings)["zlp_region_policy"]
    ids = np.flatnonzero(abs(e) <= settings["adaptive_zlp_region_search_meV"])
    if not ids.size:
        ids = np.arange(len(e))
    i = ids[np.argmax(y[ids])]
    x = e - e[i]
    scale = max(np.max(abs(y)), np.finfo(float).tiny)
    z = y / scale
    positive = np.maximum(z, 0)
    area = max(np.trapezoid(positive, e), EPS)
    edges = abs(x) >= np.percentile(abs(x), 80)
    diff = (z - mov(z, 5, "median"))[edges]
    noise = 1.4826 * np.median(abs(diff - np.median(diff)))
    asym = np.nan
    if "half_height_crossings_meV" in policy:
        pair = np.asarray(policy["half_height_crossings_meV"]) - e[i]
        asym = pair.sum() / max(np.ptp(pair), EPS)
    features = dict(
        sample_count=len(e),
        energy_step_meV=np.median(np.diff(e)),
        energy_min_meV=e[0],
        energy_max_meV=e[-1],
        peak_energy_meV=e[i],
        peak_intensity=y[i],
        intensity_abs_scale=scale,
        negative_fraction=np.mean(y < 0),
        positive_area_per_peak_meV=area,
        centroid_meV=np.trapezoid(x * positive, e) / area,
        zlp_fwhm_meV=policy["fwhm_meV"],
        half_width_asymmetry=asym,
        tail_noise_per_peak=noise,
        peak_to_noise_proxy=1 / max(noise, EPS),
        roughness_per_peak=np.median(abs(np.diff(z))),
        peak_plateau_fraction=np.mean(y[ids] >= 0.999 * y[i]),
    )
    for sign, side in ((-1, "gain"), (1, "loss")):
        for low, high in ((0, 10), (10, 30), (30, 80), (80, 150), (150, 250)):
            mask = (sign * x >= low) & (sign * x <= high)
            features[f"{side}_area_fraction_{low}_{high}"] = (
                np.trapezoid(positive[mask], e[mask]) / area
                if sum(mask) > 1
                else np.nan
            )
    grid = np.arange(-250.0, 251.0, 2.0)
    sampled = np.interp(grid, x, z, left=np.nan, right=np.nan)
    return dict(
        schema="eels-observation-v1",
        names=list(features),
        values=list(features.values()),
        valid=np.isfinite(list(features.values())),
        spectrum_grid_meV=grid,
        spectrum_normalized=np.nan_to_num(sampled),
        spectrum_valid=np.isfinite(sampled),
        window_policy=policy,
        label_free=True,
    )


def export(folder, d, train, held, config, catalog, records, req):
    energy = d["energy"]
    spectra = np.stack([d["cube"][p] for p in train], axis=1)
    validation = d["cube"][tuple(np.asarray(held, dtype=int).reshape(-1, 2).T)].T
    names = [p["name"] for p in catalog]
    actions = np.array([[r["parameters"][n] for n in names] for r in records])
    lo, hi = np.array([[p[k] for p in catalog] for k in ("lower", "upper")])
    offset = (lo == 0) * hi * 1e-4
    scaled = np.log((actions + offset) / (lo + offset)) / np.log(
        (hi + offset) / (lo + offset)
    )
    if "stage2_attention_weight_strength" in names:
        i = names.index("stage2_attention_weight_strength")
        scaled[:, i] = (actions[:, i] - lo[i]) / (hi[i] - lo[i])
    np.savez_compressed(
        folder / "benchmark.npz",
        energy_meV=energy,
        training_spectra=spectra,
        validation_spectra=validation,
        known_T_K=req.known_T_K,
        actions=actions,
        action_names=np.asarray(names),
        action_bounds=np.stack((lo, hi)),
        actions_log_normalized=scaled,
        eligible=[r["eligible"] for r in records],
        reward=[-r["search_score"] for r in records],
        score_K=[np.nan if r["mae_K"] is None else r["mae_K"] for r in records],
    )
    save_json(
        folder / "observations.json",
        [observation(energy, spectra[:, j], config) for j in range(spectra.shape[1])],
    )
    scientific_files = (
        "stage1.py",
        "stage2.py",
        "fit_weights.py",
        "settings.py",
        "defaults.json",
        "tuning.py",
        "tuning_search.py",
        "tuning_catalog.json",
        "regularization.py",
        "backend.py",
    )
    root = Path(__file__).parent
    save_json(
        folder / "manifest.json",
        dict(
            schema="web-reference-tuning-benchmark-v1",
            acquisition_group=d["info"].get("source", d["id"]),
            dataset_id=d["id"],
            optimizer=req.algorithm,
            optimizer_seed=2206,
            sample_seed=req.seed,
            objective="mean absolute raw-valley temperature error in K",
            reward="negative search_score",
            code_sha256={
                n: hashlib.sha256((root / n).read_bytes()).hexdigest()
                for n in scientific_files
            },
        ),
    )
