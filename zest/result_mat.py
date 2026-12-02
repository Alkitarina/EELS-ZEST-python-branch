"""MATLAB single-spectrum and sampled/full datacube result interchange."""

import numpy as np
from scipy.io import loadmat, savemat
from .data import unwrap
from .numeric import col


MAP_KEYS = {
    "T_map_raw": "T_raw",
    "T_map_joint": "T_joint",
    "T_map_data_valid": "T_valid",
    "T_data_valid_mask": "T_valid_mask",
    "T_uncertainty_map": "T_uncertainty",
    "T_spatial_inferred_mask": "T_inferred_mask",
    "T_joint_shift_map": "T_joint_shift",
    "T_uncertainty_joint_map": "T_joint_uncertainty",
    "R2_map": "R2",
    "NRMSE_map": "NRMSE",
}


MAP_KEYS.update(
    dict(
        T_map_repaired="T_repaired",
        T_map_spatial_refined="T_spatial_refined",
        reliability_score_map="reliability",
        attention_score_map="attention",
        fit_status_map="fit_status",
        warning_map="warning",
        bad_pixel_mask="bad_pixel",
        interface_mask="spectral_interface",
        zlp_guard_start_map="guard_start",
        zlp_guard_fraction_map="guard_fraction",
        zlp_core_width_map="core_width",
        zlp_interface_score_map="interface",
        zlp_interface_mask="zlp_sharp_interface",
        zlp_spatial_loss_map="zlp_spatial_loss",
        cluster_label_map="cluster",
        cluster_membership_map="membership",
        template_deviation_map="template_deviation",
        **{
            k + "_map": k
            for k in (
                "neighbor_loss",
                "spectrum_neighbor_loss",
                "temperature_neighbor_z",
                "attention_peak_delta",
                "signal_peak_delta",
            )
        },
    )
)


def simplify(v):
    if isinstance(v, dict):
        return {k: simplify(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)):
        return [simplify(a) for a in v]
    if isinstance(v, np.ndarray) and (v.dtype == object or v.dtype.names):
        return [simplify(unwrap(a)) for a in v.ravel(order="F")]
    if isinstance(v, np.ndarray):
        v = np.squeeze(v)
        return v.item() if v.ndim == 0 else v
    return v


def read(path):
    keys = ["stage2_cuberes", "cuberes", "stage1_cuberes", "result"]
    try:
        doc = loadmat(path, simplify_cells=True, variable_names=keys)
    except (ValueError, NotImplementedError, TypeError):
        from matio import load_from_mat

        doc = unwrap(load_from_mat(path, raw_data=True))
    key = next((k for k in keys if k in doc), None)
    if key is None:
        raise ValueError("MAT 未包含 result、cuberes、stage1_cuberes 或 stage2_cuberes")
    content = simplify(doc[key])
    if key == "result":
        shape = (1, 1)
        entries = [content]
        indices = [0]
    else:
        shape = tuple(int(i) for i in col(content["cube_info"]["size"])[:2])
        entries = content["results"]
        if isinstance(entries, dict):
            entries = [entries]
        indices = (
            np.atleast_1d(
                content.get("sample_pixels", np.arange(1, len(entries) + 1))
            ).astype(int)
            - 1
        )
        if (
            len(indices) != len(entries)
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= np.prod(shape)
        ):
            raise ValueError("MAT 像素索引与数据立方尺寸不匹配")
    pairs = []
    for index, r in zip(indices, entries):
        if not isinstance(r, dict) or "raw_data_norm" not in r:
            continue
        p = tuple(map(int, np.unravel_index(index, shape, order="F")))
        pairs.append((p, r))
    if not pairs:
        raise ValueError("文件没有可用的拟合谱")
    sample = pairs[0][1]
    e = col(sample.get("ene_raw", sample["ene_corrected"]))
    cube = np.full((*shape, len(e)), np.nan)
    maps = {
        dest: np.asarray(content[src]).reshape(shape)
        for src, dest in MAP_KEYS.items()
        if src in content and np.size(content[src]) == np.prod(shape)
    }
    for p, r in pairs:
        axis = col(r.get("ene_raw", r["ene_corrected"]))
        raw = col(r.get("raw_data", np.asarray(r["raw_data_norm"]) * r["norm_val"]))
        cube[p] = np.interp(e, axis, raw, left=np.nan, right=np.nan)
    for name in ("T_raw", "R2", "NRMSE"):
        if name not in maps:
            m = np.full(shape, np.nan)
            for p, r in pairs:
                m[p] = (
                    r.get("stage2", {}).get("T_fit", np.nan)
                    if name == "T_raw"
                    else r.get("metrics", {}).get(name, np.nan)
                )
            maps[name] = m
    return cube, e, pairs, maps


def for_matlab(r):
    from .fit_diagnostics import complete
    from .analysis import mat_fields

    r = complete(r)
    st = dict(r.get("stage2", {}))
    st.setdefault("enabled", st.get("status") == "ok")
    for part in (st, st.get("basis", {})):
        for key in (
            "hard_idx",
            "soft_idx",
            "fit_mask",
            "hard_window_mask",
            "transition_mask",
        ):
            if key in part:
                part[key] = np.asarray(part[key], bool)
    first = dict(r["stage1"])
    layout = first.get("layout", {})
    if len(np.atleast_1d(layout.get("zlp", []))) and np.min(layout["zlp"]) == 0:
        first["layout"] = {
            k: np.atleast_1d(v).astype(int) + 1 for k, v in layout.items()
        }
    return mat_fields(dict(r, stage1=first, stage2=st))


def write(path, pixels, shape, settings, maps, check):
    from .analysis import mat_fields

    results = np.empty((1, len(pixels)), object)
    indices = []
    for i, (p, r) in enumerate(pixels):
        check()
        results[0, i] = (
            for_matlab(r)
            if r and "error" not in r
            else mat_fields(r)
            if r
            else np.empty(0)
        )
        indices.append(int(np.ravel_multi_index(p, shape[:2], order="F")) + 1)
    c = {
        "results": results,
        "sample_pixels": np.asarray(indices),
        "cube_info": {"size": np.asarray(shape)},
        "settings": mat_fields(settings),
        **{src: maps[k] for src, k in MAP_KEYS.items() if k in maps},
    }
    doc = {"cuberes": c}
    if len(indices) == 1:
        doc["result"] = results[0, 0]
    savemat(path, doc, do_compression=True, long_field_names=True, oned_as="column")
