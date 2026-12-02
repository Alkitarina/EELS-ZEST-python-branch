"""Spatial metadata only; no resampling or changes to spectra / fitting."""

import numpy as np


def _scalar(value, name):
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"空间标定 {name} 必须是单个有限数值")
    number = float(array.ravel()[0])
    if not np.isfinite(number):
        raise ValueError(f"空间标定 {name} 必须是单个有限数值")
    return number


def _text(value):
    array = np.asarray(value)
    return str(array.ravel()[0]).strip() if array.size else ""


def from_metadata(metadata, shape, *, legacy_eels=False):
    """Read explicit axes or scales, retaining the provenance of defaults.

    Legacy MATLAB EELS objects use xscale/yscale in nm, as in this project's
    EELS-to-H5 exports. Generic MAT/NPZ inputs must supply their units; a bare
    scale is retained but is never silently labelled nm.
    """
    info = metadata.get("info", {})
    info = info if isinstance(info, dict) else {}
    fields = {**metadata, **info}
    saved = fields.get("spatial_calibration")
    if isinstance(saved, dict) and saved.get("schema_version") == 1:
        # Revalidate axes when loading a previously registered dataset.
        fields = dict(fields)
        for name in ("x", "y"):
            axis = saved[name]
            fields[f"{name}_axis"] = axis["values"]
            fields[f"{name}_unit"] = axis["unit"]

    axes = {}
    for name, size in (("x", int(shape[1])), ("y", int(shape[0]))):
        unit = next((_text(fields[k]) for k in
                     (f"{name}_unit", f"{name}unit", "spatial_unit")
                     if k in fields and _text(fields[k])), "")
        unit_source = "metadata" if unit else "missing"
        axis_key = next((k for k in (f"{name}_nm", f"{name}_axis") if k in fields), None)
        scale_key = f"{name}scale"
        if axis_key:
            values = np.asarray(fields[axis_key], dtype=float).reshape(-1)
            if len(values) != size or not np.isfinite(values).all():
                raise ValueError(f"空间标定 {axis_key} 必须包含 {size} 个有限坐标")
            steps = np.diff(values)
            if len(steps) and not (np.all(steps > 0) or np.all(steps < 0)):
                raise ValueError(f"空间标定 {axis_key} 必须严格单调")
            if axis_key.endswith("_nm"):
                if unit and unit != "nm":
                    raise ValueError(f"空间标定 {axis_key} 与单位 {unit} 冲突")
                unit, unit_source = "nm", axis_key
            scale = float(steps[0]) if len(steps) and np.allclose(
                steps, steps[0], rtol=1e-10, atol=0) else None
            origin_source = "axis_values"
            source = axis_key
        elif scale_key in fields:
            scale = _scalar(fields[scale_key], scale_key)
            if scale == 0:
                raise ValueError(f"空间标定 {scale_key} 不能为零")
            origin_key = f"{name}_origin"
            origin = _scalar(fields[origin_key], origin_key) if origin_key in fields else 0.0
            values = origin + np.arange(size) * scale
            origin_source = "metadata" if origin_key in fields else "first_pixel_center_zero"
            source = f"info.{scale_key}" if scale_key in info else scale_key
            if not unit and legacy_eels:
                unit, unit_source = "nm", "legacy_EELS_nm_convention"
        else:
            values = np.arange(size, dtype=float)
            scale, unit = 1.0, "pixel"
            source, unit_source, origin_source = "pixel_index", "pixel_index", "pixel_index"
        unit = unit or "unknown"
        if unit.lower() in ("px", "pixels"):
            unit = "pixel"
        axes[name] = dict(values=values.tolist(), unit=unit, scale=scale,
                          origin=float(values[0]), calibrated=unit not in ("pixel", "unknown"),
                          source=source, unit_source=unit_source, origin_source=origin_source)
        if isinstance(saved, dict) and saved.get("schema_version") == 1:
            # Preserve original source/default declarations after validation.
            for key in ("source", "unit_source", "origin_source"):
                axes[name][key] = saved[name][key]
            if size == 1:
                axes[name]["scale"] = saved[name].get("scale")
    count = sum(axis["calibrated"] for axis in axes.values())
    return dict(schema_version=1, shape=[int(shape[0]), int(shape[1])],
                axis_order="YX", pixel_index_base=0, coordinate_reference="pixel_center",
                status="calibrated" if count == 2 else "partial" if count else "unavailable",
                **axes)


def position(calibration, y, x):
    return dict(x=calibration["x"]["values"][x], y=calibration["y"]["values"][y],
                x_unit=calibration["x"]["unit"], y_unit=calibration["y"]["unit"],
                status=calibration["status"], coordinate_reference="pixel_center")


def export_metadata(calibration, entries):
    """Match completed slots (including holes) to original image coordinates."""
    return dict(**calibration, pixels=[
        dict(file=f"pixels/{i:06d}.json.gz", result_index=i,
             pixel_y=y + 1, pixel_x=x + 1, array_y=y, array_x=x,
             **position(calibration, y, x)) for i, (y, x), _ in entries
    ])


def export_arrays(calibration, entries):
    payload = dict(
        coords=np.asarray([p for _, p, _ in entries], dtype=np.int64),
        pixel_indices=np.asarray([i for i, _, _ in entries], dtype=np.int64),
        spatial_schema_version=np.int64(1),
        spatial_axis_order="YX", spatial_coordinate_reference="pixel_center",
        spatial_pixel_index_base=np.int64(0), spatial_status=calibration["status"],
        spatial_positions_yx=np.asarray([
            [calibration["y"]["values"][y], calibration["x"]["values"][x]]
            for _, (y, x), _ in entries
        ]),
    )
    for name in ("x", "y"):
        axis = calibration[name]
        payload.update({
            f"spatial_{name}": np.asarray(axis["values"], dtype=float),
            f"spatial_{name}_unit": axis["unit"],
            f"spatial_{name}scale": axis["scale"] if axis["scale"] is not None else np.nan,
            f"spatial_{name}_origin": axis["origin"],
        })
    return payload
