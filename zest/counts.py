"""Count bookkeeping in the input intensity scale; never alters fit arrays."""

import numpy as np


RULE = "sum_finite_signed_channels_without_energy_step"
NOTE = ("Totals sum channel intensities before this fit's peak normalization. "
        "Negative values are retained; NaN/Inf channels are excluded and counted. "
        "No energy-step factor is applied. Input preprocessing/normalization may "
        "already have changed intensities; these are not calibrated electron counts. "
        "source_totint is preserved source metadata, not a recomputed spectrum sum.")
SUM_FIELDS = ("total_counts", "zlp_counts", "vibrational_counts", "fitted_counts",
              "input_full_counts", "imported_full_counts", "source_totint")
MAP_FIELDS = dict(total_counts="counts_total", zlp_counts="counts_zlp",
                  vibrational_counts="counts_vibrational", fitted_counts="counts_fitted",
                  input_full_counts="counts_input_full", imported_full_counts="counts_imported_full",
                  source_totint="counts_source_totint", channel_count="counts_channel_count",
                  finite_channel_count="counts_finite_channel_count",
                  nonfinite_channel_count="counts_nonfinite_channel_count")


def finite_sum(values):
    a = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(a)
    if not finite.any():
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(np.sum(a, where=finite, dtype=np.float64))
    return total if np.isfinite(total) else None


def _nullable_map(a):
    return [[float(v) if np.isfinite(v) else None for v in row] for row in a]


def dataset(cube, energy, source_info=None):
    """Persist full-spectrum sums independently of fit-window cropping."""
    a = np.asarray(cube, dtype=np.float64)
    finite = np.isfinite(a)
    valid = np.count_nonzero(finite, axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        totals = np.sum(a, axis=-1, where=finite, dtype=np.float64)
    totals[valid == 0] = np.nan
    source_info = source_info if isinstance(source_info, dict) else {}
    recorded = source_info.get("totint")
    source_totint, status = None, "missing"
    if recorded is not None:
        try:
            recorded = np.asarray(recorded, dtype=np.float64)
            if recorded.shape != a.shape[:2] and (
                1 in a.shape[:2] and recorded.size == np.prod(a.shape[:2])
            ):
                recorded = recorded.reshape(a.shape[:2])
            if recorded.shape == a.shape[:2]:
                source_totint, status = _nullable_map(recorded), "available"
            else:
                status = "shape_mismatch"
        except (TypeError, ValueError):
            status = "invalid"
    normalized = np.asarray(source_info.get("isnormalized", []))
    is_normalized = bool(normalized.item()) if normalized.size == 1 else None
    e = np.asarray(energy, dtype=float).reshape(-1)
    return dict(schema_version=1, sum_rule=RULE, channel_count=int(a.shape[-1]),
                energy_range_meV=[float(e[0]), float(e[-1])],
                full_counts=_nullable_map(totals), finite_channel_counts=valid.tolist(),
                source_totint=source_totint, source_totint_status=status,
                source_isnormalized=is_normalized)


def context(cube, energy, info):
    current = info.get("input_counts") or dataset(cube, energy)
    imported = info.get("import_counts")
    if imported is None and not info.get("parent_id"):
        imported = current
    return dict(input=current, imported=imported, preprocessing=info.get("history", []))


def _at(metadata, key, y, x):
    values = (metadata or {}).get(key)
    return values[y][x] if values is not None else None


def pixel(result, count_context=None, y=0, x=0):
    raw = np.asarray(result.get("raw_data", []), dtype=float).reshape(-1)
    finite = np.isfinite(raw)
    energy = np.asarray(result.get("ene_corrected", []), dtype=float).reshape(-1)
    e = energy[np.isfinite(energy)]
    ctx = count_context or {}
    current, imported = ctx.get("input"), ctx.get("imported")
    total = finite_sum(raw)
    info = dict(
        schema_version=1, sum_rule=RULE, scope="exported_fit_window",
        available=total is not None, channel_count=int(raw.size),
        finite_channel_count=int(finite.sum()), nonfinite_channel_count=int(raw.size - finite.sum()),
        energy_range_meV=[float(e.min()), float(e.max())] if e.size else None,
        zlp_counts=finite_sum(result.get("zlp_only", [])),
        vibrational_counts=finite_sum(result.get("vib_only", [])),
        fitted_counts=finite_sum(result.get("fitted_spectrum", [])),
        input_full_counts=_at(current, "full_counts", y, x),
        imported_full_counts=_at(imported, "full_counts", y, x),
        source_totint=_at(imported, "source_totint", y, x),
        input_channel_count=current["channel_count"] if current else None,
        input_finite_channel_count=_at(current, "finite_channel_counts", y, x),
        imported_channel_count=imported["channel_count"] if imported else None,
        imported_finite_channel_count=_at(imported, "finite_channel_counts", y, x),
        normalization_factor=result.get("norm_val"),
        normalization_definition="max_abs_fit_window_intensity_or_one_not_total_counts",
    )
    return dict(total_counts=total, count_info=info)


def attach(result, count_context=None, y=0, x=0):
    result.update(pixel(result, count_context, y, x))


def export(entries, shape, count_context=None):
    """Only aggregate exported completed slots, keeping unavailable values null."""
    ctx = count_context or {}
    rows = []
    arrays = {name: np.full(shape[:2], np.nan) for name in MAP_FIELDS.values()}
    arrays["counts_available"] = np.zeros(shape[:2], dtype=bool)
    arrays["counts_schema_version"] = np.int64(1)
    for i, (y, x), result in entries:
        attach(result, ctx, y, x)
        row = dict(file=f"pixels/{i:06d}.json.gz", result_index=i, pixel_y=y + 1, pixel_x=x + 1,
                   total_counts=result["total_counts"], count_info=result["count_info"])
        rows.append(row)
        values = {**result["count_info"], "total_counts": result["total_counts"]}
        for field, name in MAP_FIELDS.items():
            value = values[field]
            if value is not None:
                arrays[name][y, x] = value
        arrays["counts_available"][y, x] = result["count_info"]["available"]
    sums, available = {}, {}
    for field in SUM_FIELDS:
        values = [row["total_counts"] if field == "total_counts" else row["count_info"][field]
                  for row in rows]
        good = [v for v in values if v is not None and np.isfinite(v)]
        sums[field], available[field] = finite_sum(good), len(good)
    summary = dict(schema_version=1, scope="exported_completed_pixels", sum_rule=RULE,
                   intensity_scale="input_intensity_before_fit_peak_normalization", note=NOTE,
                   exported_pixel_count=len(rows), total_counts=sums["total_counts"],
                   sums=sums, available_pixel_counts=available)
    def metadata_only(value):
        return {k: v for k, v in (value or {}).items()
                if k not in ("full_counts", "finite_channel_counts", "source_totint")}
    document = dict(**summary, shape=list(shape[:2]),
                    input_spectrum=metadata_only(ctx.get("input")),
                    imported_spectrum=metadata_only(ctx.get("imported")),
                    preprocessing=ctx.get("preprocessing", []), pixels=rows)
    return document, arrays, summary
