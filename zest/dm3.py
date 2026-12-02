"""Read calibrated spectrum images with RosettaSciIO's DigitalMicrograph reader."""

import numpy as np
from rsciio.digitalmicrograph import file_reader


def read(path):
    candidates = []
    for signal in file_reader(str(path)):
        axes = sorted(signal["axes"], key=lambda axis: axis["index_in_array"])
        spectral = [
            a
            for a in axes
            if str(a.get("units", "")).strip().lower() in ("ev", "mev", "kev")
        ]
        if len(spectral) != 1 or not 1 <= len(axes) <= 3:
            continue
        a = spectral[0]
        scale = {"ev": 1000, "mev": 1, "kev": 1e6}[a["units"].strip().lower()]
        cube = np.moveaxis(np.asarray(signal["data"]), a["index_in_array"], -1)
        if cube.ndim == 2:
            cube = cube[None, :, :]
        info = {}
        spatial_axes = [axis for axis in axes if axis is not a]
        for label, axis in zip(("y", "x")[-len(spatial_axes) :], spatial_axes):
            info[label + "scale"] = axis["scale"]
            info[label + "_origin"] = axis["offset"]
            info[label + "_unit"] = axis.get("units") or "unknown"
        candidates.append(
            dict(
                data=cube,
                ene=scale * (a["offset"] + a["scale"] * np.arange(cube.shape[-1])),
                info=info,
            )
        )
    if not candidates:
        raise ValueError("DM3 未找到带 eV、meV 或 keV 标定的谱轴")
    return max(candidates, key=lambda item: item["data"].size)
