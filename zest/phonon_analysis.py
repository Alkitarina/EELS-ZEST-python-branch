"""Signed sparse-source intensity cubes and their spatial decompositions."""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import nnls
from .numeric import EPS
from .signal_analysis import sparse


def analyze(shape, pixels, options, check, progress):
    low, high = options.get("grid", [-250, 250])
    step = float(options.get("step", 1))
    if (
        not np.isfinite([low, high, step]).all()
        or step <= 0
        or high <= low
        or (high - low) / step > 10000
    ):
        raise ValueError("稀疏强度网格无效")
    axis = np.arange(low, high + step * 1e-9, step)
    cube = np.full((*shape, len(axis)), np.nan)
    for i, (p, r) in enumerate(pixels):
        check()
        if r and "error" not in r:
            try:
                _, em, ps, pa, _ = sparse(r, options.get("stage", "current"))
            except ValueError:
                continue
            cube[p] = np.interp(
                axis, np.r_[-em[::-1], em], np.r_[pa[::-1], ps], left=0, right=0
            )
        progress(i + 1, len(pixels), "构建稀疏源强度立方")
    valid = np.isfinite(cube).all(axis=2)
    if not valid.any():
        raise ValueError("没有可用的稀疏声子强度")
    low, high = sorted(options.get("window", [40, 120]))
    win = (axis >= low) & (axis <= high)
    if not win.any():
        win[:] = True
    with np.errstate(invalid="ignore"):
        # Upstream averages rows within each column before averaging columns.
        from warnings import catch_warnings, simplefilter

        with catch_warnings():
            simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(np.nanmean(cube, axis=0), axis=0)
    out = dict(
        axis_meV=axis,
        pm_cube=cube,
        valid_mask=valid,
        mean_PM=mean,
        window_meV=axis[win],
        window_cube=cube[:, :, win],
        integral=np.nansum(cube[:, :, win], axis=2),
    )
    x = cube[valid]
    kind = options.get("decomposition", "none")
    k = int(options.get("k", 3))
    if kind != "none" and not 1 <= k <= min(x.shape[0], 16):
        raise ValueError("分量数不能超过有效像素数，最大为 16")
    if kind == "cluster":
        best = np.inf
        for seed in range(3):
            check()
            centers, labels = kmeans2(x, k, iter=200, minit="++", seed=seed)
            cost = np.sum((x - centers[labels]) ** 2)
            if cost < best:
                best = cost
                out["labels_map"] = np.full(shape, np.nan)
                out["labels_map"][valid] = labels + 1
                out["cluster_spectra"] = centers
    elif kind == "nmf":
        x = np.maximum(x, 0)
        best = np.inf
        for seed in range(2):
            rng = np.random.default_rng(seed)
            h = rng.uniform(0.1, 1, (k, x.shape[1]))
            previous = np.inf
            # Alternating nonnegative least-squares, two reproducible starts.
            for _ in range(100):
                check()
                w = np.stack([nnls(h.T, row)[0] for row in x])
                h = np.stack([nnls(w, column)[0] for column in x.T], axis=1)
                error = np.linalg.norm(x - w @ h)
                if abs(previous - error) <= 1e-5 * max(
                    previous if np.isfinite(previous) else 0, EPS
                ):
                    break
                previous = error
            if error < best:
                best = error
                out["H"] = h
                out["W"] = w
                out["nmf_maps"] = np.full((*shape, k), np.nan)
                out["nmf_maps"][valid] = w
    elif kind != "none":
        raise ValueError("未知源强度分解")
    return out
