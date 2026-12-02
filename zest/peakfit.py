"""Bounded multi-start Gaussian, Lorentzian and pseudo-Voigt fitting."""

from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from scipy.optimize import least_squares
from .numeric import EPS


def configuration(options):
    centers = np.asarray(options.get("centers", [20, 50, 75, 100]), float).ravel()
    if not 1 <= centers.size <= 20 or not np.isfinite(centers).all():
        raise ValueError("请输入 1–20 个有限峰心")
    method = options.get("method", "Gaussian")
    if method not in ("Gaussian", "Lorentzian", "Pseudo-Voigt"):
        raise ValueError("未知峰型")
    n = len(centers)

    def array(key, default):
        value = np.broadcast_to(
            np.asarray(options.get(key, default), float), (n,)
        ).copy()
        if not np.isfinite(value).all():
            raise ValueError(f"{key} 必须是有限数")
        return value

    lower = [np.zeros(n), array("center_lower", centers - 10), array("width_lower", 2)]
    upper = [np.ones(n), array("center_upper", centers + 10), array("width_upper", 50)]
    if method == "Pseudo-Voigt":
        lower.append(array("eta_lower", 0))
        upper.append(array("eta_upper", 1))
    lo, hi = np.column_stack(lower), np.column_stack(upper)
    if (
        np.any(lo > hi)
        or min(lo[:, 2]) <= 0
        or np.any((centers < lo[:, 1]) | (centers > hi[:, 1]))
    ):
        raise ValueError("峰心或 FWHM 边界无效")
    if method == "Pseudo-Voigt" and (min(lo[:, 3]) < 0 or max(hi[:, 3]) > 1):
        raise ValueError("Pseudo-Voigt eta 必须在 [0,1]")
    starts = int(options.get("starts", 6))
    if not 1 <= starts <= 64:
        raise ValueError("多起点次数须在 1–64 之间")
    return dict(
        method=method,
        centers=centers,
        lo=lo,
        hi=hi,
        eta=array("eta_init", 0.5),
        starts=starts,
        robust=options.get("robust", True),
        seed=int(options.get("seed", 23)),
    )


def components(x, p, method):
    u = ((x[:, None] - p[:, 1]) / p[:, 2]) ** 2
    gaussian = np.exp(-4 * np.log(2) * u)
    lorentz = 1 / (1 + 4 * u)
    shape = gaussian if method == "Gaussian" else lorentz
    if method == "Pseudo-Voigt":
        shape = (1 - p[:, 3]) * gaussian + p[:, 3] * lorentz
    return p[:, 0] * shape


def fit(energy, spectrum, window, cfg, check, prior=None):
    mask = (energy >= window[0]) & (energy <= window[1]) & np.isfinite(spectrum)
    n = len(cfg["centers"])
    if sum(mask) < max(8, 3 * n):
        return None
    x, y = energy[mask], spectrum[mask]
    scale = max(abs(y))
    if scale <= 0:
        return None
    y = y / scale
    lo, hi = cfg["lo"].copy(), cfg["hi"].copy()
    hi[:, 0] = 3 * max(y.max(), EPS)
    p = (lo + hi) / 2
    p[:, 1] = cfg["centers"] if prior is None else np.clip(prior, lo[:, 1], hi[:, 1])
    p[:, 0] = np.maximum(y[np.argmin(abs(x[:, None] - p[:, 1]), axis=0)], y.max() / n)
    if p.shape[1] == 4:
        p[:, 3] = cfg["eta"]
    method = cfg["method"]
    free = hi > lo

    def solve(guess, weights):
        par = np.clip(guess, lo, hi)

        def residual(v):
            check()
            par[free] = v
            return (components(x, par, method).sum(axis=1) - y) * weights

        solution = least_squares(
            residual,
            par[free],
            bounds=(lo[free], hi[free]),
            max_nfev=700,
            ftol=1e-8,
            xtol=1e-8,
        )
        par[free] = solution.x
        return par, 2 * solution.cost

    rng = np.random.default_rng(cfg["seed"])
    best, cost = solve(p, 1.0)
    for _ in range(1, cfg["starts"]):
        guess = rng.uniform(lo, hi)
        guess[:, 0] = p[:, 0] * rng.uniform(0.55, 1.45, n)
        new, value = solve(guess, 1.0)
        if value < cost:
            best, cost = new, value
    if cfg["robust"]:
        resid = y - components(x, best, method).sum(axis=1)
        centered = resid - np.median(resid)
        sigma = 1.4826 * np.median(abs(centered))
        if sigma > EPS:
            u = centered / (4.685 * sigma)
            new, value = solve(best, np.maximum(0, 1 - u * u))
            if value <= 1.2 * cost:
                best, cost = new, value
    best[:, 0] *= scale
    curves = components(energy, best, method)
    eta = (
        best[:, 3]
        if method == "Pseudo-Voigt"
        else np.full(n, method == "Lorentzian", float)
    )
    area = (
        best[:, 0]
        * best[:, 2]
        * ((1 - eta) * np.sqrt(np.pi / (4 * np.log(2))) + eta * np.pi / 2)
    )
    rms = np.mean((spectrum[mask] - curves[mask].sum(axis=1)) ** 2) ** 0.5
    return dict(
        amplitude=best[:, 0],
        position_meV=best[:, 1],
        fwhm_meV=best[:, 2],
        area=area,
        eta=eta if method == "Pseudo-Voigt" else np.full(n, np.nan),
        NRMSE=rms / max(np.ptp(spectrum[mask]), EPS),
        components=curves.T,
        fit_spectrum=curves.sum(axis=1),
    )


def batch(cube, e, roi, window, options, folder, workers, check, progress):
    cfg = configuration(options)
    mode = options.get("mode", "roi")
    y0, x0, y1, x1 = roi
    if mode == "cube":
        shape = cube.shape[:2]

        def spectrum(p):
            return cube[p]
    elif mode == "line":
        shape = (1, cube.shape[1])

        def spectrum(p):
            return np.nanmean(cube[y0 : y1 + 1, p[1], :], axis=0)
    elif mode == "roi":
        shape = (1, 1)

        def spectrum(p):
            return np.nanmean(
                np.nanmean(cube[y0 : y1 + 1, x0 : x1 + 1, :], axis=0), axis=0
            )
    else:
        raise ValueError("未知多峰计算范围")
    points = list(np.ndindex(shape))
    fields = ("amplitude", "area", "position_meV", "fwhm_meV", "eta")
    arrays = {k: np.full((*shape, len(cfg["centers"])), np.nan) for k in fields}
    arrays.update(success=np.zeros(shape, bool), NRMSE=np.full(shape, np.nan))

    def task(p):
        check()
        return p, fit(e, spectrum(p), window, cfg, check)

    def line_tasks():
        prior = None
        for p in points:
            check()
            out = fit(e, spectrum(p), window, cfg, check, prior)
            if out is not None:
                prior = out["position_meV"]
            yield p, out

    with (
        ThreadPoolExecutor(max_workers=min(workers, len(points))) as pool,
        (folder / "peaks.csv").open("w", newline="", encoding="utf-8") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(["y", "x", "peak", *fields, "NRMSE", "success"])

        # Bound pending work; the Windows Python 3.12 executor has no buffersize.
        def parallel_tasks():
            for start in range(0, len(points), 2 * workers):
                yield from pool.map(task, points[start : start + 2 * workers])

        for i, (p, out) in enumerate(
            line_tasks() if mode == "line" else parallel_tasks()
        ):
            if out is not None:
                arrays["success"][p] = True
                arrays["NRMSE"][p] = out["NRMSE"]
                for k in fields:
                    arrays[k][p] = out[k]
                if mode == "roi":
                    arrays.update(
                        energy=e,
                        spectrum=spectrum(p),
                        components=out["components"],
                        fit_spectrum=out["fit_spectrum"],
                    )
            for j in range(len(cfg["centers"])):
                writer.writerow(
                    [
                        p[0] + 1,
                        p[1] + 1,
                        j + 1,
                        *[arrays[k][p][j] for k in fields],
                        arrays["NRMSE"][p],
                        bool(arrays["success"][p]),
                    ]
                )
            progress(i + 1, len(points), "多峰拟合")
    return arrays
