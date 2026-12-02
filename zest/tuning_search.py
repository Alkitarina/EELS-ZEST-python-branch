"""Budgeted searches in the v2.2 normalized parameter space."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr, expit


HYBRID_PRIORITY = (
    "stage2_attention_start_scale",
    "stage2_attention_fit_threshold",
    "stage2_attention_threshold",
    "stage2_attention_peak_sigma_meV",
    "stage2_hard_be_pair_threshold",
    "stage2_attention_span_scale",
    "stage1_zlp_gain_asym_width_ratio",
    "stage1_zlp_gain_asym_shape_ratio",
    "stage1_zlp_core_data_weight",
    "zlp_fwhm_guard_factor",
    "zlp_wide_component_l2",
    "lambda_pm_smooth",
    "lambda_pm_l2",
    "stage1_be_soft_scale",
    "stage2_pm_smooth_weight",
    "stage2_gain_weight_ratio",
    "stage2_lowfreq_weight_ratio",
    "stage2_highfreq_weight_ratio",
    "stage2_zlp_refine_tail_asym_l2",
    "stage2_zlp_refine_tilt_l2",
    "stage2_zlp_refine_width_l2",
)
PSO_PRIORITY = (
    "stage2_zlp_refine_tail_asym_l2",
    "stage2_zlp_refine_tilt_l2",
    "stage2_zlp_refine_width_l2",
    "stage2_zlp_refine_shift_l2",
    "stage2_gain_weight_ratio",
    "stage2_lowfreq_weight_ratio",
    "stage2_highfreq_weight_ratio",
    "stage2_attention_weight_strength",
    "stage1_shoulder_weight_ratio",
    "stage1_dynamic_weight_scale",
    "stage1_vibration_weight_ratio",
    "stage2_dynamic_weight_scale",
)


def priority_order(catalog, indices, order):
    return np.asarray(
        sorted(
            indices,
            key=lambda i: (
                order.index(catalog[i]["name"])
                if catalog[i]["name"] in order
                else len(order)
            ),
        ),
        int,
    )


def surrogate_candidate(xs, scores, center, rng, lo, hi):
    # A cubic radial-basis surrogate balances predicted merit with distance to
    # previously sampled locations within the conditional group's bounds.
    from scipy.interpolate import RBFInterpolator

    x, ids = np.unique(xs, axis=0, return_index=True)
    candidates = rng.uniform(lo, hi, (max(200, 50 * len(center)), len(center)))
    dist = cdist(candidates, x).min(axis=1)
    if len(x) < len(center) + 1:
        return candidates[np.argmax(dist)]
    try:
        pred = RBFInterpolator(
            x, np.asarray(scores)[ids], kernel="cubic", smoothing=1e-8
        )(candidates)
    except np.linalg.LinAlgError:
        return candidates[np.argmax(dist)]
    merit = (pred - pred.min()) / max(np.ptp(pred), 1e-12)
    exploration = 1 - dist / max(dist.max(), 1e-12)
    weight = (0.3, 0.5, 0.8, 0.95)[len(xs) % 4]
    return candidates[np.argmin(weight * merit + (1 - weight) * exploration)]


def schedule(method, groups, budget):
    indices = np.arange(len(groups))
    blocks = [
        (group, indices[np.array(groups) == group]) for group in dict.fromkeys(groups)
    ]
    n = len(blocks)
    if budget == 1:
        return []
    if method in ("pso", "gp"):
        return [(method, "Joint", indices, budget - 1)]
    if budget < 2 * n + 3:
        raise ValueError(f"{n} 个参数组至少需要 {2 * n + 3} 次评估（含基线）")
    if method == "hybrid":
        local = max(1, int((budget - 1) * 0.15))
        joint = max(1, int((budget - 1) * 0.25))
        grouped = max(2 * n, budget - 1 - local - joint)
        if grouped + local + joint > budget - 1:
            local, joint = 1, budget - 2 - grouped
        weight = np.array(
            [2 if group == "Attention and BE selection" else 1 for group, _ in blocks]
        )
        shares = (grouped - 2 * n) * weight / weight.sum()
        counts = 2 + np.floor(shares).astype(int)
        counts[np.argsort(-(shares % 1), kind="stable")[: grouped - counts.sum()]] += 1
        return [("surrogate", g, ix, k) for (g, ix), k in zip(blocks, counts)] + [
            ("pso", "Joint", indices, joint),
            ("local", "Local refinement", indices, local),
        ]
    joint = max(2, min(max(3, int(0.3 * (budget - 1) + 0.5)), budget - 1 - 2 * n))
    if budget - joint >= 8 * n:
        blocks = blocks * 2
    remaining = budget - 1 - joint
    stages = []
    for j, (group, ix) in enumerate(blocks):
        k = remaining // (len(blocks) - j)
        stages.append((method, group, ix, k))
        remaining -= k
    return stages + [(method, "Joint", indices, joint)]


def gp_candidate(xs, scores, center, rng, radius):
    d = len(center)
    if len(xs) <= 2 * d:
        probe = center.copy()
        probe[(len(xs) - 1) // 2] += radius * (1 if len(xs) % 2 else -1)
        probe = np.clip(probe, 0, 1)
        if not np.any(np.all(np.isclose(xs, probe, rtol=0, atol=1e-12), axis=1)):
            return probe
    q = np.clip(center + rng.uniform(-radius, radius, (400, d)), 0, 1)
    q = np.vstack((q, rng.random((80, d))))
    keep = np.unique(
        np.r_[
            np.linspace(0, len(xs) - 1, min(160, len(xs))).astype(int),
            np.argmin(scores),
        ]
    )
    x, y = np.asarray(xs)[keep], np.asarray(scores)[keep]
    dist = cdist(x, q, "sqeuclidean")
    q = q[dist.min(axis=0) > 1e-14]
    kernel = np.exp(-cdist(x, x, "sqeuclidean") / (2 * 0.25**2))
    chol = cho_factor(kernel + 1e-5 * np.eye(len(x)), lower=True)
    cross = np.exp(-cdist(x, q, "sqeuclidean") / (2 * 0.25**2))
    scale = max(np.std(y), 0.1)
    pred = cross.T @ cho_solve(chol, (y - y.mean()) / scale)
    sigma = np.sqrt(
        np.maximum(
            1 - (solve_triangular(chol[0], cross, lower=True) ** 2).sum(axis=0), 1e-12
        )
    )
    gain = (y.min() - y.mean()) / scale - pred - 0.01
    u = gain / sigma
    ei = gain * ndtr(u) + sigma * np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)
    return q[np.argmax(ei)]


def search(catalog, initial, method, budget, radius, temperature, swarm_size, evaluate):
    """evaluate returns (solver score, eligible). Only eligible trials set the exported incumbent."""
    rng = np.random.default_rng(2206)
    low = np.array([p["lower"] for p in catalog])
    high = np.array([p["upper"] for p in catalog])
    offset = (low == 0) * high * 1e-4
    loglow, span = np.log(low + offset), np.log(high + offset) - np.log(low + offset)
    linear = np.array(
        [p["name"] == "stage2_attention_weight_strength" for p in catalog]
    )
    integer = np.array(
        [p["name"] == "stage1_zlp_gain_asym_prior_start_index" for p in catalog]
    )

    def encode(x):
        return np.where(
            linear, (x - low) / (high - low), (np.log(x + offset) - loglow) / span
        )

    def decode(z):
        x = np.where(linear, low + z * (high - low), np.exp(loglow + span * z) - offset)
        x = np.where(z <= 0, low, np.where(z >= 1, high, x))
        x[integer] = np.floor(x[integer] + 0.5)
        return x

    stages = schedule(method, [p["group"] for p in catalog], budget)
    best = initial.copy()
    best_score, ok = evaluate(best, "Baseline")
    if not ok:
        raise ValueError("基线参考谱拟合失败，无法建立逐点残差门槛")
    seen = {tuple(best): best_score}
    for algorithm, group, ix, allowance in stages:
        anchor = best.copy()
        if method == "hybrid":
            ordered = priority_order(catalog, ix, HYBRID_PRIORITY)
            continuous = ordered[~integer[ordered]]
            if algorithm == "surrogate":
                if len(continuous):
                    ix = continuous[: max(1, min(6, allowance // 2))]
                else:
                    algorithm = "pso"
            if algorithm == "local":
                if not len(continuous):
                    continue
                moved = abs(encode(anchor) - encode(initial))
                ix = continuous[np.argsort(-moved[continuous], kind="stable")[:3]]
        if algorithm in ("pso", "grouped_pso"):
            ix = priority_order(catalog, ix, PSO_PRIORITY)
        z = encode(anchor)[ix]
        local_lo, local_hi = np.maximum(0, z - radius), np.minimum(1, z + radius)
        epoch_radius = radius
        epoch_start = None
        epoch_count = 0
        current, scale = best_score, max(abs(best_score), 0.1)
        xs, scores = [z.copy()], [current]
        size = min(swarm_size, max(2, allowance))
        pos = np.clip(z + rng.uniform(-radius, radius, (size, len(ix))), 0, 1)
        vel = np.zeros_like(pos)
        personal, fitness = pos.copy(), np.full(size, np.inf)
        probe_count = min(len(ix), int(0.4 * allowance / 2))
        improvements = np.zeros(len(ix))
        gains = np.zeros(len(ix))
        group_start = best_score
        new = 0
        for iteration in range(10 * allowance + 10):
            if new >= allowance:
                break
            temp = max(1e-10, temperature * 0.95**iteration)
            if algorithm == "grouped_sa":
                proposal = 1 - abs(
                    (
                        z
                        + radius
                        * np.sqrt(temp / temperature)
                        * rng.normal(size=len(ix))
                    )
                    % 2
                    - 1
                )
                if np.any(integer[ix]) and rng.random() < 0.25:
                    encoded = encode(anchor)
                    encoded[ix] = z
                    stepped = decode(encoded)
                    dims = ix[integer[ix]]
                    stepped[dims] = np.clip(
                        stepped[dims] + rng.choice([-1, 1]), low[dims], high[dims]
                    )
                    proposal[integer[ix]] = encode(stepped)[dims]
            elif algorithm in ("pso", "grouped_pso") and iteration < 2 * probe_count:
                j = iteration // 2
                proposal = z.copy()
                proposal[j] = np.clip(
                    z[j] + (1 if iteration % 2 else -1) * min(0.06, radius / 2), 0, 1
                )
            elif (
                algorithm in ("pso", "grouped_pso")
                and probe_count
                and iteration == 2 * probe_count
            ):
                proposal = np.clip(z + 0.5 * improvements, 0, 1)
            elif algorithm in ("pso", "grouped_pso"):
                if epoch_start is None or epoch_count >= 2 * size:
                    if epoch_start is not None:
                        epoch_radius = (
                            min(0.35, epoch_radius * 1.3)
                            if min(scores) < epoch_start - 1e-5
                            else max(0.025, epoch_radius * 0.6)
                        )
                    leader = xs[int(np.argmin(scores))]
                    lo = np.maximum(
                        local_lo if method == "hybrid" else 0, leader - epoch_radius
                    )
                    hi = np.minimum(
                        local_hi if method == "hybrid" else 1, leader + epoch_radius
                    )
                    pos = np.clip(
                        leader + 0.35 * epoch_radius * rng.normal(size=pos.shape),
                        lo,
                        hi,
                    )
                    pos[0] = leader
                    ranked = [
                        xs[t]
                        for t in np.argsort(scores)[1:]
                        if np.all((xs[t] >= lo) & (xs[t] <= hi))
                    ]
                    count = min((size - 1) // 2, len(ranked))
                    if count:
                        pos[1 : 1 + count] = ranked[:count]
                    personal, fitness, vel = (
                        pos.copy(),
                        np.full(size, np.inf),
                        np.zeros_like(pos),
                    )
                    epoch_count = 0
                    epoch_start = min(scores)
                k = epoch_count % size
                if epoch_count >= size:
                    leader = personal[np.argmin(fitness)]
                    vel[k] = (
                        rng.uniform(0.2, 0.5) * vel[k]
                        + 0.8 * rng.random(len(ix)) * (personal[k] - pos[k])
                        + 1.2 * rng.random(len(ix)) * (leader - pos[k])
                    )
                    pos[k] = np.clip(pos[k] + vel[k], lo, hi)
                epoch_count += 1
                proposal = pos[k]
            elif algorithm == "surrogate":
                proposal = surrogate_candidate(xs, scores, z, rng, local_lo, local_hi)
            elif algorithm == "gp":
                proposal = gp_candidate(
                    xs, scores, xs[int(np.argmin(scores))], rng, radius
                )
            else:
                proposal = encode(best)[ix]
                j = (iteration // 2) % len(ix)
                proposal[j] = np.clip(
                    proposal[j]
                    + (-1) ** iteration
                    * min(0.04, radius / 2)
                    * 0.5 ** (iteration // (2 * len(ix))),
                    local_lo[j],
                    local_hi[j],
                )
            encoded = encode(anchor)
            encoded[ix] = proposal
            values = anchor.copy()
            values[ix] = decode(encoded)[ix]
            key = tuple(values)
            if key in seen:
                score = seen[key]
            else:
                score, ok = evaluate(values, group)
                if ok and score < best_score:
                    best_score, best = score, values.copy()
                new += 1
                seen[key] = score
            canonical = encode(values)[ix]
            if algorithm == "grouped_sa" and (
                score <= current
                or rng.random() < expit((current - score) / (scale * temp))
            ):
                current, z = score, canonical
            if algorithm in ("pso", "grouped_pso"):
                if iteration < 2 * probe_count:
                    gain = group_start - score
                    if gain > gains[j]:
                        gains[j], improvements[j] = gain, canonical[j] - z[j]
                elif not probe_count or iteration > 2 * probe_count:
                    if score < fitness[k]:
                        personal[k], fitness[k] = canonical, score
            xs.append(canonical.copy())
            scores.append(score)
    return best
