"""逐滴模拟与成对比较。Python 3.9+、NumPy，在任意目录运行 python matched.py。

坐标和时间分别用 μm、s。输出 matched.csv（情景汇总）和 matched_trials.csv
（逐条模拟）。三种估计在同一条轨迹上计算。各情景顺序消耗独立的高斯增量。
"""
import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "data"
DT = 0.1
LAGS = np.array([1, 2, 5, 10, 20])
TAU = LAGS / 10
S = TAU - TAU.mean()
WEIGHTS = S / (2 * (S @ S))
ALPHA = 0.05 / 3
Z_CRIT = NormalDist().inv_cdf(1 - ALPHA / 2)
SEED, BATCH, REPS = 20261224, 200, 2000


def read_drop(filename, drop):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as src:
        return [r for r in csv.DictReader(src) if int(r["drop_id"]) == drop]


def reference(drop):
    """用沉降视频的穿线时刻求半径和扩散参考，计算中使用 SI 单位。"""
    crossings = []
    for row in read_drop("crossings.csv", drop):
        ta, tb, a, b, line = (float(row[k]) for k in
                             ("t_a_s", "t_b_s", "v_a_px", "v_b_px", "line_px"))
        crossings.append(ta + (line - a) * (tb - ta) / (b - a))
    tg = crossings[1] - crossings[0]
    T, p = 296.35, 101600
    eta = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    q = 0.00823 / p
    drho = 981 - p / (287.05 * T)
    r = math.sqrt((q / 2)**2 + 9 * eta * 0.0016 / (2 * drho * 9.79 * tg)) - q / 2
    return 1.380649e-23 * T * (1 + q / r) / (6 * math.pi * eta * r) * 1e12


def estimate(x):
    """x 的末轴为时间。每个滞后分别减去位移均值，斜率允许自由截距。"""
    means, squares = [], []
    for m in LAGS:
        dx = x[..., m:] - x[..., :-m]
        means.append(dx.mean(axis=-1))
        squares.append((dx * dx).mean(axis=-1))
    mu = np.stack(means, axis=-1)
    msd = np.stack(squares, axis=-1)
    return mu @ TAU / (TAU @ TAU), msd @ WEIGHTS, (msd - mu**2) @ WEIGHTS


def scenarios(n, v):
    for scale in (0.8, 1.0, 1.2):
        yield "zero", scale, 0.0, 0.0
        yield "matched", scale, v, v
    # 另抽恒速对照。变速情景的 v 是基准速度，瞬时速度可高于或低于 v。
    k = np.arange(n - 1)
    yield "constant", 1.0, v, v
    yield "step", 1.0, v, v + np.where(k < (n - 1) / 2, 1.0, -1.0)
    yield "sine", 1.0, v, v + np.sin(2 * np.pi * DT * k / 120)


def simulate(rng, n, d_true, d_test, drift):
    """敏感性分析只改变生成时的真值，首尾速度检验始终采用该滴的 Dref。"""
    total_time = (n - 1) * DT
    v_limit = Z_CRIT * math.sqrt(2 * d_test / total_time)
    batches = []
    for _ in range(REPS // BATCH):
        dx = math.sqrt(2 * d_true * DT) * rng.standard_normal((BATCH, n - 1)) + DT * drift
        x = np.column_stack((np.zeros(BATCH), dx.cumsum(axis=1)))
        v_fit, raw, centered = estimate(x)
        v_end = x[:, -1] / total_time
        reject = np.abs(v_end) > v_limit
        selected = np.where(reject, centered, raw)
        batches.append(np.column_stack((v_end, v_fit, reject, raw, centered, selected)))
    return np.vstack(batches)


def evaluate(drop, rng, writer):
    xrows = read_drop("brownian.csv", drop)
    gaps = np.diff([float(row["t_s"]) for row in xrows])
    assert np.isclose(gaps[-1], 0.2) and np.allclose(gaps[:-1], DT)
    x = np.array([float(row["x_um"]) for row in xrows[:-1]])
    n = len(x)
    ref = reference(drop)
    v_obs, _, _ = estimate(x)
    for name, scale, v, drift in scenarios(n, v_obs):
        d_true = scale * ref
        trials = simulate(rng, n, d_true, ref, drift)
        v_end, v_fit, reject, raw, centered, selected = trials.T
        for i, a in enumerate(trials, start=1):
            writer.writerow([drop, name, scale, i, a[0], a[1], int(a[2]), *a[3:]])
        row = dict(drop=drop, scenario=name, scale=scale, n=n, ref=ref, d_true=d_true,
                   d_test=ref, v=v, reject_rate=reject.mean(), p_emp="",
                   improve_rate=(abs(centered - d_true) < abs(raw - d_true)).mean(),
                   rmse_ratio=0.0)
        # 经验双侧概率只在零漂移情景有定义，基准检验读 scale=1 的行。
        if name == "zero":
            row["p_emp"] = (1 + np.sum(abs(v_fit) >= abs(v_obs))) / (REPS + 1)
        for key, d in [("raw", raw), ("centered", centered), ("selected", selected)]:
            row["mean_" + key] = d.mean()
            row["bias_" + key] = (d - d_true).mean()
            row["sd_" + key] = d.std(ddof=1)
            row["rmse_" + key] = np.sqrt(np.mean((d - d_true)**2))
        row["rmse_ratio"] = row["rmse_centered"] / row["rmse_raw"]
        yield row


def main():
    rng = np.random.Generator(np.random.PCG64(SEED))
    with (OUT / "matched_trials.csv").open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow(["drop", "scenario", "scale", "trial", "v_end", "v_fit", "reject",
                         "raw", "centered", "selected"])
        rows = [row for i in (1, 2, 3) for row in evaluate(i, rng, writer)]
    with (OUT / "matched.csv").open("w", newline="", encoding="utf-8") as dest:
        summary = csv.DictWriter(dest, fieldnames=list(rows[0]))
        summary.writeheader()
        summary.writerows(rows)
    print(f"NumPy {np.__version__}, PCG64({SEED}), z = {Z_CRIT:.8f}, {len(rows)} x {REPS} trials")


if __name__ == "__main__":
    main()
