"""交易成本敏感性分析。

用【已保存的预测】重跑回测，只改变成本假设，观察结论是否稳健。

指标口径与 scripts/run_experiment.py::collect_metrics 完全一致
（年化 252、最大回撤用 (1+ret).cumprod() 净值曲线、夏普 sqrt(244)），
保证结果与 results/metrics.csv 可直接对比。

回测报告会被缓存到 results/_cost_cache/，重跑时无需再回测。

用法:
    python scripts/cost_sensitivity.py                # 跑全部实验
    python scripts/cost_sensitivity.py lightgbm_alpha158
    python scripts/cost_sensitivity.py --no-cache     # 强制重跑
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(RESULTS, "_cost_cache")

# ---- 成本情景：(名称, open_cost, close_cost, min_cost) ----
SCENARIOS = [
    ("零成本（理想）",     0.0000, 0.0000, 0.0),
    ("本项目设定 5/15bp",  0.0005, 0.0015, 5.0),
    ("单边 10bp",         0.0010, 0.0010, 5.0),
    ("单边 20bp（悲观）",  0.0020, 0.0020, 5.0),
    ("单边 30bp（极端）",  0.0030, 0.0030, 5.0),
]

EXPERIMENTS = ["lightgbm_alpha158", "lstm_alpha360", "transformer_alpha360",
               "lstm_alpha360_small", "transformer_alpha360_tuned"]


def metrics_from_report(pm) -> dict:
    """口径与 run_experiment.py::collect_metrics 完全一致。"""
    ret_daily = pm["return"]
    nav = (1.0 + ret_daily).cumprod()
    initial = float(pm["account"].iloc[0])
    final = float(pm["account"].iloc[-1])
    total_return = final / initial - 1.0
    annual_return = (final / initial) ** (252 / len(nav)) - 1.0
    max_drawdown = float((nav / nav.cummax() - 1).min())
    std = ret_daily.std()
    sharpe = float(ret_daily.mean() / std * np.sqrt(244)) if std else float("nan")
    bnav = (1.0 + pm["bench"]).cumprod() if "bench" in pm.columns else None
    bench_ret = float(bnav.iloc[-1] - 1) if bnav is not None else None
    return {
        "total_return": total_return * 100,
        "annual_return": annual_return * 100,
        "max_drawdown": max_drawdown * 100,
        "sharpe": sharpe,
        "total_cost": float(pm["total_cost"].iloc[-1]),
        "daily_turnover": float(pm["turnover"].mean()),
        "benchmark_return": bench_ret * 100 if bench_ret is not None else None,
        "excess_return": (total_return * 100 - bench_ret * 100)
                         if bench_ret is not None else None,
        "n_days": int(len(nav)),
    }


def run_backtest(exp, pred, oc, cc, mc, use_cache=True):
    os.makedirs(CACHE, exist_ok=True)
    key = "%s__o%g_c%g_m%g" % (exp, oc * 10000, cc * 10000, mc)
    cpath = os.path.join(CACHE, key + ".pkl")
    if use_cache and os.path.exists(cpath):
        with open(cpath, "rb") as f:
            return pickle.load(f)

    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy
    from qlib.backtest.executor import SimulatorExecutor

    qlib.init(provider_uri=os.path.expanduser(r"~/.qlib/qlib_data/cn_data"),
              region=REG_CN)

    executor = SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)
    strategy = TopkDropoutStrategy(signal=pred, topk=50, n_drop=5)
    report, _ = backtest_daily(
        "2017-01-01", "2020-08-01", strategy, executor=executor,
        account=100000000, benchmark="SH000300",
        exchange_kwargs={
            "freq": "day",
            "limit_threshold": 0.095,
            "deal_price": "close",
            "open_cost": oc,
            "close_cost": cc,
            "min_cost": mc,
        },
    )
    with open(cpath, "wb") as f:
        pickle.dump(report, f)
    return report


def main():
    use_cache = "--no-cache" not in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or EXPERIMENTS
    table = {}

    for exp in names:
        pred_path = os.path.join(RESULTS, exp, "predictions.pkl")
        if not os.path.exists(pred_path):
            print("[跳过] %s 没有 predictions.pkl" % exp)
            continue
        with open(pred_path, "rb") as f:
            pred = pickle.load(f)

        print("=" * 78)
        print("实验: %s" % exp)
        print("=" * 78)
        print("  %-20s %10s %10s %9s %11s %12s %11s" % (
            "成本情景", "总收益%", "年化%", "夏普", "回撤%", "总成本(万)", "超额%"))
        print("  " + "-" * 72)

        row = []
        for label, oc, cc, mc in SCENARIOS:
            rep = run_backtest(exp, pred, oc, cc, mc, use_cache)
            m = metrics_from_report(rep)
            print("  %-20s %10.2f %10.2f %9.3f %11.2f %12.1f %11.2f" % (
                label, m["total_return"], m["annual_return"], m["sharpe"],
                m["max_drawdown"], m["total_cost"] / 1e4,
                m["excess_return"] if m["excess_return"] is not None else float("nan")))
            row.append((label, m))
        table[exp] = row
        print()

    labels = [s[0] for s in SCENARIOS]
    print("=" * 80)
    print("汇总：年化收益(%)")
    print("=" * 80)
    print("  %-26s %s" % ("实验", " ".join("%14s" % l for l in labels)))
    for exp, row in table.items():
        print("  %-26s %s" % (exp, " ".join("%14.2f" % r[1]["annual_return"]
                                            for r in row)))

    print()
    print("  相对「本项目设定」的年化收益变化(百分点)")
    print("  %-26s %s" % ("", " ".join("%14s" % l for l in labels)))
    for exp, row in table.items():
        base = row[1][1]["annual_return"]
        print("  %-26s %s" % (exp, " ".join("%14.2f" % (r[1]["annual_return"] - base)
                                            for r in row)))

    print()
    print("  夏普")
    print("  %-26s %s" % ("", " ".join("%14s" % l for l in labels)))
    for exp, row in table.items():
        print("  %-26s %s" % (exp, " ".join("%14.3f" % r[1]["sharpe"] for r in row)))

    out = os.path.join(RESULTS, "cost_sensitivity.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"scenarios": [list(s) for s in SCENARIOS],
                   "results": {k: [(r[0], r[1]) for r in v] for k, v in table.items()}},
                  f, ensure_ascii=False, indent=2, default=str)
    print()
    print("已写出:", out)


if __name__ == "__main__":
    main()
