"""回测产物解剖器 —— 用来「亲手看见」README 里每个数字是怎么来的。

用法:
    python scripts/inspect_backtest.py                     # 默认 lightgbm_alpha158
    python scripts/inspect_backtest.py lstm_alpha360

它做三件事：
  1. 解释 qlib report 里几列的含义（尤其是 account 与 return 的差别）
  2. 用「成本前」和「含成本」两套口径并排算指标，直观展示交易成本吃掉了多少
  3. 把 IC -> 选股 -> 换手 -> 成本 的因果链串起来

不需要 GPU、不需要重新训练，秒级出结果。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

BAR = "═" * 74


def _metrics(nav, rets, total_cost, turnover):
    """nav: 净值序列; rets: 日收益率序列"""
    n = len(nav)
    total = nav.iloc[-1] / nav.iloc[0] - 1
    annual = (nav.iloc[-1] / nav.iloc[0]) ** (252 / n) - 1
    std = rets.std()
    sharpe = rets.mean() / std * np.sqrt(244) if std else float("nan")
    mdd = (nav / nav.cummax() - 1).min()
    return dict(total=total * 100, annual=annual * 100, sharpe=sharpe,
                mdd=mdd * 100, cost=total_cost, turnover=turnover)


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "lightgbm_alpha158"
    rp = os.path.join(RESULTS, exp, "report.pkl")
    mp = os.path.join(RESULTS, exp, "metrics.json")
    if not os.path.exists(rp):
        print("[错误] 找不到 %s" % rp)
        return 1

    pm = pd.read_pickle(rp)
    if isinstance(pm, tuple):
        pm = pm[0]
    if isinstance(pm, dict):
        pm = pd.DataFrame(pm)

    print(BAR)
    print("回测产物解剖：%s" % exp)
    print(BAR)
    print("  期间 %s ~ %s   %d 个交易日"
          % (str(pm.index[0])[:10], str(pm.index[-1])[:10], len(pm)))
    print()

    # ---------------- 1. 列的含义 ----------------
    print(BAR)
    print("1. report 里这几列分别是什么")
    print(BAR)
    rows = [
        ("account", "账户净值（现金 + 持仓市值）", "含", "成本从现金里扣，账户真的少了"),
        ("return", "策略日收益率", "不含", "qlib 把当日成本【加回】了这一列"),
        ("cost", "当日发生的交易成本", "-", "比例（相对上日账户）"),
        ("total_cost", "累计交易成本", "-", "到期末为止花掉的全部成本"),
        ("turnover", "当日换手率", "-", "相对上日账户"),
        ("bench", "基准日收益（SH000300）", "-", "价格指数，不含股息"),
    ]
    print("  %-11s %-34s %-5s %s" % ("列", "含义", "含成本", "备注"))
    for c, mean, cost, note in rows:
        print("  %-11s %-34s %-5s %s" % (c, mean, cost, note))
    print()
    print("  ⚠️ qlib 源码 backtest/account.py：")
    print('     return_rate = (now_earning + now_cost) / last_account_value')
    print("     —— 成本被【加回】，好让这一列与旧版 evaluate.py 的定义一致。")
    print("     所以：年化收益该从 account 算，夏普/回撤若用 return 就是零成本口径。")
    print()

    # ---------------- 2. 两套口径并排 ----------------
    acct = pm["account"].astype(float)
    gross_ret = pm["return"].astype(float)
    nav_net = acct / acct.iloc[0]
    nav_gross = (1.0 + gross_ret).cumprod()

    net = _metrics(nav_net, acct.pct_change().fillna(0.0),
                   float(pm["total_cost"].iloc[-1]), float(pm["turnover"].mean()))
    gross = _metrics(nav_gross, gross_ret, 0.0, float(pm["turnover"].mean()))

    print(BAR)
    print("2. 同一段回测，两套口径算出来的结果")
    print(BAR)
    print("  %-16s %12s %10s %9s %10s" % ("口径", "总收益%", "年化%", "夏普", "回撤%"))
    print("  %-16s %12.2f %10.2f %9.3f %10.2f"
          % ("成本前(gross)", gross["total"], gross["annual"], gross["sharpe"], gross["mdd"]))
    print("  %-16s %12.2f %10.2f %9.3f %10.2f"
          % ("含成本(net)", net["total"], net["annual"], net["sharpe"], net["mdd"]))
    print("  %-16s %12.2f %10.2f %9.3f %10.2f"
          % ("差异", net["total"] - gross["total"], net["annual"] - gross["annual"],
             net["sharpe"] - gross["sharpe"], net["mdd"] - gross["mdd"]))
    print()
    print("  >>> 交易成本吃掉了 %.2f 个百分点的年化收益。" % (gross["annual"] - net["annual"]))
    print("      README 里写的夏普/回撤，用的是【含成本】那一行。")
    print()

    # ---------------- 3. 成本从哪来 ----------------
    print(BAR)
    print("3. 成本是怎么产生的：IC -> 选股 -> 换手 -> 成本")
    print(BAR)
    meta = {}
    if os.path.exists(mp):
        meta = json.load(open(mp, encoding="utf-8"))
    ic = meta.get("rankic_mean")
    print("  预测能力      RankIC 均值 %s" % (("%.4f" % ic) if ic else "(见 metrics.json)"))
    print("                -> 每天按预测分选 top 50，组合天天在换人")
    print("  换手          日均 %.2f%%   累计成交额 %.1f 亿元（相当于本金周转 %.0f 倍）"
          % (net["turnover"] * 100, float(pm["total_turnover"].iloc[-1]) / 1e8,
             net["turnover"] * len(pm)))
    print("  单边成本      买 5bp / 卖 15bp（卖含印花税）")
    print("  累计成本      %.2f 万元 = 期末资产的 %.1f%%"
          % (net["cost"] / 1e4, net["cost"] / acct.iloc[-1] * 100))
    print()
    print("  代价最高的时段是换手最凶的时候 —— 也就是市场震荡期。")
    print("  这就是 README 里「高波动期年化全部转负」的直接原因。")
    print()

    # ---------------- 4. 敏感度提示 ----------------
    print(BAR)
    print("4. 想自己动手改一个假设？")
    print(BAR)
    print("  改成本假设（秒级，报告有缓存）：")
    print("     python scripts/cost_sensitivity.py %s" % exp)
    print("  改组合参数后重跑回测（分钟级）：")
    print("     编辑 configs/%s.yaml 的 topk / n_drop / exchange_kwargs" % exp)
    print("     python scripts/run_experiment.py --config configs/%s.yaml --force" % exp)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
