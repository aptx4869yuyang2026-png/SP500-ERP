#!/usr/bin/env python3
"""把 implied_erp.csv 转成网页用的 DATA（web/data.js）。

生成的数据包含：
- 日频序列：隐含 ERP（国债 / 调整口径）、隐含预期收益 r、10Y 国债、标普 500 点位
- 达摩达兰月度官方 ERP（上月末散点锚点）
- 1/3/5/10/全部 窗口的 ERP 分位与档位判断
- 台账：当月按周采样 + 月末达摩达兰官方 ERP 历史对账锚点
- 加仓 / 防守阈值线
"""

from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "implied_erp.csv")
MONTHLY_CSV_PATH = os.path.join(BASE_DIR, "data", "damodaran_monthly_calibrated.csv")
OUT_PATH = os.path.join(BASE_DIR, "web", "data.js")

TIERS = [
    {"max": 20, "label": "极端便宜", "color": "#1b7f4b", "verdict": "ERP 处历史高位，性价比突出"},
    {"max": 40, "label": "偏便宜", "color": "#639922", "verdict": "ERP 偏高，具备配置价值"},
    {"max": 60, "label": "中性", "color": "#b07d20", "verdict": "ERP 处于历史中枢"},
    {"max": 80, "label": "偏贵", "color": "#c96a2b", "verdict": "ERP 偏低，注意安全边际"},
    {"max": float("inf"), "label": "贵", "color": "#c0392b", "verdict": "ERP 处历史低位，性价比不足"},
]


def tier_for(pct: float | None):
    if pct is None or (isinstance(pct, float) and math.isnan(pct)):
        return TIERS[2]
    return next((t for t in TIERS if pct <= t["max"]), TIERS[-1])


def verdict_for(erp_pct, r_pct):
    """双确认：ERP 分位低（便宜）且隐含收益分位低（收益端配合）。"""
    tier = tier_for(erp_pct)
    cheap = erp_pct is not None and erp_pct <= 40
    r_ok = r_pct is not None and r_pct <= 40
    if cheap and r_ok:
        return f"{tier['label']} · 双确认，可加"
    if cheap:
        return f"{tier['label']} · 单边，收益端未确认"
    if erp_pct is not None and erp_pct <= 60:
        return f"{tier['label']} · 维持观望"
    return f"{tier['label']} · 性价比不足"


def load_rows():
    rows = []
    with open(CSV_PATH, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            def num(key):
                v = r.get(key, "")
                return None if v in ("", "nan", "NaN") else float(v)
            rows.append({
                "dt": r["dt"],
                "sp500": num("sp500"),
                "rf": num("us_10y_tbond_rate"),
                "erp": num("implied_erp"),
                "erp_adj": num("implied_erp_adjusted"),
                "erp_off": num("damodaran_erp_month"),
            })
    return rows


def load_official_points(rows):
    """把达摩达兰月度 ERP 散点标到对应的上月末交易日。

    月度表的 "Start of month" 是发布标签（如 2026-01-01），但表内的标普点位
    实际是上月末收盘（2025-12-31 的 6846）。因此散点应落在上月末交易日，
    而不是月初标签日。
    """
    trading_dates = [datetime.strptime(r["dt"], "%Y-%m-%d") for r in rows]
    available = {d.strftime("%Y-%m-%d") for d in trading_dates}
    month_end = {}
    for d in trading_dates:
        year, month = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
        month_end[f"{year:04d}-{month:02d}"] = d.strftime("%Y-%m-%d")

    points = []
    with open(MONTHLY_CSV_PATH, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            label = next(iter(row.values()))  # 第一列是未命名的 month_start
            value = row.get("erp_official", "")
            if value in ("", "nan", "NaN"):
                continue
            target = month_end.get(label[:7])
            if target is None or target not in available:
                continue
            points.append([target, round(float(value) * 100, 2)])
    return points


def pct_rank(values, cur, start=0):
    """窗口内高于当前值的天数占比；低分位 = 当前 ERP 高 = 便宜。"""
    win = [v for v in values[start:] if v is not None and not math.isnan(v)]
    if not win or cur is None:
        return None
    return round(sum(1 for v in win if v > cur) / len(win) * 100, 2)


def quantile(values, q):
    vals = sorted(v for v in values if v is not None and not math.isnan(v))
    if not vals:
        return None
    idx = (len(vals) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def window_start(values_dates, years):
    if not years:
        return 0
    end = datetime.strptime(values_dates[-1], "%Y-%m-%d")
    cutoff = end - timedelta(days=years * 365.25)
    for i, d in enumerate(values_dates):
        if datetime.strptime(d, "%Y-%m-%d") >= cutoff:
            return i
    return 0


def build_current_log(rows, key, all_vals):
    """当月台账：按 ISO 周采样，取每周最后一个交易日（最新在前）。"""
    month = rows[-1]["dt"][:7]
    buckets = {}
    for r in rows:
        if r["dt"][:7] != month or r[key] is None:
            continue
        dt = datetime.strptime(r["dt"], "%Y-%m-%d")
        buckets[dt.isocalendar()[:2]] = r
    out = []
    for r in sorted(buckets.values(), key=lambda x: x["dt"]):
        pct = pct_rank(all_vals, r[key])
        out.append({
            "date": r["dt"],
            "rf": round((r["rf"] or 0) * 100, 2),
            "erp": round(r[key] * 100, 2),
            "off": None if r["erp_off"] is None else round(r["erp_off"] * 100, 2),
            "pct": pct,
            "tier": tier_for(pct)["label"],
        })
    return list(reversed(out))


def build_official_log(rows, key, all_vals, off_points):
    """历史对账：取每月最后一个交易日，与达摩达兰官方月度 ERP 对照。"""
    official = {d: v / 100 for d, v in off_points}
    out = []
    for r in rows:
        if r["dt"] not in official or r[key] is None:
            continue
        off = official[r["dt"]]
        pct = pct_rank(all_vals, r[key])
        out.append({
            "date": r["dt"],
            "rf": round((r["rf"] or 0) * 100, 2),
            "erp": round(r[key] * 100, 2),
            "off": round(off * 100, 2),
            "diff": round((r[key] - off) * 10000, 1),
            "pct": pct,
            "tier": tier_for(pct)["label"],
        })
    return list(reversed(out))


def build_variant(rows, dates, key, label, updated):
    vals = [r[key] for r in rows]
    rf_vals = [r["rf"] for r in rows]
    r_vals = [
        None if r[key] is None or r["rf"] is None else (r[key] + r["rf"]) * 100
        for r in rows
    ]
    off_vals = [None if r["erp_off"] is None else r["erp_off"] * 100 for r in rows]
    # 月度行按上月末交易日落点；2026-01 行会自然落在 2025-12-31 锚点日。
    off_pts = load_official_points(rows)

    last = rows[-1]
    prev = rows[-6] if len(rows) >= 6 else rows[0]

    by_window = {}
    for wy in ("1", "3", "5", "10", "0"):
        si = window_start(dates, 0 if wy == "0" else int(wy))
        ep = pct_rank(vals, last[key], si)
        rp = pct_rank([None if v is None else v / 100 for v in r_vals],
                      None if r_vals[-1] is None else r_vals[-1] / 100, si)
        tier = tier_for(ep)
        by_window[wy] = {
            "erp_pct": ep,
            "r_pct": rp,
            "tier": tier["label"],
            "verdict": verdict_for(ep, rp),
            "color": tier["color"],
            "bg": tier["color"] + "14",
            "border": tier["color"] + "55",
        }

    return {
        "key": key,
        "name": label,
        "stats": {
            "asof": last["dt"],
            "updated": updated,
            "erp": round(last[key] * 100, 3),
            "erp_adj": round(last["erp_adj"] * 100, 3),
            "r": round(r_vals[-1], 3) if r_vals[-1] is not None else None,
            "rf": round(last["rf"] * 100, 3),
            "sp500": round(last["sp500"], 2),
            "change_1w": round((last[key] - prev[key]) * 10000, 1),
            "cheap": round(quantile(vals, 0.75) * 100, 1),
            "rich": round(quantile(vals, 0.25) * 100, 1),
        },
        "by_window": by_window,
        "log_current": build_current_log(rows, key, vals),
        "log_official": build_official_log(rows, key, vals, off_pts),
        "series": {
            "dates": dates,
            "erp": [round(v * 100, 3) if v is not None else None for v in vals],
            "r": [round(v, 3) if v is not None else None for v in r_vals],
            "y10": [round((v or 0) * 100, 3) for v in rf_vals],
            "close": [round((r["sp500"] or 0), 2) for r in rows],
            "off": [round(v, 3) if v is not None else None for v in off_vals],
            "off_pts": off_pts,
        },
    }


def main():
    rows = load_rows()
    dates = [r["dt"] for r in rows]
    updated = datetime.now().strftime("%Y-%m-%d %H:%M")
    data = {
        "meta": {
            "asof": rows[-1]["dt"],
            "updated": updated,
            "rows": len(rows),
            "start": dates[0],
        },
        "tiers": TIERS,
        "tier_colors": {t["label"]: t["color"] for t in TIERS},
        "variants": [
            build_variant(rows, dates, "erp", "国债口径", updated),
            build_variant(rows, dates, "erp_adj", "调整口径", updated),
        ],
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("const DATA = ")
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        fh.write(";\n")
    size = os.path.getsize(OUT_PATH)
    print(f"已生成 {OUT_PATH} ({size/1024:.0f} KB, {len(rows)} 个交易日)")
    v = data["variants"][0]
    print("最新:", v["stats"])
    print("5年窗口:", v["by_window"]["5"])


if __name__ == "__main__":
    main()
