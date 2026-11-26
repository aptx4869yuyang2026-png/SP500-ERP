#!/usr/bin/env python3
"""连续隐含股权风险溢价 (Continuous Implied ERP) 计算。

思路
----
达摩达兰每年 1 月 1 日公布一次标普 500 隐含 ERP（ Figure 11），并在
ERPbymonth.xlsx 中逐月公布同口径的现金流、增长率与各口径 ERP。本脚本把
"年度/月度的基本面假设" 与 "每日的市场价格和利率" 分离：

1. 从达摩达兰月度表读取每月的 TTM 现金流 CF、预期增长率 g、Target ERP；
2. 用当月官方 ERP 反推出一个现金流基准缩放系数，使两阶段 DDM 在月初
   精确复现达摩达兰公布的 ERP；
3. 对每个交易日，用当日 S&P 500 点位和当日 10Y 美债收益率重新求解隐含
   预期收益 r，得到 ERP = r - rf；
4. 同时给出以调整后无风险利率（扣除 Aa1 违约价差）为基准的 ERP。

数据
----
- FRED: SP500 (近 10 年日频标普 500), DGS10 (日频 10 年期美债收益率)
- 长历史日频标普 500：vijinho/sp500 公开 CSV（仅取 FRED 起点之前的部分，
  与 FRED 重叠 521 天中 520 天完全一致），补足 2008–2016 年缺口
- Damodaran: ERPbymonth.xlsx (月度基本面与官方 ERP)
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
DAMODARAN_MONTHLY_URL = (
    "https://pages.stern.nyu.edu/~adamodar/pc/implprem/ERPbymonth.xlsx"
)

SP500_CACHE = os.path.join(DATA_DIR, "sp500_fred.csv")
SP500_HIST_URL = (
    "https://raw.githubusercontent.com/vijinho/sp500/master/csv/sp500.csv"
)
SP500_HIST_CACHE = os.path.join(DATA_DIR, "sp500_hist.csv")
DGS10_CACHE = os.path.join(DATA_DIR, "dgs10_fred.csv")
MONTHLY_CACHE = os.path.join(DATA_DIR, "ERPbymonth.xlsx")
OUTPUT_CSV = os.path.join(BASE_DIR, "implied_erp.csv")

# 论文 Figure 11 / 2026-01-01 锚点
ANCHOR_DATE = pd.Timestamp("2025-12-31")
PAPER_ANCHOR = {
    "index": 6845.50,
    "earnings_ttm": 271.52,
    "cash_ttm": 198.99,
    "payout": 0.7785,
    "growth_5y": 0.1050,
    "rf": 0.0418,
    "default_spread": 0.0023,
    "expected_return": 0.0841,
    "erp_treasury": 0.0423,
    "erp_adjusted": 0.0446,
}


# ----------------------------------------------------------------------------
# 数据下载与读取
# ----------------------------------------------------------------------------
def _load_or_download(path: str, url: str, refresh: bool = False) -> str:
    """返回本地文件路径；不存在或 refresh 时从网络下载并缓存。"""
    if os.path.exists(path) and not refresh:
        return path
    print(f"下载 {url} ...")
    # 用 curl 而非 urllib：FRED 对 urllib 的默认连接偶发超时
    subprocess.run(
        ["curl", "-L", "--fail", "--max-time", "90", "--silent", "--show-error",
         "-o", path, url],
        check=True,
    )
    return path


def load_fred_series(path: str, url: str, column: str) -> pd.Series:
    csv_path = _load_or_download(path, url)
    df = pd.read_csv(csv_path)
    date_col = df.columns[0]
    value_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    s = df.dropna(subset=[date_col, value_col]).set_index(date_col)[value_col].sort_index()
    s.name = column
    return s[~s.index.duplicated(keep="last")]


def load_long_history_sp500() -> pd.Series:
    """读取 1950 年起的日频标普 500，用于补 FRED 近 10 年窗口之前的历史。"""
    csv_path = _load_or_download(SP500_HIST_CACHE, SP500_HIST_URL)
    df = pd.read_csv(csv_path)
    date_col = next(c for c in df.columns if c.strip().lower() == "date")
    dates = pd.to_datetime(
        df[date_col].astype(str).str.slice(0, 10), errors="coerce"
    )
    values = pd.to_numeric(df["Close"], errors="coerce").to_numpy()
    s = pd.Series(values, index=dates, name="sp500").dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


def _pct_to_decimal(value) -> float:
    """FRED DGS10 始终以百分数给出(4.18 或 0.62)，统一除以 100。"""
    return float(value) / 100.0


def _to_numeric_series(series: pd.Series) -> pd.Series:
    """数值列转换；兼容达摩达兰表里少量以文本存储的百分数(如 '3.90%')。"""
    def one(v):
        if isinstance(v, str):
            s = v.strip()
            if s.endswith("%"):
                try:
                    return float(s[:-1].replace(",", "")) / 100.0
                except ValueError:
                    return np.nan
        return pd.to_numeric(v, errors="coerce")
    return series.map(one)


def load_damodaran_monthly() -> pd.DataFrame:
    """读取达摩达兰月度 ERP 表，返回每月基本面与官方 ERP。"""
    xlsx_path = _load_or_download(
        MONTHLY_CACHE, DAMODARAN_MONTHLY_URL
    )
    df = pd.read_excel(
        xlsx_path,
        sheet_name="Historical ERP",
        usecols="A:N",
        header=0,
    )
    df = df.rename(
        columns={
            "Start of month": "month_start",
            "S&P 500": "spx_month",
            "T.Bond Rate": "rf",
            "$ Riskfree Rate": "rf_adjusted",
            "CF (Trailing 12 month)": "cf_ttm",
            "Expected growth rate": "growth",
            "ERP (T12 m with sustainable payout)": "erp_sustainable",
            "ERP (T12m)": "erp_official",
            "ERP (T12m) with adj riskfree rate": "erp_adjusted",
        }
    )
    df["month_start"] = pd.to_datetime(df["month_start"], errors="coerce")
    df["growth_raw"] = df["growth"]
    for col in [
        "spx_month", "rf", "rf_adjusted", "cf_ttm", "growth", "growth_raw",
        "erp_sustainable", "erp_official", "erp_adjusted",
    ]:
        df[col] = _to_numeric_series(df[col])
    df = df.dropna(subset=["month_start"])
    df = df.set_index("month_start").sort_index()
    # 个别月份若整行缺失，用前后相邻月线性插值补齐（不外推）。
    # 注意：2024-09 曾因百分数以文本存储被误判为缺失，已在上面 _to_numeric_series
    # 中正确处理，这里不会再对它插值。
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    df = df.reindex(df.index.union(full_index)).sort_index()
    numeric_cols = [
        "spx_month", "rf", "rf_adjusted", "cf_ttm", "growth", "growth_raw",
        "erp_sustainable", "erp_official", "erp_adjusted",
    ]
    df[numeric_cols] = df[numeric_cols].interpolate(
        method="linear", limit_area="inside"
    )
    # 2008-09 ~ 2008-12 达摩达兰只公布 ERP / 利率 / 点位，未公布 TTM 现金流和
    # 增长率。用其后第一个月（2009-01）的早值回填开头缺失；由于现金流会按
    # 官方 ERP 校准，月末仍精确对齐官方值，且日频序列可追溯到 2008-08-29。
    for col in ["cf_ttm", "growth", "growth_raw"]:
        df[col] = df[col].bfill()
    # 勘误：ERPbymonth.xlsx 把 2026-03 的增长率误写为 0.83%，
    # ERPNov26.xlsx「Implied ERP (Monthly from 9-08)」对应值为 10.83%。
    # 这里以交叉核对后的正确值覆盖，growth_raw 保留原值便于追溯。
    df.loc[pd.Timestamp("2026-03-01"), "growth"] = 0.1083
    # 2008 年四个月虽无现金流输入，仍保留其官方 ERP 作为散点锚点。
    df = df.dropna(subset=["spx_month", "erp_official"])
    return df


# ----------------------------------------------------------------------------
# 两阶段股利贴现模型
# ----------------------------------------------------------------------------
def solve_implied_return(
    index_level: float,
    base_cash_flow: float,
    growth: float,
    riskfree: float,
    terminal_growth: float | None = None,
    years: int = 5,
) -> float:
    """求解使两阶段 DDM 现值等于指数点位的隐含预期收益 r。

    CF_t = base_cash_flow * (1 + growth)^t,  t = 1..years
    Terminal = CF_years * (1 + g_term) / (r - g_term)
    默认 g_term = rf（与达摩达兰口径一致）。
    """
    g_term = riskfree if terminal_growth is None else terminal_growth
    cfs = np.array([base_cash_flow * (1 + growth) ** t for t in range(1, years + 1)])
    terminal_cf = cfs[-1] * (1 + g_term)

    def pv(r: float) -> float:
        discount = np.array([(1 + r) ** t for t in range(1, years + 1)])
        return float(np.sum(cfs / discount) + terminal_cf / (r - g_term) / discount[-1])

    lo, hi = g_term + 1e-10, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if pv(mid) > index_level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calibrate_cash_scale(row: pd.Series) -> float:
    """用月初官方 ERP 反推现金流缩放系数。"""
    target_erp = float(row["erp_official"])
    lo, hi = 0.01, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        r = solve_implied_return(
            float(row["spx_month"]),
            float(row["cf_ttm"]) * mid,
            float(row["growth"]),
            float(row["rf"]),
        )
        if (r - float(row["rf"])) < target_erp:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def paper_anchor_cashflows() -> list[float]:
    """Figure 11 中 2026-2030 年的现金流（按 77.85% payout）。"""
    a = PAPER_ANCHOR
    earnings = [a["earnings_ttm"] * (1 + a["growth_5y"]) ** t for t in range(1, 6)]
    return [e * a["payout"] for e in earnings]


def solve_with_schedule(index_level: float, cashflows: list[float], rf: float) -> float:
    cfs = np.array(cashflows, dtype=float)
    g_term = rf
    terminal_cf = cfs[-1] * (1 + g_term)

    def pv(r: float) -> float:
        disc = np.array([(1 + r) ** t for t in range(1, 6)])
        return float(np.sum(cfs / disc) + terminal_cf / (r - g_term) / disc[-1])

    lo, hi = g_term + 1e-10, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if pv(mid) > index_level:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def build_daily_erp(refresh: bool = False) -> pd.DataFrame:
    spx = load_fred_series(
        SP500_CACHE, FRED_URL.format("SP500"), "sp500"
    )
    # FRED SP500 只保留近 10 年；用长历史源补它起点之前的交易日。
    hist = load_long_history_sp500()
    spx = pd.concat([hist[hist.index < spx.index.min()], spx]).sort_index()
    spx = spx[~spx.index.duplicated(keep="last")]
    spx.name = "sp500"
    dgs10 = load_fred_series(
        DGS10_CACHE, FRED_URL.format("DGS10"), "dgs10"
    )
    dgs10 = dgs10.apply(_pct_to_decimal)

    monthly = load_damodaran_monthly()
    # 长历史源可追到 1950 年，但月度基本面从 2008-09 才有；只保留首个
    # 月度标签对应的上月末交易日之后的点位，避免前面出现几十年空行。
    first_prev_month = monthly.index.min().to_period("M") - 1
    prev_days = spx.index[spx.index.to_period("M") == first_prev_month]
    if len(prev_days):
        spx = spx[spx.index >= prev_days.max()]
    monthly["cash_scale"] = monthly.apply(calibrate_cash_scale, axis=1)
    monthly["cf_base_calibrated"] = monthly["cf_ttm"] * monthly["cash_scale"]
    monthly["default_spread"] = (
        monthly["rf"] - monthly["rf_adjusted"]
    ).where(lambda s: s.between(0.0005, 0.01), 0.0022)
    review_cols = [
        "spx_month", "cf_ttm", "growth_raw", "growth", "rf",
        "erp_official", "erp_adjusted", "cf_base_calibrated",
        "cash_scale", "default_spread",
    ]
    monthly[review_cols].to_csv(os.path.join(DATA_DIR, "monthly_review.csv"))
    monthly = monthly[["cf_base_calibrated", "growth", "rf", "default_spread",
                       "spx_month", "erp_official", "erp_adjusted", "cash_scale"]]
    monthly.to_csv(os.path.join(DATA_DIR, "damodaran_monthly_calibrated.csv"))

    prices = pd.DataFrame({"sp500": spx, "rf": dgs10}).dropna(subset=["sp500"])
    prices["rf"] = prices["rf"].ffill()
    prices = prices.dropna(subset=["rf"])

    # 达摩达兰月度行的 "Start of month" 是发布标签，表内点位/利率实际取自
    # 上月末交易日。因此该行参数从"上月末交易日"起生效：每月最后一个交易日
    # 使用下月标签的参数，其余交易日使用当月标签参数。这样月末日频 ERP 才能
    # 与官方月度值对齐（包括 2025-12-31 -> 2026-01-01 锚点）。
    month_last = {}
    for d in prices.index:  # index 已升序；同月后者覆盖前者
        month_last[(d.year, d.month)] = d
    eff_dates = []
    for d in prices.index:
        eff = d.replace(day=1)
        if d == month_last[(d.year, d.month)]:
            year, month = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
            nxt = pd.Timestamp(year, month, 1)
            if nxt in monthly.index:  # 最后一个月若无下月标签，保持当月参数
                eff = nxt
        eff_dates.append(eff)
    eff_dates = pd.DatetimeIndex(eff_dates)
    params = pd.DataFrame(index=prices.index)
    for col in ["cf_base_calibrated", "growth", "default_spread", "cash_scale"]:
        params[col] = eff_dates.map(monthly[col])
    params["erp_official_month"] = eff_dates.map(monthly["erp_official"])

    results = []
    for dt, row in prices.iterrows():
        px, rf = float(row["sp500"]), float(row["rf"])
        p = params.loc[dt]
        if not np.isnan(p["cf_base_calibrated"]):
            r = solve_implied_return(px, p["cf_base_calibrated"], p["growth"], rf)
            erp = r - rf
            erp_adj = erp + p["default_spread"]
            cf, g, scale = p["cf_base_calibrated"], p["growth"], p["cash_scale"]
            erp_off = p["erp_official_month"]
        else:
            erp = erp_adj = cf = g = scale = erp_off = np.nan
        results.append(
            {
                "dt": dt.strftime("%Y-%m-%d"),
                "sp500": px,
                "us_10y_tbond_rate": rf,
                "cf_base": cf,
                "growth_5y": g,
                "cash_scale": scale,
                "implied_erp": erp,
                "implied_erp_adjusted": erp_adj,
                "damodaran_erp_month": erp_off,
            }
        )
    return pd.DataFrame(results)


def validate(result: pd.DataFrame) -> None:
    """复现论文 Figure 11 并与达摩达兰月度官方值对账。"""
    a = PAPER_ANCHOR
    r_paper = solve_with_schedule(a["index"], paper_anchor_cashflows(), a["rf"])
    print("\n=== 论文 Figure 11 校验 (2025-12-31) ===")
    print(f"隐含预期收益 r = {r_paper:.4%} (论文 8.41%)")
    print(f"ERP (国债口径) = {r_paper - a['rf']:.4%} (论文 4.23%)")
    print(f"ERP (调整口径) = {r_paper - a['rf'] + a['default_spread']:.4%} (论文 4.46%)")

    anchor_rows = result[result["dt"] == ANCHOR_DATE.strftime("%Y-%m-%d")]
    if not anchor_rows.empty:
        row = anchor_rows.iloc[0]
        print("脚本锚点:", row[["sp500", "implied_erp", "implied_erp_adjusted"]].to_dict())

    # 官方月度值现在从"上月末交易日"起生效，因此对齐检查也取每月最后一个交易日
    checks = result.dropna(subset=["damodaran_erp_month"]).copy()
    checks["ym"] = checks["dt"].str[:7]
    checks = checks.groupby("ym", as_index=False).tail(1)
    # 最新月份还没有"下月"官方行，无法做月末对齐，排除后再统计
    if len(checks) > 1:
        checks = checks[checks["ym"] != checks["ym"].iloc[-1]]
    if not checks.empty:
        diff = (checks["implied_erp"] - checks["damodaran_erp_month"]).abs()
        print(f"\n=== 月度官方值对账 ({len(checks)} 个锚点) ===")
        print(f"平均绝对偏差 = {diff.mean():.6%}, 最大偏差 = {diff.max():.6%}")


def main() -> None:
    result = build_daily_erp()
    result.to_csv(OUTPUT_CSV, index=False)
    validate(result)
    print(f"\n已保存 {len(result)} 行 -> {OUTPUT_CSV}")
    print("\n首行:")
    print(result.head(3).to_string(index=False))
    print("\n末行:")
    print(result.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
