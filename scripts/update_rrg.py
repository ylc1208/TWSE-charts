import json
import logging
import os
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
from stocks import BUILTIN_NAMES
import yfinance as yf

# 屏蔽 yfinance 冗餘警告
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# 載入概念族群清單
with open("concepts_49.json", "r", encoding="utf-8") as f:
    CONCEPTS = json.load(f)

all_codes = sorted(list({code for sec in CONCEPTS.values() for code in sec["stocks"]}))


def parse_num(val):
    try:
        return float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return 0.0


def fetch_official_today_snapshot():
    """抓取證交所與櫃買中心最新交易日的收盤價、成交值（億元）與三大法人買賣超股數"""
    headers = {"User-Agent": "Mozilla/5.0"}
    today_date = None
    bench_today = None
    stocks_today = {}

    # 1. 加權指數 (TWSE FMTQIK)
    try:
        r_idx = requests.get("https://www.twse.com.tw/exchangeReport/FMTQIK?response=json", headers=headers, timeout=15)
        data_idx = r_idx.json().get("data", [])
        if data_idx:
            last_row = data_idx[-1]
            parts = last_row[0].strip().split("/")
            year = int(parts[0]) + 1911
            today_date = f"{year}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
            bench_today = parse_num(last_row[4])
    except Exception as e:
        print("TWSE 加權指數官方 API 抓取異常:", e)

    # 2. 上市個股行情 (TWSE STOCK_DAY_ALL)
    try:
        r_twse = requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data", headers=headers, timeout=20)
        for line in r_twse.text.splitlines()[1:]:
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 8:
                code = parts[0].strip()
                name = parts[1].strip()
                turnover_b = parse_num(parts[3]) / 1e8
                close_p = parse_num(parts[7])
                if close_p > 0:
                    stocks_today[code] = {
                        "close": close_p,
                        "turnover": turnover_b,
                        "name": name,
                        "market": "TW",
                        "inst_net_shares": 0.0,
                        "ft_net_shares": 0.0
                    }
    except Exception as e:
        print("TWSE 上市全市場官方 API 抓取異常:", e)

    # 3. 上櫃個股行情 (TPEx OpenAPI)
    try:
        r_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=20)
        for item in r_tpex.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            name = str(item.get("CompanyName", "")).strip()
            close_p = parse_num(item.get("Close"))
            turnover_b = parse_num(item.get("TransactionAmount")) / 1e8
            if close_p > 0 and code:
                stocks_today[code] = {
                    "close": close_p,
                    "turnover": turnover_b,
                    "name": name,
                    "market": "TWO",
                    "inst_net_shares": 0.0,
                    "ft_net_shares": 0.0
                }
    except Exception as e:
        print("TPEx 上櫃 OpenAPI 抓取異常:", e)

    # 4. 抓取上市三大法人買賣超日報 (TWSE T86)
    if today_date:
        ymd = today_date.replace("-", "")
        try:
            r_t86 = requests.get(
                f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json",
                headers=headers,
                timeout=20
            )
            t86_data = r_t86.json().get("data", [])
            for row in t86_data:
                if len(row) >= 19:
                    code = row[0].strip()
                    if code in stocks_today:
                        foreign_net = parse_num(row[4]) + parse_num(row[7])
                        trust_net = parse_num(row[10])
                        total_inst_net = parse_num(row[18])
                        stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                        stocks_today[code]["inst_net_shares"] = total_inst_net
        except Exception as e:
            print("TWSE T86 三大法人 API 抓取異常:", e)

    # 5. 抓取上櫃三大法人買賣超日報 (TPEx OpenAPI)
    try:
        r_tpex_inst = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading",
            headers=headers,
            timeout=20
        )
        for item in r_tpex_inst.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            if code in stocks_today:
                foreign_net = parse_num(item.get("ForeignInvestorsIncludeMainlandAreaInvestorsNetBuySellShares"))
                trust_net = parse_num(item.get("SecuritiesInvestmentTrustCompaniesNetBuySellShares"))
                total_inst_net = parse_num(item.get("TotalNetBuySellShares"))
                stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                stocks_today[code]["inst_net_shares"] = total_inst_net
    except Exception as e:
        print("TPEx 三大法人 OpenAPI 抓取異常:", e)

    print(f"官方盤後快照日期: {today_date} | 加權指數: {bench_today} | 取得個股數: {len(stocks_today)}")
    return today_date, bench_today, stocks_today


def fetch_yahoo_chart_direct(symbol, range_str="1y"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": range_str, "interval": "1d"}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }
    try:
        r = requests.get(url, params=params, headers=headers, timeout=12)
        if r.status_code != 200:
            return None
        res = r.json().get("chart", {}).get("result", [])
        if not res:
            return None
        timestamps = res[0].get("timestamp", [])
        quote = res[0].get("indicators", {}).get("quote", [{}])[0]
        closes = quote.get("close", [])
        vols = quote.get("volume", [])
        if len(timestamps) < 60:
            return None
        dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None).normalize()
        df = pd.DataFrame({"close": closes, "vol": vols}, index=dates).dropna(subset=["close"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df["vol"] = df["vol"].fillna(0)
        df["turnover"] = (df["close"] * df["vol"]) / 1e8
        return df[["close", "turnover"]]
    except Exception:
        return None


def fetch_market_data(codes, period="1y"):
    print(f"開始抓取大盤與 {len(codes)} 檔台股價量及籌碼行情...")
    off_date_str, off_bench, off_stocks = fetch_official_today_snapshot()
    off_ts = pd.to_datetime(off_date_str).normalize() if off_date_str else None

    bench_close = pd.Series(dtype=float)
    try:
        bench_df = yf.download("^TWII", period=period, progress=False, auto_adjust=True)
        if not bench_df.empty:
            if isinstance(bench_df.columns, pd.MultiIndex):
                bench_df.columns = bench_df.columns.get_level_values(0)
            s = bench_df["Close"].dropna()
            if len(s) >= 60:
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                bench_close = s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass

    if len(bench_close) < 60:
        direct_bench = fetch_yahoo_chart_direct("%5ETWII", period)
        if direct_bench is not None:
            bench_close = direct_bench["close"]

    if len(bench_close) < 60:
        raise RuntimeError(f"大盤加權指數歷史資料不足（僅 {len(bench_close)} 筆）！")

    if off_ts is not None and off_bench is not None and off_ts >= bench_close.index.max():
        bench_close.loc[off_ts] = off_bench
        bench_close = bench_close.sort_index()

    tw_list = [f"{c}.TW" for c in codes if off_stocks.get(c, {}).get("market") != "TWO"]
    two_list = [f"{c}.TWO" for c in codes if off_stocks.get(c, {}).get("market") != "TW"]

    raw_tw = yf.download(tw_list, period=period, group_by="ticker", progress=False, threads=True) if tw_list else pd.DataFrame()
    raw_two = yf.download(two_list, period=period, group_by="ticker", progress=False, threads=True) if two_list else pd.DataFrame()

    name_map = dict(BUILTIN_NAMES)
    for code, info in off_stocks.items():
        if info.get("name"):
            name_map[code] = info["name"]

    stock_data = {}
    inst_meta = {}
    direct_count = 0

    for code in codes:
        s_df = None
        for suffix, raw_pool in [(".TW", raw_tw), (".TWO", raw_two)]:
            if raw_pool.empty:
                continue
            ticker = f"{code}{suffix}"
            if isinstance(raw_pool.columns, pd.MultiIndex) and ticker in raw_pool.columns.get_level_values(0):
                sub = raw_pool[ticker].dropna(subset=["Close"]).copy()
                if len(sub) >= 60 and sub["Close"].nunique() > 10:
                    sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
                    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
                    vol = sub["Volume"].fillna(0)
                    turnover_b = (sub["Close"] * vol) / 1e8
                    s_df = pd.DataFrame({"close": sub["Close"], "turnover": turnover_b})
                    break

        if s_df is None:
            mkt = off_stocks.get(code, {}).get("market")
            try_suffixes = [".TWO", ".TW"] if mkt == "TWO" else [".TW", ".TWO"]
            for sfx in try_suffixes:
                s_df = fetch_yahoo_chart_direct(f"{code}{sfx}", period)
                if s_df is not None and len(s_df) >= 60 and s_df["close"].nunique() > 10:
                    direct_count += 1
                    break
                s_df = None
            time.sleep(0.05)

        if s_df is not None and len(s_df) >= 60:
            if off_ts is not None and code in off_stocks and off_ts >= s_df.index.max():
                s_df.loc[off_ts] = [off_stocks[code]["close"], off_stocks[code]["turnover"]]
                s_df = s_df.sort_index()

            combined_idx = bench_close.index.union(s_df.index).sort_values()
            aligned = s_df.reindex(combined_idx).ffill().reindex(bench_close.index)
            if aligned["close"].dropna().nunique() > 10:
                stock_data[code] = aligned
                snap = off_stocks.get(code, {})
                close_latest = float(aligned["close"].iloc[-1])
                inst_b = (snap.get("inst_net_shares", 0.0) * close_latest) / 1e8
                ft_b = (snap.get("ft_net_shares", 0.0) * close_latest) / 1e8
                inst_meta[code] = {
                    "inst_net_billion": round(inst_b, 2),
                    "foreign_trust_net_billion": round(ft_b, 2)
                }

    print(f"有效個股共 {len(stock_data)} 檔（v8 Chart 補齊 {direct_count} 檔）")
    return bench_close, stock_data, name_map, inst_meta


def calc_vol_price_rs_series(target_close: pd.Series, target_turnover: pd.Series,
                             bench_close: pd.Series, window=20):
    # 1. X 軸：相對於大盤的 20 日位階（月線生命線，平滑度只用 span=2 減少延遲）
    price_rs = (target_close / bench_close) * 100
    rs_ma20 = price_rs.rolling(window, min_periods=5).mean()
    raw_ratio = ((price_rs / rs_ma20) - 1.0) * 100
    smooth_ratio = raw_ratio.ewm(span=2, adjust=False).mean()

    # 2. 量能比改為「3日均量 / 20日均量」，提早捕捉資金剛進駐的轉折
    turn_ma3 = target_turnover.rolling(3, min_periods=1).mean()
    turn_ma20 = target_turnover.rolling(window, min_periods=5).mean().replace(0, np.nan)
    vol_ratio = (turn_ma3 / turn_ma20).fillna(1.0).clip(0.5, 2.5)

    # 3. Y 軸改為「近 3 日斜率推進速度」，比 5 日提早 2 個交易日抓到起漲點
    rs_slope_3d = smooth_ratio - smooth_ratio.shift(3)
    vol_weight = np.where(
        rs_slope_3d > 0,
        np.sqrt(vol_ratio),
        np.where(vol_ratio > 1.2, np.sqrt(vol_ratio), 1.0)
    )
    weighted_mom = pd.Series(rs_slope_3d * vol_weight, index=smooth_ratio.index)
    smooth_mom = weighted_mom.ewm(span=2, adjust=False).mean()

    return smooth_ratio, smooth_mom, vol_ratio


def main():
    bench_close, stock_data, name_map, inst_meta = fetch_market_data(all_codes, period="1y")

    if len(stock_data) < 30:
        raise RuntimeError(f"有效個股僅 {len(stock_data)} 檔，中止更新！")

    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

    # 計算個股價量複合 RS 序列
    stock_raw_map = {}
    for code, s_df in stock_data.items():
        s_ratio, s_mom, s_vol_r = calc_vol_price_rs_series(s_df["close"], s_df["turnover"], bench_close)
        stock_raw_map[code] = (s_ratio, s_mom, s_vol_r)

    all_stk_ratios_df = pd.DataFrame({c: val[0] for c, val in stock_raw_map.items()})
    all_stk_moms_df = pd.DataFrame({c: val[1] for c, val in stock_raw_map.items()})

    stk_med_ratio = all_stk_ratios_df.median(axis=1)
    stk_std_ratio = all_stk_ratios_df.std(axis=1).replace(0, np.nan).fillna(1.0)
    stk_med_mom = all_stk_moms_df.median(axis=1)
    stk_std_mom = all_stk_moms_df.std(axis=1).replace(0, np.nan).fillna(1.0)

    # 計算族群等權指數與族群總成交額
    sec_series_map = {}
    sec_turn_map = {}
    sec_valid_codes = {}

    for sec_id, meta in CONCEPTS.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        ret_df = pd.DataFrame({c: stock_data[c]["close"].pct_change().fillna(0) for c in valid_codes})
        sec_ret = ret_df.mean(axis=1)
        sec_index = (1 + sec_ret).cumprod() * 1000
        sec_turn = sum(stock_data[c]["turnover"].fillna(0) for c in valid_codes)

        r_ratio, r_mom, r_vol_r = calc_vol_price_rs_series(sec_index, sec_turn, bench_close)
        sec_series_map[sec_id] = (r_ratio, r_mom, r_vol_r)
        sec_turn_map[sec_id] = sec_turn
        sec_valid_codes[sec_id] = valid_codes

    all_ratios_df = pd.DataFrame({sid: val[0] for sid, val in sec_series_map.items()})
    all_moms_df = pd.DataFrame({sid: val[1] for sid, val in sec_series_map.items()})

    cs_med_ratio = all_ratios_df.median(axis=1)
    cs_std_ratio = all_ratios_df.std(axis=1).replace(0, np.nan).fillna(1.0)
    cs_med_mom = all_moms_df.median(axis=1)
    cs_std_mom = all_moms_df.std(axis=1).replace(0, np.nan).fillna(1.0)

    sectors_output = []
    for sec_id, meta in CONCEPTS.items():
        if sec_id not in sec_series_map:
            continue

        r_ratio, r_mom, r_vol_r = sec_series_map[sec_id]
        cal_x = (100 + ((r_ratio - cs_med_ratio) / cs_std_ratio) * 2.5).clip(82, 118).round(2)
        cal_y = (100 + ((r_mom - cs_med_mom) / cs_std_mom) * 2.5).clip(82, 118).round(2)

        sec_df = pd.DataFrame({"x": cal_x, "y": cal_y}).dropna().tail(out_days)
        if len(sec_df) < out_days or sec_df.isna().any().any():
            continue

        stocks_output = []
        sec_inst_sum = 0.0
        sec_ft_sum = 0.0

        for c in sec_valid_codes[sec_id]:
            s_df = stock_data[c]
            s_ratio, s_mom, s_vol_r = stock_raw_map[c]
            s_x = (100 + ((s_ratio - stk_med_ratio) / stk_std_ratio) * 2.2).clip(82, 118).round(2)
            s_y = (100 + ((s_mom - stk_med_mom) / stk_std_mom) * 2.2).clip(82, 118).round(2)
            s_rrg = pd.DataFrame({"x": s_x, "y": s_y}).dropna().tail(out_days)

            if len(s_rrg) < out_days or s_rrg.isna().any().any():
                continue

            s_name = name_map.get(c, c)
            turn_val = float(s_df["turnover"].iloc[-1])
            c_inst = inst_meta.get(c, {}).get("inst_net_billion", 0.0)
            c_ft = inst_meta.get(c, {}).get("foreign_trust_net_billion", 0.0)
            sec_inst_sum += c_inst
            sec_ft_sum += c_ft

            stocks_output.append({
                "id": c,
                "name": f"{c} {s_name}",
                "turnover_billion": 0.0 if np.isnan(turn_val) else round(turn_val, 1),
                "vol_ratio": round(float(s_vol_r.iloc[-1]), 2),
                "inst_net_billion": round(c_inst, 2),
                "foreign_trust_net_billion": round(c_ft, 2),
                "trail": s_rrg[["x", "y"]].values.tolist()
            })

        sec_turn_val = float(sec_turn_map[sec_id].iloc[-1])
        sectors_output.append({
            "id": sec_id,
            "name": meta["name"],
            "group": meta["group"],
            "turnover_billion": 0.0 if np.isnan(sec_turn_val) else round(sec_turn_val, 1),
            "vol_ratio": round(float(r_vol_r.iloc[-1]), 2),
            "inst_net_billion": round(sec_inst_sum, 2),
            "foreign_trust_net_billion": round(sec_ft_sum, 2),
            "trail": sec_df[["x", "y"]].values.tolist(),
            "stocks": stocks_output
        })

    sample_trails = [pt for s in sectors_output for pt in s["trail"]]
    unique_pts = {tuple(pt) for pt in sample_trails}
    print(f"【診斷】輸出族群數: {len(sectors_output)} | 獨立座標點數: {len(unique_pts)}")
    if len(unique_pts) <= 5:
        raise RuntimeError("RRG 軌跡計算結果缺乏變異，中止寫入檔案！")

    os.makedirs("data", exist_ok=True)
    result = {"dates": dates, "sectors": sectors_output}
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(f"成功輸出價量籌碼版 data/sectors_49.json，最新日期: {dates[-1]}，共 {len(sectors_output)} 個族群。")


if __name__ == "__main__":
    main()