import json
import logging
import os
import sys
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 確保能匯入同目錄或根目錄的 stocks.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stocks import BUILTIN_NAMES

logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def load_concepts(path="concepts_49.json"):
    with open(path, "r", encoding="utf-8") as f:
        concepts = json.load(f)
    all_codes = sorted(list({code for sec in concepts.values() for code in sec["stocks"]}))
    return concepts, all_codes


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

    # 4. 上市三大法人買賣超日報 (TWSE T86)
    if today_date:
        ymd = today_date.replace("-", "")
        try:
            r_t86 = requests.get(
                f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json",
                headers=headers,
                timeout=20
            )
            for row in r_t86.json().get("data", []):
                if len(row) >= 19:
                    code = row[0].strip()
                    if code in stocks_today:
                        foreign_net = parse_num(row[4]) + parse_num(row[7])
                        trust_net = parse_num(row[10])
                        stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                        stocks_today[code]["inst_net_shares"] = parse_num(row[18])
        except Exception as e:
            print("TWSE T86 三大法人 API 抓取異常:", e)

    # 5. 上櫃三大法人買賣超日報 (TPEx OpenAPI)
    try:
        r_tpex_inst = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading", headers=headers, timeout=20)
        for item in r_tpex_inst.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            if code in stocks_today:
                foreign_net = parse_num(item.get("ForeignInvestorsIncludeMainlandAreaInvestorsNetBuySellShares"))
                trust_net = parse_num(item.get("SecuritiesInvestmentTrustCompaniesNetBuySellShares"))
                stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                stocks_today[code]["inst_net_shares"] = parse_num(item.get("TotalNetBuySellShares"))
    except Exception as e:
        print("TPEx 三大法人 OpenAPI 抓取異常:", e)

    print(f"官方盤後快照日期: {today_date} | 加權指數: {bench_today} | 取得個股數: {len(stocks_today)}")
    return today_date, bench_today, stocks_today


def fetch_yahoo_chart_direct(symbol, range_str="1y"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"range": range_str, "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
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