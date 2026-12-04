import json
import os
import re
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def load_concepts(path="data/concepts_49.json"):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    concepts = {}
    all_codes = set()
    for item in raw:
        sec_id = item["id"]
        stocks = [str(s).strip() for s in item.get("stocks", [])]
        concepts[sec_id] = {
            "id": sec_id,
            "name": item["name"],
            "group": item.get("group", "未分類"),
            "stocks": stocks
        }
        all_codes.update(stocks)
    return concepts, sorted(all_codes)


def parse_num(val):
    if val is None:
        return 0.0
    s = str(val).replace(",", "").replace("+", "").replace(" ", "").strip()
    if s in ("", "-", "--", "---", "N/A", "NaN", "None", "X0.00"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_roc_date(roc_str):
    roc_str = str(roc_str).strip()
    if re.match(r"^\d{8}$", roc_str):
        return f"{roc_str[:4]}-{roc_str[4:6]}-{roc_str[6:8]}"
    m = re.match(r"^(\d{2,3})[/\-](\d{1,2})[/\-](\d{1,2})$", roc_str)
    if m:
        year = int(m.group(1)) + 1911
        return f"{year:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None


def fetch_official_today_snapshot():
    """
    直接向證交所 (TWSE) 與櫃買中心 (TPEx) OpenAPI 取得最新交易日收盤價、成交金額、官方漲跌幅、三大法人買賣超。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
    }
    official_date = None
    stocks_today = {}

    # 1. 大盤加權指數最新日期 (TWSE FMTQIK)
    try:
        r_idx = requests.get("https://www.twse.com.tw/exchangeReport/FMTQIK?response=json", headers=headers, timeout=15)
        data_idx = r_idx.json()
        if data_idx.get("stat") == "OK" and data_idx.get("data"):
            official_date = parse_roc_date(data_idx["data"][-1][0])
    except Exception as e:
        print("TWSE FMTQIK 日期查詢異常:", e)

    # 2. 上市個股行情 (TWSE STOCK_DAY_ALL)
    try:
        r_twse = requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data", headers=headers, timeout=20)
        for line in r_twse.text.splitlines()[1:]:
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 9:
                code = parts[0].strip()
                name = parts[1].strip()
                turnover_b = parse_num(parts[3]) / 1e8
                close_p = parse_num(parts[7])
                diff_p = parse_num(parts[8])
                prev_close = close_p - diff_p
                ret_pct = ((diff_p / prev_close) * 100) if prev_close > 0 else 0.0
                if close_p > 0:
                    stocks_today[code] = {
                        "close": close_p,
                        "turnover": turnover_b,
                        "ret_pct": round(ret_pct, 2),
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
            diff_p = parse_num(item.get("Change"))
            prev_close = close_p - diff_p
            ret_pct = ((diff_p / prev_close) * 100) if prev_close > 0 else 0.0
            turnover_b = parse_num(item.get("TransactionAmount")) / 1e8
            if close_p > 0 and code:
                stocks_today[code] = {
                    "close": close_p,
                    "turnover": turnover_b,
                    "ret_pct": round(ret_pct, 2),
                    "name": name,
                    "market": "TWO",
                    "inst_net_shares": 0.0,
                    "ft_net_shares": 0.0
                }
    except Exception as e:
        print("TPEx 上櫃 OpenAPI 抓取異常:", e)

    # 4. 上市三大法人買賣超 (TWSE T86)
    if official_date:
        ymd = official_date.replace("-", "")
        try:
            r_t86 = requests.get(
                f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json",
                headers=headers, timeout=20
            )
            j_t86 = r_t86.json()
            if j_t86.get("stat") == "OK" and j_t86.get("data"):
                for row in j_t86["data"]:
                    code = str(row[0]).strip()
                    if code in stocks_today:
                        foreign_net = parse_num(row[4])
                        trust_net = parse_num(row[10])
                        total_inst = parse_num(row[-1])
                        stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                        stocks_today[code]["inst_net_shares"] = total_inst
        except Exception as e:
            print("TWSE T86 三大法人 API 抓取異常:", e)

        # 5. 上櫃三大法人買賣超 (TPEx OpenAPI)
        try:
            r_tpex_inst = requests.get(
                "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading",
                headers=headers, timeout=20
            )
            for item in r_tpex_inst.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                if code in stocks_today:
                    foreign_net = parse_num(item.get("ForeignInvestorsIncludeMainlandAreaInvestorsNetBuySellShares"))
                    trust_net = parse_num(item.get("SecuritiesInvestmentTrustCompaniesNetBuySellShares"))
                    total_inst = parse_num(item.get("TotalNetBuySellShares"))
                    stocks_today[code]["ft_net_shares"] = foreign_net + trust_net
                    stocks_today[code]["inst_net_shares"] = total_inst
        except Exception as e:
            print("TPEx 三大法人 OpenAPI 抓取異常:", e)

    return official_date, stocks_today


def fetch_market_data(codes, lookback_days=220):
    """
    混合架構：
    - 歷史 220 天區間由 yfinance 批次下載建立基線
    - 最新交易日以 TWSE / TPEx 官方 API 數據覆寫補齊（含官方漲跌幅、三大法人買賣超）
    """
    official_date, official_today = fetch_official_today_snapshot()
    print(f"TWSE/TPEx 官方最新交易日: {official_date}，取得 {len(official_today)} 檔官方行情")

    end_dt = datetime.now() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_days)

    bench_df = yf.download("^TWII", start=start_dt, end=end_dt, auto_adjust=True, progress=False)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_close = bench_df["Close"].iloc[:, 0].dropna()
    else:
        bench_close = bench_df["Close"].dropna()
    bench_close.index = pd.to_datetime(bench_close.index).tz_localize(None).normalize()
    bench_close = bench_close[~bench_close.index.duplicated(keep="last")]

    if official_date:
        off_ts = pd.to_datetime(official_date)
        if off_ts not in bench_close.index:
            bench_close.loc[off_ts] = float(bench_close.iloc[-1])
            bench_close = bench_close.sort_index()

    tickers_tw = [f"{c}.TW" for c in codes]
    tickers_two = [f"{c}.TWO" for c in codes]

    raw_tw = yf.download(tickers_tw, start=start_dt, end=end_dt, auto_adjust=True, group_by="ticker", threads=True, progress=False)
    raw_two = yf.download(tickers_two, start=start_dt, end=end_dt, auto_adjust=True, group_by="ticker", threads=True, progress=False)

    stock_data = {}
    name_map = {}
    inst_meta = {}

    for code in codes:
        df_sub = None
        for suffix, raw_pool in [(".TW", raw_tw), (".TWO", raw_two)]:
            tk = f"{code}{suffix}"
            try:
                if isinstance(raw_pool.columns, pd.MultiIndex) and tk in raw_pool.columns.get_level_values(0):
                    cand = raw_pool[tk].dropna(subset=["Close"])
                    if len(cand) >= 15:
                        df_sub = cand.copy()
                        break
            except Exception:
                continue

        if df_sub is not None:
            df_sub.index = pd.to_datetime(df_sub.index).tz_localize(None).normalize()
            df_sub = df_sub[~df_sub.index.duplicated(keep="last")]
            s_df = pd.DataFrame(index=bench_close.index)
            s_df["close"] = df_sub["Close"].reindex(bench_close.index).ffill()
            vol = df_sub["Volume"].reindex(bench_close.index).fillna(0)
            s_df["turnover"] = (s_df["close"] * vol) / 1e8

            if code in official_today and official_date:
                off_ts = pd.to_datetime(official_date)
                snap = official_today[code]
                s_df.loc[off_ts, "close"] = snap["close"]
                s_df.loc[off_ts, "turnover"] = snap["turnover"]
                name_map[code] = snap["name"]
                inst_b = (snap["inst_net_shares"] * snap["close"]) / 1e8
                ft_b = (snap["ft_net_shares"] * snap["close"]) / 1e8
                inst_meta[code] = {
                    "ret_pct": snap.get("ret_pct", 0.0),
                    "inst_net_billion": round(inst_b, 2),
                    "foreign_trust_net_billion": round(ft_b, 2)
                }
            else:
                name_map[code] = code
                closes = s_df["close"].dropna()
                fallback_ret = ((float(closes.iloc[-1]) / float(closes.iloc[-2])) - 1.0) * 100 if len(closes) >= 2 else 0.0
                inst_meta[code] = {
                    "ret_pct": round(fallback_ret, 2),
                    "inst_net_billion": 0.0,
                    "foreign_trust_net_billion": 0.0
                }

            if s_df["close"].dropna().shape[0] >= 15:
                stock_data[code] = s_df

    return bench_close, stock_data, name_map, inst_meta