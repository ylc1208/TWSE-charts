import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 載入概念族群清單
with open("concepts_49.json", "r", encoding="utf-8") as f:
    CONCEPTS = json.load(f)

all_codes = sorted(list({code for sec in CONCEPTS.values() for code in sec["stocks"]}))


def get_taiwan_today_str():
    tz_tw = timezone(timedelta(hours=8))
    return datetime.now(tz_tw).strftime("%Y-%m-%d")


def fetch_official_today_snapshot():
    """向證交所與櫃買中心官方 OpenAPI 抓取最新一個交易日的全市場收盤價與成交值（億元）"""
    headers = {"User-Agent": "Mozilla/5.0"}
    today_date = None
    bench_today = None
    stocks_today = {}  # {code: {"close": float, "turnover": float, "name": str}}

    # 1. 抓取加權指數最新收盤 (TWSE FMTQIK)
    try:
        r_idx = requests.get("https://www.twse.com.tw/exchangeReport/FMTQIK?response=json", headers=headers, timeout=15)
        data_idx = r_idx.json().get("data", [])
        if data_idx:
            last_row = data_idx[-1]
            # 民國年轉西元年: e.g. "115/12/02" -> "2026-12-02"
            parts = last_row[0].strip().split("/")
            year = int(parts[0]) + 1911
            today_date = f"{year}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
            bench_today = float(last_row[4].replace(",", ""))
    except Exception as e:
        print("TWSE 加權指數官方 API 抓取異常:", e)

    # 2. 抓取上市個股當日收盤與成交金額 (TWSE STOCK_DAY_ALL)
    try:
        r_twse = requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data", headers=headers, timeout=20)
        for line in r_twse.text.splitlines()[1:]:
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 8:
                code = parts[0].strip()
                name = parts[1].strip()
                try:
                    # 成交金額單位為元 -> 轉為億元
                    turnover_b = float(parts[3].replace(",", "")) / 1e8
                    close_p = float(parts[7].replace(",", ""))
                    if close_p > 0:
                        stocks_today[code] = {"close": close_p, "turnover": turnover_b, "name": name}
                except ValueError:
                    continue
    except Exception as e:
        print("TWSE 上市全市場官方 API 抓取異常:", e)

    # 3. 抓取上櫃個股當日收盤與成交金額 (TPEx dailyQuotes)
    try:
        r_tpex = requests.get("https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?response=json", headers=headers, timeout=20)
        tables = r_tpex.json().get("tables", [])
        if tables:
            for row in tables[0].get("data", []):
                if len(row) >= 10:
                    code = row[0].strip()
                    name = row[1].strip()
                    try:
                        close_p = float(row[2].replace(",", ""))
                        # 上櫃成交金額單位為千元 -> 轉為億元 (/ 1e5)
                        turnover_b = float(row[9].replace(",", "")) / 1e5
                        if close_p > 0:
                            stocks_today[code] = {"close": close_p, "turnover": turnover_b, "name": name}
                    except ValueError:
                        continue
    except Exception as e:
        print("TPEx 上櫃全市場官方 API 抓取異常:", e)

    print(f"官方盤後快照日期: {today_date} | 加權指數: {bench_today} | 取得個股數: {len(stocks_today)}")
    return today_date, bench_today, stocks_today


def fetch_market_data(codes, period="4mo"):
    print(f"開始抓取大盤與 {len(codes)} 檔台股歷史行情...")
    bench_df = yf.download("^TWII", period=period, progress=False)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].dropna()
    bench_close.index = pd.to_datetime(bench_close.index).tz_localize(None)

    tw_list = [f"{c}.TW" for c in codes]
    two_list = [f"{c}.TWO" for c in codes]
    raw_tw = yf.download(tw_list, period=period, group_by="ticker", progress=False, threads=True)
    raw_two = yf.download(two_list, period=period, group_by="ticker", progress=False, threads=True)

    # 取得官方最新盤後快照並補齊時間差
    off_date_str, off_bench, off_stocks = fetch_official_today_snapshot()
    off_ts = pd.to_datetime(off_date_str) if off_date_str else None

    if off_ts is not None and off_bench is not None:
        if off_ts not in bench_close.index or pd.isna(bench_close.loc[off_ts]):
            bench_close.loc[off_ts] = off_bench
            bench_close = bench_close.sort_index()

    stock_data = {}
    for code in codes:
        df = None
        for suffix, raw_pool in [(".TW", raw_tw), (".TWO", raw_two)]:
            ticker = f"{code}{suffix}"
            if ticker in raw_pool.columns.get_level_values(0):
                sub = raw_pool[ticker].dropna(subset=["Close", "Volume"]).copy()
                if len(sub) >= 25:
                    sub.index = pd.to_datetime(sub.index).tz_localize(None)
                    df = sub
                    break

        if df is not None:
            turnover_b = (df["Close"] * df["Volume"]) / 1e8
            s_df = pd.DataFrame({"close": df["Close"], "turnover": turnover_b})

            # 若官方 API 有最新一日資料且 yfinance 尚未更新，直接寫入最新一列
            if off_ts is not None and code in off_stocks:
                s_df.loc[off_ts] = [off_stocks[code]["close"], off_stocks[code]["turnover"]]
                s_df = s_df.sort_index()

            stock_data[code] = s_df.reindex(bench_close.index).ffill()

    name_map = {code: info["name"] for code, info in off_stocks.items()}
    print(f"歷史與最新盤後合併完成，有效個股共 {len(stock_data)} 檔")
    return bench_close, stock_data, name_map


def calc_rrg_trail(target_close: pd.Series, target_turnover: pd.Series,
                   bench_close: pd.Series, bench_turnover: pd.Series,
                   short=5, long=20, out_days=20):
    """計算資金進駐強度 (X) 與 資金推力動能 (Y)"""
    price_rs = (target_close / bench_close) * 100
    turn_share = (target_turnover / bench_turnover.replace(0, np.nan)).fillna(0)
    turn_rs = (turn_share / turn_share.rolling(long).mean().replace(0, np.nan)).fillna(1.0) * 100

    # 綜合強度指標 (70% 價格相對強弱 + 30% 資金比重變化)
    composite_rs = 0.7 * price_rs + 0.3 * turn_rs

    ema_s = composite_rs.ewm(span=short, adjust=False).mean()
    ema_l = composite_rs.ewm(span=long, adjust=False).mean()
    ratio_raw = (ema_s / ema_l) * 100

    std_r = ratio_raw.rolling(long).std().replace(0, np.nan).fillna(1.0)
    rs_ratio = 100 + ((ratio_raw - ratio_raw.rolling(long).mean()) / std_r) * 1.5

    mom_raw = (rs_ratio / rs_ratio.ewm(span=short, adjust=False).mean()) * 100
    std_m = mom_raw.rolling(long).std().replace(0, np.nan).fillna(1.0)
    rs_momentum = 100 + ((mom_raw - mom_raw.rolling(long).mean()) / std_m) * 1.5

    df_out = pd.DataFrame({
        "x": rs_ratio.clip(90, 110).round(2),
        "y": rs_momentum.clip(90, 110).round(2)
    }).dropna()

    return df_out.tail(out_days)


def main():
    bench_close, stock_data, name_map = fetch_market_data(all_codes)

    total_market_turn = sum(df["turnover"] for df in stock_data.values())
    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

    sectors_output = []
    for sec_id, meta in CONCEPTS.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        returns_df = pd.concat([stock_data[c]["close"].pct_change().fillna(0) for c in valid_codes], axis=1)
        sec_ret = returns_df.mean(axis=1)
        sec_index = (1 + sec_ret).cumprod() * 1000
        sec_turn = sum(stock_data[c]["turnover"] for c in valid_codes)

        sec_rrg = calc_rrg_trail(sec_index, sec_turn, bench_close, total_market_turn, out_days=out_days)
        if len(sec_rrg) < out_days:
            continue

        stocks_output = []
        for c in valid_codes:
            s_df = stock_data[c]
            s_rrg = calc_rrg_trail(s_df["close"], s_df["turnover"], bench_close, total_market_turn, out_days=out_days)
            if len(s_rrg) < out_days or s_rrg.isna().any().any():
                continue
            s_name = name_map.get(c, c)
            turn_val = float(s_df["turnover"].iloc[-1])
            stocks_output.append({
                "id": c,
                "name": f"{c} {s_name}",
                "turnover_billion": 0.0 if np.isnan(turn_val) else round(turn_val, 1),
                "trail": s_rrg[["x", "y"]].values.tolist()
            })

        if sec_rrg.isna().any().any():
            continue

        sec_turn_val = float(sec_turn.iloc[-1])
        sectors_output.append({
            "id": sec_id,
            "name": meta["name"],
            "group": meta["group"],
            "turnover_billion": 0.0 if np.isnan(sec_turn_val) else round(sec_turn_val, 1),
            "trail": sec_rrg[["x", "y"]].values.tolist(),
            "stocks": stocks_output
        })

    os.makedirs("data", exist_ok=True)
    result = {"dates": dates, "sectors": sectors_output}
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
    print(f"成功輸出合法 JSON data/sectors_49.json，最新日期: {dates[-1]}，共 {len(sectors_output)} 個族群。")


if __name__ == "__main__":
    main()