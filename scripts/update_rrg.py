import json
import os
import time
import numpy as np
import pandas as pd
import yfinance as yf

# 載入概念族群清單
with open("concepts_49.json", "r", encoding="utf-8") as f:
    CONCEPTS = json.load(f)

# 收集所有不重複股票代號
all_codes = set()
for sec in CONCEPTS.values():
    all_codes.update(sec["stocks"])
all_codes = sorted(list(all_codes))

def resolve_tickers(codes):
    """將台股代號對應為 Yahoo Finance 格式 (.TW 或 .TWO)"""
    tw_tickers = [f"{c}.TW" for c in codes]
    two_tickers = [f"{c}.TWO" for c in codes]
    return tw_tickers, two_tickers

def fetch_market_data(codes, period="4mo"):
    print(f"開始抓取大盤與 {len(codes)} 檔台股歷史行情...")
    bench_df = yf.download("^TWII", period=period, progress=False)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].dropna()

    tw_list, two_list = resolve_tickers(codes)
    # 批次下載上市與上櫃
    raw_tw = yf.download(tw_list, period=period, group_by="ticker", progress=False, threads=True)
    raw_two = yf.download(two_list, period=period, group_by="ticker", progress=False, threads=True)

    stock_data = {}
    for code in codes:
        df = None
        for suffix, raw_pool in [(".TW", raw_tw), (".TWO", raw_two)]:
            ticker = f"{code}{suffix}"
            if ticker in raw_pool.columns.get_level_values(0):
                sub = raw_pool[ticker].dropna(subset=["Close", "Volume"])
                if len(sub) >= 30:
                    df = sub
                    break
        if df is not None:
            # 估算成交金額 (億元) = 收盤價 * 成交股數 / 1e8
            turnover_b = (df["Close"] * df["Volume"]) / 1e8
            stock_data[code] = pd.DataFrame({
                "close": df["Close"],
                "turnover": turnover_b
            }).reindex(bench_close.index).ffill()

    print(f"成功取得 {len(stock_data)} 檔有效歷史資料")
    return bench_close, stock_data

def calc_rrg_trail(target_close: pd.Series, target_turnover: pd.Series,
                   bench_close: pd.Series, bench_turnover: pd.Series,
                   short=5, long=20, out_days=20):
    """計算資金進駐強度 (X) 與 資金推力動能 (Y)"""
    # 1. 相對價格強度 + 相對資金佔比結合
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

    # 2. 資金推力動能 (Y軸)
    mom_raw = (rs_ratio / rs_ratio.ewm(span=short, adjust=False).mean()) * 100
    std_m = mom_raw.rolling(long).std().replace(0, np.nan).fillna(1.0)
    rs_momentum = 100 + ((mom_raw - mom_raw.rolling(long).mean()) / std_m) * 1.5

    df_out = pd.DataFrame({
        "x": rs_ratio.clip(90, 110).round(2),
        "y": rs_momentum.clip(90, 110).round(2)
    }).dropna()

    return df_out.tail(out_days)

def get_stock_names_map():
    """從證交所與櫃買中心取得股票中文簡稱對照表"""
    import requests
    name_map = {}
    try:
        r1 = requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data", timeout=15)
        for line in r1.text.splitlines()[1:]:
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 2:
                name_map[parts[0]] = parts[1]
    except Exception as e:
        print("TWSE 名稱抓取略過:", e)

    try:
        r2 = requests.get("https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?response=json", timeout=15)
        tables = r2.json().get("tables", [])
        if tables:
            for row in tables[0].get("data", []):
                if len(row) >= 2:
                    name_map[row[0].strip()] = row[1].strip()
    except Exception as e:
        print("TPEx 名稱抓取略過:", e)
    return name_map

def main():
    bench_close, stock_data = fetch_market_data(all_codes)
    name_map = get_stock_names_map()

    # 計算全樣本總成交金額作為市場資金基準
    total_market_turn = sum(df["turnover"] for df in stock_data.values())
    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

    sectors_output = []
    for sec_id, meta in CONCEPTS.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        # 合成等權重族群指數 & 加總族群成交金額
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
            # 個股對比大盤基準
            s_rrg = calc_rrg_trail(s_df["close"], s_df["turnover"], bench_close, total_market_turn, out_days=out_days)
            if len(s_rrg) < out_days:
                continue
            s_name = name_map.get(c, c)
            stocks_output.append({
                "id": c,
                "name": f"{c} {s_name}",
                "turnover_billion": round(float(s_df["turnover"].iloc[-1]), 1),
                "trail": s_rrg[["x", "y"]].values.tolist()
            })

        sectors_output.append({
            "id": sec_id,
            "name": meta["name"],
            "group": meta["group"],
            "turnover_billion": round(float(sec_turn.iloc[-1]), 1),
            "trail": sec_rrg[["x", "y"]].values.tolist(),
            "stocks": stocks_output
        })

    os.makedirs("data", exist_ok=True)
    result = {"dates": dates, "sectors": sectors_output}
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"成功輸出 data/sectors_49.json，共 {len(sectors_output)} 個族群。")

if __name__ == "__main__":
    main()