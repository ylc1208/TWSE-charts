import json
import logging
import os
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

with open("concepts_49.json", "r", encoding="utf-8") as f:
    CONCEPTS = json.load(f)

all_codes = sorted(list({code for sec in CONCEPTS.values() for code in sec["stocks"]}))

BUILTIN_NAMES = {
    "1101": "台泥", "1102": "亞泥", "1301": "台塑", "1303": "南亞", "1312": "國喬",
    "1314": "中石化", "1319": "東陽", "1326": "台化", "1503": "士電", "1504": "東元",
    "1513": "中興電", "1514": "亞力", "1519": "華城", "1522": "堤維西", "1524": "耿鼎",
    "1536": "和大", "1560": "中砂", "1590": "亞德客-KY", "1605": "華新", "1608": "華榮",
    "1609": "大亞", "1618": "合機", "1717": "長興", "1760": "寶齡富錦", "1773": "勝一",
    "1795": "美時", "1802": "台玻", "1815": "富喬", "2002": "中鋼", "2006": "東和鋼鐵",
    "2014": "中鴻", "2027": "大成鋼", "2031": "新光鋼", "2034": "允強", "2049": "上銀",
    "2059": "川湖", "2201": "裕隆", "2207": "和泰車", "2208": "台船", "2301": "光寶科",
    "2303": "聯電", "2308": "台達電", "2313": "華通", "2317": "鴻海", "2324": "仁寶",
    "2327": "國巨", "2330": "台積電", "2337": "旺宏", "2340": "台亞", "2344": "華邦電",
    "2345": "智邦", "2353": "宏碁", "2356": "英業達", "2357": "華碩", "2359": "所羅門",
    "2368": "金像電", "2375": "凱美", "2376": "技嘉", "2377": "微星", "2379": "瑞昱",
    "2382": "廣達", "2383": "台光電", "2395": "研華", "2404": "漢唐", "2408": "南亞科",
    "2409": "友達", "2412": "中華電", "2421": "建準", "2436": "偉詮電", "2449": "京元電子",
    "2454": "聯發科", "2464": "盟立", "2467": "志聖", "2481": "強茂", "2492": "華新科",
    "2501": "國建", "2520": "冠德", "2542": "興富發", "2548": "華固", "2603": "長榮",
    "2605": "新興", "2606": "裕民", "2609": "陽明", "2610": "華航", "2612": "中航",
    "2615": "萬海", "2618": "長榮航", "2634": "漢翔", "2637": "慧洋-KY", "2641": "正德",
    "2645": "長榮航太", "2646": "星宇航空", "2707": "晶華", "2727": "王品", "2731": "雄獅",
    "2801": "彰銀", "2812": "台中銀", "2834": "臺企銀", "2855": "統一證", "2880": "華南金",
    "2881": "富邦金", "2882": "國泰金", "2883": "凱基金", "2884": "玉山金", "2885": "元大金",
    "2886": "兆豐金", "2887": "台新金", "2890": "永豐金", "2891": "中信金", "2892": "第一金",
    "3003": "健和興", "3004": "豐達科", "3006": "晶豪科", "3008": "大立光", "3016": "嘉晶",
    "3017": "奇鋐", "3019": "亞光", "3022": "威強電", "3023": "信邦", "3029": "零壹",
    "3032": "偉訓", "3034": "聯詠", "3035": "智原", "3037": "欣興", "3042": "晶技",
    "3044": "健鼎", "3045": "台灣大", "3059": "華晶科", "3062": "建漢", "3081": "聯亞",
    "3131": "弘塑", "3163": "波若威", "3189": "景碩", "3211": "順達", "3227": "原相",
    "3231": "緯創", "3234": "眾達-KY", "3260": "威剛", "3324": "雙鴻", "3338": "泰碩",
    "3363": "上詮", "3374": "精材", "3406": "玉晶光", "3413": "京鼎", "3441": "聯一光",
    "3443": "創意", "3450": "聯鈞", "3481": "群創", "3491": "昇達科", "3504": "揚明光",
    "3529": "力旺", "3532": "台勝科", "3533": "嘉澤", "3552": "同致", "3563": "牧德",
    "3576": "聯合再生", "3583": "辛耘", "3596": "智易", "3624": "光頡", "3653": "健策",
    "3661": "世芯-KY", "3665": "貿聯-KY", "3675": "德微", "3680": "家登", "3693": "營邦",
    "3704": "合勤控", "3707": "漢磊", "3708": "上緯投控", "3711": "日月光投控", "3714": "富采",
    "3715": "定穎投控", "4105": "東洋", "4107": "邦特", "4128": "中天", "4137": "麗豐-KY",
    "4162": "智擎", "4163": "鐿鈦", "4541": "晟田", "4562": "全球傳動", "4576": "大銀微系統",
    "4583": "台灣精銳", "4743": "合一", "4749": "新應材", "4772": "台特化", "4904": "遠傳",
    "4908": "前鼎", "4931": "新盛力", "4938": "和碩", "4953": "緯軟", "4958": "臻鼎-KY",
    "4966": "譜瑞-KY", "4967": "十銓", "4968": "立積", "4973": "廣穎", "4979": "華星光",
    "5234": "達興材料", "5269": "祥碩", "5284": "jpp-KY", "5289": "宜鼎", "5309": "系統電",
    "5347": "世界", "5388": "中磊", "5425": "台半", "5426": "振發", "5443": "均豪",
    "5457": "宣德", "5469": "瀚宇博", "5483": "中美晶", "5522": "遠雄", "5536": "聖暉*",
    "5608": "四維航", "5876": "上海商銀", "5880": "合庫金", "6005": "群益證", "6104": "創惟",
    "6116": "彩晶", "6117": "迎廣", "6121": "新普", "6125": "廣運", "6138": "茂達",
    "6147": "頎邦", "6153": "嘉聯益", "6166": "凌華", "6168": "宏齊", "6173": "信昌電",
    "6182": "合晶", "6187": "萬潤", "6196": "帆宣", "6197": "佳必琪", "6209": "今國光",
    "6213": "聯茂", "6214": "精誠", "6215": "和椿", "6216": "居易", "6223": "旺矽",
    "6230": "尼得科超眾", "6239": "力成", "6274": "台燿", "6279": "胡連", "6282": "康舒",
    "6285": "啟碁", "6412": "群電", "6414": "樺漢", "6415": "矽力*-KY", "6442": "光聖",
    "6443": "元晶", "6446": "藥華藥", "6451": "訊芯-KY", "6472": "保瑞", "6488": "環球晶",
    "6505": "台塑化", "6510": "精測", "6515": "穎崴", "6531": "愛普*", "6547": "高端疫苗",
    "6579": "研揚", "6605": "帝寶", "6643": "M31", "6667": "信紘科", "6669": "緯穎",
    "6683": "雍智科技", "6689": "伊雲谷", "6690": "安碁資訊", "6752": "叡揚", "6770": "力積電",
    "6781": "AES-KY", "6782": "視陽", "6806": "森崴能源", "7711": "永擎", "8027": "鈦昇",
    "8028": "昇陽半導體", "8033": "雷虎", "8039": "台虹", "8042": "金山電", "8046": "南電",
    "8069": "元太", "8081": "致新", "8088": "品安", "8114": "振樺電", "8210": "勤誠",
    "8261": "富鼎", "8271": "宇瞻", "8299": "群聯", "8358": "金居", "8374": "羅昇",
    "8436": "大江", "8936": "國統", "8996": "高力", "9958": "世紀鋼"
}


def fetch_official_today_snapshot():
    headers = {"User-Agent": "Mozilla/5.0"}
    today_date = None
    bench_today = None
    stocks_today = {}

    try:
        r_idx = requests.get("https://www.twse.com.tw/exchangeReport/FMTQIK?response=json", headers=headers, timeout=15)
        data_idx = r_idx.json().get("data", [])
        if data_idx:
            last_row = data_idx[-1]
            parts = last_row[0].strip().split("/")
            year = int(parts[0]) + 1911
            today_date = f"{year}-{parts[1].zfill(2)}-{parts[2].zfill(2)}"
            bench_today = float(last_row[4].replace(",", ""))
    except Exception as e:
        print("TWSE 加權指數官方 API 抓取異常:", e)

    try:
        r_twse = requests.get("https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data", headers=headers, timeout=20)
        for line in r_twse.text.splitlines()[1:]:
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 8:
                code = parts[0].strip()
                name = parts[1].strip()
                try:
                    turnover_b = float(parts[3].replace(",", "")) / 1e8
                    close_p = float(parts[7].replace(",", ""))
                    if close_p > 0:
                        stocks_today[code] = {"close": close_p, "turnover": turnover_b, "name": name, "market": "TW"}
                except ValueError:
                    continue
    except Exception as e:
        print("TWSE 上市全市場官方 API 抓取異常:", e)

    try:
        r_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=20)
        for item in r_tpex.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            name = str(item.get("CompanyName", "")).strip()
            try:
                close_p = float(str(item.get("Close", "0")).replace(",", ""))
                turnover_b = float(str(item.get("TransactionAmount", "0")).replace(",", "")) / 1e8
                if close_p > 0 and code:
                    stocks_today[code] = {"close": close_p, "turnover": turnover_b, "name": name, "market": "TWO"}
            except ValueError:
                continue
    except Exception as e:
        print("TPEx 上櫃 OpenAPI 抓取異常:", e)

    print(f"官方盤後快照日期: {today_date} | 加權指數: {bench_today} | 取得個股數: {len(stocks_today)}")
    return today_date, bench_today, stocks_today


def fetch_yahoo_chart_direct(symbol, range_str="1y"):
    """直接呼叫 Yahoo Finance v8 Chart API（比 yf.download 批量抓更不容易被阻擋）"""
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
    print(f"開始抓取大盤與 {len(codes)} 檔台股波段行情...")
    off_date_str, off_bench, off_stocks = fetch_official_today_snapshot()
    off_ts = pd.to_datetime(off_date_str).normalize() if off_date_str else None

    # 1. 抓取大盤加權指數（優先 yf.download，失敗改用 Yahoo v8 Chart API）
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

    print(f"大盤歷史有效天數: {len(bench_close)} | 區間: {bench_close.index.min() if len(bench_close) else 'N/A'} ~ {bench_close.index.max() if len(bench_close) else 'N/A'}")
    if len(bench_close) < 60:
        raise RuntimeError(f"大盤加權指數歷史資料不足（僅 {len(bench_close)} 筆）！")

    if off_ts is not None and off_bench is not None and off_ts >= bench_close.index.max():
        bench_close.loc[off_ts] = off_bench
        bench_close = bench_close.sort_index()

    # 2. 批量抓取個股歷史
    tw_list = [f"{c}.TW" for c in codes if off_stocks.get(c, {}).get("market") != "TWO"]
    two_list = [f"{c}.TWO" for c in codes if off_stocks.get(c, {}).get("market") != "TW"]

    raw_tw = yf.download(tw_list, period=period, group_by="ticker", progress=False, threads=True) if tw_list else pd.DataFrame()
    raw_two = yf.download(two_list, period=period, group_by="ticker", progress=False, threads=True) if two_list else pd.DataFrame()

    name_map = dict(BUILTIN_NAMES)
    for code, info in off_stocks.items():
        if info.get("name"):
            name_map[code] = info["name"]

    stock_data = {}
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

        # 若批量 yf.download 漏抓或被擋，改用單檔 v8 Chart API 補抓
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

            # 改用 inner/outer 聯集對齊後再依 bench_close 索引截取，避免日期差一天全變 NaN
            combined_idx = bench_close.index.union(s_df.index).sort_values()
            aligned = s_df.reindex(combined_idx).ffill().reindex(bench_close.index)
            if aligned["close"].dropna().nunique() > 10:
                stock_data[code] = aligned

    print(f"有效個股共 {len(stock_data)} 檔（其中 v8 Chart 直抓補齊 {direct_count} 檔）")
    return bench_close, stock_data, name_map


def calc_raw_rs_series(target_close: pd.Series, bench_close: pd.Series, short=10, long=40):
    price_rs = (target_close / bench_close) * 100
    ema_s = price_rs.ewm(span=short, adjust=False).mean()
    ema_l = price_rs.ewm(span=long, adjust=False).mean()
    raw_ratio = ((ema_s / ema_l) - 1.0) * 100
    smooth_ratio = raw_ratio.ewm(span=4, adjust=False).mean()
    raw_mom = (smooth_ratio - smooth_ratio.shift(5)) * 1.5
    smooth_mom = raw_mom.ewm(span=4, adjust=False).mean()
    return smooth_ratio, smooth_mom


def main():
    bench_close, stock_data, name_map = fetch_market_data(all_codes, period="1y")

    if len(stock_data) < 30:
        raise RuntimeError(f"有效個股僅 {len(stock_data)} 檔，中止更新！")

    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

    stock_raw_map = {}
    for code, s_df in stock_data.items():
        s_ratio, s_mom = calc_raw_rs_series(s_df["close"], bench_close)
        stock_raw_map[code] = (s_ratio, s_mom)

    all_stk_ratios_df = pd.DataFrame({c: val[0] for c, val in stock_raw_map.items()})
    all_stk_moms_df = pd.DataFrame({c: val[1] for c, val in stock_raw_map.items()})

    stk_med_ratio = all_stk_ratios_df.median(axis=1)
    stk_std_ratio = all_stk_ratios_df.std(axis=1).replace(0, np.nan).fillna(1.0)
    stk_med_mom = all_stk_moms_df.median(axis=1)
    stk_std_mom = all_stk_moms_df.std(axis=1).replace(0, np.nan).fillna(1.0)

    sec_series_map = {}
    sec_turn_map = {}
    sec_valid_codes = {}

    for sec_id, meta in CONCEPTS.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        ret_df = pd.DataFrame({c: stock_data[c]["close"].pct_change().fillna(0) for c in valid_codes})
        turn_df = pd.DataFrame({c: stock_data[c]["turnover"].shift(1).fillna(0) for c in valid_codes})
        weights = turn_df.div(turn_df.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(valid_codes))

        sec_ret = (ret_df * weights).sum(axis=1)
        sec_index = (1 + sec_ret).cumprod() * 1000
        sec_turn = sum(stock_data[c]["turnover"].fillna(0) for c in valid_codes)

        r_ratio, r_mom = calc_raw_rs_series(sec_index, bench_close)
        sec_series_map[sec_id] = (r_ratio, r_mom)
        sec_turn_map[sec_id] = sec_turn
        sec_valid_codes[sec_id] = valid_codes

    all_ratios_df = pd.DataFrame({sid: val[0] for sid, val in sec_series_map.items()})
    all_moms_df = pd.DataFrame({sid: val[1] for sid, val in sec_series_map.items()})

    print("【診斷】all_ratios_df 非空筆數:", all_ratios_df.dropna(how="all").shape, "標準差末值:", round(float(all_ratios_df.std(axis=1).iloc[-1]), 4))

    cs_med_ratio = all_ratios_df.median(axis=1)
    cs_std_ratio = all_ratios_df.std(axis=1).replace(0, np.nan).fillna(1.0)
    cs_med_mom = all_moms_df.median(axis=1)
    cs_std_mom = all_moms_df.std(axis=1).replace(0, np.nan).fillna(1.0)

    sectors_output = []
    for sec_id, meta in CONCEPTS.items():
        if sec_id not in sec_series_map:
            continue

        r_ratio, r_mom = sec_series_map[sec_id]
        cal_x = (100 + ((r_ratio - cs_med_ratio) / cs_std_ratio) * 2.5).clip(82, 118).round(2)
        cal_y = (100 + ((r_mom - cs_med_mom) / cs_std_mom) * 2.5).clip(82, 118).round(2)

        sec_df = pd.DataFrame({"x": cal_x, "y": cal_y}).dropna().tail(out_days)
        if len(sec_df) < out_days or sec_df.isna().any().any():
            continue

        stocks_output = []
        for c in sec_valid_codes[sec_id]:
            s_df = stock_data[c]
            s_ratio, s_mom = stock_raw_map[c]
            s_x = (100 + ((s_ratio - stk_med_ratio) / stk_std_ratio) * 2.2).clip(82, 118).round(2)
            s_y = (100 + ((s_mom - stk_med_mom) / stk_std_mom) * 2.2).clip(82, 118).round(2)
            s_rrg = pd.DataFrame({"x": s_x, "y": s_y}).dropna().tail(out_days)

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

        sec_turn_val = float(sec_turn_map[sec_id].iloc[-1])
        sectors_output.append({
            "id": sec_id,
            "name": meta["name"],
            "group": meta["group"],
            "turnover_billion": 0.0 if np.isnan(sec_turn_val) else round(sec_turn_val, 1),
            "trail": sec_df[["x", "y"]].values.tolist(),
            "stocks": stocks_output
        })

    sample_trails = [pt for s in sectors_output for pt in s["trail"]]
    unique_pts = {tuple(pt) for pt in sample_trails}
    print(f"【診斷】輸出族群數: {len(sectors_output)} | 獨立座標點數: {len(unique_pts)}")
    if len(unique_pts) <= 5:
        raise RuntimeError("RRG 軌跡計算結果缺乏變異（疑似全為 100.0），中止寫入檔案！")

    os.makedirs("data", exist_ok=True)
    result = {"dates": dates, "sectors": sectors_output}
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(f"成功輸出橫截面 Z-Score 展開版 data/sectors_49.json，最新日期: {dates[-1]}，共 {len(sectors_output)} 個族群。")


if __name__ == "__main__":
    main()