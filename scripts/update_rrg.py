import json
import logging
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# 屏蔽 yfinance 冗餘警告
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# 載入概念族群清單
with open("concepts_49.json", "r", encoding="utf-8") as f:
    CONCEPTS = json.load(f)

all_codes = sorted(list({code for sec in CONCEPTS.values() for code in sec["stocks"]}))

# 內建完整成分股中文名稱備援字典（確保半夜或官方 API 維護時 100% 顯示中文名稱）
BUILTIN_NAMES = {
    "1101": "台泥", "1102": "亞泥", "1301": "台塑", "1303": "南亞", "1312": "國喬",
    "1319": "東陽", "1326": "台化", "1503": "士電", "1504": "東元", "1513": "中興電",
    "1514": "亞力", "1519": "華城", "1522": "堤維西", "1524": "耿鼎", "1536": "和大",
    "1560": "中砂", "1590": "亞德客-KY", "1605": "華新", "1608": "華榮", "1609": "大亞",
    "1618": "合機", "1717": "長興", "1760": "寶齡富錦", "1773": "勝一", "1795": "美時",
    "1802": "台玻", "1815": "富喬", "2002": "中鋼", "2006": "東和鋼鐵", "2014": "中鴻",
    "2027": "大成鋼", "2031": "新光鋼", "2049": "上銀", "2059": "川湖", "2201": "裕隆",
    "2207": "和泰車", "2301": "光寶科", "2303": "聯電", "2308": "台達電", "2313": "華通",
    "2317": "鴻海", "2324": "仁寶", "2327": "國巨", "2330": "台積電", "2337": "旺宏",
    "2340": "台亞", "2344": "華邦電", "2345": "智邦", "2353": "宏碁", "2356": "英業達",
    "2357": "華碩", "2359": "所羅門", "2368": "金像電", "2375": "凱美", "2376": "技嘉",
    "2377": "微星", "2379": "瑞昱", "2382": "廣達", "2383": "台光電", "2395": "研華",
    "2404": "漢唐", "2408": "南亞科", "2409": "友達", "2412": "中華電", "2421": "建準",
    "2436": "偉詮電", "2449": "京元電子", "2454": "聯發科", "2464": "盟立", "2467": "志聖",
    "2481": "強茂", "2492": "華新科", "2501": "國建", "2520": "冠德", "2542": "興富發",
    "2603": "長榮", "2605": "新興", "2606": "裕民", "2609": "陽明", "2610": "華航",
    "2612": "中航", "2615": "萬海", "2618": "長榮航", "2634": "漢翔", "2637": "慧洋-KY",
    "2645": "長榮航太", "2646": "星宇航空", "2727": "王品", "2731": "雄獅", "2801": "彰銀",
    "2812": "台中銀", "2834": "臺企銀", "2855": "統一證", "2881": "富邦金", "2882": "國泰金",
    "2884": "玉山金", "2885": "元大金", "2886": "兆豐金", "2891": "中信金", "2892": "第一金",
    "3003": "健和興", "3004": "豐達科", "3006": "晶豪科", "3008": "大立光", "3016": "嘉晶",
    "3017": "奇鋐", "3019": "亞光", "3022": "威強電", "3023": "信邦", "3029": "零壹",
    "3032": "偉訓", "3034": "聯詠", "3035": "智原", "3037": "欣興", "3042": "晶技",
    "3044": "健鼎", "3045": "台灣大", "3059": "華晶科", "3081": "聯亞", "3131": "弘塑",
    "3163": "波若威", "3189": "景碩", "3211": "順達", "3227": "原相", "3231": "緯創",
    "3234": "眾達-KY", "3260": "威剛", "3324": "雙鴻", "3338": "泰碩", "3363": "上詮",
    "3374": "精材", "3406": "玉晶光", "3413": "京鼎", "3443": "創意", "3450": "聯鈞",
    "3481": "群創", "3491": "昇達科", "3504": "揚明光", "3529": "力旺", "3532": "台勝科",
    "3533": "嘉澤", "3563": "牧德", "3583": "辛耘", "3596": "智易", "3653": "健策",
    "3661": "世芯-KY", "3665": "貿聯-KY", "3675": "德微", "3680": "家登", "3693": "營邦",
    "3704": "合勤控", "3707": "漢磊", "3708": "上緯投控", "3711": "日月光投控", "3714": "富采",
    "3715": "定穎投控", "4105": "東洋", "4107": "邦特", "4137": "麗豐-KY", "4162": "智擎",
    "4541": "晟田", "4562": "全球傳動", "4576": "大銀微系統", "4583": "台灣精銳", "4743": "合一",
    "4749": "新應材", "4772": "台特化", "4904": "遠傳", "4908": "前鼎", "4931": "新盛力",
    "4938": "和碩", "4958": "臻鼎-KY", "4966": "譜瑞-KY", "4967": "十銓", "4979": "華星光",
    "5234": "達興材料", "5269": "祥碩", "5284": "jpp-KY", "5289": "宜鼎", "5309": "系統電",
    "5347": "世界", "5388": "中磊", "5425": "台半", "5443": "均豪", "5457": "宣德",
    "5469": "瀚宇博", "5483": "中美晶", "5522": "遠雄", "5536": "聖暉*", "5608": "四維航",
    "5880": "合庫金", "6005": "群益證", "6116": "彩晶", "6117": "迎廣", "6121": "新普",
    "6125": "廣運", "6138": "茂達", "6147": "頎邦", "6153": "嘉聯益", "6166": "凌華",
    "6173": "信昌電", "6182": "合晶", "6187": "萬潤", "6196": "帆宣", "6197": "佳必琪",
    "6209": "今國光", "6213": "聯茂", "6214": "精誠", "6215": "和椿", "6223": "旺矽",
    "6230": "尼得科超眾", "6239": "力成", "6274": "台燿", "6279": "胡連", "6282": "康舒",
    "6285": "啟碁", "6412": "群電", "6414": "樺漢", "6415": "矽力*-KY", "6442": "光聖",
    "6443": "元晶", "6446": "藥華藥", "6451": "訊芯-KY", "6472": "保瑞", "6488": "環球晶",
    "6505": "台塑化", "6510": "精測", "6515": "穎崴", "6531": "愛普*", "6547": "高端疫苗",
    "6605": "帝寶", "6643": "M31", "6667": "信紘科", "6669": "緯穎", "6683": "雍智科技",
    "6690": "安碁資訊", "6752": "叡揚", "6770": "力積電", "6781": "AES-KY", "6782": "視陽",
    "6806": "森崴能源", "7711": "永擎", "8027": "鈦昇", "8028": "昇陽半導體", "8033": "雷虎",
    "8039": "台虹", "8042": "金山電", "8046": "南電", "8069": "元太", "8081": "致新",
    "8088": "品安", "8114": "振樺電", "8210": "勤誠", "8261": "富鼎", "8271": "宇瞻",
    "8299": "群聯", "8358": "金居", "8374": "羅昇", "8436": "大江", "8936": "國統",
    "8996": "高力", "9958": "世紀鋼"
}


def fetch_official_today_snapshot():
    """向證交所與櫃買中心官方 OpenAPI 抓取最新一個交易日的全市場收盤價、成交值（億元）與市場別"""
    headers = {"User-Agent": "Mozilla/5.0"}
    today_date = None
    bench_today = None
    stocks_today = {}  # {code: {"close": float, "turnover": float, "name": str, "market": "TW"|"TWO"}}

    # 1. 抓取加權指數最新收盤 (TWSE FMTQIK)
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

    # 2. 抓取上市個股 (TWSE STOCK_DAY_ALL)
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

    # 3. 抓取上櫃個股 (TPEx OpenAPI 官方標準端點，結構最穩定)
    try:
        r_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", headers=headers, timeout=20)
        for item in r_tpex.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            name = str(item.get("CompanyName", "")).strip()
            try:
                close_p = float(str(item.get("Close", "0")).replace(",", ""))
                # TPEx OpenAPI 成交金額(TransactionAmount)單位為元 -> 轉為億元
                turnover_b = float(str(item.get("TransactionAmount", "0")).replace(",", "")) / 1e8
                if close_p > 0 and code:
                    stocks_today[code] = {"close": close_p, "turnover": turnover_b, "name": name, "market": "TWO"}
            except ValueError:
                continue
    except Exception as e:
        print("TPEx 上櫃 OpenAPI 抓取異常:", e)

    print(f"官方盤後快照日期: {today_date} | 加權指數: {bench_today} | 取得個股數: {len(stocks_today)}")
    return today_date, bench_today, stocks_today


def fetch_market_data(codes, period="6mo"):
    print(f"開始抓取大盤與 {len(codes)} 檔台股波段行情...")
    # 先抓官方快照，順便精準分流上市(.TW)與上櫃(.TWO)
    off_date_str, off_bench, off_stocks = fetch_official_today_snapshot()
    off_ts = pd.to_datetime(off_date_str) if off_date_str else None

    bench_df = yf.download("^TWII", period=period, progress=False, auto_adjust=True)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].dropna()
    bench_close.index = pd.to_datetime(bench_close.index).tz_localize(None)

    if off_ts is not None and off_bench is not None:
        if off_ts not in bench_close.index or pd.isna(bench_close.loc[off_ts]):
            bench_close.loc[off_ts] = off_bench
            bench_close = bench_close.sort_index()

    # 依據官方回傳市場別精準分流，未知市場別才兩邊都試
    tw_list = [f"{c}.TW" for c in codes if off_stocks.get(c, {}).get("market") != "TWO"]
    two_list = [f"{c}.TWO" for c in codes if off_stocks.get(c, {}).get("market") != "TW"]

    raw_tw = yf.download(tw_list, period=period, group_by="ticker", progress=False, threads=True) if tw_list else pd.DataFrame()
    raw_two = yf.download(two_list, period=period, group_by="ticker", progress=False, threads=True) if two_list else pd.DataFrame()

    # 合併名稱字典：內建字典為基底 -> 官方 API 最新名稱覆蓋（同步公司更名）
    name_map = dict(BUILTIN_NAMES)
    for code, info in off_stocks.items():
        if info.get("name"):
            name_map[code] = info["name"]

    stock_data = {}
    for code in codes:
        df = None
        for suffix, raw_pool in [(".TW", raw_tw), (".TWO", raw_two)]:
            if raw_pool.empty:
                continue
            ticker = f"{code}{suffix}"
            if ticker in raw_pool.columns.get_level_values(0):
                sub = raw_pool[ticker].dropna(subset=["Close", "Volume"]).copy()
                if len(sub) >= 45:
                    sub.index = pd.to_datetime(sub.index).tz_localize(None)
                    df = sub
                    break

        if df is not None:
            turnover_b = (df["Close"] * df["Volume"]) / 1e8
            s_df = pd.DataFrame({"close": df["Close"], "turnover": turnover_b})

            if off_ts is not None and code in off_stocks:
                s_df.loc[off_ts] = [off_stocks[code]["close"], off_stocks[code]["turnover"]]
                s_df = s_df.sort_index()

            stock_data[code] = s_df.reindex(bench_close.index).ffill()

    print(f"歷史與最新盤後合併完成，有效個股共 {len(stock_data)} 檔")
    return bench_close, stock_data, name_map

def calc_raw_rs_series(target_close: pd.Series, bench_close: pd.Series, short=10, long=40):
    """計算單一標的相對於大盤的平滑趨勢線與動能斜率（未經橫截面校正前）"""
    price_rs = (target_close / bench_close) * 100
    ema_s = price_rs.ewm(span=short, adjust=False).mean()
    ema_l = price_rs.ewm(span=long, adjust=False).mean()
    # 趨勢強度 (百分比偏離)
    raw_ratio = ((ema_s / ema_l) - 1.0) * 100
    smooth_ratio = raw_ratio.ewm(span=4, adjust=False).mean()
    # 動能斜率 (近 5 日趨勢變化速度)
    raw_mom = (smooth_ratio - smooth_ratio.shift(5)) * 1.5
    smooth_mom = raw_mom.ewm(span=4, adjust=False).mean()
    return smooth_ratio, smooth_mom

def calc_rrg_trail(target_close: pd.Series, target_turnover: pd.Series,
                   bench_close: pd.Series, bench_turnover: pd.Series,
                   short=10, long=40, out_days=20):
    """正統穩健版 RRG：固定比例相對強弱 + 平滑動能斜率（消除單日暴衝與鋸齒）"""
    # 1. 純價格相對強弱 (Price RS)
    price_rs = (target_close / bench_close) * 100

    # 2. 趨勢強度 (RS-Ratio / X軸)：10日均線相對於40日均線的百分比偏離，再做5日平滑
    ema_s = price_rs.ewm(span=short, adjust=False).mean()
    ema_l = price_rs.ewm(span=long, adjust=False).mean()
    raw_ratio = 100 + ((ema_s / ema_l) - 1) * 100 * 0.8
    rs_ratio = raw_ratio.ewm(span=5, adjust=False).mean()

    # 3. 推力動能 (RS-Momentum / Y軸)：直接衡量 X 軸近 5 個交易日的推進速度，再做5日平滑
    raw_mom = 100 + (rs_ratio - rs_ratio.shift(5)) * 1.6
    rs_momentum = raw_mom.ewm(span=5, adjust=False).mean()

    df_out = pd.DataFrame({
        "x": rs_ratio.clip(90, 110).round(2),
        "y": rs_momentum.clip(90, 110).round(2)
    }).dropna()

    return df_out.tail(out_days)


def main():
    bench_close, stock_data, name_map = fetch_market_data(all_codes, period="1y")

    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

    # 第一階段：先計算各族群合成指數與原始 RS 序列
    sec_series_map = {}
    sec_turn_map = {}
    sec_valid_codes = {}

    for sec_id, meta in CONCEPTS.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        ret_df = pd.concat([stock_data[c]["close"].pct_change().fillna(0) for c in valid_codes], axis=1)
        turn_df = pd.concat([stock_data[c]["turnover"].shift(1).fillna(0) for c in valid_codes], axis=1)
        weights = turn_df.div(turn_df.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(valid_codes))

        sec_ret = (ret_df * weights).sum(axis=1)
        sec_index = (1 + sec_ret).cumprod() * 1000
        sec_turn = sum(stock_data[c]["turnover"] for c in valid_codes)

        r_ratio, r_mom = calc_raw_rs_series(sec_index, bench_close)
        sec_series_map[sec_id] = (r_ratio, r_mom)
        sec_turn_map[sec_id] = sec_turn
        sec_valid_codes[sec_id] = valid_codes

    # 橫截面校準：每日扣除 49 族群的中位數（濾除大盤共同波動的同質化干擾）
    all_ratios_df = pd.DataFrame({sid: val[0] for sid, val in sec_series_map.items()})
    all_moms_df = pd.DataFrame({sid: val[1] for sid, val in sec_series_map.items()})
    market_median_ratio = all_ratios_df.median(axis=1)
    market_median_mom = all_moms_df.median(axis=1)

    sectors_output = []
    for sec_id, meta in CONCEPTS.items():
        if sec_id not in sec_series_map:
            continue

        r_ratio, r_mom = sec_series_map[sec_id]
        # 扣除全市場中位數後以 100 為中心展開（比例尺 1.2 倍）
        cal_x = (100 + (r_ratio - market_median_ratio) * 1.2).clip(90, 110).round(2)
        cal_y = (100 + (r_mom - market_median_mom) * 1.4).clip(90, 110).round(2)

        sec_df = pd.DataFrame({"x": cal_x, "y": cal_y}).dropna().tail(out_days)
        if len(sec_df) < out_days or sec_df.isna().any().any():
            continue

        # 計算該族群內成分股的軌跡（同樣扣除市場中位數基準，方便直接與族群對比）
        stocks_output = []
        for c in sec_valid_codes[sec_id]:
            s_df = stock_data[c]
            s_ratio, s_mom = calc_raw_rs_series(s_df["close"], bench_close)
            s_x = (100 + (s_ratio - market_median_ratio) * 1.0).clip(90, 110).round(2)
            s_y = (100 + (s_mom - market_median_mom) * 1.2).clip(90, 110).round(2)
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

    os.makedirs("data", exist_ok=True)
    result = {"dates": dates, "sectors": sectors_output}
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
    print(f"成功輸出橫截面校準版 data/sectors_49.json，最新日期: {dates[-1]}，共 {len(sectors_output)} 個族群。")


if __name__ == "__main__":
    main()