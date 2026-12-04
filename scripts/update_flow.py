import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_fetcher import load_concepts, fetch_market_data

# 跨族群權值股白名單：計算資金流向消長時，這些大型或跨界指標股只計入其「本業核心族群」，避免稀釋中小型題材的資金動能
CORE_SECTOR_ONLY = {
    "2330": "01_adv_process_fab",     # 台積電只計入先進製程/晶圓代工
    "2454": "07_highspeed_ic",        # 聯發科只計入高速傳輸/IC設計
    "2317": "21_ai_server_odm",       # 鴻海只計入AI伺服器組裝
    "2382": "21_ai_server_odm",       # 廣達只計入AI伺服器組裝
    "3231": "21_ai_server_odm",       # 緯創只計入AI伺服器組裝
    "2308": "24_ai_power_supply",     # 台達電只計入AI電源供應器
    "2301": "24_ai_power_supply",     # 光寶科只計入AI電源供應器
    "2345": "20_networking_switch",   # 智邦只計入網通交換器，不稀釋矽光子
    "3037": "15_abf_substrate",       # 欣興在資金流向中主歸ABF載板
    "1303": "45_petrochem_plastics",  # 南亞主歸塑化，不稀釋CCL
    "3374": "02_adv_packaging",       # 精材主歸先進封裝測試，不稀釋矽光子
}


def generate_money_flow(concepts, bench_close, stock_data, name_map, inst_meta):
    latest_date = bench_close.index[-1].strftime("%Y-%m-%d")

    # 1. 計算所有追蹤個股的去重總成交額（作為全市場分母）
    unique_turn_df = pd.DataFrame({c: df["turnover"].fillna(0) for c, df in stock_data.items()})
    total_tracked_turn = unique_turn_df.sum(axis=1).replace(0, np.nan)

    flow_items = []
    for sec_id, meta in concepts.items():
        # 過濾掉不屬於該族群本業的跨界大型權值股
        valid_codes = [
            c for c in meta["stocks"]
            if c in stock_data and (c not in CORE_SECTOR_ONLY or CORE_SECTOR_ONLY[c] == sec_id)
        ]
        if not valid_codes:
            valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        sec_turn = sum(stock_data[c]["turnover"].fillna(0) for c in valid_codes)
        share_pct = (sec_turn / total_tracked_turn) * 100

        pp_1d = float((share_pct - share_pct.shift(1)).iloc[-1])
        pp_5d = float((share_pct - share_pct.shift(1).rolling(5, min_periods=1).mean()).iloc[-1])
        curr_share = float(share_pct.iloc[-1])
        curr_turn = float(sec_turn.iloc[-1])

        rets = []
        top_stocks = []
        for c in valid_codes:
            s_df = stock_data[c]
            # 優先採用 TWSE / TPEx 官方 API 計算出的真實當日漲跌幅
            s_ret = inst_meta.get(c, {}).get("ret_pct")
            if s_ret is None:
                closes = s_df["close"].dropna()
                if len(closes) >= 2 and float(closes.iloc[-2]) > 0:
                    s_ret = ((float(closes.iloc[-1]) / float(closes.iloc[-2])) - 1.0) * 100
                else:
                    s_ret = 0.0
            rets.append(float(s_ret))

            s_turn = float(s_df["turnover"].iloc[-1])
            s_ft = inst_meta.get(c, {}).get("foreign_trust_net_billion", 0.0)
            top_stocks.append({
                "id": c,
                "name": name_map.get(c, c),
                "ret_pct": round(float(s_ret), 2),
                "turnover_billion": round(s_turn, 1),
                "ft_net_billion": round(s_ft, 2)
            })

        top_stocks.sort(key=lambda x: x["turnover_billion"], reverse=True)
        ret_today = float(np.mean(rets)) if rets else 0.0

        flow_items.append({
            "id": sec_id,
            "name": meta["name"],
            "group": meta["group"],
            "share_pct": 0.0 if np.isnan(curr_share) else round(curr_share, 2),
            "turnover_billion": 0.0 if np.isnan(curr_turn) else round(curr_turn, 1),
            "pp_1d": 0.0 if np.isnan(pp_1d) else round(pp_1d, 2),
            "pp_5d": 0.0 if np.isnan(pp_5d) else round(pp_5d, 2),
            "ret_pct": 0.0 if np.isnan(ret_today) else round(ret_today, 2),
            "top_stocks": top_stocks[:4]
        })

    # 預設依 pp_5d（對比近5日平均資金佔比消長）由高到低排序
    flow_items.sort(key=lambda x: x["pp_5d"], reverse=True)

    os.makedirs("data", exist_ok=True)
    with open("data/money_flow.json", "w", encoding="utf-8") as f:
        json.dump({"date": latest_date, "items": flow_items}, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(f"成功輸出 data/money_flow.json，最新日期: {latest_date}，共 {len(flow_items)} 個族群。")


if __name__ == "__main__":
    concepts, all_codes = load_concepts()
    bench_close, stock_data, name_map, inst_meta = fetch_market_data(all_codes)
    if len(stock_data) < 30:
        raise RuntimeError(f"有效個股僅 {len(stock_data)} 檔，中止更新！")
    generate_money_flow(concepts, bench_close, stock_data, name_map, inst_meta)