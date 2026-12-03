import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_fetcher import load_concepts, fetch_market_data


def generate_money_flow(concepts, bench_close, stock_data, name_map, inst_meta):
    latest_date = bench_close.index[-1].strftime("%Y-%m-%d")

    # 1. 計算所有追蹤個股的「去重」總成交額（避免跨族群股票被重複加總）
    unique_turn_df = pd.DataFrame({c: df["turnover"].fillna(0) for c, df in stock_data.items()})
    total_tracked_turn = unique_turn_df.sum(axis=1).replace(0, np.nan)

    flow_items = []
    for sec_id, meta in concepts.items():
        valid_codes = [c for c in meta["stocks"] if c in stock_data]
        if not valid_codes:
            continue

        sec_turn = sum(stock_data[c]["turnover"].fillna(0) for c in valid_codes)
        share_pct = (sec_turn / total_tracked_turn) * 100

        # 對比前 1 日與前 5 日平均的資金佔比變化 (百分點 pp)
        pp_1d = float((share_pct - share_pct.shift(1)).iloc[-1])
        pp_5d = float((share_pct - share_pct.shift(1).rolling(5, min_periods=1).mean()).iloc[-1])
        curr_share = float(share_pct.iloc[-1])
        curr_turn = float(sec_turn.iloc[-1])

        # 計算族群當日平均漲跌幅
        ret_today = np.mean([float(stock_data[c]["close"].pct_change().iloc[-1]) * 100 for c in valid_codes])

        # 找出該族群今日資金佔比增加最多 / 漲幅最強的前 3 檔代表股
        top_stocks = []
        for c in valid_codes:
            s_df = stock_data[c]
            s_ret = float(s_df["close"].pct_change().iloc[-1]) * 100
            s_turn = float(s_df["turnover"].iloc[-1])
            s_ft = inst_meta.get(c, {}).get("foreign_trust_net_billion", 0.0)
            top_stocks.append({
                "id": c,
                "name": name_map.get(c, c),
                "ret_pct": round(s_ret, 2),
                "turnover_billion": round(s_turn, 1),
                "ft_net_billion": round(s_ft, 2)
            })
        top_stocks.sort(key=lambda x: x["turnover_billion"], reverse=True)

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

    # 預設依 pp_1d（當日資金消長百分點）由高到低排序
    flow_items.sort(key=lambda x: x["pp_1d"], reverse=True)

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