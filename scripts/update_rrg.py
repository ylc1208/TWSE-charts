import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_fetcher import load_concepts, fetch_market_data


def calc_vol_price_rs_series(target_close: pd.Series, target_turnover: pd.Series,
                             bench_close: pd.Series, window=20):
    price_rs = (target_close / bench_close) * 100
    rs_ma20 = price_rs.rolling(window, min_periods=5).mean()
    raw_ratio = ((price_rs / rs_ma20) - 1.0) * 100
    smooth_ratio = raw_ratio.ewm(span=2, adjust=False).mean()

    turn_ma3 = target_turnover.rolling(3, min_periods=1).mean()
    turn_ma20 = target_turnover.rolling(window, min_periods=5).mean().replace(0, np.nan)
    vol_ratio = (turn_ma3 / turn_ma20).fillna(1.0).clip(0.5, 2.5)

    rs_slope_3d = smooth_ratio - smooth_ratio.shift(3)
    vol_weight = np.where(
        rs_slope_3d > 0,
        np.sqrt(vol_ratio),
        np.where(vol_ratio > 1.2, np.sqrt(vol_ratio), 1.0)
    )
    weighted_mom = pd.Series(rs_slope_3d * vol_weight, index=smooth_ratio.index)
    smooth_mom = weighted_mom.ewm(span=2, adjust=False).mean()

    return smooth_ratio, smooth_mom, vol_ratio


def generate_rrg(concepts, bench_close, stock_data, name_map, inst_meta):
    out_days = 20
    dates = [d.strftime("%Y-%m-%d") for d in bench_close.index[-out_days:]]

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

    sec_series_map = {}
    sec_turn_map = {}
    sec_valid_codes = {}

    for sec_id, meta in concepts.items():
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
    for sec_id, meta in concepts.items():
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
    if len({tuple(pt) for pt in sample_trails}) <= 5:
        raise RuntimeError("RRG 軌跡計算結果缺乏變異，中止寫入檔案！")

    os.makedirs("data", exist_ok=True)
    with open("data/sectors_49.json", "w", encoding="utf-8") as f:
        json.dump({"dates": dates, "sectors": sectors_output}, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(f"成功輸出 data/sectors_49.json，最新日期: {dates[-1]}，共 {len(sectors_output)} 個族群。")


if __name__ == "__main__":
    concepts, all_codes = load_concepts()
    bench_close, stock_data, name_map, inst_meta = fetch_market_data(all_codes)
    if len(stock_data) < 30:
        raise RuntimeError(f"有效個股僅 {len(stock_data)} 檔，中止更新！")
    generate_rrg(concepts, bench_close, stock_data, name_map, inst_meta)