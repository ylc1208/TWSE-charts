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
        print("TWSE 上市