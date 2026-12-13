import os
import sys
import json
import gzip
import csv
import io
import re
import urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent.resolve()
FUTURES_KEYS_FILE = SCRIPT_DIR / "futures_keys.json"
POSITION_FILE = SCRIPT_DIR / "live_pairs_positions.json"
TRADES_CSV = SCRIPT_DIR / "live_pairs_trades.csv"

# ANSI Colors
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BOLD = "\033[1m"
RESET = "\033[0m"


def calculate_zerodha_futures_costs(qty_a, entry_a, exit_a, qty_b, entry_b, exit_b, pos_val):
    """
    Exact NSE Futures statutory & Zerodha charges for a 4-leg round-trip pair trade:
      - Brokerage: Rs. 20/order x 4 orders = Rs. 80.00
      - STT: 0.02% on Sell-side turnover
      - Exchange Txn (NSE): 0.0019% on total turnover
      - SEBI Charges: 0.0001% on total turnover
      - Stamp Duty: 0.002% on Buy-side turnover
      - GST: 18% on (Brokerage + Exchange Txn + SEBI)
    """
    if pos_val == 1:  # Long A / Short B
        buy_turnover = (qty_a * entry_a) + (qty_b * exit_b)
        sell_turnover = (qty_b * entry_b) + (qty_a * exit_a)
    else:             # Short A / Long B
        sell_turnover = (qty_a * entry_a) + (qty_b * exit_b)
        buy_turnover = (qty_b * entry_b) + (qty_a * exit_a)

    total_turnover = buy_turnover + sell_turnover
    brokerage = 80.0
    stt = sell_turnover * 0.0002
    exch_txn = total_turnover * 0.000019
    sebi = total_turnover * 0.000001
    stamp = buy_turnover * 0.00002
    gst = (brokerage + exch_txn + sebi) * 0.18
    return brokerage + stt + exch_txn + sebi + stamp + gst


def fetch_latest_active_futures():
    """Downloads Upstox instrument master and finds nearest active monthly futures."""
    url = 'https://assets.upstox.com/market-quote/instruments/exchange/complete.csv.gz'
    print(f"{CYAN}[ROLLOVER] Downloading latest Upstox instrument master...{RESET}")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as resp:
        data = io.BytesIO(resp.read())

    now = datetime.now()
    today = now.strftime('%Y-%m-%d')
    after_expiry_cut = (now.hour > 15) or (now.hour == 15 and now.minute >= 15)
    futures = {}

    with gzip.open(data, 'rt', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['instrument_type'] == 'FUTSTK' and row['exchange'] == 'NSE_FO':
                ts = row['tradingsymbol']
                m = re.match(r'^(.+?)(\d{2}[A-Z]{3}FUT)$', ts)
                if m:
                    sym = m.group(1)
                    exp = row['expiry']
                    # After 15:15 on expiry day, roll forward to strictly future expiry
                    valid = (exp > today) if after_expiry_cut else (exp >= today)
                    if valid:
                        if sym not in futures:
                            futures[sym] = []
                        futures[sym].append({
                            'key': row['instrument_key'],
                            'expiry': exp,
                            'lot': int(row['lot_size']),
                            'symbol': ts
                        })

    out = {}
    for s, contracts in futures.items():
        contracts.sort(key=lambda x: x['expiry'])
        out[s] = contracts[0]

    with open(FUTURES_KEYS_FILE, "w") as f:
        json.dump(out, f, indent=4)

    print(f"{GREEN}[ROLLOVER] Successfully updated {FUTURES_KEYS_FILE} with active contracts.{RESET}")
    return out


def get_active_futures_map():
    """Reads futures_keys.json; refreshes only when expired (past today, or expiry day >= 15:15)."""
    now = datetime.now()
    today = now.strftime('%Y-%m-%d')
    after_expiry_cut = (now.hour > 15) or (now.hour == 15 and now.minute >= 15)
    need_refresh = False

    if not FUTURES_KEYS_FILE.exists():
        need_refresh = True
    else:
        try:
            with open(FUTURES_KEYS_FILE, 'r') as f:
                data = json.load(f)
            if not data:
                need_refresh = True
            for _, details in data.items():
                exp = details.get('expiry', '2000-01-01')
                if (exp < today) or (exp == today and after_expiry_cut):
                    need_refresh = True
                    break
        except Exception:
            need_refresh = True

    if need_refresh:
        return fetch_latest_active_futures()
    with open(FUTURES_KEYS_FILE, 'r') as f:
        return json.load(f)


def square_off_expired_positions(positions, pairs_config, fetcher=None, lots_per_leg=1):
    """
    Checks all open positions against their stored contract expiry (falling back to pair config).
    If past expiry or on expiry day >= 15:15, squares off and logs with exact Zerodha costs.
    """
    now = datetime.now()
    today_str = now.strftime('%Y-%m-%d')
    is_expiry_close_time = (now.hour > 15) or (now.hour == 15 and now.minute >= 15)

    positions_modified = False

    for pair_name, pos_data in list(positions.items()):
        pos_val = pos_data.get("position", 0)
        if pos_val == 0:
            continue

        pair_cfg = pairs_config.get(pair_name)
        if not pair_cfg:
            continue

        expiry_date = pos_data.get("expiry") or pair_cfg.get("expiry", "2000-01-01")
        is_expired = (today_str > expiry_date) or (today_str == expiry_date and is_expiry_close_time)

        if is_expired:
            print(f"\n{YELLOW}{BOLD}[EXPIRY AUTO-SQUAREOFF]{RESET} Position in {BOLD}{pair_name}{RESET} reached expiry ({expiry_date})! Squaring off...")

            exit_price_a = pos_data["entry_price_a"]
            exit_price_b = pos_data["entry_price_b"]

            if fetcher:
                try:
                    keys_str = f"{pair_cfg['key_a']},{pair_cfg['key_b']}"
                    quote_data = fetcher.get_quote(keys_str)
                    data = quote_data.get("data", {}) or {}
                    key_a_colon = pair_cfg['key_a'].replace("|", ":")
                    key_b_colon = pair_cfg['key_b'].replace("|", ":")
                    for k, v in data.items():
                        tok = v.get("instrument_token", "")
                        lp = float(v.get("last_price", 0.0) or 0.0)
                        if lp > 0:
                            if tok == pair_cfg['key_a'] or key_a_colon in k:
                                exit_price_a = lp
                            elif tok == pair_cfg['key_b'] or key_b_colon in k:
                                exit_price_b = lp
                except Exception:
                    pass

            qty_a = lots_per_leg * pair_cfg.get('lot_a', 1)
            qty_b = lots_per_leg * pair_cfg.get('lot_b', 1)

            if pos_val == 1:
                pnl_a = qty_a * (exit_price_a - pos_data['entry_price_a'])
                pnl_b = qty_b * (pos_data['entry_price_b'] - exit_price_b)
                trade_type = "LONG_SPREAD (EXPIRY_CLOSE)"
            else:
                pnl_a = qty_a * (pos_data['entry_price_a'] - exit_price_a)
                pnl_b = qty_b * (exit_price_b - pos_data['entry_price_b'])
                trade_type = "SHORT_SPREAD (EXPIRY_CLOSE)"

            gross_pnl = pnl_a + pnl_b
            entry_val = (qty_a * pos_data['entry_price_a']) + (qty_b * pos_data['entry_price_b'])
            costs = calculate_zerodha_futures_costs(
                qty_a, pos_data['entry_price_a'], exit_price_a,
                qty_b, pos_data['entry_price_b'], exit_price_b,
                pos_val
            )
            net_pnl = gross_pnl - costs
            pnl_pct = (net_pnl / entry_val) * 100 if entry_val > 0 else 0.0

            exit_spread = np.log(exit_price_a) - np.log(exit_price_b)
            exit_time_str = now.strftime("%Y-%m-%d %H:%M:%S")

            file_exists = TRADES_CSV.exists()
            with open(TRADES_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["pair", "type", "entry_time", "exit_time", "entry_price_a", "entry_price_b", "exit_price_a", "exit_price_b", "entry_spread", "exit_spread", "pnl_pct", "expiry_a", "expiry_b"])
                writer.writerow([
                    pair_name, trade_type, pos_data["entry_time"], exit_time_str,
                    pos_data["entry_price_a"], pos_data["entry_price_b"],
                    exit_price_a, exit_price_b,
                    pos_data["entry_spread"], exit_spread, f"{pnl_pct:.2f}",
                    expiry_date, expiry_date
                ])

            print(f"  Closed {pair_name}: Net PnL = Rs. {net_pnl:+.2f} ({pnl_pct:+.2f}%) logged to tradebook.")

            positions[pair_name] = {
                "position": 0,
                "entry_price_a": 0.0,
                "entry_price_b": 0.0,
                "entry_spread": 0.0,
                "entry_time": "",
                "expiry": pair_cfg.get("expiry", ""),
                "cooldown_until": pos_data.get("cooldown_until", "")
            }
            positions_modified = True

    if positions_modified:
        with open(POSITION_FILE, 'w') as f:
            json.dump(positions, f, indent=4)
        print(f"{GREEN}[EXPIRY AUTO-SQUAREOFF] All expired positions reset to FLAT.{RESET}\n")


def sync_pairs_config(pairs_config):
    """
    Checks PAIRS config and updates expired or stale keys with active futures.
    Returns the refreshed PAIRS dictionary and whether it changed.
    """
    now = datetime.now()
    today = now.strftime('%Y-%m-%d')
    after_expiry_cut = (now.hour > 15) or (now.hour == 15 and now.minute >= 15)
    active_futures = get_active_futures_map()

    updated = False
    for pair_name, cfg in pairs_config.items():
        sym_a = cfg['symbol_a']
        sym_b = cfg['symbol_b']
        current_exp = cfg.get('expiry', '2000-01-01')

        need_sync = (current_exp < today) or (current_exp == today and after_expiry_cut)
        if sym_a in active_futures and sym_b in active_futures:
            target_exp = active_futures[sym_a]['expiry']
            if need_sync or cfg.get('key_a') != active_futures[sym_a]['key'] or current_exp != target_exp:
                new_a = active_futures[sym_a]
                new_b = active_futures[sym_b]
                cfg['key_a'] = new_a['key']
                cfg['key_b'] = new_b['key']
                cfg['lot_a'] = new_a['lot']
                cfg['lot_b'] = new_b['lot']
                cfg['expiry'] = new_a['expiry']
                print(f"{CYAN}[ROLLOVER] {pair_name} synced to expiry {new_a['expiry']} (Keys: {new_a['key']}, {new_b['key']}){RESET}")
                updated = True

    return pairs_config, updated


if __name__ == "__main__":
    print("Running manual futures rollover check...")
    get_active_futures_map()
    print("Done.")
