import os
import sys
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Setup path to import UpstoxFetcher (local or external fallback)
try:
    from fetcher import UpstoxFetcher
    HAS_UPSTOX = True
except ImportError:
    UPSTOX_DIR = Path("E:/Trading_Agents/nifty_mcp_upstox")
    if str(UPSTOX_DIR) not in sys.path and UPSTOX_DIR.exists():
        sys.path.insert(0, str(UPSTOX_DIR))
    try:
        from fetcher import UpstoxFetcher
        HAS_UPSTOX = True
    except ImportError:
        HAS_UPSTOX = False

from rollover_engine import (
    calculate_zerodha_futures_costs,
    square_off_expired_positions,
    sync_pairs_config,
)

# Strategy Parameters (Validated across 65 trading days under real Zerodha taxes + 2.0-3.5 bps slippage)
BAR_INTERVAL = "60min"     # Hourly bars (fetched via 30minute Upstox candles + live intraday tick)
WINDOW = 50                # 50 hourly bars (~7.5 trading days rolling lookback)
ENTRY_Z = 2.0              # Enter mean-reversion spread at +/- 2.0 Z-Score
MAX_ENTRY_Z = 4.0          # Do not open new trades on extreme gap spikes already near STOP_Z
EXIT_Z = 0.2               # Exit near mean reversion (Long Z >= -0.2 / Short Z <= +0.2)
STOP_Z = 4.5               # Hard Z-Score breakdown stop-loss
MAX_LOSS_INR = -15000.0    # Hard per-trade Rupee MTM stop-loss (after Zerodha statutory taxes)
TRAIL_ARM_INR = 5000.0     # Arm trailing profit lock once Net MTM reaches +Rs. 5,000
TRAIL_KEEP_PCT = 0.60      # Lock at least 60% of peak Net MTM once armed (max 40% pullback)
MIN_CORR = 0.40            # Minimum 50-hour rolling return correlation required to enter
MAX_SPREAD_BPS = 5.0       # Max allowed live Bid-Ask spread per leg (5 bps = 0.05%) for new entries
COOLDOWN_MINS = 120        # 2-hour cooldown after a stop-loss exit on that pair
LOTS_PER_LEG = 1           # Trade 1 lot of futures per leg

SCRIPT_DIR = Path(__file__).parent.resolve()
POSITION_FILE = SCRIPT_DIR / "live_pairs_positions.json"
TRADES_CSV = SCRIPT_DIR / "live_pairs_trades.csv"

# ANSI Terminal Colors
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
RED = "\033[31m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"

# Stock Pairs Map (synced dynamically on startup via rollover_engine.sync_pairs_config)
PAIRS = {
    "PFC-REC": {
        "symbol_a": "PFC", "symbol_b": "RECLTD",
        "key_a": "NSE_FO|59080", "key_b": "NSE_FO|59096",
        "lot_a": 1300, "lot_b": 1575, "expiry": "2026-12-29"
    },
    "TCS-INFY": {
        "symbol_a": "TCS", "symbol_b": "INFY",
        "key_a": "NSE_FO|59132", "key_b": "NSE_FO|59001",
        "lot_a": 225, "lot_b": 400, "expiry": "2026-12-29"
    },
    "ICICI-HDFC": {
        "symbol_a": "ICICIBANK", "symbol_b": "HDFCBANK",
        "key_a": "NSE_FO|58989", "key_b": "NSE_FO|58979",
        "lot_a": 700, "lot_b": 650, "expiry": "2026-12-29"
    },
    "TATASTEEL-JSW": {
        "symbol_a": "TATASTEEL", "symbol_b": "JSWSTEEL",
        "key_a": "NSE_FO|59131", "key_b": "NSE_FO|59009",
        "lot_a": 2750, "lot_b": 675, "expiry": "2026-12-29"
    },
    "BOB-CANBK": {
        "symbol_a": "BANKBARODA", "symbol_b": "CANBK",
        "key_a": "NSE_FO|58918", "key_b": "NSE_FO|58932",
        "lot_a": 2925, "lot_b": 6750, "expiry": "2026-12-29"
    },
    "NTPC-POWERGRID": {
        "symbol_a": "NTPC", "symbol_b": "POWERGRID",
        "key_a": "NSE_FO|59055", "key_b": "NSE_FO|59090",
        "lot_a": 1500, "lot_b": 1900, "expiry": "2026-12-29"
    },
    "HEROMOTO-BAJAJ": {
        "symbol_a": "HEROMOTOCO", "symbol_b": "BAJAJ-AUTO",
        "key_a": "NSE_FO|58981", "key_b": "NSE_FO|58910",
        "lot_a": 150, "lot_b": 75, "expiry": "2026-12-29"
    },
    "AXIS-KOTAK": {
        "symbol_a": "AXISBANK", "symbol_b": "KOTAKBANK",
        "key_a": "NSE_FO|58909", "key_b": "NSE_FO|59015",
        "lot_a": 625, "lot_b": 2000, "expiry": "2026-12-29"
    }
}


def is_market_open(now=None):
    """True during NSE regular F&O hours (Mon-Fri, 09:15:00 - 15:30:59 IST)."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hhmmss = now.hour * 10000 + now.minute * 100 + now.second
    return 91500 <= hhmmss <= 153059


def is_entry_window_open(now=None):
    """True during safe new-entry window (Mon-Fri, 09:20:00 - 15:15:00 IST)."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hhmmss = now.hour * 10000 + now.minute * 100 + now.second
    return 92000 <= hhmmss <= 151500


def log_pairs_trade(pair, pos_type, entry_time, exit_time, entry_a, entry_b, exit_a, exit_b, entry_spread, exit_spread, pnl_pct, expiry_override=None):
    expiry = expiry_override or PAIRS.get(pair, {}).get('expiry', '2026-12-29')
    file_exists = TRADES_CSV.exists()
    with open(TRADES_CSV, "a", newline="") as f:
        import csv
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["pair", "type", "entry_time", "exit_time", "entry_price_a", "entry_price_b", "exit_price_a", "exit_price_b", "entry_spread", "exit_spread", "pnl_pct", "expiry_a", "expiry_b"])
        writer.writerow([pair, pos_type, entry_time, exit_time, entry_a, entry_b, exit_a, exit_b, entry_spread, exit_spread, f"{pnl_pct:.2f}", expiry, expiry])


def save_positions(positions):
    """Save active pairs trading positions to JSON file."""
    with open(POSITION_FILE, 'w') as f:
        json.dump(positions, f, indent=4)


def load_positions():
    """Load active pairs trading positions from JSON file."""
    positions = {}
    if POSITION_FILE.exists():
        try:
            with open(POSITION_FILE, 'r') as f:
                positions = json.load(f)
        except Exception:
            pass

    updated = False
    for pair, cfg in PAIRS.items():
        if pair not in positions:
            positions[pair] = {
                "position": 0,
                "entry_price_a": 0.0,
                "entry_price_b": 0.0,
                "entry_spread": 0.0,
                "entry_time": "",
                "expiry": cfg.get("expiry", ""),
                "cooldown_until": "",
                "peak_net_inr": 0.0
            }
            updated = True
        else:
            if "cooldown_until" not in positions[pair]:
                positions[pair]["cooldown_until"] = ""
                updated = True
            if "peak_net_inr" not in positions[pair]:
                positions[pair]["peak_net_inr"] = 0.0
                updated = True
            if "expiry" not in positions[pair] or (positions[pair]["position"] == 0 and positions[pair]["expiry"] != cfg.get("expiry", "")):
                positions[pair]["expiry"] = cfg.get("expiry", "")
                updated = True

    if updated:
        save_positions(positions)

    return positions


def _extract_quote_metrics(quote_obj):
    """Extract last_price, best bid, best ask, and bid-ask spread in bps from Upstox quote object."""
    ltp = float(quote_obj.get("last_price", 0.0) or 0.0)
    depth = quote_obj.get("depth", {}) or {}
    buys = depth.get("buy", []) or []
    sells = depth.get("sell", []) or []
    bid = float(buys[0].get("price", 0.0) or 0.0) if buys else 0.0
    ask = float(sells[0].get("price", 0.0) or 0.0) if sells else 0.0
    if bid > 0 and ask > bid:
        mid = (bid + ask) / 2.0
        spread_bps = ((ask - bid) / mid) * 10000.0
    else:
        spread_bps = 999.0
    return ltp, bid, ask, spread_bps


def fetch_pair_quotes(fetcher, pair_config):
    """Fetch live LTP and orderbook bid/ask quotes for both legs in the pair."""
    keys_str = f"{pair_config['key_a']},{pair_config['key_b']}"
    quote_data = fetcher.get_quote(keys_str)
    data = quote_data.get("data", {}) or {}

    qa = None
    qb = None
    key_a_colon = pair_config['key_a'].replace("|", ":")
    key_b_colon = pair_config['key_b'].replace("|", ":")

    for k, v in data.items():
        tok = v.get("instrument_token", "")
        if tok == pair_config['key_a'] or key_a_colon in k:
            qa = v
        elif tok == pair_config['key_b'] or key_b_colon in k:
            qb = v

    ltp_a, bid_a, ask_a, sbps_a = _extract_quote_metrics(qa or {})
    ltp_b, bid_b, ask_b, sbps_b = _extract_quote_metrics(qb or {})
    return {
        "price_a": ltp_a, "bid_a": bid_a, "ask_a": ask_a, "spread_bps_a": sbps_a,
        "price_b": ltp_b, "bid_b": bid_b, "ask_b": ask_b, "spread_bps_b": sbps_b,
    }


def fetch_pair_prices(fetcher, pair_config):
    """Fetch live LTP prices for both stocks in the pair."""
    try:
        q = fetch_pair_quotes(fetcher, pair_config)
        return q["price_a"], q["price_b"]
    except Exception as e:
        try:
            qa = fetcher.get_option_quote(pair_config['key_a'])
            qb = fetcher.get_option_quote(pair_config['key_b'])
            price_a = qa.price if qa else 0.0
            price_b = qb.price if qb else 0.0
            return price_a, price_b
        except Exception as e_fallback:
            raise Exception(f"Failed to fetch live prices: {e} | Fallback: {e_fallback}")


def get_live_pairs_metrics(fetcher, pair_name, pair_config):
    """
    Fetches 30m historical candles (days=28), resamples to 60min bars (preserving live intraday),
    pulls live quotes + bid/ask depth, and computes rolling mean, std, zscore, correlation, and liquidity gate.
    """
    df_a = fetcher.get_historical(pair_config['key_a'], "30minute", days=28)
    df_b = fetcher.get_historical(pair_config['key_b'], "30minute", days=28)

    if df_a.empty or df_b.empty:
        raise Exception("Failed to fetch historical data.")

    df_a_clean = df_a[['timestamps', 'close']].rename(columns={'close': 'close_a'})
    df_b_clean = df_b[['timestamps', 'close']].rename(columns={'close': 'close_b'})

    df = pd.merge(df_a_clean, df_b_clean, on='timestamps', how='inner')
    df = df.sort_values('timestamps').set_index('timestamps').resample(BAR_INTERVAL).last().dropna().reset_index()

    if len(df) < WINDOW:
        raise Exception(f"Not enough aligned hourly candles for {pair_name} ({len(df)} < {WINDOW}).")

    # Pull live quotes + bid/ask depth
    try:
        q = fetch_pair_quotes(fetcher, pair_config)
    except Exception:
        price_a, price_b = fetch_pair_prices(fetcher, pair_config)
        q = {
            "price_a": price_a, "bid_a": 0.0, "ask_a": 0.0, "spread_bps_a": 999.0,
            "price_b": price_b, "bid_b": 0.0, "ask_b": 0.0, "spread_bps_b": 999.0,
        }
    price_a = q["price_a"]
    price_b = q["price_b"]

    if price_a == 0.0 or price_b == 0.0:
        price_a = float(df['close_a'].iloc[-1])
        price_b = float(df['close_b'].iloc[-1])

    liquidity_ok = (
        q["bid_a"] > 0 and q["ask_a"] > q["bid_a"] and
        q["bid_b"] > 0 and q["ask_b"] > q["bid_b"] and
        q["spread_bps_a"] <= MAX_SPREAD_BPS and
        q["spread_bps_b"] <= MAX_SPREAD_BPS
    )

    # Update current forming hour with live tick (avoid double-counting active hour)
    closes_a = list(df['close_a'])
    closes_b = list(df['close_b'])
    now_dt = datetime.now()
    last_ts = df['timestamps'].iloc[-1]
    if last_ts.date() == now_dt.date() and last_ts.hour == now_dt.hour:
        closes_a[-1] = price_a
        closes_b[-1] = price_b
    else:
        closes_a.append(price_a)
        closes_b.append(price_b)

    s_a = pd.Series(closes_a)
    s_b = pd.Series(closes_b)
    corr = float(s_a.pct_change().tail(WINDOW).corr(s_b.pct_change().tail(WINDOW)))
    if np.isnan(corr):
        corr = 0.0

    spreads = np.log(s_a) - np.log(s_b)
    active_spreads = spreads.iloc[-WINDOW:]

    current_spread = float(spreads.iloc[-1])
    mean = float(active_spreads.mean())
    std = float(active_spreads.std(ddof=0))
    zscore = (current_spread - mean) / std if std > 0 else 0.0

    return {
        "price_a": price_a,
        "price_b": price_b,
        "bid_a": q["bid_a"] if q["bid_a"] > 0 else price_a,
        "ask_a": q["ask_a"] if q["ask_a"] > 0 else price_a,
        "spread_bps_a": q["spread_bps_a"],
        "bid_b": q["bid_b"] if q["bid_b"] > 0 else price_b,
        "ask_b": q["ask_b"] if q["ask_b"] > 0 else price_b,
        "spread_bps_b": q["spread_bps_b"],
        "liquidity_ok": liquidity_ok,
        "corr": corr,
        "corr_ok": corr >= MIN_CORR,
        "spread": current_spread,
        "mean": mean,
        "std": std,
        "zscore": zscore,
        "buy_z": -ENTRY_Z,
        "sell_z": ENTRY_Z,
        "exit_z": EXIT_Z
    }


def _calc_pair_pnl(pair_name, pos_val, entry_a, entry_b, exit_a, exit_b):
    """Compute gross PnL, net PnL (INR after exact Zerodha statutory charges), and net return (%)."""
    qty_a = LOTS_PER_LEG * PAIRS[pair_name]['lot_a'] if entry_a > 0 else 0.0
    qty_b = LOTS_PER_LEG * PAIRS[pair_name]['lot_b'] if entry_b > 0 else 0.0
    if pos_val == 1:
        pnl_a = qty_a * (exit_a - entry_a)
        pnl_b = qty_b * (entry_b - exit_b)
    else:
        pnl_a = qty_a * (entry_a - exit_a)
        pnl_b = qty_b * (exit_b - entry_b)
    gross_pnl = pnl_a + pnl_b
    entry_value = (qty_a * entry_a) + (qty_b * entry_b)
    total_costs = calculate_zerodha_futures_costs(
        qty_a, entry_a, exit_a,
        qty_b, entry_b, exit_b,
        pos_val
    )
    net_pnl_inr = gross_pnl - total_costs
    pnl_pct = (net_pnl_inr / entry_value) * 100 if entry_value > 0 else 0.0
    return gross_pnl, net_pnl_inr, pnl_pct


def _in_cooldown(pos_data, now):
    cd_str = pos_data.get("cooldown_until", "")
    if not cd_str:
        return False
    try:
        return now < datetime.strptime(cd_str, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return False


def print_dashboard(positions, all_metrics, market_status):
    """Prints a formatted pairs trading console dashboard with realistic Zerodha Net P&L."""
    os.system('cls' if os.name == 'nt' else 'clear')

    now = datetime.now()
    print(f"{BOLD}============================================================{RESET}")
    print(f"{BOLD}      NIFTY 50 LIVE PAIRS TRADING MONITOR (1H Z-SCORE)      {RESET}")
    print(f"{BOLD}============================================================{RESET}")
    print(f" Timestamp : {now.strftime('%Y-%m-%d %H:%M:%S')} | Market: {market_status}")
    print(f" Rules     : 1H W={WINDOW} | Entry=+/-{ENTRY_Z}..{MAX_ENTRY_Z} | Exit=+/-{EXIT_Z} | Trail=+{TRAIL_ARM_INR:.0f}({int(TRAIL_KEEP_PCT*100)}%) | Stop=+/-{STOP_Z} or Rs.{MAX_LOSS_INR:.0f}")
    print(f" Filters   : Corr >= {MIN_CORR:.2f} | Max Bid-Ask <= {MAX_SPREAD_BPS:.1f}bps | Cooldown={COOLDOWN_MINS}m | Real Zerodha Tax")
    print(f"============================================================{RESET}")

    for idx, (pair, metrics) in enumerate(all_metrics.items(), 1):
        pos_data = positions[pair]
        pos_val = pos_data["position"]

        pos_text = f"{CYAN}FLAT{RESET}"
        if pos_val == 1:
            pos_text = f"{GREEN}LONG SPREAD (Long {PAIRS[pair]['symbol_a']} / Short {PAIRS[pair]['symbol_b']}){RESET}"
        elif pos_val == -1:
            pos_text = f"{RED}SHORT SPREAD (Short {PAIRS[pair]['symbol_a']} / Long {PAIRS[pair]['symbol_b']}){RESET}"

        z_color = RESET
        if metrics['zscore'] < -ENTRY_Z:
            z_color = GREEN + BOLD
        elif metrics['zscore'] > ENTRY_Z:
            z_color = RED + BOLD
        elif abs(metrics['zscore']) < 0.2:
            z_color = CYAN

        pnl_text = "N/A"
        net_pnl_inr = 0.0
        peak_net = float(pos_data.get("peak_net_inr", 0.0) or 0.0)
        if pos_val != 0:
            exec_exit_a = metrics['bid_a'] if pos_val == 1 else metrics['ask_a']
            exec_exit_b = metrics['ask_b'] if pos_val == 1 else metrics['bid_b']
            _, net_pnl_inr, pnl_pct = _calc_pair_pnl(
                pair, pos_val,
                pos_data['entry_price_a'], pos_data['entry_price_b'],
                exec_exit_a, exec_exit_b
            )
            peak_net = max(peak_net, net_pnl_inr)
            pnl_color = GREEN if net_pnl_inr >= 0 else RED
            trail_str = f" | Peak: +Rs.{peak_net:.0f} (Floor: +Rs.{peak_net*TRAIL_KEEP_PCT:.0f})" if peak_net >= TRAIL_ARM_INR else ""
            pnl_text = f"{pnl_color}Rs. {net_pnl_inr:+.2f} ({pnl_pct:+.2f}%){RESET}{trail_str}"

        alert_text = f"{BOLD}HOLD / WAIT{RESET}"
        if pos_val == 0:
            if _in_cooldown(pos_data, now):
                alert_text = f"{YELLOW}[COOLDOWN UNTIL {pos_data['cooldown_until']}]{RESET}"
            elif not is_entry_window_open(now):
                alert_text = f"{CYAN}[OUTSIDE ENTRY WINDOW 09:20-15:15]{RESET}"
            elif -MAX_ENTRY_Z <= metrics['zscore'] < -ENTRY_Z:
                if not metrics['corr_ok']:
                    alert_text = f"{YELLOW}[BLOCKED: LOW CORR {metrics['corr']:.2f} < {MIN_CORR}]{RESET}"
                elif metrics['liquidity_ok']:
                    alert_text = f"{GREEN}{BOLD}*** BUY SPREAD SIGNAL (Z < -{ENTRY_Z}) ***{RESET}"
                else:
                    alert_text = f"{YELLOW}{BOLD}[BLOCKED: WIDE BID-ASK A={metrics['spread_bps_a']:.1f}bps B={metrics['spread_bps_b']:.1f}bps]{RESET}"
            elif ENTRY_Z < metrics['zscore'] <= MAX_ENTRY_Z:
                if not metrics['corr_ok']:
                    alert_text = f"{YELLOW}[BLOCKED: LOW CORR {metrics['corr']:.2f} < {MIN_CORR}]{RESET}"
                elif metrics['liquidity_ok']:
                    alert_text = f"{RED}{BOLD}*** SELL SPREAD SIGNAL (Z > {ENTRY_Z}) ***{RESET}"
                else:
                    alert_text = f"{YELLOW}{BOLD}[BLOCKED: WIDE BID-ASK A={metrics['spread_bps_a']:.1f}bps B={metrics['spread_bps_b']:.1f}bps]{RESET}"
            elif abs(metrics['zscore']) > MAX_ENTRY_Z:
                alert_text = f"{YELLOW}[BLOCKED: EXTREME GAP |Z|={abs(metrics['zscore']):.2f} > {MAX_ENTRY_Z}]{RESET}"
        else:
            if (pos_val == 1 and metrics['zscore'] <= -STOP_Z) or (pos_val == -1 and metrics['zscore'] >= STOP_Z):
                alert_text = f"{RED}{BOLD}!!! HARD STOP LOSS (Z-SCORE >= {STOP_Z}) !!!{RESET}"
            elif net_pnl_inr <= MAX_LOSS_INR:
                alert_text = f"{RED}{BOLD}!!! HARD STOP LOSS (MTM <= Rs.{MAX_LOSS_INR:.0f}) !!!{RESET}"
            elif peak_net >= TRAIL_ARM_INR and net_pnl_inr <= peak_net * TRAIL_KEEP_PCT:
                alert_text = f"{GREEN}{BOLD}TRAILING PROFIT LOCK (Peak +Rs.{peak_net:.0f} -> +Rs.{net_pnl_inr:.0f}){RESET}"
            elif (pos_val == 1 and metrics['zscore'] >= -EXIT_Z) or (pos_val == -1 and metrics['zscore'] <= EXIT_Z):
                alert_text = f"{CYAN}{BOLD}EXIT SPREAD SIGNAL (MEAN REVERSION |Z| <= {EXIT_Z}){RESET}"

        liq_tag = f"{GREEN}LIQUID{RESET}" if metrics['liquidity_ok'] else f"{YELLOW}WIDE{RESET}"
        corr_tag = f"{GREEN}{metrics['corr']:.2f}{RESET}" if metrics['corr_ok'] else f"{RED}{metrics['corr']:.2f}{RESET}"
        print(f" {BOLD}PAIR {idx}: {pair} (FUTURES){RESET}")
        exp_display = PAIRS[pair].get('expiry', '2026-12-29')
        print(f"   Prices    : {PAIRS[pair]['symbol_a']} = {metrics['price_a']:.2f} | {PAIRS[pair]['symbol_b']} = {metrics['price_b']:.2f} ({exp_display} Expiry)")
        print(f"   Bid/Ask   : A={metrics['spread_bps_a']:.1f}bps ({metrics['bid_a']:.2f}/{metrics['ask_a']:.2f}) | B={metrics['spread_bps_b']:.1f}bps ({metrics['bid_b']:.2f}/{metrics['ask_b']:.2f}) [{liq_tag}]")
        print(f"   Spread/Cor: {metrics['spread']:.4f} (Mean: {metrics['mean']:.4f}) | Corr: {corr_tag}")
        print(f"   Z-Score   : {z_color}{metrics['zscore']:+.2f}{RESET} (Entry: +/-{ENTRY_Z}..{MAX_ENTRY_Z} | Exit: {EXIT_Z} | Stop: +/-{STOP_Z})")
        print(f"   Position  : {pos_text}")
        if pos_val != 0:
            print(f"   Entry Info: Entry Spread = {pos_data['entry_spread']:.4f} (Time: {pos_data['entry_time']})")
            print(f"   Live Net  : {pnl_text}")
        print(f"   Alert     : {alert_text}")
        print(f"------------------------------------------------------------")

    realized_pnl_inr = 0.0
    trades_count = 0
    if TRADES_CSV.exists():
        try:
            df_t = pd.read_csv(TRADES_CSV)
            trades_count = len(df_t)
            for _, row in df_t.iterrows():
                pair = row.get('pair', '')
                entry_a = float(row['entry_price_a'])
                exit_a = float(row['exit_price_a'])
                entry_b = float(row['entry_price_b'])
                exit_b = float(row['exit_price_b'])
                pos_type = str(row['type'])

                if entry_a <= 0 or entry_b <= 0:
                    continue
                if exit_a <= 0:
                    exit_a = entry_a
                if exit_b <= 0:
                    exit_b = entry_b

                if pair in PAIRS:
                    qty_a = LOTS_PER_LEG * PAIRS[pair]['lot_a']
                    qty_b = LOTS_PER_LEG * PAIRS[pair]['lot_b']
                else:
                    qty_a = 50000.0 / entry_a
                    qty_b = 50000.0 / entry_b

                pos_val = 1 if "LONG" in pos_type else -1
                if pos_val == 1:
                    gross_pnl = qty_a * (exit_a - entry_a) + qty_b * (entry_b - exit_b)
                else:
                    gross_pnl = qty_a * (entry_a - exit_a) + qty_b * (exit_b - entry_b)

                costs = calculate_zerodha_futures_costs(qty_a, entry_a, exit_a, qty_b, entry_b, exit_b, pos_val)
                realized_pnl_inr += (gross_pnl - costs)
        except Exception:
            pass

    print(f" {BOLD}PORTFOLIO PERFORMANCE SUMMARY (REALISTIC ZERODHA NET):{RESET}")
    print(f"   Completed Paper Trades : {trades_count}")
    print(f"   Cumulative Realized PNL: {GREEN if realized_pnl_inr >= 0 else RED}Rs. {realized_pnl_inr:+.2f}{RESET}")
    print(f"------------------------------------------------------------")
    print(f" Dashboard is active. Updating automatically every 60s... (Ctrl+C to exit)")
    print(f"============================================================{RESET}")


def main():
    if os.name == 'nt':
        os.system('')

    if not HAS_UPSTOX:
        print("ERROR: Could not import UpstoxFetcher.")
        sys.exit(1)

    fetcher = UpstoxFetcher()
    sync_pairs_config(PAIRS)
    positions = load_positions()

    print("Initializing Live Pairs Trading Monitor (1H Realistic Mode)...")
    square_off_expired_positions(positions, PAIRS, fetcher, LOTS_PER_LEG)

    while True:
        try:
            now = datetime.now()
            sync_pairs_config(PAIRS)
            market_live = is_market_open(now)

            if market_live:
                square_off_expired_positions(positions, PAIRS, fetcher, LOTS_PER_LEG)

            all_metrics = {}
            for pair_name, cfg in PAIRS.items():
                metrics = get_live_pairs_metrics(fetcher, pair_name, cfg)
                all_metrics[pair_name] = metrics

                if not market_live:
                    continue

                pos_data = positions[pair_name]
                pos_val = pos_data["position"]

                if pos_val == 0:
                    can_enter = (
                        is_entry_window_open(now) and
                        not _in_cooldown(pos_data, now) and
                        metrics['corr_ok'] and
                        metrics['liquidity_ok']
                    )
                    if can_enter:
                        if -MAX_ENTRY_Z <= metrics['zscore'] < -ENTRY_Z:
                            positions[pair_name] = {
                                "position": 1,
                                "entry_price_a": metrics['ask_a'],
                                "entry_price_b": metrics['bid_b'],
                                "entry_spread": metrics['spread'],
                                "entry_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                "expiry": cfg.get("expiry", ""),
                                "cooldown_until": "",
                                "peak_net_inr": 0.0
                            }
                            save_positions(positions)
                        elif ENTRY_Z < metrics['zscore'] <= MAX_ENTRY_Z:
                            positions[pair_name] = {
                                "position": -1,
                                "entry_price_a": metrics['bid_a'],
                                "entry_price_b": metrics['ask_b'],
                                "entry_spread": metrics['spread'],
                                "entry_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                                "expiry": cfg.get("expiry", ""),
                                "cooldown_until": "",
                                "peak_net_inr": 0.0
                            }
                            save_positions(positions)
                else:
                    exec_exit_a = metrics['bid_a'] if pos_val == 1 else metrics['ask_a']
                    exec_exit_b = metrics['ask_b'] if pos_val == 1 else metrics['bid_b']
                    _, net_pnl_inr, pnl_pct = _calc_pair_pnl(
                        pair_name, pos_val,
                        pos_data["entry_price_a"], pos_data["entry_price_b"],
                        exec_exit_a, exec_exit_b
                    )

                    prev_peak = float(pos_data.get("peak_net_inr", 0.0) or 0.0)
                    peak_net = max(prev_peak, net_pnl_inr)
                    if peak_net > prev_peak:
                        pos_data["peak_net_inr"] = peak_net
                        save_positions(positions)

                    exit_reason = None
                    if (pos_val == 1 and metrics['zscore'] <= -STOP_Z) or (pos_val == -1 and metrics['zscore'] >= STOP_Z):
                        exit_reason = "STOP_LOSS_Z"
                    elif net_pnl_inr <= MAX_LOSS_INR:
                        exit_reason = "STOP_LOSS_MTM"
                    elif peak_net >= TRAIL_ARM_INR and net_pnl_inr <= peak_net * TRAIL_KEEP_PCT:
                        exit_reason = "TRAIL_PROFIT"
                    elif (pos_val == 1 and metrics['zscore'] >= -EXIT_Z) or (pos_val == -1 and metrics['zscore'] <= EXIT_Z):
                        exit_reason = "MEAN_REVERT"

                    if exit_reason is not None:
                        base_type = "LONG_SPREAD" if pos_val == 1 else "SHORT_SPREAD"
                        trade_label = base_type if exit_reason == "MEAN_REVERT" else f"{base_type} ({exit_reason})"
                        log_pairs_trade(
                            pair_name, trade_label, pos_data["entry_time"],
                            now.strftime("%Y-%m-%d %H:%M:%S"),
                            pos_data["entry_price_a"], pos_data["entry_price_b"],
                            exec_exit_a, exec_exit_b,
                            pos_data["entry_spread"], metrics["spread"], pnl_pct,
                            expiry_override=pos_data.get("expiry") or cfg.get("expiry")
                        )
                        cooldown_str = ""
                        if exit_reason in ("STOP_LOSS_Z", "STOP_LOSS_MTM"):
                            cooldown_str = (now + timedelta(minutes=COOLDOWN_MINS)).strftime("%Y-%m-%d %H:%M:%S")
                        positions[pair_name] = {
                            "position": 0,
                            "entry_price_a": 0.0,
                            "entry_price_b": 0.0,
                            "entry_spread": 0.0,
                            "entry_time": "",
                            "expiry": cfg.get("expiry", ""),
                            "cooldown_until": cooldown_str,
                            "peak_net_inr": 0.0
                        }
                        save_positions(positions)

            market_status = f"{GREEN}LIVE (NSE){RESET}" if market_live else f"{YELLOW}CLOSED (SLEEPING){RESET}"
            print_dashboard(positions, all_metrics, market_status)

        except KeyboardInterrupt:
            print("\nExiting Pairs Monitor. Goodbye!")
            sys.exit(0)
        except Exception as e:
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {YELLOW}WARNING: Connection or data processing error: {e}{RESET}")
            print("Retrying in 60 seconds...")

        time.sleep(60)


if __name__ == "__main__":
    main()
