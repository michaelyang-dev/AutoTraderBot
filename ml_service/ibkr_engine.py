#!/usr/bin/env python3
"""
IBKR Trading Engine
=====================
Executes the v12 long strategy (combined momentum/value/low-vol sleeves) via the
Interactive Brokers TWS API. Consumes signals from signal_server.py (which owns all
selection AND regime logic) and manages positions on IBKR — this file is execution
only, no signal/regime computation lives here.

Architecture:
    signal_server.py (port 5001) → /signals endpoint
        ↓
    ibkr_engine.py (this file) → reads signals, executes trades
        ↓
    IB Gateway (port 4001) → TWS API socket → IBKR servers

Features:
    - Fetches all BUY signals (up to MAX_POSITIONS=30; ~22-25 held)
    - Rebalances to match signals every REBAL_DAYS (20) trading days
    - Closed-loop sizing to EFFECTIVE_LEVERAGE (1.65 since 2026-10-20; was 1.49) × vol_scale; 15% position cap
    - 40% trailing stop per position
    - Runs continuously during market hours
    - Telegram command bot + trade alerts

Usage:
    cd ml_service && python3 ibkr_engine.py
"""

import asyncio
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from ib_insync import *

# Setup
ML_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_DIR))
os.chdir(ML_DIR)

from dotenv import load_dotenv
load_dotenv(ML_DIR.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ibkr_engine")

# Quiet ib_insync's per-tick portfolio/account spam: its Wrapper logs an INFO line
# for every position on every price change (updatePortfolio fires constantly), which
# buries connection/NAV/rebalance/error lines. Raising only this logger to WARNING
# keeps real ib_insync errors (they log at WARNING/ERROR) and our own errorEvent
# handler + main-loop connection checks, which are on separate loggers.
logging.getLogger("ib_insync.wrapper").setLevel(logging.WARNING)

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
IB_HOST = os.getenv("IB_HOST", "127.0.0.1")
IB_PORT = int(os.getenv("IB_PORT", "4002"))       # 4001=live, 4002=paper
IBKR_INITIAL_CAPITAL = float(os.getenv("IBKR_INITIAL_CAPITAL", "30000"))  # funded amount, for since-inception P&L
IB_CLIENT_ID = int(os.getenv("IB_CLIENT_ID", "1"))
IB_GATEWAY_CONTAINER = os.getenv("IB_GATEWAY_CONTAINER", "ibgateway")  # docker container /reconnect restarts when the Gateway itself is down
SIGNAL_PORT = os.getenv("SIGNAL_SERVER_PORT", "5001")
SIGNAL_URL = f"http://localhost:{SIGNAL_PORT}/signals"
SIGNAL_HEALTH_URL = f"http://localhost:{SIGNAL_PORT}/health"

# v12 strategy parameters (must match backtest + signal_builder + tradingEngine.js)
MAX_POSITIONS = 30      # hold all combined sleeve picks (~22-25)
POSITION_CAP = 0.15     # v12: 15% max per position
TRAILING_STOP = 0.40    # v12: 40% trailing stop
LEVERAGE = 1.80         # CEILING for the adaptive sizing multiplier. Sizing is CLOSED-LOOP:
                        # _calibrate_quantities targets EFFECTIVE_LEVERAGE of realized gross and
                        # derives the overshoot itself each rebalance (the old fixed 1.8 was tuned
                        # for $30K rounding drag and would silently over-lever as NAV grows).
REBALANCE_INTERVAL = 600  # check every 10 minutes
MIN_TRADE_PCT = 0.01    # don't trade if delta < 1% of portfolio (existing holdings only)

# Vol-scaling overlay (Phase 1): scale effective leverage DOWN when realized
# portfolio vol exceeds the target. Can only de-risk (never levers above base).
# Backtest (2018-2025): cuts 1.49x MaxDD ~-43%->-32% for ~2pp CAGR; helped in
# all 4 major selloffs; lowers turnover. Ramps in once 20+ NAV days accumulate.
VOL_SCALING = True
VOL_TARGET_1X = 0.15    # backtest semantic: target for the UNLEVERED (1x) portfolio vol
EFFECTIVE_LEVERAGE = float(os.getenv("IBKR_EFFECTIVE_LEVERAGE", "1.65"))  # 2026-10-20: 1.49 -> 1.65 (owner's risk choice;
# EXP-059 batch 13: 26yr +0.6pp CAGR / -2pp MaxDD, Sharpe flat). Env override = instant rollback (IBKR_EFFECTIVE_LEVERAGE=1.49).
assert 1.0 <= EFFECTIVE_LEVERAGE <= 1.80, f"IBKR_EFFECTIVE_LEVERAGE out of range: {EFFECTIVE_LEVERAGE}"
# We measure the LEVERAGED NAV vol, so compare it against the leveraged target:
# VOL TARGET IS PINNED, NOT SCALED WITH THE LEVERAGE (backtest parity, 2026-10-20). The clean room's overlay targets
# 0.15 x 1.49 = 22.35% account-NAV vol for EVERY leverage arm — the batch-13 numbers for 1.65x were produced with
# this constant. Scaling it with EFFECTIVE_LEVERAGE would have raised it to 24.75% at 1.65x: brakes applied later
# and more weakly than anything validated.
VOL_TARGET = VOL_TARGET_1X * 1.49  # 0.2235 account-NAV-vol target (== the clean room's VOL_TARGET)
VOL_LOOKBACK = 40       # trading days of NAV history for the vol estimate
VOL_SCALE_FLOOR = 0.30  # never cut effective leverage below 30% of base

# Credit de-risk gate (2026-07-18): halve the gross-leverage target while the HY credit
# spread (FRED BAMLH0A0HYM2) sits in the top 5% of its own expanding-history percentile.
# Orthogonal to vol-scaling (credit-led crises vs equity-vol crises; measured ~93% additive).
# Validated full-engine (26yr): MaxDD -63.5%->-56.6% at +0.3pp CAGR (free tail insurance);
# walk-forward OOS: +16.6pp MaxDD and +1.8pp CAGR on an OOS-selected book, with the 2008
# de-risk decision using only pre-2008 data. Historically ON ~8.7% of days. Signal file is
# maintained by the daily credit_gate.py cron; the engine only READS it (no network in the
# trading path) and FAILS SAFE to 1.0. See research/THREAD_T_FINDINGS.md + THREAD_B/WF docs.
CREDIT_GATE = True

# Telegram
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT = os.getenv("TELEGRAM_CHAT_ID", "")

# Short sleeve parameters (event-driven forced selling)
# DISABLED: EDGAR 8-K backtest showed -6.6% CAGR, -0.31 Sharpe (2015-2025)
# Only auditor_change produced positive returns; restatement/impairment/delisting lose money.
# Keep EDGAR monitor running for data collection; re-enable when validated.
SHORT_ENABLED = False
SHORT_MAX_POSITIONS = 10
SHORT_HOLD_DAYS = 30
SHORT_STOP_LOSS = 0.25   # exit if stock RISES 25% from entry
SHORT_ALLOCATION = 0.25  # 25% of NAV allocated to short sleeve
SHORT_MIN_PRICE = 5.0
SHORT_DEDUP_DAYS = 90
SHORT_EVENTS_FILE = ML_DIR / "data" / "short_sleeve" / "realtime_events.json"
# Primary event types that trigger shorts (validated in backtest)
SHORT_TRIGGER_TYPES = {"auditor_change", "financial_restatement", "material_impairment", "delisting_notice"}


def send_telegram(msg):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        # Tag every message with the engine so IBKR vs Alpaca is unambiguous
        tag = "🟢 [IBKR LIVE] " if IB_PORT == 4001 else "🟡 [IBKR PAPER] "
        r = requests.post(url, json={"chat_id": TELEGRAM_CHAT, "text": tag + str(msg)}, timeout=10)
        if r.status_code != 200:  # log it — a silent drop here is undiagnosable later
            log.warning(f"Telegram send FAILED ({r.status_code}): {r.text[:120]}")
    except Exception as e:
        log.warning(f"Telegram send FAILED: {e}")  # log, but never crash the trading loop


TRAILING_PEAKS_FILE = Path(__file__).resolve().parent / "data" / "ibkr_trailing_peaks.json"
NAV_HISTORY_FILE = Path(__file__).resolve().parent / "data" / "ibkr_nav_history.json"
CAPITAL_FLOWS_FILE = Path(__file__).resolve().parent / "data" / "ibkr_capital_flows.json"
CLOSE_SNAPSHOT_FILE = Path(__file__).resolve().parent / "data" / "ibkr_close_snapshot.json"
DISCONNECT_ESCALATE_SECS = 900  # only Telegram-alert if Gateway stays down >15 min (needs 2FA); brief blips are silent
HANG_TIMEOUT_SECS = 360  # watchdog: if the main loop makes no progress this long (e.g. Error-1100 hang), force-restart
RECONNECT_FAIL_LIMIT = 5  # connection watchdog: force-restart after N CONSECUTIVE failed reconnects.
# The HANG watchdog cannot catch a reconnect loop (it counts as progress — see its docstring),
# so a wedged clientId spins forever. Retries are ~60s apart, so 5 ~= 5 min: long enough to ride
# out the nightly Gateway restart (recovers in ONE retry) and short enough to self-heal before
# the 09:30 open. See the 2026-08-11 01:05-01:11 Error-326 incident.
REBAL_STATE_FILE = Path(__file__).resolve().parent / "data" / "ibkr_rebal_state.json"
REBAL_DAYS = 20  # rebalance cadence in trading days (must match backtest rebal_days)
# ── TRANCHED REBALANCE (decision 2026-09-08: deploy FINAL @1.49x) ─────────────────────
# The book is split into TRANCHES virtual sub-books of NAV/TRANCHES each. Every TRANCHE_STRIDE
# trading days ONE sub-book is rebuilt to the day's signals (its own 15% cap, its own
# closed-loop 1.49x target, its own trailing peaks); the other sub-books are untouched. Same
# signals, same stops, same leverage as before -- only the rebalance date is de-concentrated.
# Audited on the rebuilt v2 universes (research/FINAL_RECOMMENDATION.md §0): vs the single
# 20-day book, +0.07 Sharpe and MaxDD shallower in 24/24 26yr starts, cost-2x intact.
# TRANCHES=1 restores the legacy single-book path unchanged (rollback switch).
# Transition: the first tranche day splits the existing holdings equally across the books
# (whole shares, remainder to the lowest books) and rebuilds book 0; books 1..3 follow at
# 5-session intervals, so the whole book is on the new schedule after 20 sessions.
TRANCHES = int(os.getenv("IBKR_TRANCHES", "4"))
TRANCHE_STRIDE = int(os.getenv("IBKR_TRANCHE_STRIDE", "5"))
TRANCHE_STATE_FILE = Path(__file__).resolve().parent / "data" / "ibkr_tranche_state.json"
TRANCHE_MIN_TRADE_PCT = 0.003   # backtest: an existing holding is not resized for |delta| < 0.3% of the book NAV
# EXP-059 (2026-09-17) "de-risk-only prompt overlay" — OFF by default, owner's call (research/FRONTIER_059.md).
# On every tranche day, after the rebuilding book is done, every OTHER book is compared with today's
# vol-scale x credit-gate target (book NAV x EFFECTIVE_LEVERAGE x vol_scale x credit_derisk); a book more
# than (1 - THR) above it is trimmed pro rata (whole shares, min-trade band); books are NEVER levered up
# between their own rebuilds. Backtest (24 starts): 26yr +0.77pp CAGR / +0.036 Sharpe / +5.5pp MaxDD.
TRANCHE_OVERLAY_DOWN = os.getenv("IBKR_OVERLAY_DOWN", "0") == "1"
TRANCHE_OVERLAY_THR = 0.95
# STOCK SPLITS (2026-09-30). The backtest's prices are split-adjusted, so a split is invisible to it. Live, a split
# multiplies the broker's share count and divides the price overnight, but neither the per-book ledger nor the
# trailing-stop peaks were adjusted: a 2:1 split read as a -50% drawdown and would have fired the 40% stop in EVERY
# book holding the name at the next open (and _reconcile_books credited all the extra shares to ONE book). High-priced
# holdings (SNDK ~$1,730, MU ~$1,065, LITE ~$973 on 2026-09-29) are exactly the names that split. Now, before the
# first stop check / rebuild of each ET day, the engine reads that day's splits from the Massive (Polygon) reference
# API and, once, scales each book's shares by the ratio and each book's peak by its inverse. Fail-safe: while the
# calendar cannot be read, a name whose broker quantity moved by a split-like ratio vs the ledger is kept out of the
# stops and the reconciliation, and the owner is alerted, instead of being sold.
SPLIT_CHECK = os.getenv("IBKR_SPLIT_CHECK", "1") == "1"
SPLIT_LIKE_HI, SPLIT_LIKE_LO = 1.4, 0.72       # broker qty / ledger qty outside this band looks like a split
# TRAILING STOPS AT THE CLOSE (2026-09-30, EXP-062). The validated backtest updates each book's peak with the day's
# CLOSE and stops when the close is <= 60% of it. The engine used to poll all session: peaks rose with intraday
# highs (a ~37% effective stop from the closing peak) and it sold on intraday dips. Same engine, same deployed
# package, 8yr 12 starts: live-style stops -4.88pp CAGR / -0.104 Sharpe on 12/12 starts, no drawdown benefit
# (peaks from highs alone -2.89pp; intraday triggers alone -0.38pp; ~60% more stop-outs). Now the peak and the stop
# are evaluated ONCE per day in the last STOP_WINDOW_MIN minutes before the scheduled close (13:00 on half days),
# with the backtest's rule (peak = max(peak, price); sell if price <= peak x 0.60). IBKR_STOP_AT_CLOSE=0 restores
# the old intraday behaviour.
STOP_AT_CLOSE = os.getenv("IBKR_STOP_AT_CLOSE", "1") == "1"
STOP_WINDOW_MIN = 10
# ACCOUNT-LEVEL ROUNDING (EXP-063, 2026-10-02) — OFF by default, owner's call (research/LOG.md cycle 61). With it OFF
# each book sizes its own NAV/4 slice and truncates to whole shares, so a bear-weight momentum slot of ~$567 in a
# ~$1,000 stock (0.58 share) is 0 in EVERY book: LITE / SNDK were BUY signals at every rebuild in Sep 2026 and held 0.
# With it ON the books keep FRACTIONAL virtual shares and only the ACCOUNT holds whole shares — "floor" (never more
# than the books' sum) or "round" (nearest, never rounding UP through POSITION_CAP of NAV) — and the account trades
# only when that whole number changes, one net order per name. st["acct_target"] is the whole-share position the
# engine intends per name; reconciliation compares the broker with IT (stops, manual trades, partial fills), never
# with a re-rounding. Research, 24 starts, shares counted as a $62k account: 8yr floor +0.87pp CAGR / +0.021 Sharpe,
# round +1.89pp / +0.029; 26yr floor +0.29pp / +0.008, round +0.59pp / +0.011 — positive on every start of both.
# Rollback: IBKR_ACCOUNT_ROUNDING=off — the ledger is truncated back to whole shares and reconciled to the broker.
_ACCOUNT_ROUNDING_RAW = os.getenv("IBKR_ACCOUNT_ROUNDING", "off").strip().lower()
ACCOUNT_ROUNDING = _ACCOUNT_ROUNDING_RAW if _ACCOUNT_ROUNDING_RAW in ("off", "floor", "round") else "off"

class IBKREngine:
    def __init__(self):
        self.ib = IB()
        self.ib.errorEvent += self._on_ib_error   # catch Error 1100 connectivity loss
        self._last_progress = time.time()         # watchdog heartbeat
        self.positions = {}       # symbol -> {qty, avg_cost, market_value, peak_price}
        self.trailing_peaks = self._load_trailing_peaks()
        self.last_signals = []
        self.last_rebalance = None
        self.account_id = None
        self.running = False
        # Short sleeve state
        self.short_positions = {}  # symbol -> {qty, entry_price, entry_date, event_type, days_held}
        self.short_recent = {}     # symbol -> last entry datetime (dedup)
        self.short_sleeve_value = 0  # track sleeve P&L for kill switch
        self.short_sleeve_peak = 0
        self.short_halted = False
        # Drawdown-based position scaling
        self.portfolio_peak = 0.0
        # Rebalance clock — persisted to disk so the 20-day cadence survives restarts.
        # Defaults below = fresh-deploy behavior (allow an immediate first rebalance to converge);
        # _load_rebal_state() overrides them from disk if a prior state exists.
        self._trading_days_since_rebal = REBAL_DAYS
        self._last_rebal_date = None
        self._last_counted_day = None
        self._load_rebal_state()
        self._tranche = self._load_tranche_state()

    # ── tranche state (persisted; survives restarts) ─────────────────────────────────
    def _tranche_default(self):
        """Fresh state fires on the FIRST trading day AFTER deployment, at the open -- never
        mid-session on the deploy day. The counter starts one short of the stride; the day that
        completes it is counted on the first market-open cycle of a NEW day. If the engine is
        (re)started during a session, today is pre-marked as counted so a fresh state cannot
        trigger an intraday rebuild on the deploy day (the legacy clock had the same property:
        day 20 was reached at the next open)."""
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("US/Eastern"))
        in_session = now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0)
        return {"books": {str(t): {} for t in range(TRANCHES)}, "stride_counter": TRANCHE_STRIDE - 1,
                "next_tranche": 0, "last_counted_day": now.date().isoformat() if in_session else None,
                "initialized": False, "last_tranche_rebal": None, "last_tranche": None,
                "acct_target": None, "acct_mode": None}     # ACCOUNT_ROUNDING bookkeeping (None = not in use)

    def _load_tranche_state(self):
        st = self._tranche_default()
        try:
            if TRANCHE_STATE_FILE.exists():
                import json
                d = json.load(open(TRANCHE_STATE_FILE))
                for k in st:
                    if k in d:
                        st[k] = d[k]
                if ACCOUNT_ROUNDING != "off":
                    # virtual (fractional) book shares; whole-share ledgers from before are valid virtual ledgers
                    st["books"] = {str(t): {s: float(q) for s, q in st["books"].get(str(t), {}).items() if float(q) > 1e-9}
                                   for t in range(TRANCHES)}
                else:
                    # whole shares. A ledger written with ACCOUNT_ROUNDING on is truncated here (rollback); the
                    # reconciliation then credits the broker's surplus to the next book, as for any manual buy.
                    st["books"] = {str(t): {s: int(q) for s, q in st["books"].get(str(t), {}).items() if int(q) > 0}
                                   for t in range(TRANCHES)}
                    st["acct_target"], st["acct_mode"] = None, None
                log.info(f"Loaded tranche state: counter {st['stride_counter']}/{TRANCHE_STRIDE}, "
                         f"next book {st['next_tranche']}, initialized={st['initialized']}")
                log.info(f"EXP-059 de-risk overlay (IBKR_OVERLAY_DOWN): {'ON' if TRANCHE_OVERLAY_DOWN else 'off'} "
                         f"(threshold {TRANCHE_OVERLAY_THR}, min trade {TRANCHE_MIN_TRADE_PCT:.1%} of book)")
                log.info(f"EXP-063 account-level rounding (IBKR_ACCOUNT_ROUNDING): {ACCOUNT_ROUNDING}"
                         + ("" if _ACCOUNT_ROUNDING_RAW in ("off", "floor", "round")
                            else f" (UNRECOGNISED value {_ACCOUNT_ROUNDING_RAW!r} -> off)"))
        except Exception as e:
            log.warning(f"Could not load tranche state: {e}")
        return st

    def _save_tranche_state(self):
        try:
            import json
            with open(TRANCHE_STATE_FILE, "w") as f:
                json.dump(self._tranche, f)
        except Exception as e:
            log.warning(f"Could not save tranche state: {e}")

    @staticmethod
    def _split_books(positions_qty, k):
        """Transition helper: split each existing position across k books in whole shares,
        remainder (fewer than k shares) to the lowest-numbered books."""
        books = {str(t): {} for t in range(k)}
        for sym, q in positions_qty.items():
            base, rem = divmod(int(q), k)
            for t in range(k):
                qt = base + (1 if t < rem else 0)
                if qt > 0:
                    books[str(t)][sym] = qt
        return books

    @staticmethod
    def _reconcile_books(books, positions_qty, assign_to):
        """Make the books' bookkeeping agree with the broker: the sum over books of a symbol must
        equal the actual position. A shortfall (a trailing stop, a manual sell, a partial fill)
        is removed from the books holding the most of it; a surplus (a manual buy) is credited
        to `assign_to`. Pure function."""
        books = {t: dict(b) for t, b in books.items()}
        syms = set(positions_qty) | {s for b in books.values() for s in b}
        for sym in syms:
            actual = int(positions_qty.get(sym, 0))
            held = sum(b.get(sym, 0) for b in books.values())
            if actual == held:
                continue
            if actual < held:
                deficit = held - actual
                for t in sorted(books, key=lambda t: -books[t].get(sym, 0)):
                    if deficit <= 0:
                        break
                    take = min(deficit, books[t].get(sym, 0))
                    if take:
                        books[t][sym] -= take
                        deficit -= take
                    if books[t].get(sym, 1) == 0:
                        books[t].pop(sym, None)
            else:
                books[assign_to][sym] = books[assign_to].get(sym, 0) + (actual - held)
        return books

    @staticmethod
    def _split_adjust(books, peaks, sym, ratio, virtual=False):
        """Pure: apply a `ratio` split (shares after / shares before; 2.0 = 2-for-1, 0.1 = 1-for-10) of `sym` to
        every book — quantity x ratio rounded DOWN (the broker pays cash in lieu of fractions; a slice that becomes
        0 shares leaves the book) and the book's trailing peak / ratio. Returns (books, peaks); inputs untouched.
        virtual=True (ACCOUNT_ROUNDING): book quantities are virtual fractions and are scaled exactly."""
        books = {t: dict(b) for t, b in books.items()}
        peaks = dict(peaks)
        if not ratio or ratio <= 0:
            return books, peaks
        for t, b in books.items():
            q = b.get(sym, 0)
            if q <= 0:
                continue
            nq = q * ratio if virtual else int(q * ratio + 1e-9)
            key = f"{t}:{sym}"
            if nq > (1e-9 if virtual else 0):
                b[sym] = nq
                if key in peaks:
                    peaks[key] = peaks[key] / ratio
            else:
                b.pop(sym, None)
                peaks.pop(key, None)
        return books, peaks

    @staticmethod
    def _split_like(books, positions_qty, acct_target=None):
        """Symbols whose broker quantity differs from the ledger total by a split-like ratio. With ACCOUNT_ROUNDING the
        ledger's whole-share position is acct_target (the books hold virtual fractions)."""
        out = set()
        for sym, actual in positions_qty.items():
            held = (int(acct_target.get(sym, 0)) if acct_target is not None
                    else sum(b.get(sym, 0) for b in books.values()))
            if held > 0 and actual > 0 and not (SPLIT_LIKE_LO < actual / held < SPLIT_LIKE_HI):
                out.add(sym)
        return out

    def _fetch_splits_on(self, day_iso):
        """{ticker: ratio} for every US split executing on `day_iso`, from the Massive (Polygon) reference API."""
        key = os.getenv("MASSIVE_API_KEY") or os.getenv("POLYGON_API_KEY")
        if not key:
            raise RuntimeError("no MASSIVE_API_KEY in the environment")
        url = "https://api.polygon.io/v3/reference/splits"
        params = {"execution_date": day_iso, "limit": 1000, "apiKey": key}
        out = {}
        for _ in range(5):                                  # pagination guard (a day has far fewer than 1000)
            r = requests.get(url, params=params, timeout=15)
            r.raise_for_status()
            d = r.json()
            for x in d.get("results", []):
                t, f, to = x.get("ticker"), x.get("split_from"), x.get("split_to")
                if t and f and to and float(f) > 0:
                    out[t] = float(to) / float(f)
            nxt = d.get("next_url")
            if not nxt:
                break
            url, params = nxt, {"apiKey": key}
        return out

    def _apply_todays_splits(self):
        """Once per ET day, before any reconciliation: scale books and peaks for today's splits of held names.
        Returns True when today's calendar has been read (successfully), False otherwise."""
        if not SPLIT_CHECK or not (TRANCHES > 1 and self._tranche.get("initialized")):
            return True
        from zoneinfo import ZoneInfo
        st = self._tranche
        today = datetime.now(ZoneInfo("US/Eastern")).date().isoformat()
        if st.get("split_check_day") == today:
            return True
        if time.time() < getattr(self, "_split_retry_at", 0):
            return False
        held = {s for b in st["books"].values() for s in b}
        try:
            splits = self._fetch_splits_on(today)
        except Exception as e:
            self._split_retry_at = time.time() + 600
            log.error(f"SPLIT CALENDAR unavailable ({e}) — split-like quantity changes will be held out of stops")
            if st.get("split_alert_day") != today:
                st["split_alert_day"] = today
                self._save_tranche_state()
                send_telegram("⚠️ Could not read today's stock-split calendar. Stops are suspended ONLY for names whose "
                              "share count changed by a split-like ratio; retrying every 10 min.")
            return False
        applied = st.setdefault("splits_applied", {})
        done = set(applied.get(today, []))
        for sym, ratio in sorted(splits.items()):
            if sym not in held or sym in done or abs(ratio - 1.0) < 1e-9:
                continue
            before = {t: b.get(sym, 0) for t, b in st["books"].items() if b.get(sym, 0)}
            st["books"], self.trailing_peaks = self._split_adjust(st["books"], self.trailing_peaks, sym, ratio,
                                                                  virtual=ACCOUNT_ROUNDING != "off")
            if ACCOUNT_ROUNDING != "off" and st.get("acct_target") and sym in st["acct_target"]:
                nq = int(int(st["acct_target"][sym]) * ratio + 1e-9)        # the broker's new whole-share count
                if nq > 0:
                    st["acct_target"][sym] = nq
                else:
                    st["acct_target"].pop(sym, None)
            after = {t: b.get(sym, 0) for t, b in st["books"].items() if b.get(sym, 0)}
            done.add(sym)
            log.warning(f"SPLIT {sym} x{ratio:g} applied to the ledger {before} -> {after} and to its trailing peaks")
            send_telegram(f"✂️ {sym} split {ratio:g}-for-1 today: book shares {before} → {after}, stop peaks divided "
                          f"by {ratio:g} (no false stop).")
        applied[today] = sorted(done)
        cutoff = (datetime.now(ZoneInfo("US/Eastern")).date() - timedelta(days=45)).isoformat()
        st["splits_applied"] = {d: v for d, v in applied.items() if d >= cutoff}
        st["split_check_day"] = today
        self._save_tranche_state()
        self._save_trailing_peaks()
        return True

    @staticmethod
    def _tranche_orders(book, target_qty, prices, book_nav, positions_qty, others_total):
        """Pure: the orders that move ONE book to its targets. Sells are bounded by what the
        book holds AND by (actual position - other books' holdings), so one book can never sell
        another book's shares. Existing holdings are not resized for tiny deltas.
        Returns [(sym, delta_qty, reason)], sells first."""
        sells, buys = [], []
        for sym, q in book.items():
            if sym not in target_qty:
                sellable = min(q, max(0, int(positions_qty.get(sym, 0)) - int(others_total.get(sym, 0))))
                if sellable > 0:
                    sells.append((sym, -sellable, "tranche_exit"))
        for sym, tq in target_qty.items():
            px = prices.get(sym)
            if not px or px <= 0:
                continue
            cur = book.get(sym, 0)
            d = int(tq) - cur
            if cur > 0 and abs(d * px) < book_nav * TRANCHE_MIN_TRADE_PCT:
                continue
            if d > 0:
                buys.append((sym, d, "tranche_rebalance"))
            elif d < 0:
                sellable = min(-d, max(0, int(positions_qty.get(sym, 0)) - int(others_total.get(sym, 0))))
                if sellable > 0:
                    sells.append((sym, -sellable, "tranche_trim"))
        return sells + buys

    @staticmethod
    def _overlay_trims(books, skip_book, prices, book_nav, target_eff, positions_qty, thr=TRANCHE_OVERLAY_THR):
        """Pure (EXP-059 de-risk-only overlay): for every book except `skip_book` (the one just rebuilt),
        if gross / (book_nav x target_eff) > 1/thr, scale every priced holding to int(q x f) where
        f = target / gross. Never scales UP. Skips |delta x px| < TRANCHE_MIN_TRADE_PCT of the book NAV and
        names without a price. Sells are bounded by (actual position - other books' holdings), like
        _tranche_orders. Returns [(book_id, sym, delta_qty<0, reason)] — identical maths to the clean-room
        harness (research/EXP059_frontier.py, overlay_down).
        CREDIT GATE (fixed 2026-10-02): a target of 0 (gate ON at depth 0.00) gives f = 0, i.e. every other book
        is flattened on the tranche day, as the clean room does (`tgt2 <= 0` trims) and as the validated package
        numbers assume. Before, `target_eff <= 0` returned no trims: only the rebuilding book went to cash and the
        other three stayed invested until their own rebuilds (up to 15 more sessions) — the parity test drew a
        continuous leverage and never hit 0."""
        out = []
        if book_nav <= 0:
            return out
        target = max(0.0, book_nav * target_eff)
        for bid, book in books.items():
            if str(bid) == str(skip_book) or not book:
                continue
            gross = 0.0
            for sym, q in book.items():
                px = prices.get(sym)
                if px and px > 0:
                    gross += q * px
            if gross <= 0:
                continue
            f = target / gross
            if f >= thr:
                continue
            others = {}
            for b2, bk2 in books.items():
                if str(b2) == str(bid):
                    continue
                for sym, q in bk2.items():
                    others[sym] = others.get(sym, 0) + q
            for sym, q_old in list(book.items()):
                px = prices.get(sym)
                if not px or px <= 0:
                    continue
                q_new = int(q_old * f)
                dq = q_new - q_old
                if dq >= 0 or abs(dq * px) < book_nav * TRANCHE_MIN_TRADE_PCT:
                    continue
                sellable = min(-dq, max(0, int(positions_qty.get(sym, 0)) - int(others.get(sym, 0))), q_old)
                if sellable > 0:
                    out.append((str(bid), sym, -sellable, "overlay_derisk"))
        return out

    # ── ACCOUNT_ROUNDING (EXP-063): virtual fractional books, whole shares only at the account. All pure. ──────────
    @staticmethod
    def _acct_whole(total, price, nav, mode):
        """Whole shares the ACCOUNT holds for `total` virtual shares (the sum over the books). floor: never more than
        the books want. round: nearest (half up), but never rounded UP through POSITION_CAP of NAV — without a price
        and a NAV a round-up is refused. Identical to research/EXP063_account_rounding.py (acct_floor / acct_round)."""
        if total <= 1e-12:
            return 0
        if mode == "round":
            n = int(total + 0.5)
            if n > total and not (price and price > 0 and nav and nav > 0 and n * price <= POSITION_CAP * nav * 1.0000001):
                n -= 1
            return n
        return int(total + 1e-9)

    @staticmethod
    def _book_totals(books):
        tot = {}
        for b in books.values():
            for s, q in b.items():
                tot[s] = tot.get(s, 0.0) + q
        return tot

    @staticmethod
    def _acct_orders(books_before, books_after, acct_target, prices, nav, mode):
        """Whole-share ACCOUNT orders for every name whose virtual total changed between the two ledgers:
        [(sym, delta, new_target)], sells first. A name whose whole number does not change is not traded (the
        research harness's rule: keep the holding when the rounded count equals the one held)."""
        tb = IBKREngine._book_totals(books_before)
        ta = IBKREngine._book_totals(books_after)
        sells, buys = [], []
        for sym in sorted(set(tb) | set(ta)):
            if abs(ta.get(sym, 0.0) - tb.get(sym, 0.0)) < 1e-12:
                continue
            cur = int(acct_target.get(sym, 0))
            new = IBKREngine._acct_whole(ta.get(sym, 0.0), prices.get(sym), nav, mode)
            if new < cur:
                sells.append((sym, new - cur, new))
            elif new > cur:
                buys.append((sym, new - cur, new))
        return sells + buys

    @staticmethod
    def _reconcile_virtual(books, acct_target, positions_qty, assign_to):
        """Make the virtual ledger agree with the broker. acct_target is the whole-share position the engine
        intends per name; a broker SHORTFALL (a stop, a manual sell, a partial fill) removes that many shares of
        virtual holdings from the books holding the most, a SURPLUS (a manual buy) is credited to `assign_to`, and
        acct_target becomes the broker's. Virtual holdings the account does not hold (Σ < 1 share) are kept.
        Returns (books, acct_target); inputs untouched."""
        books = {t: dict(b) for t, b in books.items()}
        tgt = {s: int(q) for s, q in (acct_target or {}).items() if int(q) > 0}
        for sym in sorted(set(positions_qty) | set(tgt)):
            actual = int(positions_qty.get(sym, 0))
            intended = tgt.get(sym, 0)
            if actual == intended:
                continue
            if actual < intended:
                deficit = float(intended - actual)
                for t in sorted(books, key=lambda t_: -books[t_].get(sym, 0.0)):
                    if deficit <= 1e-12:
                        break
                    take = min(deficit, books[t].get(sym, 0.0))
                    if take > 0:
                        books[t][sym] = books[t][sym] - take
                        deficit -= take
                        if books[t][sym] <= 1e-9:
                            books[t].pop(sym, None)
            else:
                books[assign_to][sym] = books[assign_to].get(sym, 0.0) + (actual - intended)
            if actual > 0:
                tgt[sym] = actual
            else:
                tgt.pop(sym, None)
        return books, tgt

    @staticmethod
    def _virtual_book(book, target_qty, prices, book_nav):
        """The rebuilt book's VIRTUAL holdings: today's fractional targets, except that a change smaller than
        TRANCHE_MIN_TRADE_PCT of the book NAV is skipped (an existing holding keeps its size, a tiny new one is not
        opened) — the clean room's no-trade band. Names no longer targeted (or unpriced) leave the book."""
        new = {}
        for sym, tq in target_qty.items():
            px = prices.get(sym)
            if not px or px <= 0 or tq <= 0:
                continue
            cur = book.get(sym, 0.0)
            if abs((tq - cur) * px) < book_nav * TRANCHE_MIN_TRADE_PCT:
                if cur > 0:
                    new[sym] = cur
                continue
            new[sym] = float(tq)
        return new

    @staticmethod
    def _virtual_overlay(books, skip_book, prices, book_nav, target_eff, thr=TRANCHE_OVERLAY_THR):
        """EXP-059 de-risk-only overlay on VIRTUAL holdings: every book except `skip_book` whose gross is more than
        (1 - thr) above book_nav x target_eff is scaled to q x f, f = target / gross — f = 0 when the target is 0
        (credit gate flat), exactly as the clean room (`tgt2 <= 0` trims). Changes under TRANCHE_MIN_TRADE_PCT of
        the book NAV and unpriced names are skipped. Never scales UP. Returns new books; inputs untouched."""
        out = {t: dict(b) for t, b in books.items()}
        if book_nav <= 0:
            return out
        target = max(0.0, book_nav * target_eff)
        for bid, book in books.items():
            if str(bid) == str(skip_book) or not book:
                continue
            gross = sum(q * prices[s] for s, q in book.items() if prices.get(s) and prices[s] > 0)
            if gross <= 0:
                continue
            f = target / gross
            if f >= thr:
                continue
            for sym, q_old in book.items():
                px = prices.get(sym)
                if not px or px <= 0:
                    continue
                q_new = q_old * f
                if abs((q_new - q_old) * px) < book_nav * TRANCHE_MIN_TRADE_PCT:
                    continue
                if q_new > 1e-9:
                    out[bid][sym] = q_new
                else:
                    out[bid].pop(sym, None)
        return out

    def _rebal_left(self):
        """Trading days until the next rebalance (tranche or legacy), for status messages."""
        if TRANCHES > 1:
            return max(0, TRANCHE_STRIDE - int(self._tranche.get("stride_counter", 0)))
        return max(0, REBAL_DAYS - self._trading_days_since_rebal)

    def _load_rebal_state(self):
        """Resume the rebalance clock from disk so a restart doesn't reset the
        20-day cadence (which would cause an extra rebalance at the next open)."""
        try:
            if REBAL_STATE_FILE.exists():
                import json
                from datetime import date
                d = json.load(open(REBAL_STATE_FILE))
                self._trading_days_since_rebal = d.get("trading_days_since_rebal", REBAL_DAYS)
                lrd = d.get("last_rebal_date");   self._last_rebal_date = date.fromisoformat(lrd) if lrd else None
                lcd = d.get("last_counted_day");  self._last_counted_day = date.fromisoformat(lcd) if lcd else None
                lr = d.get("last_rebalance");     self.last_rebalance = datetime.fromisoformat(lr) if lr else None
                log.info(f"Loaded rebal state: {self._trading_days_since_rebal}/{REBAL_DAYS} days since rebal, last_rebal={self._last_rebal_date}")
        except Exception as e:
            log.warning(f"Could not load rebal state: {e}")

    def _save_rebal_state(self):
        """Persist the rebalance clock so restarts resume the 20-day cadence."""
        try:
            import json
            d = {"trading_days_since_rebal": self._trading_days_since_rebal,
                 "last_rebal_date": self._last_rebal_date.isoformat() if self._last_rebal_date else None,
                 "last_counted_day": self._last_counted_day.isoformat() if self._last_counted_day else None,
                 "last_rebalance": self.last_rebalance.isoformat() if self.last_rebalance else None}
            with open(REBAL_STATE_FILE, "w") as f:
                json.dump(d, f)
        except Exception as e:
            log.warning(f"Could not save rebal state: {e}")

    def _load_trailing_peaks(self):
        """Load trailing peaks from disk (survives restarts)."""
        try:
            if TRAILING_PEAKS_FILE.exists():
                import json
                with open(TRAILING_PEAKS_FILE) as f:
                    data = json.load(f)
                log.info(f"Loaded {len(data)} trailing peaks from disk")
                return data
        except Exception as e:
            log.warning(f"Could not load trailing peaks: {e}")
        return {}

    def _save_trailing_peaks(self):
        """Persist trailing peaks to disk."""
        try:
            import json
            # Only save numeric peak prices, not datetime entries
            peaks = {k: v for k, v in self.trailing_peaks.items()
                     if isinstance(v, (int, float))}
            with open(TRAILING_PEAKS_FILE, "w") as f:
                json.dump(peaks, f)
        except Exception:
            pass

    # ── Vol-scaling overlay ──────────────────────────────────────────────
    def _load_nav_history(self):
        """Load [[date, nav], ...] history from disk."""
        try:
            if NAV_HISTORY_FILE.exists():
                import json
                with open(NAV_HISTORY_FILE) as f:
                    return json.load(f)
        except Exception as e:
            log.warning(f"Could not load NAV history: {e}")
        return []

    def _load_flows(self):
        """[[date, amount], ...] signed capital flows (deposit +, withdrawal -),
        recorded via /deposit. NAV history stays RAW; consumers adjust."""
        try:
            if CAPITAL_FLOWS_FILE.exists():
                import json
                with open(CAPITAL_FLOWS_FILE) as f:
                    return json.load(f)
        except Exception as e:
            log.warning(f"Could not load capital flows: {e}")
        return []

    def _flow_between(self, d0, d1):
        """Net flow with d0 < date <= d1 (ISO strings) — catches flows recorded on
        weekends/holidays between two NAV marks. d0=None (dailyPnL path has no base
        date) -> 0.0, defensively (None < str would TypeError)."""
        if d0 is None or d1 is None:
            return 0.0
        return sum(a for d, a in self._load_flows() if d0 < d <= d1)

    def _is_trading_day(self, d=None):
        """True if d (ISO 'YYYY-MM-DD' str, or None=today ET) is an NYSE trading day.
        Uses pandas_market_calendars when available (handles holidays like Juneteenth);
        falls back to a plain weekday check if the calendar can't be loaded."""
        from datetime import date as _date
        if d is None:
            from zoneinfo import ZoneInfo
            d = datetime.now(ZoneInfo("US/Eastern")).date()
        elif isinstance(d, str):
            d = _date.fromisoformat(d[:10])
        if d.weekday() >= 5:
            return False
        try:
            import pandas_market_calendars as mcal
            iso = d.isoformat()
            return len(mcal.get_calendar("NYSE").valid_days(iso, iso)) > 0
        except Exception:
            return True  # calendar unavailable -> weekday already passed above

    def _close_time_et(self, d):
        """Scheduled NYSE close (hour, minute) in ET for date d — 13:00 on half days; (16, 0) if the calendar is
        unavailable. Cached per date."""
        cache = getattr(self, "_close_cache", None)
        if cache is None:
            cache = self._close_cache = {}
        if d in cache:
            return cache[d]
        t = (16, 0)
        try:
            import pandas as pd
            import pandas_market_calendars as mcal
            sch = mcal.get_calendar("NYSE").schedule(start_date=str(d), end_date=str(d))
            if len(sch):
                c = pd.Timestamp(sch["market_close"].iloc[0]).tz_convert("US/Eastern")
                t = (int(c.hour), int(c.minute))
        except Exception:
            pass
        cache[d] = t
        return t

    def record_nav(self, nav, at_close=False):
        """Append today's NAV once per trading day; keep last 70 days. Skips
        weekends/holidays so flat non-trading days don't dampen the realized-vol
        estimate used for vol-scaling (mirrors the backtest's trading-day series).

        at_close=True marks the authoritative 4pm value (the 16:05 EOD path) and may
        overwrite today's entry. All other callers (e.g. engine startup) only SEED a
        missing entry and never overwrite — an evening restart used to replace the 4pm
        close with an after-hours NAV, corrupting the next day's 'Today' P&L baseline."""
        try:
            import json
            if not self._is_trading_day():
                return
            today = datetime.now().date().isoformat()
            hist = self._load_nav_history()
            prev = hist[-1] if (hist and hist[-1][0] != today) else (hist[-2] if len(hist) > 1 else None)
            if hist and hist[-1][0] == today:
                if not at_close:
                    return               # today already recorded — never clobber the close mark
                hist[-1] = [today, nav]  # authoritative 4pm close value
            else:
                hist.append([today, nav])
            hist = hist[-70:]
            with open(NAV_HISTORY_FILE, "w") as f:
                json.dump(hist, f)
            # SAFETY NET: an unexplained NAV jump usually means an unrecorded
            # deposit/withdrawal — which would poison vol-scaling and P&L. Nudge once.
            if (at_close and prev and prev[1] and
                    abs(nav / prev[1] - 1) > 0.05 and
                    self._flow_between(prev[0], today) == 0):
                send_telegram(
                    f"⚠️ NAV moved {nav / prev[1] - 1:+.1%} today (${prev[1]:,.0f} → ${nav:,.0f}).\n"
                    f"If you deposited or withdrew money, send /deposit &lt;amount&gt; "
                    f"(negative for withdrawal) so vol-scaling and P&amp;L stay honest.")
        except Exception:
            pass

    def _load_close_snapshot(self):
        """Load the most recent market-close portfolio snapshot (or None)."""
        try:
            if CLOSE_SNAPSHOT_FILE.exists():
                import json
                with open(CLOSE_SNAPSHOT_FILE) as f:
                    return json.load(f)
        except Exception as e:
            log.warning(f"Could not load close snapshot: {e}")
        return None

    async def _record_close_snapshot(self):
        """Snapshot the portfolio at the 4pm close so /portfolio and /pnl can show the
        official close value next to the live (after-hours) value. NAV is taken from the
        recorded EOD NAV history when available, so it matches the daily summary exactly."""
        try:
            import json
            s = await self._ibkr_snapshot()
            today = datetime.now().date().isoformat()           # server runs in ET
            hist = self._load_nav_history()
            close_nav = hist[-1][1] if (hist and hist[-1][0] == today and hist[-1][1]) else s["nav"]
            # Freeze IBKR's dailyPnL at the close = the REGULAR-SESSION P&L. /pnl and
            # /daily subtract this from live dailyPnL to show after-hours separately
            # while still matching each other. Deposit-clean (dailyPnL excludes flows).
            _dp = getattr(self, "_pnl_obj", None)
            close_pnl = (float(_dp.dailyPnL) if (_dp is not None and _dp.dailyPnL is not None
                         and _dp.dailyPnL == _dp.dailyPnL and abs(_dp.dailyPnL) < 1e8) else None)
            snap = {
                "date": today,
                "captured": datetime.now().strftime("%H:%M ET"),
                "nav": close_nav, "cash": s["cash"], "gross": s["gross"], "upl": s["upl"],
                "close_pnl": close_pnl,
                "lev": (s["gross"] / close_nav if close_nav else 0),
                "positions": sorted(
                    [{"symbol": it.contract.symbol, "qty": it.position,
                      "value": it.marketValue, "upl": it.unrealizedPNL} for it in s["items"]],
                    key=lambda p: -p["value"]),
            }
            with open(CLOSE_SNAPSHOT_FILE, "w") as f:
                json.dump(snap, f)
            log.info(f"Close snapshot recorded: NAV ${close_nav:,.0f}, {len(snap['positions'])} positions")
            return close_pnl   # broker dailyPnL — so the Daily Close summary matches /pnl exactly
        except Exception as e:
            log.warning(f"Close snapshot failed: {e}")
            return None

    # ── Disconnect alerting (suppress brief blips, escalate real outages) ──
    def _on_disconnect_detected(self):
        """Track outage start. Stay SILENT for brief blips; send ONE loud,
        actionable alert only once the Gateway has been down past the escalate
        threshold (the signature of an IBKR forced-2FA login that needs you)."""
        now = datetime.now()
        if self._disconnect_since is None:
            self._disconnect_since = now
        down_secs = (now - self._disconnect_since).total_seconds()
        if down_secs >= DISCONNECT_ESCALATE_SECS and not self._escalated:
            self._escalated = True
            send_telegram(
                f"🔴 IBKR Gateway still DOWN after {int(down_secs/60)} min — likely needs your 2FA.\n"
                f"Open the IBKR mobile app (IB Key) and approve the login, or the bot can't trade."
            )

    def _on_reconnect(self):
        """Reset outage state. Only confirm recovery if we'd escalated (i.e., it
        was a real outage you were alerted about) — brief blips stay silent."""
        if self._escalated:
            send_telegram("🟢 IBKR reconnected — Gateway back online, trading resumed.")
        self._disconnect_since = None
        self._escalated = False

    def _on_ib_error(self, reqId, errorCode, errorString, contract=None):
        """Log IBKR system messages. Error 1100 = connectivity to IBKR lost while the
        SOCKET stays open (isConnected() keeps returning True), which is exactly the
        silent-hang case the watchdog exists to catch. 1102 = restored."""
        if errorCode == 1100:
            log.error("IBKR Error 1100: connectivity to IBKR lost (socket still open) — watchdog armed")
            if not getattr(self, "_uplink_lost", False):
                self._uplink_lost = True
                send_telegram("🔴 IBKR uplink LOST (Error 1100) — Gateway socket is up but its "
                              "login to IBKR dropped (usually: a phone/web login with the same "
                              "user). Trading is blind until it's back.\n"
                              "→ log out elsewhere, then send /reconnect (needs your 2FA).")
        elif errorCode in (1101, 1102):
            log.info(f"IBKR Error {errorCode}: connectivity restored")
            if getattr(self, "_uplink_lost", False):
                self._uplink_lost = False
                send_telegram(f"🟢 IBKR uplink RESTORED (Error {errorCode}) — session live again.")

    def _start_watchdog(self):
        """Thread (not asyncio — survives a blocked loop): if the main loop makes no
        progress for HANG_TIMEOUT_SECS, alert and force-exit so PM2 restarts us with a
        clean reconnect. Catches Error-1100 hangs and any other stall that isConnected()
        can't see. Reconnect loops keep the heartbeat fresh, so this won't false-fire."""
        self._last_progress = time.time()

        def _watch():
            while True:
                time.sleep(30)
                stale = time.time() - getattr(self, "_last_progress", time.time())
                if stale > HANG_TIMEOUT_SECS:
                    log.error(f"WATCHDOG: no loop progress for {stale:.0f}s — force-restarting")
                    send_telegram(f"🔴 IBKR engine STUCK — no progress for {stale/60:.0f} min "
                                  f"(likely connectivity loss, e.g. you logged in elsewhere). "
                                  f"Auto-restarting; reply /status in ~1 min to confirm it recovered.")
                    os._exit(1)   # PM2 restarts -> fresh connect

        threading.Thread(target=_watch, daemon=True).start()
        log.info(f"Watchdog started (force-restart if no progress > {HANG_TIMEOUT_SECS}s)")

    def compute_vol_scale(self):
        """Scale effective leverage down when realized portfolio vol > VOL_TARGET.
        Returns a multiplier in [VOL_SCALE_FLOOR, 1.0]. 1.0 = no scaling (also
        the default until 20+ NAV days accumulate). Mirrors the backtest:
        vol_scale = clamp(VOL_TARGET / realized_vol, floor, 1.0)."""
        if not VOL_SCALING:
            return 1.0, None
        # COMPLETED SESSIONS ONLY (2026-09-30). record_nav() seeds TODAY's entry at engine start with
        # the then-current NAV. On 2026-09-30 the engine restarted at 00:21 ET after IBKR's nightly
        # reset and wrote the previous evening's after-hours NAV as "2026-09-30"; left in, that entry
        # swapped the oldest real return for a ~0 pseudo-return and moved the book-3 target from
        # 1.41x to 1.46x — i.e. the leverage depended on whether the engine happened to restart
        # overnight. The validated convention (it reproduces the logged 2026-09-09 26.1% / 0.86
        # exactly) is 40 close-to-close returns ending at the LAST COMPLETED close, so today's entry
        # counts only once the 16:05 EOD path has written the authoritative close.
        from zoneinfo import ZoneInfo
        _now = datetime.now(ZoneInfo("US/Eastern"))
        _today = _now.date().isoformat()
        _closed = (_now.hour, _now.minute) >= (16, 10)
        hist = [h for h in self._load_nav_history()
                if self._is_trading_day(h[0]) and (h[0] < _today or _closed)][-(VOL_LOOKBACK + 1):]
        if len(hist) < 20:
            return 1.0, None  # insufficient history — ramp-up, no scaling yet
        # FLOW-ADJUSTED returns: a deposit/withdrawal (/deposit ledger) is not a
        # return — unadjusted, a $10K deposit on $33K NAV reads as a +30% day and
        # slams vol_scale to the floor for the whole lookback window.
        fl = self._load_flows()
        rets = [(hist[i][1] - sum(a for d, a in fl if hist[i - 1][0] < d <= hist[i][0]))
                / hist[i - 1][1] - 1
                for i in range(1, len(hist)) if hist[i - 1][1] > 0]
        if len(rets) < 19:
            return 1.0, None
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        realized_vol = (var ** 0.5) * (252 ** 0.5)
        if realized_vol < 0.01:
            return 1.0, realized_vol
        vol_scale = min(1.0, max(VOL_SCALE_FLOOR, VOL_TARGET / realized_vol))
        return vol_scale, realized_vol

    def compute_credit_derisk(self):
        """Credit-spread de-risk gate multiplier: 1.0 normal, 0.5 while HY-OAS >= p95 of
        its own expanding history (exact parity with the validated backtest math — see
        credit_gate.py). Pure FILE read via credit_gate.gate_status(); the daily cron
        maintains the data, so there is NO network in the trading path. FAIL-SAFE: any
        problem (missing/stale file, import error) -> 1.0, with one Telegram warning per
        day so a dead feed can't silently change sizing."""
        if not CREDIT_GATE:
            return 1.0, None
        try:
            from credit_gate import gate_status
            st = gate_status()
        except Exception as e:
            st = {"derisk": 1.0, "ok": False, "stale": True,
                  "why": f"{type(e).__name__}: {e}", "pctile": None}
        if (not st.get("ok")) or st.get("stale"):
            today = datetime.now().date().isoformat()
            if getattr(self, "_credit_warned", None) != today:
                self._credit_warned = today
                send_telegram(f"⚠️ Credit-gate data problem ({st.get('why') or 'stale data'}) "
                              f"— gate inert at 1.0 (fail-safe). Check the credit_gate cron.")
        return st.get("derisk", 1.0), st

    def get_drawdown_scale(self, current_value):
        """Reduce position sizes as drawdown deepens from peak."""
        if self.portfolio_peak <= 0:
            return 1.0
        dd = 1 - current_value / self.portfolio_peak
        if dd <= 0.10: return 1.00
        if dd <= 0.15: return 0.85
        if dd <= 0.20: return 0.70
        if dd <= 0.25: return 0.50
        return 0.35

    async def connect(self):
        """Connect to IB Gateway."""
        log.info(f"Connecting to IB Gateway at {IB_HOST}:{IB_PORT}...")
        self.ib = IB()
        await self.ib.connectAsync(IB_HOST, IB_PORT, clientId=IB_CLIENT_ID, readonly=False, timeout=20)
        # Request real-time market data (type 1) — live account has streaming subscription.
        # get_market_price() falls back to close if a symbol returns no real-time tick.
        self.ib.reqMarketDataType(1)
        accounts = self.ib.managedAccounts()
        self.account_id = accounts[0] if accounts else None
        self._uplink_lost = False   # fresh session — clear any stale Error-1100 banner
        # Subscribe to IBKR's OWN daily P&L — the broker's authoritative number that
        # ALREADY excludes deposits/withdrawals. This is what /pnl and /daily use, so
        # deposits are handled automatically (no manual /deposit, no fragile detection).
        try:
            self._pnl_obj = self.ib.reqPnL(self.account_id)
        except Exception as e:
            self._pnl_obj = None
            log.warning(f"reqPnL subscription failed: {e}")
        log.info(f"Connected. Account: {self.account_id}")
        send_telegram(f"🟢 IBKR Engine connected. Account: {self.account_id}")

    async def get_account_summary(self):
        """Get account NAV and buying power."""
        summary = {}
        items = await self.ib.accountSummaryAsync()
        for item in items:
            if item.tag in ["NetLiquidation", "TotalCashValue", "BuyingPower", "AvailableFunds"]:
                summary[item.tag] = float(item.value)
        return summary

    async def get_portfolio_value(self):
        """Get current portfolio NAV."""
        summary = await self.get_account_summary()
        return summary.get("NetLiquidation", 0)

    async def update_positions(self):
        """Refresh positions from IBKR."""
        self.positions = {}
        positions = await self.ib.reqPositionsAsync()
        for pos in positions:
            if pos.contract.secType == "STK" and pos.position != 0:
                sym = pos.contract.symbol
                self.positions[sym] = {
                    "qty": int(pos.position),
                    "avg_cost": pos.avgCost,
                    "contract": pos.contract,
                }
        log.info(f"Positions: {list(self.positions.keys())} ({len(self.positions)} total)")

    def fetch_signals(self):
        """Fetch BUY signals from signal server (with health check)."""
        try:
            # Quick health check first — refuse stale signals
            health = requests.get(SIGNAL_HEALTH_URL, timeout=5)
            if health.status_code == 200:
                h = health.json()
                if h.get("is_stale"):
                    log.warning(f"Signal server data is STALE (last update: {h.get('last_update')}) — NOT trading")
                    send_telegram(f"⚠️ IBKR skipping rebalance — signals are STALE")
                    return []
                # FEATURE-COVERAGE GATE (2026-09-02). Staleness and CORRECTNESS are different
                # properties, and only the first was checked. The coverage guard has fired twice
                # (dist_sma200 30.6% on 2026-08-18, 19.7% on 2026-09-01); both times the signals
                # were perfectly FRESH while up to 1,208 of 1,504 names were silently missing from
                # the momentum and lowvol sleeves. Had either landed on a rebalance day this
                # engine would have rebuilt the entire book from ~20% of the universe and logged
                # nothing unusual. Refuse instead — skipping a rebalance costs at most 20 sessions
                # of drift, which is recoverable; trading a corrupt book is not.
                if h.get("coverage_ok") is False:
                    _cov = h.get("coverage", {})
                    _bad = ", ".join(f"{k} {v:.1%}" for k, v in sorted(_cov.items())
                                     if isinstance(v, (int, float)) and v < 0.85)
                    log.error("Signal feature COVERAGE is degraded (%s) — NOT trading", _bad)
                    send_telegram("🚨 IBKR skipping rebalance — feature coverage degraded "
                                  f"({_bad}). Names are being silently dropped from sleeves; "
                                  "the book would be built from a fraction of the universe.")
                    return []
            resp = requests.get(SIGNAL_URL, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                signals = data.get("signals", data) if isinstance(data, dict) else data
                buys = [s for s in signals if s.get("signal") == "BUY"]
                buys.sort(key=lambda s: s.get("probability", 0), reverse=True)
                self.last_signals = buys[:MAX_POSITIONS]
                log.info(f"Signals: {[s['symbol'] for s in self.last_signals]}")
                return self.last_signals
        except Exception as e:
            log.error(f"Signal fetch failed: {e}")
        return []

    def is_market_open(self):
        """US market open = the ET session window AND the signal server's flag.

        BOTH are required, and the ORDER matters. This used to `return` the server's
        market_open flag directly, which made the ET check below unreachable whenever the
        server was up — i.e. essentially always. The server's flag goes TRUE around 09:16
        (the misfire already documented at the rebalance() gate from Jul-3-2026), so on
        2026-08-11 the 20-day rebalance fired at 09:16:39 and submitted every order
        13 minutes BEFORE the open. It was benign that day only because IBKR queued the
        market orders and filled them at 09:30:00-09:30:02 — but the orders sat live and
        cancellable-by-nobody through the pre-market, and every future rebalance would
        repeat it. `_is_trading_day()` did not save us: it validates the DAY, not that the
        session has STARTED.

        So the clock is authoritative on TIME (it cannot misfire early) and the server is
        authoritative on HOLIDAYS/early closes (which a naive clock cannot see). Requiring
        both means a false TRUE from either one cannot open the gate on its own.
        If the server is unreachable we fall back to the clock alone — unchanged from
        before, and the rebalance path additionally gates on NYSE-calendar _is_trading_day().
        """
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("US/Eastern"))
        if now.weekday() >= 5:
            return False
        if now.hour < 9 or now.hour >= 16:
            return False
        if now.hour == 9 and now.minute < 30:
            return False
        # Clock says we are inside the session; let the server veto (holiday / early close).
        try:
            resp = requests.get(SIGNAL_HEALTH_URL, timeout=5)
            if resp.status_code == 200:
                return bool(resp.json().get("market_open", False))
        except Exception:
            log.debug("Signal server unreachable for market_open check, using time fallback")
        return True

    async def get_market_price(self, contract):
        """Get current market price for a contract."""
        await self.ib.qualifyContractsAsync(contract)
        ticker = self.ib.reqMktData(contract, "", False, False)
        await asyncio.sleep(4)  # let the live (type-1) tick populate before reading
        price = ticker.marketPrice()
        self.ib.cancelMktData(contract)
        if price and price > 0 and not util.isNan(price):
            return price
        # Fallback chain: last → close → delayed last → delayed close
        for attr in ["last", "close", "delayedLast", "delayedClose"]:
            val = getattr(ticker, attr, None)
            if val and val > 0 and not util.isNan(val):
                return val
        return None

    async def check_trailing_stops(self):
        """Check and execute trailing stops."""
        portfolio_value = await self.get_portfolio_value()
        if portfolio_value <= 0:
            return

        await self.update_positions()

        if TRANCHES > 1 and self._tranche.get("initialized"):
            await self._check_trailing_stops_tranched()
            return

        # Prune orphan peaks for stocks no longer held — prevents a stale high peak
        # from a prior stint causing an immediate/loose stop if the name is re-bought.
        # Guard on non-empty positions so a transient empty fetch can't nuke live peaks.
        if self.positions:
            for orphan in [s for s in list(self.trailing_peaks) if s not in self.positions]:
                del self.trailing_peaks[orphan]

        for sym, pos in list(self.positions.items()):
            contract = pos.get("contract")
            if not contract:
                contract = Stock(sym, "SMART", "USD")

            price = await self.get_market_price(contract)
            if not price:
                continue

            # Update trailing peak
            if sym not in self.trailing_peaks:
                self.trailing_peaks[sym] = price
            if price > self.trailing_peaks[sym]:
                self.trailing_peaks[sym] = price

            # Check stop
            peak = self.trailing_peaks[sym]
            dd = (price - peak) / peak
            if dd < -TRAILING_STOP:
                log.warning(f"TRAILING STOP: {sym} dropped {dd:.1%} from peak ${peak:.2f}")
                await self.sell_position(sym, pos["qty"], f"trailing_stop ({dd:.1%})")
                self.trailing_peaks.pop(sym, None)  # sell_position already deletes it; idempotent (was del -> KeyError)

        # Persist peaks to disk after every check
        self._save_trailing_peaks()

    async def _check_trailing_stops_tranched(self):
        """Per-book trailing stops (peak keyed 'book:SYM'): a book that bought a name later at a
        lower price has its own, lower peak -- the backtest's construction. A stop sells only that
        book's shares (bounded by the actual position minus the other books' holdings)."""
        if ACCOUNT_ROUNDING != "off":
            return await self._check_trailing_stops_acct()
        st = self._tranche
        cal_ok = self._apply_todays_splits()                # splits BEFORE any reconciliation (see SPLIT_CHECK)
        positions_qty = {s: int(p["qty"]) for s, p in self.positions.items() if p["qty"] > 0}
        suspect = set() if cal_ok else self._split_like(st["books"], positions_qty)
        if suspect and getattr(self, "_split_suspect_alerted", None) != (datetime.now().date(), frozenset(suspect)):
            self._split_suspect_alerted = (datetime.now().date(), frozenset(suspect))
            log.error(f"SPLIT-LIKE quantity change with no split calendar: {sorted(suspect)} — held out of stops")
            send_telegram(f"⚠️ Share count changed by a split-like ratio for {sorted(suspect)} and the split calendar "
                          "is unavailable: their stops and ledger are frozen until it is read. Please check.")
        if positions_qty:
            pq = dict(positions_qty)
            for s_ in suspect:                               # leave a suspected split's ledger untouched
                pq[s_] = sum(b.get(s_, 0) for b in st["books"].values())
            st["books"] = self._reconcile_books(st["books"], pq, str(st["next_tranche"]))
            live_keys = {f"{t}:{s}" for t, b in st["books"].items() for s in b}
            for orphan in [k for k in list(self.trailing_peaks) if k not in live_keys]:
                del self.trailing_peaks[orphan]
        if STOP_AT_CLOSE:
            from zoneinfo import ZoneInfo
            _now = datetime.now(ZoneInfo("US/Eastern"))
            _today = _now.date().isoformat()
            _ch, _cm = self._close_time_et(_now.date())
            _mins = _now.hour * 60 + _now.minute
            if not ((_ch * 60 + _cm) - STOP_WINDOW_MIN <= _mins < _ch * 60 + _cm) or st.get("stop_eval_day") == _today:
                self._save_tranche_state()                  # reconciliation / split results only
                self._save_trailing_peaks()
                return
            log.info(f"STOP CHECK at the close window ({_now:%H:%M} ET, close {_ch:02d}:{_cm:02d}): peaks and 40% stops "
                     "evaluated once, backtest rule")
        for sym, pos in list(self.positions.items()):
            if sym in suspect:
                continue
            holders = [t for t, b in st["books"].items() if b.get(sym, 0) > 0]
            if not holders:
                continue
            contract = pos.get("contract") or Stock(sym, "SMART", "USD")
            price = await self.get_market_price(contract)
            self._last_progress = time.time()          # 39 names x ~4s per check; feed the watchdog
            if not price:
                continue
            for t in holders:
                key = f"{t}:{sym}"
                self.trailing_peaks[key] = max(price, self.trailing_peaks.get(key, 0))
                peak = self.trailing_peaks[key]
                dd = (price - peak) / peak
                if price <= peak * (1.0 - TRAILING_STOP):     # the backtest's comparison (p <= peak x 0.60)
                    others = sum(b.get(sym, 0) for tt, b in st["books"].items() if tt != t)
                    qty = min(st["books"][t][sym], max(0, positions_qty.get(sym, 0) - others))
                    log.warning(f"TRAILING STOP book {t}: {sym} dropped {dd:.1%} from peak ${peak:.2f} -> sell {qty}")
                    if qty > 0:
                        await self.sell_position(sym, qty, f"trailing_stop book {t} ({dd:.1%})")
                        positions_qty[sym] = max(0, positions_qty.get(sym, 0) - qty)
                    st["books"][t].pop(sym, None)
                    self.trailing_peaks.pop(key, None)
        if STOP_AT_CLOSE:
            st["stop_eval_day"] = _today
        self._save_tranche_state()
        self._save_trailing_peaks()

    # ── ACCOUNT_ROUNDING (EXP-063) engine paths ─────────────────────────────────────────────────────────────
    def _acct_init(self, positions_qty, assign_to):
        """First use of ACCOUNT_ROUNDING (or a floor <-> round switch): adopt the broker's whole-share positions as
        the engine's intended account position. On the very first use the ledger is still whole shares from the
        per-book regime, so it is first reconciled the old way — otherwise a stop that sold shares since the last
        reconciliation would be bought back by the first account-level order."""
        st = self._tranche
        if st.get("acct_mode") == ACCOUNT_ROUNDING and st.get("acct_target") is not None:
            return
        first = st.get("acct_target") is None
        if first:
            st["books"] = self._reconcile_books({t: {s: int(q) for s, q in b.items()} for t, b in st["books"].items()},
                                                positions_qty, assign_to)
            st["books"] = {t: {s: float(q) for s, q in b.items() if q > 0} for t, b in st["books"].items()}
        st["acct_target"] = {s: int(q) for s, q in positions_qty.items() if int(q) > 0}
        prev, st["acct_mode"] = st.get("acct_mode"), ACCOUNT_ROUNDING
        self._save_tranche_state()
        log.warning(f"ACCOUNT ROUNDING {ACCOUNT_ROUNDING.upper()} active (was {prev or 'off'}): "
                    f"{len(st['acct_target'])} positions adopted as the account's whole-share target")
        send_telegram(f"🧮 Account-level rounding is now {ACCOUNT_ROUNDING.upper()}: books keep fractional shares and "
                      f"only the account rounds to whole shares. {len(st['acct_target'])} current positions adopted "
                      "unchanged — nothing is traded by the switch itself.")

    async def _check_trailing_stops_acct(self):
        """ACCOUNT_ROUNDING version of _check_trailing_stops_tranched: per-book peaks and the backtest's stop rule on
        EVERY virtual holding — including names the account holds 0 whole shares of, as the clean room does — and a
        stop removes that book's virtual slice; the account sells only what its whole-share position loses."""
        st = self._tranche
        cal_ok = self._apply_todays_splits()                # splits BEFORE any reconciliation (see SPLIT_CHECK)
        positions_qty = {s: int(p["qty"]) for s, p in self.positions.items() if p["qty"] > 0}
        self._acct_init(positions_qty, str(st["next_tranche"]))
        suspect = set() if cal_ok else self._split_like(st["books"], positions_qty, st["acct_target"])
        if suspect and getattr(self, "_split_suspect_alerted", None) != (datetime.now().date(), frozenset(suspect)):
            self._split_suspect_alerted = (datetime.now().date(), frozenset(suspect))
            log.error(f"SPLIT-LIKE quantity change with no split calendar: {sorted(suspect)} — held out of stops")
            send_telegram(f"⚠️ Share count changed by a split-like ratio for {sorted(suspect)} and the split calendar "
                          "is unavailable: their stops and ledger are frozen until it is read. Please check.")
        pq = dict(positions_qty)
        for s_ in suspect:                                   # leave a suspected split's ledger untouched
            pq[s_] = int(st["acct_target"].get(s_, 0))
        st["books"], st["acct_target"] = self._reconcile_virtual(st["books"], st["acct_target"], pq,
                                                                 str(st["next_tranche"]))
        if positions_qty:                                    # guard: a transient empty fetch must not wipe peaks
            live_keys = {f"{t}:{s}" for t, b in st["books"].items() for s in b}
            for orphan in [k for k in list(self.trailing_peaks) if k not in live_keys]:
                del self.trailing_peaks[orphan]
        if STOP_AT_CLOSE:
            from zoneinfo import ZoneInfo
            _now = datetime.now(ZoneInfo("US/Eastern"))
            _today = _now.date().isoformat()
            _ch, _cm = self._close_time_et(_now.date())
            _mins = _now.hour * 60 + _now.minute
            if not ((_ch * 60 + _cm) - STOP_WINDOW_MIN <= _mins < _ch * 60 + _cm) or st.get("stop_eval_day") == _today:
                self._save_tranche_state()
                self._save_trailing_peaks()
                return
            log.info(f"STOP CHECK at the close window ({_now:%H:%M} ET, close {_ch:02d}:{_cm:02d}): peaks and 40% stops "
                     "evaluated once on every virtual holding, backtest rule (account-level rounding)")
        nav = (await self.get_portfolio_value()) if ACCOUNT_ROUNDING == "round" else None
        for sym in sorted({s for b in st["books"].values() for s in b}):
            if sym in suspect:
                continue
            holders = [t for t, b in st["books"].items() if b.get(sym, 0) > 0]
            contract = (self.positions.get(sym) or {}).get("contract") or Stock(sym, "SMART", "USD")
            price = await self.get_market_price(contract)
            self._last_progress = time.time()
            if not price:
                continue
            stopped = []
            for t in holders:
                key = f"{t}:{sym}"
                self.trailing_peaks[key] = max(price, self.trailing_peaks.get(key, 0))
                peak = self.trailing_peaks[key]
                if price <= peak * (1.0 - TRAILING_STOP):     # the backtest's comparison (p <= peak x 0.60)
                    stopped.append((t, (price - peak) / peak, peak))
            if not stopped:
                continue
            after = {t: dict(b) for t, b in st["books"].items()}
            for t, _, _ in stopped:
                after[t].pop(sym, None)
            orders = self._acct_orders(st["books"], after, st["acct_target"], {sym: price}, nav, ACCOUNT_ROUNDING)
            for t, dd, peak in stopped:
                log.warning(f"TRAILING STOP book {t}: {sym} dropped {dd:.1%} from peak ${peak:.2f} -> its virtual "
                            f"{st['books'][t][sym]:.2f} sh leave the book")
            for s_, d, new in orders:
                if d < 0:                                    # a stop never buys
                    await self.sell_position(s_, -d, f"trailing_stop book {'+'.join(t for t, _, _ in stopped)} "
                                                     f"({stopped[0][1]:.1%})")
                    if new > 0:
                        st["acct_target"][s_] = new
                    else:
                        st["acct_target"].pop(s_, None)
            st["books"] = after
            for t, _, _ in stopped:
                self.trailing_peaks.pop(f"{t}:{sym}", None)
            self._save_tranche_state()
            self._save_trailing_peaks()
        if STOP_AT_CLOSE:
            st["stop_eval_day"] = _today
        self._save_tranche_state()
        self._save_trailing_peaks()

    async def sell_position(self, symbol, qty, reason="rebalance"):
        """Sell a position. Never sell more than currently held (prevents accidental shorts)."""
        # Refresh positions to get actual qty
        await self.update_positions()
        actual_pos = self.positions.get(symbol, {})
        actual_qty = actual_pos.get("qty", 0)

        if actual_qty <= 0:
            log.warning(f"SKIP SELL {symbol}: no long position (qty={actual_qty})")
            return None

        sell_qty = min(abs(qty), actual_qty)  # never sell more than held

        contract = Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        order = MarketOrder("SELL", sell_qty)
        order.tif = "DAY"
        trade = self.ib.placeOrder(contract, order)
        await asyncio.sleep(3)

        status = trade.orderStatus.status
        filled = trade.orderStatus.filled
        price = trade.orderStatus.avgFillPrice

        if price and price > 0:
            log.info(f"SELL {sell_qty} {symbol}: {status} filled={filled} @ ${price:.2f} ({reason})")
            send_telegram(f"📉 SELL {sell_qty} {symbol} @ ${price:.2f} | {reason}")
        else:
            log.info(f"SELL {sell_qty} {symbol}: {status} filled={filled} — market order, fill pending ({reason})")
            send_telegram(f"📉 SELL {sell_qty} {symbol} — market order submitted, fill pending | {reason}")

        # Clean up tracking
        if symbol in self.trailing_peaks:
            del self.trailing_peaks[symbol]

        return trade

    async def buy_position(self, symbol, qty, reason="signal"):
        """Buy a position."""
        if qty <= 0:
            log.warning(f"SKIP BUY {symbol}: invalid qty={qty}")
            return None
        if qty > 10000:
            log.error(f"SANITY CHECK: {symbol} qty={qty} exceeds 10000 — aborting buy")
            send_telegram(f"🔴 SANITY CHECK: tried to buy {qty} shares of {symbol}!")
            return None
        contract = Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        order = MarketOrder("BUY", qty)
        order.tif = "DAY"
        trade = self.ib.placeOrder(contract, order)
        await asyncio.sleep(3)

        status = trade.orderStatus.status
        filled = trade.orderStatus.filled
        price = trade.orderStatus.avgFillPrice

        if price and price > 0:
            log.info(f"BUY {qty} {symbol}: {status} filled={filled} @ ${price:.2f} ({reason})")
            send_telegram(f"📈 BUY {qty} {symbol} @ ${price:.2f} | {reason}")
        else:
            # Market order not filled within the wait (e.g., queued pre-open) — avgFillPrice is 0.
            log.info(f"BUY {qty} {symbol}: {status} filled={filled} — market order, fill pending ({reason})")
            send_telegram(f"📈 BUY {qty} {symbol} — market order submitted, fill pending | {reason}")

        return trade

    @staticmethod
    def _calibrate_quantities(signals, prices, nav, vol_scale, credit_derisk=1.0, whole=True):
        """CLOSED-LOOP position sizing. Chooses integer share counts whose ACTUAL
        gross (after the 15% cap and whole-share truncation) hits
        EFFECTIVE_LEVERAGE x vol_scale x credit_derisk of NAV.

        Replaces the open-loop LEVERAGE=1.8 overshoot: that constant was tuned for
        ~$30K rounding drag, so as NAV grows (drag shrinks) realized leverage would
        creep silently toward the raw multiplier — past the 1.49x optimum. Here the
        multiplier m starts AT the target (no overshoot), we simulate cap+truncation
        with real prices, and rescale m to close the gap. gross(m) is a monotone
        step function, so 4 fixed-point passes converge to within ~1 share per name.
        m is hard-capped at LEVERAGE (the old constant, now a safety ceiling) so the
        worst case equals the old behavior, never exceeds it.

        Pure function (no self, no I/O) — unit-testable offline.
        whole=False (ACCOUNT_ROUNDING): fractional VIRTUAL quantities — no truncation, so the loop converges at once.
        Returns (qty_by_symbol, final_multiplier, projected_gross_$)."""
        priced = [(s["symbol"], s.get("probability", 0), prices[s["symbol"]])
                  for s in signals if prices.get(s["symbol"], 0) and prices[s["symbol"]] > 0]
        if not priced or nav <= 0:
            return {}, 0.0, 0.0
        total_prob = sum(p for _, p, _ in priced)
        target_gross = nav * EFFECTIVE_LEVERAGE * vol_scale * credit_derisk
        m = EFFECTIVE_LEVERAGE * vol_scale * credit_derisk   # pass 1: assume zero rounding drag
        qty, gross = {}, 0.0
        for i in range(4):
            qty, gross = {}, 0.0
            for sym, prob, px in priced:
                w = (prob / total_prob) * m if (total_prob > 0 and prob > 0) else m / MAX_POSITIONS
                w = min(w, POSITION_CAP)        # v12: 15% cap AFTER vol-scale, matches backtest
                q = int(nav * w / px) if whole else nav * w / px
                if q > 0:
                    qty[sym] = q
                    gross += q * px
            if i == 3 or gross <= 0:
                break                            # keep qty consistent with the m that built it
            m = min(m * (target_gross / gross), LEVERAGE)
        return qty, m, gross

    async def rebalance(self):
        """Rebalance portfolio to match signal server picks.

        v12: Matches backtest exactly:
        - Full reconstruction every REBAL_DAYS trading days
        - On rebal day: sell ALL not-in-target, buy ALL in-target, resize ALL
        - Between rebal days: only trailing stops fire, NO buying/selling
        """
        # Rebal clock (_trading_days_since_rebal / _last_rebal_date / _last_counted_day) is
        # initialized AND loaded-from-disk in __init__, so it survives restarts.
        # Only count trading days when market is open. BOTH gates required: the signal
        # server's market_open flag misfired TRUE at 9:16am on the Jul-3-2026 holiday
        # (counted a phantom trading day -> would have rebalanced a day before the JS
        # engine, on a different signal). _is_trading_day() is the NYSE-calendar,
        # holiday-aware check; it also stops orders being queued on a misfired holiday.
        if not self.is_market_open() or not self._is_trading_day():
            return
        if TRANCHES > 1:
            await self.rebalance_tranche()
            return

        # Count trading days (only increment once per calendar day)
        today = datetime.now().date()
        if self._last_counted_day != today:
            self._last_counted_day = today
            self._trading_days_since_rebal += 1
            log.info(f"Trading day count: {self._trading_days_since_rebal}/{REBAL_DAYS}")
            self._save_rebal_state()  # persist daily so the cadence survives restarts

        if self._trading_days_since_rebal < REBAL_DAYS:
            return  # only trailing stops fire between rebal days

        signals = self.fetch_signals()
        if not signals:
            log.warning("No signals available — skipping rebalance")
            return

        log.info(f"═══ REBALANCE DAY ({self._trading_days_since_rebal}d since last) ═══")
        # NOTE (2026-07-11 audit fix): the day counter is reset AT THE END of this method,
        # after the buy loop completes. Resetting here meant a mid-rebalance failure
        # (gateway drop, crash) left a half-built book untouched for 20 days. Now a
        # failure leaves the counter >= 20, so the next cycle simply retries: completed
        # sells are no-ops (positions already gone) and missing buys resume — same
        # convergent semantics as the JS engine's REBALANCE COMPLETE gate.

        # SAFETY: Close any accidental short positions first
        await self.update_positions()
        for sym, pos in list(self.positions.items()):
            if pos["qty"] < 0:
                log.warning(f"EMERGENCY COVER: {sym} has short position ({pos['qty']} shares)")
                contract = Stock(sym, "SMART", "USD")
                await self.ib.qualifyContractsAsync(contract)
                cover_order = MarketOrder("BUY", abs(pos["qty"]))
                cover_order.tif = "DAY"
                trade = self.ib.placeOrder(contract, cover_order)
                await asyncio.sleep(5)
                log.info(f"Cover order status: {trade.orderStatus.status} filled={trade.orderStatus.filled}")
                send_telegram(f"⚠️ COVERING accidental short: {sym} ({abs(pos['qty'])} shares)")

        portfolio_value = await self.get_portfolio_value()
        if portfolio_value <= 0:
            log.error("Portfolio value is 0 — skipping rebalance")
            return

        await self.update_positions()

        target_symbols = set(s["symbol"] for s in signals)
        held_symbols = set(self.positions.keys())

        # 1. SELL ALL positions not in signals (no min-hold on rebal day — matches backtest)
        for sym in held_symbols - target_symbols:
            pos = self.positions[sym]
            log.info(f"REBAL SELL {sym} — no longer in target set")
            await self.sell_position(sym, pos["qty"], "rebalance_exit")

        # Wait for sells to settle
        if held_symbols - target_symbols:
            await asyncio.sleep(2)
            await self.update_positions()
            portfolio_value = await self.get_portfolio_value()

        # Vol-scaling overlay: scale effective leverage by realized portfolio vol.
        # Logs the realized-leverage path for the live-vs-backtest watch-item.
        vol_scale, realized_vol = self.compute_vol_scale()
        # Credit de-risk gate: multiplies the leverage target alongside vol_scale.
        credit_derisk, credit_st = self.compute_credit_derisk()
        if credit_derisk < 1.0:
            log.warning(f"CREDIT GATE ON: HY-OAS pctile {credit_st['pctile']:.1%} "
                        f"-> gross-leverage target x{credit_derisk:.2f}")
            send_telegram(f"🛡️ CREDIT GATE ON: HY credit spread at the "
                          f"{credit_st['pctile']:.0%} percentile of its history — "
                          f"leverage target cut to "
                          f"{EFFECTIVE_LEVERAGE * vol_scale * credit_derisk:.2f}x until stress passes.")
        elif credit_st and credit_st.get("ok"):
            log.info(f"CREDIT-GATE: HY-OAS {credit_st['latest']:.2f} "
                     f"pctile {credit_st['pctile']:.1%} -> off (1.00)")
        target_eff = EFFECTIVE_LEVERAGE * vol_scale * credit_derisk
        if realized_vol is not None:
            log.info(f"VOL-SCALE: realized_vol={realized_vol:.1%} target={VOL_TARGET:.0%} "
                     f"-> scale={vol_scale:.2f} -> effective leverage target {target_eff:.2f}x "
                     f"(base {EFFECTIVE_LEVERAGE})")
            send_telegram(f"📊 Vol-scale: vol {realized_vol:.0%} → lev target {target_eff:.2f}x ({vol_scale:.2f}× base)")
        else:
            log.info(f"VOL-SCALE: ramp-up (insufficient NAV history) — no scaling, "
                     f"leverage target {EFFECTIVE_LEVERAGE}x")

        # 2. Fetch prices for ALL targets first — closed-loop sizing needs the full
        # price vector before any quantity is chosen.
        live_prices = {}
        for sig in signals:
            sym = sig["symbol"]
            contract = Stock(sym, "SMART", "USD")
            price = await self.get_market_price(contract)
            if not price or price <= 0:
                log.warning(f"Cannot get price for {sym} — skipping")
                continue
            live_prices[sym] = price

        # 2b. Closed-loop sizing: integer quantities whose ACTUAL gross hits the
        # EFFECTIVE_LEVERAGE target (see _calibrate_quantities for why).
        target_qty_map, sizing_mult, projected_gross = self._calibrate_quantities(
            signals, live_prices, portfolio_value, vol_scale, credit_derisk)
        log.info(f"SIZING: adaptive mult {sizing_mult:.2f} (ceiling {LEVERAGE:.2f}) -> "
                 f"projected gross ${projected_gross:,.0f} = "
                 f"{(projected_gross / portfolio_value if portfolio_value else 0):.2f}x NAV "
                 f"(target {EFFECTIVE_LEVERAGE * vol_scale * credit_derisk:.2f}x)")

        # 3. BUY new positions / adjust existing
        for sig in signals:
            sym = sig["symbol"]
            if sym not in live_prices:
                continue
            price = live_prices[sym]
            current_qty = self.positions.get(sym, {}).get("qty", 0)
            target_qty = target_qty_map.get(sym, 0)
            delta_qty = target_qty - current_qty

            # Skip if delta is too small — ONLY for existing holdings (avoid churn).
            delta_value = abs(delta_qty * price)
            if current_qty > 0 and delta_value < portfolio_value * MIN_TRADE_PCT:
                continue

            if delta_qty > 0:
                # BUY (new position or top-up)
                await self.buy_position(sym, delta_qty, "rebalance")
                # Only set trailing peak if new position or price is higher than existing peak
                existing_peak = self.trailing_peaks.get(sym, 0)
                if price > existing_peak:
                    self.trailing_peaks[sym] = price
            elif delta_qty < 0:
                # TRIM (sell excess)
                await self.sell_position(sym, abs(delta_qty), "trim_overweight")

        # Rebalance COMPLETED — only now reset the day counter (see note at method top:
        # a failure anywhere above leaves the counter >= 20 and the next cycle retries).
        self._trading_days_since_rebal = 0
        # keep this a date object (not .isoformat() string): _load_rebal_state reads it via
        # date.fromisoformat and _save_rebal_state calls .isoformat() on it — passing a string
        # here made the end-of-rebalance save throw "'str' object has no attribute 'isoformat'",
        # so the counter reset never persisted (disk stuck at 20 -> restart would re-rebalance).
        self._last_rebal_date = datetime.now().date()
        self.last_rebalance = datetime.now()
        self._save_rebal_state()
        await self.update_positions()
        log.info(f"Rebalance complete. Positions: {list(self.positions.keys())}")

    async def rebalance_tranche(self):
        """One sub-book every TRANCHE_STRIDE trading days (see the TRANCHES block at the top).
        Mirrors rebalance() step for step -- same signal gate, same emergency cover, same
        vol-scale x credit-gate target, same closed-loop integer sizing -- applied to ONE book
        of NAV/TRANCHES. Called only from rebalance() after the market-open/trading-day gates."""
        st = self._tranche
        today = datetime.now().date().isoformat()
        if st.get("last_counted_day") != today:
            st["last_counted_day"] = today
            st["stride_counter"] = int(st.get("stride_counter", 0)) + 1
            log.info(f"Tranche day count: {st['stride_counter']}/{TRANCHE_STRIDE} (next book {st['next_tranche']})")
            self._save_tranche_state()
        if st["stride_counter"] < TRANCHE_STRIDE:
            return

        signals = self.fetch_signals()
        if not signals:
            log.warning("No signals available — skipping tranche rebalance")
            return
        t = int(st["next_tranche"]) % TRANCHES
        log.info(f"═══ TRANCHE REBALANCE: book {t} of {TRANCHES} ({st['stride_counter']}d since last) ═══")

        # SAFETY: close any accidental short first (same as the legacy path)
        await self.update_positions()
        for sym, pos in list(self.positions.items()):
            if pos["qty"] < 0:
                log.warning(f"EMERGENCY COVER: {sym} has short position ({pos['qty']} shares)")
                contract = Stock(sym, "SMART", "USD")
                await self.ib.qualifyContractsAsync(contract)
                cover_order = MarketOrder("BUY", abs(pos["qty"]))
                cover_order.tif = "DAY"
                trade = self.ib.placeOrder(contract, cover_order)
                await asyncio.sleep(5)
                send_telegram(f"⚠️ COVERING accidental short: {sym} ({abs(pos['qty'])} shares)")
        portfolio_value = await self.get_portfolio_value()
        if portfolio_value <= 0:
            log.error("Portfolio value is 0 — skipping tranche rebalance")
            return
        await self.update_positions()
        positions_qty = {s: int(p["qty"]) for s, p in self.positions.items() if p["qty"] > 0}

        # Transition (first tranche day ever): the existing single book becomes TRANCHES equal books.
        if not st.get("initialized"):
            st["books"] = self._split_books(positions_qty, TRANCHES)
            # carry the legacy single-book peaks into every book's slice, so a holding that is
            # already 30% off its high keeps its 40% stop reference instead of resetting to today
            for sym in positions_qty:
                legacy_peak = self.trailing_peaks.get(sym)
                if isinstance(legacy_peak, (int, float)) and legacy_peak > 0:
                    for tt in range(TRANCHES):
                        if st["books"][str(tt)].get(sym, 0) > 0:
                            self.trailing_peaks[f"{tt}:{sym}"] = float(legacy_peak)
            st["initialized"] = True
            log.info(f"Tranche transition: split {len(positions_qty)} holdings across {TRANCHES} books")
            send_telegram(f"🧩 Tranche transition: existing {len(positions_qty)} holdings split into "
                          f"{TRANCHES} sub-books; book {t} rebuilds today, the others follow every "
                          f"{TRANCHE_STRIDE} sessions.")
        # Stock splits first (see SPLIT_CHECK): a split must scale the ledger, not be "reconciled" into one book.
        if st.get("initialized") and not self._apply_todays_splits():
            suspect = self._split_like(st["books"], positions_qty,
                                       st.get("acct_target") if ACCOUNT_ROUNDING != "off" else None)
            if suspect:
                log.error(f"Tranche rebuild paused: split-like quantity change {sorted(suspect)} and no split calendar")
                send_telegram(f"⏸️ Book {t} rebuild paused: {sorted(suspect)} share counts changed by a split-like "
                              "ratio and the split calendar is unavailable. Retrying every 10 minutes.")
                return
        if ACCOUNT_ROUNDING != "off":                  # EXP-063: virtual books, whole shares at the account
            await self._rebuild_book_acct(t, signals, portfolio_value, positions_qty)
            return
        # Reconcile bookkeeping with the broker (stops, manual trades, partial fills since last time).
        st["books"] = self._reconcile_books(st["books"], positions_qty, str(t))
        book = st["books"][str(t)]
        others_total = {}
        for tt, b in st["books"].items():
            if tt != str(t):
                for sym, q in b.items():
                    others_total[sym] = others_total.get(sym, 0) + q

        book_nav = portfolio_value / TRANCHES
        vol_scale, realized_vol = self.compute_vol_scale()
        credit_derisk, credit_st = self.compute_credit_derisk()
        if credit_derisk < 1.0:
            log.warning(f"CREDIT GATE ON: HY-OAS pctile {credit_st['pctile']:.1%} -> book {t} target x{credit_derisk:.2f}")
            send_telegram(f"🛡️ CREDIT GATE ON: HY credit spread at the {credit_st['pctile']:.0%} percentile — "
                          f"book {t} rebuilt at {EFFECTIVE_LEVERAGE * vol_scale * credit_derisk:.2f}x "
                          f"(x{credit_derisk:.2f}); the other books follow on their own days.")
        elif credit_st and credit_st.get("ok"):
            log.info(f"CREDIT-GATE: HY-OAS {credit_st['latest']:.2f} pctile {credit_st['pctile']:.1%} -> off (1.00)")
        target_eff = EFFECTIVE_LEVERAGE * vol_scale * credit_derisk
        if realized_vol is not None:
            log.info(f"VOL-SCALE: realized_vol={realized_vol:.1%} target={VOL_TARGET:.0%} -> scale={vol_scale:.2f} "
                     f"-> book {t} leverage target {target_eff:.2f}x")
            send_telegram(f"📊 Vol-scale: vol {realized_vol:.0%} → book {t} lev target {target_eff:.2f}x ({vol_scale:.2f}× base)")

        live_prices = {}
        for sig in signals:
            sym = sig["symbol"]
            price = await self.get_market_price(Stock(sym, "SMART", "USD"))
            self._last_progress = time.time()          # ~4s per name; keep the watchdog fed
            if not price or price <= 0:
                log.warning(f"Cannot get price for {sym} — skipping")
                continue
            live_prices[sym] = price
        target_qty, sizing_mult, projected_gross = self._calibrate_quantities(
            signals, live_prices, book_nav, vol_scale, credit_derisk)
        log.info(f"SIZING book {t}: NAV/{TRANCHES}=${book_nav:,.0f}, mult {sizing_mult:.2f} -> projected gross "
                 f"${projected_gross:,.0f} = {(projected_gross / book_nav if book_nav else 0):.2f}x book NAV "
                 f"(target {target_eff:.2f}x)")
        orders = self._tranche_orders(book, target_qty, live_prices, book_nav, positions_qty, others_total)
        n_sell = sum(1 for _, d, _ in orders if d < 0)
        n_buy = len(orders) - n_sell
        send_telegram(f"🔄 Tranche rebalance — book {t}/{TRANCHES}: {n_sell} sells, {n_buy} buys, "
                      f"book NAV ${book_nav:,.0f}, target {target_eff:.2f}x")
        # INCIDENT 2026-09-16 (book 1): a rebuild takes 4-6 minutes of blocking awaits (a 4s price
        # tick per name + 3s per order) with no heartbeat, so the HANG watchdog force-restarted the
        # process after 15 sells + 16 buys. The ledger was only written at the END of the rebuild,
        # so the restarted engine reconciled the already-executed sells against the STALE ledger,
        # charged them to the largest holders (other books) and then "exited" book 1's phantom
        # slices a second time: 4 PAYX + 1 MU (~$1.4k) sold that belonged to books 0/2/3.
        # Fix: (1) heartbeat the watchdog after every price fetch and every order; (2) persist the
        # ledger + peaks after EVERY fill so a crash at any point leaves an accurate book and the
        # retry only completes what is missing.
        for sym, d, reason in orders:
            if d < 0:
                await self.sell_position(sym, -d, reason)
                book[sym] = book.get(sym, 0) + d           # d is negative
                if book[sym] <= 0:
                    book.pop(sym, None)
                    self.trailing_peaks.pop(f"{t}:{sym}", None)
            else:
                await self.buy_position(sym, d, reason)
                book[sym] = book.get(sym, 0) + d
                key = f"{t}:{sym}"
                if live_prices[sym] > self.trailing_peaks.get(key, 0):
                    self.trailing_peaks[key] = live_prices[sym]
            st["books"][str(t)] = book
            self._save_tranche_state()
            self._save_trailing_peaks()
            self._last_progress = time.time()          # keep the HANG watchdog fed mid-rebuild
        # EXP-059 de-risk-only overlay for the OTHER books (flag OFF by default; see the TRANCHE_OVERLAY_DOWN block).
        if TRANCHE_OVERLAY_DOWN:
            try:
                await self.update_positions()
                positions_qty = {s_: int(p_["qty"]) for s_, p_ in self.positions.items() if p_["qty"] > 0}
                held_elsewhere = {s_ for tt, b_ in st["books"].items() if tt != str(t) for s_ in b_}
                for sym in sorted(held_elsewhere - set(live_prices)):
                    px_ = await self.get_market_price(Stock(sym, "SMART", "USD"))
                    self._last_progress = time.time()
                    if px_ and px_ > 0:
                        live_prices[sym] = px_
                trims = self._overlay_trims(st["books"], str(t), live_prices, book_nav, target_eff, positions_qty)
                if trims:
                    by_book = {}
                    for bid, _s, _d, _r in trims:
                        by_book[bid] = by_book.get(bid, 0) + 1
                    log.info(f"OVERLAY de-risk: target {target_eff:.2f}x -> {len(trims)} trims across books {sorted(by_book)}")
                    send_telegram(f"🪂 Overlay de-risk: {len(trims)} trims in books {sorted(by_book)} to the {target_eff:.2f}x target "
                                  f"(vol-scale {vol_scale:.2f} x gate {credit_derisk:.2f}); never levers up.")
                    for bid, sym, d, reason in trims:
                        await self.sell_position(sym, -d, reason)
                        b_ = st["books"][bid]
                        b_[sym] = b_.get(sym, 0) + d
                        if b_[sym] <= 0:
                            b_.pop(sym, None)
                            self.trailing_peaks.pop(f"{bid}:{sym}", None)
                        self._save_tranche_state()
                        self._save_trailing_peaks()
                        self._last_progress = time.time()
                else:
                    log.info(f"OVERLAY de-risk: no book above the {target_eff:.2f}x target by more than {1 - TRANCHE_OVERLAY_THR:.0%} — no trims")
            except Exception as e:
                log.error(f"OVERLAY de-risk step failed (books untouched beyond persisted fills): {e}")
        # Whatever the broker actually filled is picked up by _reconcile_books next time.
        st["books"][str(t)] = book
        st["stride_counter"] = 0
        st["next_tranche"] = (t + 1) % TRANCHES
        st["last_tranche"] = t
        st["last_tranche_rebal"] = today
        self._save_tranche_state()
        self._save_trailing_peaks()
        # keep the legacy fields meaningful for status/EOD messages
        self._trading_days_since_rebal = 0
        self._last_rebal_date = datetime.now().date()
        self.last_rebalance = datetime.now()
        self._save_rebal_state()
        await self.update_positions()
        log.info(f"Tranche rebalance complete (book {t}). Positions: {list(self.positions.keys())}")

    async def _rebuild_book_acct(self, t, signals, portfolio_value, positions_qty):
        """ACCOUNT_ROUNDING (EXP-063) second half of rebalance_tranche: book `t` gets FRACTIONAL virtual targets and
        the account trades, per name, only the change of its whole-share position (floor / round of the books'
        sum). Same signal gate, vol-scale x credit-gate target, sizing, overlay and closing bookkeeping as the
        per-book path. Crash safety as INCIDENT 2026-09-16: every name's fill and ledger change are persisted
        before the next name, so a retry only completes what is missing."""
        st = self._tranche
        today = datetime.now().date().isoformat()
        self._acct_init(positions_qty, str(t))
        st["books"], st["acct_target"] = self._reconcile_virtual(st["books"], st["acct_target"], positions_qty, str(t))
        book_nav = portfolio_value / TRANCHES
        vol_scale, realized_vol = self.compute_vol_scale()
        credit_derisk, credit_st = self.compute_credit_derisk()
        if credit_derisk < 1.0:
            log.warning(f"CREDIT GATE ON: HY-OAS pctile {credit_st['pctile']:.1%} -> book {t} target x{credit_derisk:.2f}")
            send_telegram(f"🛡️ CREDIT GATE ON: HY credit spread at the {credit_st['pctile']:.0%} percentile — "
                          f"book {t} rebuilt at {EFFECTIVE_LEVERAGE * vol_scale * credit_derisk:.2f}x "
                          f"(x{credit_derisk:.2f}); the other books follow on their own days.")
        elif credit_st and credit_st.get("ok"):
            log.info(f"CREDIT-GATE: HY-OAS {credit_st['latest']:.2f} pctile {credit_st['pctile']:.1%} -> off (1.00)")
        target_eff = EFFECTIVE_LEVERAGE * vol_scale * credit_derisk
        if realized_vol is not None:
            log.info(f"VOL-SCALE: realized_vol={realized_vol:.1%} target={VOL_TARGET:.0%} -> scale={vol_scale:.2f} "
                     f"-> book {t} leverage target {target_eff:.2f}x")
            send_telegram(f"📊 Vol-scale: vol {realized_vol:.0%} → book {t} lev target {target_eff:.2f}x ({vol_scale:.2f}× base)")
        live_prices = {}
        for sig in signals:
            sym = sig["symbol"]
            price = await self.get_market_price(Stock(sym, "SMART", "USD"))
            self._last_progress = time.time()
            if not price or price <= 0:
                log.warning(f"Cannot get price for {sym} — skipping")
                continue
            live_prices[sym] = price
        target_qty, sizing_mult, projected_gross = self._calibrate_quantities(
            signals, live_prices, book_nav, vol_scale, credit_derisk, whole=False)
        log.info(f"SIZING book {t} (account-level {ACCOUNT_ROUNDING}): NAV/{TRANCHES}=${book_nav:,.0f}, mult "
                 f"{sizing_mult:.2f} -> virtual gross ${projected_gross:,.0f} = "
                 f"{(projected_gross / book_nav if book_nav else 0):.2f}x book NAV (target {target_eff:.2f}x)")
        old_book = dict(st["books"].get(str(t), {}))
        new_book = self._virtual_book(old_book, target_qty, live_prices, book_nav)
        books_after = {k: dict(v) for k, v in st["books"].items()}
        books_after[str(t)] = new_book
        orders = self._acct_orders(st["books"], books_after, st["acct_target"], live_prices, portfolio_value,
                                   ACCOUNT_ROUNDING)
        n_sell = sum(1 for _, d, _ in orders if d < 0)
        send_telegram(f"🔄 Tranche rebalance — book {t}/{TRANCHES} (account-level {ACCOUNT_ROUNDING}): {n_sell} sells, "
                      f"{len(orders) - n_sell} buys, book NAV ${book_nav:,.0f}, target {target_eff:.2f}x")
        order_of = {sym: (d, new) for sym, d, new in orders}
        changed = {s for s in set(old_book) | set(new_book) if abs(new_book.get(s, 0.0) - old_book.get(s, 0.0)) > 1e-12}
        for sym in [s for s, _, _ in orders] + sorted(changed - set(order_of)):
            if sym in order_of:
                d, new = order_of[sym]
                if d < 0:
                    await self.sell_position(sym, -d, "tranche_exit" if new == 0 else "tranche_trim")
                else:
                    await self.buy_position(sym, d, "tranche_rebalance")
                if new > 0:
                    st["acct_target"][sym] = new
                else:
                    st["acct_target"].pop(sym, None)
            if sym in new_book:
                st["books"][str(t)][sym] = new_book[sym]
                key = f"{t}:{sym}"
                if new_book[sym] > old_book.get(sym, 0.0) and live_prices.get(sym, 0) > self.trailing_peaks.get(key, 0):
                    self.trailing_peaks[key] = live_prices[sym]
            else:
                st["books"][str(t)].pop(sym, None)
                self.trailing_peaks.pop(f"{t}:{sym}", None)
            self._save_tranche_state()
            self._save_trailing_peaks()
            self._last_progress = time.time()
        if TRANCHE_OVERLAY_DOWN:
            try:
                held_elsewhere = {s_ for tt, b_ in st["books"].items() if tt != str(t) for s_ in b_}
                for sym in sorted(held_elsewhere - set(live_prices)):
                    px_ = await self.get_market_price(Stock(sym, "SMART", "USD"))
                    self._last_progress = time.time()
                    if px_ and px_ > 0:
                        live_prices[sym] = px_
                after2 = self._virtual_overlay(st["books"], str(t), live_prices, book_nav, target_eff)
                orders2 = [o for o in self._acct_orders(st["books"], after2, st["acct_target"], live_prices,
                                                        portfolio_value, ACCOUNT_ROUNDING) if o[1] < 0]
                moved = sorted(s_ for s_ in self._book_totals(st["books"])
                               if abs(self._book_totals(after2).get(s_, 0.0) - self._book_totals(st["books"]).get(s_, 0.0)) > 1e-12)
                if moved:
                    log.info(f"OVERLAY de-risk: target {target_eff:.2f}x -> {len(moved)} virtual trims, "
                             f"{len(orders2)} account sells")
                    send_telegram(f"🪂 Overlay de-risk: books above the {target_eff:.2f}x target trimmed "
                                  f"(vol-scale {vol_scale:.2f} x gate {credit_derisk:.2f}); {len(orders2)} account "
                                  "sells; never levers up.")
                    sells2 = {s_: (d_, n_) for s_, d_, n_ in orders2}
                    for sym in moved:
                        if sym in sells2:
                            d_, n_ = sells2[sym]
                            await self.sell_position(sym, -d_, "overlay_derisk")
                            if n_ > 0:
                                st["acct_target"][sym] = n_
                            else:
                                st["acct_target"].pop(sym, None)
                        for bid in st["books"]:
                            if bid == str(t):
                                continue
                            if sym in after2[bid]:
                                st["books"][bid][sym] = after2[bid][sym]
                            elif sym in st["books"][bid]:
                                st["books"][bid].pop(sym, None)
                                self.trailing_peaks.pop(f"{bid}:{sym}", None)
                        self._save_tranche_state()
                        self._save_trailing_peaks()
                        self._last_progress = time.time()
                else:
                    log.info(f"OVERLAY de-risk: no book above the {target_eff:.2f}x target by more than "
                             f"{1 - TRANCHE_OVERLAY_THR:.0%} — no trims")
            except Exception as e:
                log.error(f"OVERLAY de-risk step failed (books untouched beyond persisted fills): {e}")
        st["stride_counter"] = 0
        st["next_tranche"] = (t + 1) % TRANCHES
        st["last_tranche"] = t
        st["last_tranche_rebal"] = today
        self._save_tranche_state()
        self._save_trailing_peaks()
        self._trading_days_since_rebal = 0
        self._last_rebal_date = datetime.now().date()
        self.last_rebalance = datetime.now()
        self._save_rebal_state()
        await self.update_positions()
        log.info(f"Tranche rebalance complete (book {t}, account-level {ACCOUNT_ROUNDING}). "
                 f"Positions: {list(self.positions.keys())}")

    # ═══════════════════════════════════════════════════════════════
    # SHORT SLEEVE
    # ═══════════════════════════════════════════════════════════════
    def load_short_events(self):
        """Load pending short events from EDGAR monitor."""
        if not SHORT_EVENTS_FILE.exists():
            return []
        try:
            with open(SHORT_EVENTS_FILE) as f:
                events = json.load(f)
            # Filter to primary events only
            primary = [e for e in events
                       if e.get("is_primary", False)
                       and any(t in SHORT_TRIGGER_TYPES for t in e.get("event_types", []))]
            return primary
        except Exception as e:
            log.error(f"Failed to load short events: {e}")
            return []

    async def check_short_exits(self):
        """Check short positions for exit conditions."""
        for sym, pos in list(self.short_positions.items()):
            if pos["qty"] == 0:
                continue

            contract = Stock(sym, "SMART", "USD")
            price = await self.get_market_price(contract)
            if not price:
                continue

            pos["days_held"] += 1
            should_exit = False
            reason = ""

            # Hold period complete
            if pos["days_held"] >= SHORT_HOLD_DAYS:
                should_exit = True
                reason = "hold_complete"

            # Stop loss: stock ROSE 25% from entry
            if price / pos["entry_price"] - 1 > SHORT_STOP_LOSS:
                should_exit = True
                reason = f"stop_loss (stock up {price/pos['entry_price']-1:.0%})"

            if should_exit:
                # Cover: buy to close
                await self.cover_short(sym, pos["qty"], reason)

    async def short_sell(self, symbol, qty, reason="event_short"):
        """Short sell a stock."""
        contract = Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        order = MarketOrder("SELL", qty)
        order.tif = "DAY"
        trade = self.ib.placeOrder(contract, order)
        await asyncio.sleep(3)

        status = trade.orderStatus.status
        filled = trade.orderStatus.filled
        price = trade.orderStatus.avgFillPrice

        log.info(f"SHORT {qty} {symbol}: {status} filled={filled} @ ${price:.2f} ({reason})")
        send_telegram(f"🔴 SHORT {qty} {symbol} @ ${price:.2f} | {reason}")

        if status in ["Filled", "Submitted", "PreSubmitted"]:
            self.short_positions[symbol] = {
                "qty": int(qty),
                "entry_price": price if price > 0 else 0,
                "entry_date": datetime.now().isoformat(),
                "event_type": reason,
                "days_held": 0,
            }
        return trade

    async def cover_short(self, symbol, qty, reason="exit"):
        """Buy to cover a short position."""
        contract = Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        order = MarketOrder("BUY", abs(qty))
        trade = self.ib.placeOrder(contract, order)
        await asyncio.sleep(3)

        status = trade.orderStatus.status
        filled = trade.orderStatus.filled
        price = trade.orderStatus.avgFillPrice

        entry = self.short_positions.get(symbol, {}).get("entry_price", 0)
        pnl = (entry - price) / entry * 100 if entry > 0 else 0

        log.info(f"COVER {qty} {symbol}: {status} @ ${price:.2f} P&L={pnl:+.1f}% ({reason})")
        send_telegram(f"🟢 COVER {qty} {symbol} @ ${price:.2f} | P&L={pnl:+.1f}% | {reason}")

        if symbol in self.short_positions:
            del self.short_positions[symbol]
        if symbol in self.short_recent:
            self.short_recent[symbol] = datetime.now()
        return trade

    def check_short_kill_switch(self):
        """Check sleeve-level circuit breaker (-35% DD → halt)."""
        if not self.short_positions:
            return False

        # Compute sleeve cumulative value (sum of all short P&L)
        sleeve_pnl = sum(
            pos.get("entry_price", 0) * pos.get("qty", 0)  # this is approximate
            for pos in self.short_positions.values()
        )
        if sleeve_pnl > self.short_sleeve_peak:
            self.short_sleeve_peak = sleeve_pnl

        if self.short_sleeve_peak > 0:
            dd = (sleeve_pnl - self.short_sleeve_peak) / self.short_sleeve_peak
            if dd < -0.35 and not self.short_halted:
                log.warning(f"SHORT KILL SWITCH: sleeve DD = {dd:.1%}")
                send_telegram(f"🛑 SHORT KILL SWITCH: DD = {dd:.1%} — halting new entries")
                self.short_halted = True
            elif self.short_halted and dd > -0.15:
                log.info(f"Short kill switch released: DD = {dd:.1%}")
                self.short_halted = False

        return self.short_halted

    async def process_short_events(self):
        """Process new short events from EDGAR monitor."""
        if not SHORT_ENABLED:
            return

        # Kill switch check
        if self.check_short_kill_switch():
            return

        if len(self.short_positions) >= SHORT_MAX_POSITIONS:
            return

        events = self.load_short_events()
        if not events:
            return

        portfolio_value = await self.get_portfolio_value()
        short_budget = portfolio_value * SHORT_ALLOCATION
        per_position = short_budget / SHORT_MAX_POSITIONS

        # Get long positions to avoid conflict (don't short what we're long)
        await self.update_positions()
        long_syms = set(self.positions.keys())

        for event in events:
            if len(self.short_positions) >= SHORT_MAX_POSITIONS:
                break

            ticker = event.get("ticker", "")
            if not ticker:
                continue

            # Already in short position
            if ticker in self.short_positions:
                continue

            # Conflict: held long
            if ticker in long_syms:
                log.info(f"Short skip {ticker} — held long")
                continue

            # Dedup cooldown
            if ticker in self.short_recent:
                last = self.short_recent[ticker]
                if isinstance(last, str):
                    last = datetime.fromisoformat(last)
                if (datetime.now() - last).days < SHORT_DEDUP_DAYS:
                    continue

            # Get price and check filters
            contract = Stock(ticker, "SMART", "USD")
            try:
                await self.ib.qualifyContractsAsync(contract)
            except Exception:
                log.debug(f"Failed to qualify contract for {ticker}")
                continue

            price = await self.get_market_price(contract)
            if not price or price < SHORT_MIN_PRICE:
                continue

            # SMA50 filter: must be below 50-day SMA (critical for avoiding V-recoveries)
            try:
                bars = await self.ib.reqHistoricalDataAsync(
                    contract, endDateTime="", durationStr="70 D",
                    barSizeSetting="1 day", whatToShow="ADJUSTED_LAST",
                    useRTH=True, formatDate=1)
                if bars and len(bars) >= 50:
                    closes = [b.close for b in bars[-50:]]
                    sma50 = sum(closes) / len(closes)
                    if price >= sma50:
                        log.info(f"Short skip {ticker} — above SMA50 ({price:.0f} >= {sma50:.0f})")
                        continue
                else:
                    log.warning(f"Short skip {ticker} — insufficient price history")
                    continue
            except Exception as e:
                log.warning(f"Short skip {ticker} — SMA50 check failed: {e}")
                continue

            # Size the position
            shares = int(per_position / price)
            if shares <= 0:
                continue

            event_types = ", ".join(event.get("event_types", []))
            log.info(f"Short signal: {ticker} — {event_types}")
            await self.short_sell(ticker, shares, f"event: {event_types}")
            self.short_recent[ticker] = datetime.now()

    # ═══════════════════════════════════════════════════════════════
    # TELEGRAM COMMAND BOT
    #   reads: open to the allowlist (READONLY_COMMANDS)
    #   actions (/deploy places live BUY orders, /reconnect, /deposit): OWNER-ONLY,
    #   default-deny — anything not in READONLY_COMMANDS requires the owner chat id.
    # ═══════════════════════════════════════════════════════════════
    def _tg_send_raw(self, text, chat_id=None):
        """Send a reply to a Telegram chat (defaults to the primary chat). Tries HTML
        parse mode first (bold headers + <pre> aligned tables); if Telegram rejects the
        markup (400 parse error), resends as plain text so a reply is never dropped."""
        try:
            r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                              json={"chat_id": chat_id or TELEGRAM_CHAT, "text": text,
                                    "parse_mode": "HTML"}, timeout=10)
            if r.status_code != 200:  # bad markup — fall back to plain so the user still gets it
                import re
                requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                              json={"chat_id": chat_id or TELEGRAM_CHAT,
                                    "text": re.sub(r"</?(b|i|code|pre)>", "", text)}, timeout=10)
        except Exception:
            pass

    def _tg_allowed_chats(self):
        """Chat IDs allowed to use the command bot. Live-editable via
        data/telegram_allowed.json (a JSON list of IDs) — no restart needed.
        Defaults to just the primary chat if the file is absent."""
        import json
        f = Path(__file__).resolve().parent / "data" / "telegram_allowed.json"
        try:
            if f.exists():
                return set(str(c) for c in json.load(open(f)))
        except Exception:
            pass
        return {str(TELEGRAM_CHAT)} if TELEGRAM_CHAT else set()

    def _alpaca_get(self, path):
        """GET the Alpaca paper API; returns parsed JSON or None."""
        ak = (os.getenv("ALPACA_API_KEY") or "").strip()
        sk = (os.getenv("ALPACA_SECRET_KEY") or "").strip()
        if not ak or not sk:
            return None
        try:
            r = requests.get("https://paper-api.alpaca.markets" + path,
                             headers={"APCA-API-KEY-ID": ak, "APCA-API-SECRET-KEY": sk}, timeout=10)
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    @staticmethod
    def _alpaca_baseline_from(cash, poss, bars, fills, use_prev=True, official_prev=False):
        """Alpaca equity at the START of the session the bars describe (use_prev=True: the previous
        session's close) or at the END of it (use_prev=False: that session's close), rebuilt from the
        account itself. Pure — no I/O, unit-testable.

        WHY not acct['last_equity']: found WRONG 2026-12-17 — Alpaca reported last_equity 985,699 (and a
        1D portfolio-history bar of 970,477) for the 12-16 close, while cash + positions x official close
        was 1,016,647 and the hourly history said ~1,017,900, so /pnl and /daily showed +6.7% on a +3.4%
        day. Formula (exact, ignoring fees): base = cash_now + sum(qty_now x prev) + sum(buys q x (fill -
        prev)) - sum(sells q x (fill - prev)), i.e. undo today's trades at their fill prices. Names
        without a price are counted at their current market value (no move). None when >20% of
        holdings, or any filled name, lack a price — the caller then shows n/a, never a wrong number.
        official_prev=True (market open): the position's lastday_price = the OFFICIAL previous close
        (IEX prevDailyBar differed by 0.12% of the book on 2026-12-17); it resets in Alpaca's evening
        processing, so after hours the IEX bar is used."""
        key = "prev" if use_prev else "close"
        base, missing = float(cash or 0), 0
        for p in poss or []:
            b = bars.get(p["symbol"]) or {}
            off = float(p.get("lastday_price") or 0) if (use_prev and official_prev) else 0
            px = off or b.get(key) or (float(p.get("lastday_price") or 0) if use_prev else 0)
            if px:
                base += float(p["qty"]) * float(px)
            else:
                missing += 1
                base += float(p.get("market_value") or 0)
        if poss and missing > 0.2 * len(poss):
            return None
        if use_prev:
            held_off = ({p["symbol"]: float(p.get("lastday_price") or 0) for p in poss or []}
                        if official_prev else {})
            for f in fills or []:
                pv = held_off.get(f.get("symbol")) or (bars.get(f.get("symbol")) or {}).get("prev")
                if not pv:
                    return None
                sgn = 1.0 if str(f.get("side", "")).lower() == "buy" else -1.0
                base += sgn * float(f["qty"]) * (float(f["price"]) - float(pv))
        return base

    def _alpaca_baseline(self, acct, poss, bars, session_day, use_prev=True):
        """I/O wrapper: fetches that session's FILL activities (and prices for names sold out today)."""
        fills = []
        if use_prev and session_day:
            fills = self._alpaca_get(f"/v2/account/activities/FILL?date={session_day}&page_size=100")
            if fills is None:
                return None
            need = [f.get("symbol") for f in fills if f.get("symbol") and f.get("symbol") not in bars]
            if need:
                bars.update(self._alpaca_daily_bars(need))
        return self._alpaca_baseline_from(acct.get("cash", 0), poss, bars, fills, use_prev,
                                          official_prev=self.is_market_open())

    @staticmethod
    def _ibkr_fallback_bars(items, snap, today):
        """Price the IBKR book WITHOUT the Alpaca data API: px = IBKR's own portfolio mark
        (ib.portfolio() marketPrice), prev = the last 4pm close snapshot's value/qty. Only
        symbols with both numbers are returned; a snapshot dated today is not a 'previous'
        close and yields nothing. Pure: no I/O, unit-testable."""
        out = {}
        try:
            if not snap or not snap.get("positions") or str(snap.get("date")) == str(today):
                return out
            prev = {}
            for p in snap["positions"]:
                q = float(p.get("qty") or 0)
                v = float(p.get("value") or 0)
                if q > 0 and v > 0:
                    prev[p["symbol"]] = v / q
            for it in items or []:
                sym = getattr(getattr(it, "contract", None), "symbol", None)
                px = float(getattr(it, "marketPrice", 0) or 0)
                if sym and px > 0 and prev.get(sym, 0) > 0:
                    out[sym] = {"px": px, "close": px, "prev": prev[sym],
                                "bar_date": str(today), "src": "ibkr"}
        except Exception:
            return {}
        return out

    def _alpaca_daily_bars(self, symbols):
        """Per-symbol daily price data from the Alpaca DATA API (works for ANY symbol,
        not just Alpaca holdings — used to price the IBKR book's daily moves too).
        Returns {sym: {px, close, prev, bar_date}}: px = latest trade (live-ish, IEX),
        close = today's session close (dailyBar), prev = previous session close.
        NOTE: chosen over the positions API's intraday fields because those RESET after
        Alpaca's evening EOD processing (change_today=0 at night); daily bars stay correct."""
        ak = (os.getenv("ALPACA_API_KEY") or "").strip()
        sk = (os.getenv("ALPACA_SECRET_KEY") or "").strip()
        out = {}
        if not ak or not sk or not symbols:
            return out
        syms = sorted(set(symbols))
        for i in range(0, len(syms), 50):
            try:
                r = requests.get("https://data.alpaca.markets/v2/stocks/snapshots",
                                 params={"symbols": ",".join(syms[i:i + 50]), "feed": "iex"},
                                 headers={"APCA-API-KEY-ID": ak, "APCA-API-SECRET-KEY": sk},
                                 timeout=10)
                if r.status_code != 200:
                    continue
                for sym, s in r.json().items():
                    daily = s.get("dailyBar") or {}
                    prev = s.get("prevDailyBar") or {}
                    lt = s.get("latestTrade") or {}
                    out[sym] = {"px": lt.get("p") or daily.get("c"),
                                "close": daily.get("c"), "prev": prev.get("c"),
                                "bar_date": (daily.get("t") or "")[:10]}
            except Exception:
                continue
        return out

    async def _ibkr_snapshot(self):
        """Live IBKR NAV + per-position P&L from the engine's own connection."""
        summary = await self.get_account_summary()
        nav = summary.get("NetLiquidation", 0.0)
        cash = summary.get("TotalCashValue", 0.0)
        items = [it for it in self.ib.portfolio()
                 if it.position != 0 and it.contract.secType == "STK"]
        gross = sum(abs(it.marketValue) for it in items)
        upl = sum(it.unrealizedPNL for it in items)
        return {"nav": nav, "cash": cash, "gross": gross, "upl": upl,
                "lev": (gross / nav if nav else 0), "items": items}

    # Commands open to every allowlisted user — pure reads, no state change.
    # DEFAULT-DENY: anything NOT in this set is owner-only, so any action command
    # (now /reconnect, and any added later) is automatically restricted to the owner.
    READONLY_COMMANDS = frozenset({
        "start", "help", "portfolio", "positions", "alpaca", "pnl", "daily",
        "status", "signals", "rebal", "data", "connection"})

    def _tg_header(self, title, mkt_open=None):
        """Uniform one-line command header: bold title · time · market state.
        Carries the uplink-lost banner so EVERY panel warns when IBKR figures
        may be frozen (2026-07-12: /status said connected while the Gateway's
        IBKR login was dead and all IBKR numbers were stale cache)."""
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("US/Eastern"))
        state = "" if mkt_open is None else (" · 🟢 open" if mkt_open else " · 🌙 closed")
        head = f"<b>{title}</b> · <i>{now.strftime('%b %d, %I:%M %p').replace(' 0', ' ')}{state}</i>\n"
        if getattr(self, "_uplink_lost", False):
            head += "🔴 <b>IBKR uplink LOST — IBKR figures may be frozen · /reconnect</b>\n"
        return head

    @staticmethod
    def _tg_table(rows):
        """Monospace-align rows WITHOUT <pre>: one <code> span per line. Telegram puts
        a copy-chip overlay on <pre> blocks (it covers the top-right numbers); per-line
        <code> keeps the alignment and has no overlay."""
        return "\n".join(f"<code>{r}</code>" for r in rows)

    @staticmethod
    def _chip(x):
        """Green/red chip for gains/losses (Telegram has no colored text — squares are
        the color channel; 🟢/🔵 circles stay reserved for the IBKR/Alpaca book markers)."""
        return "🟩" if x >= 0 else "🟥"

    async def _handle_command(self, text, chat_id=None):
        cmd = text.split()[0].lower().lstrip("/").split("@")[0]
        # Owner = the configured TELEGRAM_CHAT_ID (8746062845). Only the owner may run
        # commands that act on the live engine; everyone else allowlisted gets reads only.
        is_owner = bool(TELEGRAM_CHAT) and str(chat_id) == str(TELEGRAM_CHAT)
        if cmd not in self.READONLY_COMMANDS and not is_owner:
            log.info(f"Telegram: non-owner chat {chat_id} blocked from action '/{cmd}'")
            return ("🔒 Read-only access.\nThat command performs an action on the live "
                    "engine and is restricted to the account owner.\nYou can use every "
                    "read-only command — send /help to see them.")
        if cmd in ("start", "help"):
            base = (self._tg_header("🤖 AutoTrader Bot") +
                    "\n<b>💵 Money</b>\n"
                    "/pnl — today, after-hours &amp; total gains\n"
                    "/daily — <i>today's move, position by position</i>\n"
                    "/portfolio — NAV, cash, leverage (both books)\n"
                    "\n<b>📋 Books</b>\n"
                    "/positions — IBKR holdings + P&amp;L since entry\n"
                    "/alpaca — Alpaca paper holdings + P&amp;L\n"
                    "\n<b>⚙️ System</b>\n"
                    "/status — engine + signal health\n"
                    "/connection — live data-feed round-trip test\n"
                    "/signals — current top picks\n"
                    "/rebal — rebalance countdown\n"
                    "/data — data freshness check")
            if is_owner:
                base += ("\n\n<b>🔑 Owner</b>\n"
                         "/reconnect — force a clean engine/Gateway reconnect\n"
                         "/deposit &lt;amt&gt; — record a deposit (negative = withdrawal)\n"
                         "/deploy — put idle cash to work now (preview, then /deploy go)")
            return base
        handlers = {"portfolio": self._cmd_portfolio, "positions": self._cmd_positions,
                    "alpaca": self._cmd_alpaca, "pnl": self._cmd_pnl, "daily": self._cmd_daily,
                    "status": self._cmd_status,
                    "signals": self._cmd_signals, "rebal": self._cmd_rebal, "data": self._cmd_data,
                    "connection": self._cmd_connection, "reconnect": self._cmd_reconnect}
        if cmd == "deposit":
            arg = text.split(maxsplit=1)[1] if len(text.split()) > 1 else None
            return self._cmd_deposit(arg)
        if cmd == "deploy":
            arg = text.split(maxsplit=1)[1].strip().lower() if len(text.split()) > 1 else None
            return await self._cmd_deploy(arg)
        h = handlers.get(cmd)
        if not h:
            return f"Unknown command: /{cmd}. Try /help"
        out = h()
        return await out if asyncio.iscoroutine(out) else out

    async def _cmd_portfolio(self):
        import html as _h
        await self._detect_capital_flow()   # keep the flows ledger current on any look
        mkt_open = self.is_market_open()
        out = [self._tg_header("📊 PORTFOLIO", mkt_open)]
        try:
            s = await self._ibkr_snapshot()
            out.append("<b>🟢 IBKR LIVE</b>\n" + self._tg_table([
                f"{'NAV':<10}│ ${s['nav']:>10,.0f}",
                f"{'Cash':<10}│ ${s['cash']:>10,.0f}",
                f"{'Positions':<10}│ {len(s['items']):>11}",
                f"{'Leverage':<10}│ {s['lev']:>10.2f}x"]))
        except Exception as e:
            out.append(f"<b>🟢 IBKR LIVE</b> — ⚠️ {self._ib_err_text(e)}")
        # "at close" line ONLY if the snapshot is the ACTUAL last trading close (its date
        # matches the NAV history's last trading day). A snapshot left over from a
        # non-trading-day restart (e.g. the 7/12 Sunday one) is stale and its leverage
        # would contradict the live line — hide it rather than show a phantom close.
        snap = self._load_close_snapshot()
        hist = self._load_nav_history()
        last_close_date = hist[-1][0] if hist else None
        if snap and snap.get("date") == last_close_date:
            out.append(f"<i>at close {snap['date']}: ${snap['nav']:,.0f} · "
                       f"{len(snap.get('positions', []))} pos · {snap.get('lev', 0):.2f}x</i>")
        acct = self._alpaca_get("/v2/account"); poss = self._alpaca_get("/v2/positions")
        if acct:
            eq = float(acct.get("equity", 0)); cash = float(acct.get("cash", 0))
            gross = sum(abs(float(p["market_value"])) for p in poss) if poss else 0
            out.append("\n<b>🔵 ALPACA PAPER</b>\n" + self._tg_table([
                f"{'NAV':<10}│ ${eq:>10,.0f}",
                f"{'Cash':<10}│ ${cash:>10,.0f}",
                f"{'Positions':<10}│ {len(poss) if poss else 0:>11}",
                f"{'Leverage':<10}│ {(gross/eq if eq else 0):>10.2f}x"]))
        else:
            out.append("\n<b>🔵 ALPACA PAPER</b> — unavailable")
        return "\n".join(out)

    async def _cmd_positions(self):
        s = await self._ibkr_snapshot()
        items = sorted(s["items"], key=lambda it: -it.marketValue)
        rule = "   " + "─" * 6 + "┼" + "─" * 7 + "┼" + "─" * 8 + "┼" + "─" * 4
        rows = [f"   {'SYM':<6}│{'VALUE':>6} │{'P&L':>7} │{'%':>4}", rule]
        for it in items:
            cost = it.marketValue - it.unrealizedPNL
            pct = (it.unrealizedPNL / cost * 100) if cost else 0
            rows.append(f"{self._chip(it.unrealizedPNL)} {it.contract.symbol:<6}│{it.marketValue:>6,.0f} │{it.unrealizedPNL:>+7,.0f} │{pct:>+4.0f}")
        rows.append(rule)
        rows.append(f"{self._chip(s['upl'])} {'ALL':<6}│{s['gross']:>6,.0f} │{s['upl']:>+7,.0f} │")
        return (self._tg_header("📈 IBKR POSITIONS", self.is_market_open())
                + f"{len(items)} positions · P&amp;L since entry\n\n"
                + self._tg_table(rows))

    def _cmd_alpaca(self):
        poss = self._alpaca_get("/v2/positions")
        if poss is None:
            return "<b>🔵 ALPACA</b> — unavailable"
        poss = sorted(poss, key=lambda p: -float(p["market_value"]))
        upl = sum(float(p["unrealized_pl"]) for p in poss)
        gross = sum(abs(float(p["market_value"])) for p in poss)
        rule = "   " + "─" * 6 + "┼" + "─" * 10 + "┼" + "─" * 9 + "┼" + "─" * 4
        rows = [f"   {'SYM':<6}│{'VALUE':>9} │{'P&L':>8} │{'%':>4}", rule]
        for p in poss[:30]:
            rows.append(f"{self._chip(float(p['unrealized_pl']))} {p['symbol']:<6}│{float(p['market_value']):>9,.0f}"
                        f" │{float(p['unrealized_pl']):>+8,.0f} │{float(p['unrealized_plpc'])*100:>+4.0f}")
        rows.append(rule)
        rows.append(f"{self._chip(upl)} {'ALL':<6}│{gross:>9,.0f} │{upl:>+8,.0f} │")
        return (self._tg_header("🔵 ALPACA POSITIONS", self.is_market_open())
                + f"{len(poss)} positions · P&amp;L since entry\n\n"
                + self._tg_table(rows))

    def _ibkr_today_pnl(self, live_nav):
        """CANONICAL IBKR 'today' P&L — used by BOTH /pnl and /daily so they agree.
        PREFERS IBKR's OWN dailyPnL (the reqPnL subscription) — the broker's
        authoritative daily number that ALREADY EXCLUDES deposits/withdrawals, so
        deposits are handled AUTOMATICALLY with no manual /deposit and no fragile
        detection. Falls back to the NAV-history baseline only if the subscription
        isn't populated yet. Returns (pnl, label, pct_base, base_date)."""
        from datetime import date as _date
        dp = getattr(self, "_pnl_obj", None)
        if dp is not None and dp.dailyPnL is not None and dp.dailyPnL == dp.dailyPnL \
                and abs(dp.dailyPnL) < 1e8:
            pnl = float(dp.dailyPnL)
            pct_base = (live_nav - pnl) or live_nav   # start-of-session value (deposit-clean)
            return pnl, "Today", pct_base, None
        # ── fallback (reqPnL not ready): NAV-history baseline, flow-adjusted ──
        hist = self._load_nav_history()
        today = datetime.now().date().isoformat()
        prev = [p for p in hist if p[0] != today and p[1]]
        if not prev:
            return None, "Today", None, None
        base_date, base_nav = prev[-1]
        flow = self._flow_between(base_date, today)
        pnl = live_nav - base_nav - flow
        # % denominator = capital AT RISK when today started (deposits made since the
        # last close were already in the account), so a deposit doesn't distort the %.
        pct_base = base_nav + flow
        gap = (_date.fromisoformat(today) - _date.fromisoformat(base_date)).days
        label = "Today" if gap <= 1 else f"Since {_date.fromisoformat(base_date).strftime('%b %-d')}"
        return pnl, label, pct_base, base_date

    def _ibkr_daily_split(self, nav):
        """Split IBKR's day into REGULAR-SESSION + AFTER-HOURS (or PRE-MARKET). Returns
        (regular_pnl, after_hrs_pnl, label, pct_base); BOTH /pnl and /daily use it.

        CRITICAL: IBKR's dailyPnL is only reliable DURING the regular session — it RESETS
        to ~0 after the bell to start the next session (verified 2026-07-13: -1,100 at
        4:50pm -> -33 at 9:11pm). So AFTER the close we must NOT use dailyPnL:
          - regular session = the 4pm-frozen close_pnl (best) OR NAV-based
            (close_nav - prev_close - flows) from the close snapshot;
          - after-hours     = NAV DRIFT (live_nav - close_nav), always reliable.
        Deposit-clean (flows subtracted; dailyPnL itself excludes deposits)."""
        dpo = getattr(self, "_pnl_obj", None)
        dp = (float(dpo.dailyPnL) if (dpo is not None and dpo.dailyPnL is not None
              and dpo.dailyPnL == dpo.dailyPnL and abs(dpo.dailyPnL) < 1e8) else None)
        today = datetime.now().date().isoformat()
        snap = self._load_close_snapshot()
        today_close = snap.get("nav") if (snap and snap.get("date") == today) else None
        close_pnl = snap.get("close_pnl") if (snap and snap.get("date") == today) else None
        hist = self._load_nav_history()
        prev = [p for p in hist if p[0] != today and p[1]]

        if self.is_market_open():
            # regular session in progress — dailyPnL is reliable
            if dp is None:
                return None, None, None, None
            return dp, None, "Today", (nav - dp) or nav

        # MARKET CLOSED — dailyPnL has reset, do NOT use it.
        if today_close is not None and prev:
            pn0 = prev[-1][1]
            flow = self._flow_between(prev[-1][0], today)
            regular = close_pnl if close_pnl is not None else (today_close - pn0 - flow)
            after_hrs = nav - today_close                       # NAV drift since 4pm
            return regular, after_hrs, "Today", (pn0 + flow) or nav

        # pre-market (before today's close) or weekend/holiday — NAV vs last close
        from zoneinfo import ZoneInfo
        hr = datetime.now(ZoneInfo("US/Eastern")).hour
        lbl = "Overnight" if not self._is_trading_day() else ("Pre-mkt" if hr < 12 else "Today")
        if prev:
            pn0 = prev[-1][1]
            flow = self._flow_between(prev[-1][0], today)
            return nav - pn0 - flow, None, lbl, (pn0 + flow) or nav
        if dp is not None:
            return dp, None, lbl, (nav - dp) or nav
        return None, None, None, None

    async def _cmd_pnl(self):
        import html as _h
        await self._detect_capital_flow()   # ledger a fresh deposit BEFORE the math
        mkt_open = self.is_market_open()
        out = [self._tg_header("💰 P&L", mkt_open)]
        today = datetime.now().date().isoformat()
        # ── IBKR: REGULAR-SESSION "Today" (IBKR dailyPnL, deposit-excluded) + a separate
        # After-hours / Pre-mkt line via the 4pm-frozen close_pnl. Same split /daily uses.
        try:
            s = await self._ibkr_snapshot()
            live_nav = s["nav"]
            rows = []
            reg, ah, lbl, pct_base = self._ibkr_daily_split(live_nav)
            if reg is not None:
                tag = "live" if mkt_open else ("close + after-hrs" if ah is not None else lbl.lower())
                rows.append(f"{self._chip(reg)} {lbl:<10}│{reg:>+9,.0f} │{reg/pct_base*100:>+6.2f}%")
                if ah is not None:
                    ah_base = (pct_base + reg) or live_nav   # close NAV = start of after-hours
                    rows.append(f"{self._chip(ah)} {'After-hrs':<10}│{ah:>+9,.0f} │{ah/ah_base*100:>+6.2f}%")
            else:
                # fallback: NAV-history baseline (reqPnL not ready yet)
                tag = "live" if mkt_open else "closed"
                d, lbl, pb, base_date = self._ibkr_today_pnl(live_nav)
                if d is not None:
                    rows.append(f"{self._chip(d)} {lbl:<10}│{d:>+9,.0f} │{d/pb*100:>+6.2f}%")
                    if base_date is not None:
                        flow = self._flow_between(base_date, today)
                        if flow:
                            rows.append(f"💵 {'Flow':<10}│{flow:>+9,.0f} │ <i>excl.</i>")
                else:
                    rows.append("Today      n/a (building history)")
            rows.append(f"{self._chip(s['upl'])} {'Open P&L':<10}│{s['upl']:>+9,.0f} │")
            invested = IBKR_INITIAL_CAPITAL + sum(a for _, a in self._load_flows())
            since = live_nav - invested
            rows.append(f"{self._chip(since)} {'All-time':<10}│{since:>+9,.0f} │{since/invested*100:>+6.1f}%")
            out.append(f"<b>🟢 IBKR · ${live_nav:,.0f}</b> <i>{tag}</i>\n" + self._tg_table(rows))
        except Exception as e:
            out.append(f"<b>🟢 IBKR</b> — ⚠️ {self._ib_err_text(e)}")
        # ── ALPACA: same regular-hours discipline. equity drifts after hours, so when the
        # market is closed we rebuild the 4pm close as cash + Σ qty×dailyBar.close from the
        # data API (positions' intraday fields reset in the evening and can't be trusted).
        acct = self._alpaca_get("/v2/account")
        if acct:
            try:
                # Baselines are rebuilt from cash + positions (+ today's fills), NOT Alpaca's
                # last_equity, which was found stale 2026-12-17 (see _alpaca_baseline_from).
                eq = float(acct.get("equity", 0))
                poss = self._alpaca_get("/v2/positions") or []
                rows, nav_shown, tag = [], eq, "live"
                bars = self._alpaca_daily_bars([p["symbol"] for p in poss])
                na = f"⚪ {'Today':<10}│{'n/a':>9} │ <i>no prices</i>"
                if not mkt_open:
                    fresh = [b for b in bars.values() if b.get("bar_date") == today]
                    if poss and fresh and len(fresh) >= len(poss) * 0.8:   # today's bars exist → real close
                        close_eq = float(acct.get("cash", 0)) + sum(
                            float(p["qty"]) * (bars.get(p["symbol"], {}).get("close")
                                               or float(p["current_price"])) for p in poss)
                        nav_shown, tag = close_eq, "4pm close"
                        base = self._alpaca_baseline(acct, poss, bars, today)
                        if base:
                            rows.append(f"{self._chip(close_eq-base)} {'Today':<10}│{close_eq-base:>+9,.0f} │{(close_eq-base)/base*100:>+6.2f}%")
                        else:
                            rows.append(na)
                        ah = eq - close_eq
                        rows.append(f"{self._chip(ah)} {'After-hrs':<10}│{ah:>+9,.0f} │{ah/close_eq*100:>+6.2f}%")
                    else:                                                  # pre-market / no session today
                        tag = "pre-mkt"
                        base = self._alpaca_baseline(acct, poss, bars, None, use_prev=False)   # last session's close
                        if base:
                            rows.append(f"{self._chip(eq-base)} {'Overnight':<10}│{eq-base:>+9,.0f} │{(eq-base)/base*100:>+6.2f}%")
                else:
                    base = self._alpaca_baseline(acct, poss, bars, today)
                    if base:
                        rows.append(f"{self._chip(eq-base)} {'Today':<10}│{eq-base:>+9,.0f} │{(eq-base)/base*100:>+6.2f}%")
                    else:
                        rows.append(na)
                if poss:
                    upl_al = sum(float(p['unrealized_pl']) for p in poss)
                    rows.append(f"{self._chip(upl_al)} {'Open P&L':<10}│{upl_al:>+9,.0f} │")
                out.append(f"\n<b>🔵 ALPACA · ${nav_shown:,.0f}</b> <i>{tag}</i>\n" + self._tg_table(rows))
            except Exception as e:
                out.append(f"\n<b>🔵 ALPACA</b> — ⚠️ {_h.escape(str(e))}")
        return "\n".join(out)

    async def _cmd_daily(self):
        """NEW: today's move, position by position, for BOTH books. Prices from the
        Alpaca data API daily bars (correct during market hours AND after the close;
        also prices the IBKR book, which has no cheap per-symbol daily-change source)."""
        import html as _h
        await self._detect_capital_flow()   # ledger a fresh deposit BEFORE the math
        mkt_open = self.is_market_open()
        out = [self._tg_header("📅 TODAY BY POSITION", mkt_open)]

        def table(entries, bars, pct_base, auth_pnl):
            """Per-position PRICE moves (the breakdown) + an AUTHORITATIVE account-P&L
            total. auth_pnl is the broker-NAV day P&L (flow-adjusted for IBKR, so a
            deposit is never counted as a gain) — this makes /daily's headline match
            /pnl EXACTLY. pct_base is the start-of-day capital (base + flows) so the %
            isn't distorted by a deposit. The rows are Alpaca-priced contributions and
            may not sum to auth_pnl (cash, fees, financing, deposits, shares bought
            today); the gap is shown when material so the numbers reconcile."""
            rows, price_sum, missing = [], 0.0, []
            for sym, qty in entries:
                b = bars.get(sym) or {}
                px = (b.get("px") if mkt_open else b.get("close")) or b.get("px")
                prev = b.get("prev")
                if not px or not prev:
                    missing.append(sym)
                    continue
                d = (px - prev) * qty
                price_sum += d
                rows.append((sym, (px / prev - 1) * 100, d))
            rows.sort(key=lambda r: -r[2])
            tot = auth_pnl if auth_pnl is not None else price_sum
            pctd = (tot / pct_base * 100) if pct_base else 0
            rule = "   " + "─" * 6 + "┼" + "─" * 7 + "┼" + "─" * 9
            body = [f"   {'SYM':<6}│{'DAY%':>6} │{'DAY$':>9}", rule]
            body += [f"{self._chip(d)} {sym:<6}│{pct:>+6.1f} │{d:>+9,.0f}" for sym, pct, d in rows]
            body.append(rule)
            body.append(f"{self._chip(tot)} {'TOTAL':<6}│{pctd:>+6.2f} │{tot:>+9,.0f}")
            note = ""
            if auth_pnl is not None and abs(auth_pnl - price_sum) > max(40, 0.0008 * (pct_base or 0)):
                note += (f"\n<i>rows = current holdings vs yesterday's close (Σ {price_sum:+,.0f}); "
                         f"TOTAL {auth_pnl:+,.0f} = account P&amp;L (matches /pnl); they differ by "
                         f"{auth_pnl - price_sum:+,.0f} — on rebalance days rows miss stocks sold "
                         f"at the open + fees</i>")
            if missing:
                note += f"\n<i>no data: {', '.join(missing)}</i>"
            return f"{self._chip(tot)} {pctd:+.2f}% today", self._tg_table(body) + note

        # collect both books first so one data-API call prices everything
        ib_entries, ib_nav, ib_live_nav, ib_err = [], 0, 0, None
        ib_items = []
        try:
            s = await self._ibkr_snapshot()
            ib_items = s["items"]
            ib_entries = [(it.contract.symbol, it.position) for it in s["items"]]
            ib_nav = ib_live_nav = s["nav"]   # ib_live_nav stays live (for the dailyPnL split)
        except Exception as e:
            ib_err = self._ib_err_text(e)
        poss = self._alpaca_get("/v2/positions") or []
        al_entries = [(p["symbol"], float(p["qty"])) for p in poss]
        acct = self._alpaca_get("/v2/account") or {}
        al_nav = float(acct.get("equity", 0) or 0)
        bars = self._alpaca_daily_bars([sym for sym, _ in ib_entries + al_entries])
        # VENDOR-OUTAGE FALLBACK (2026-09-11: Alpaca's data API returned 504 all morning and
        # /daily listed NO stocks). The IBKR book can always be priced from IBKR itself:
        # px = the engine's own portfolio mark, prev = yesterday's 4pm close snapshot.
        _fb = self._ibkr_fallback_bars(ib_items, self._load_close_snapshot(),
                                       datetime.now().date().isoformat())
        _fb_used = [sym for sym in _fb if sym not in bars]
        for sym in _fb_used:
            bars[sym] = _fb[sym]
        if not mkt_open:
            # CONSISTENCY with /pnl: after the bell, headers show the 4pm close, not the
            # after-hours-drifting live NAV (the two commands used to disagree at night).
            today = datetime.now().date().isoformat()
            snap = self._load_close_snapshot()
            if snap and snap.get("date") == today and snap.get("nav"):
                ib_nav = snap["nav"]
            fresh = [b for b in bars.values() if b.get("bar_date") == today]
            if poss and fresh and len(fresh) >= len(poss) * 0.8:
                al_nav = float(acct.get("cash", 0) or 0) + sum(
                    float(p["qty"]) * (bars.get(p["symbol"], {}).get("close")
                                       or float(p["current_price"])) for p in poss)
            # WEEKEND/HOLIDAY HONESTY: with no session today, the bars (and this whole
            # panel) describe the LAST session — title it so. /pnl meanwhile shows ~0
            # "overnight since Friday": same moment, different (both correct) questions.
            # Mislabeled, they looked like a bug (2026-07-12 user report).
            sess = max((b.get("bar_date") for b in bars.values() if b.get("bar_date")),
                       default=None)
            if sess and sess != today:
                out[0] = self._tg_header(f"📅 LAST SESSION ({sess}) BY POSITION", mkt_open)

        # authoritative day P&L per book (matches /pnl): IBKR = broker NAV minus last
        # trading close minus capital flows; Alpaca = equity minus last_equity (paper,
        # no flows). These are the ACCURATE numbers; pct_base = start-of-day capital so
        # the % isn't distorted by a deposit; the tables' rows are the breakdown.
        ib_pnl, ib_pct_base, ib_ah = (None, ib_nav, None)
        if not ib_err:
            reg, ah, _l, ib_pct_base = self._ibkr_daily_split(ib_live_nav)
            if reg is not None:
                ib_pnl, ib_ah = reg, ah   # regular-session P&L (matches /pnl) + after-hrs
            else:
                _p, _l, ib_pct_base, _d = self._ibkr_today_pnl(ib_live_nav)
                ib_pnl = _p
        # Alpaca day P&L = the session's end/now value minus its START value rebuilt from cash +
        # positions at the previous close + that session's fills — NOT acct['last_equity'] (stale,
        # 2026-12-17: showed +6.7% on a +3.4% day). The session is the one the bars describe.
        al_sess = datetime.now().date().isoformat()
        if not mkt_open:
            _s = max((b.get("bar_date") for b in bars.values() if b.get("bar_date")), default=None)
            if _s and _s != al_sess and poss:   # weekend/pre-market: the panel shows the LAST session
                al_sess = _s
                al_nav = float(acct.get("cash", 0) or 0) + sum(
                    float(p["qty"]) * (bars.get(p["symbol"], {}).get("close") or float(p["current_price"]))
                    for p in poss)
        al_base = self._alpaca_baseline(acct, poss, bars, al_sess) if poss else None
        al_pnl = (al_nav - al_base) if al_base else None
        al_pct_base = al_base or al_nav
        if ib_err:
            out.append(f"<b>🟢 IBKR</b> — ⚠️ {ib_err}")
        elif ib_entries:
            day, tbl = table(ib_entries, bars, ib_pct_base, ib_pnl)
            block = f"<b>🟢 IBKR · ${ib_nav:,.0f} · {day}</b>\n{tbl}"
            if _fb_used:
                block += (f"\n<i>{len(_fb_used)} row(s) priced from IBKR marks vs yesterday's close "
                          f"(Alpaca data API unavailable)</i>")
            if ib_ah is not None:   # after-hours drift on its own line (matches /pnl)
                ah_base = (ib_pct_base + ib_pnl) or ib_nav
                block += "\n" + self._tg_table(
                    [f"{self._chip(ib_ah)} {'Aft-hr':<6}│{ib_ah/ah_base*100:>+6.2f} │{ib_ah:>+9,.0f}"])
            out.append(block)
        if al_entries:
            day, tbl = table(al_entries, bars, al_pct_base, al_pnl)
            out.append(f"\n<b>🔵 ALPACA · ${al_nav:,.0f} · {day}</b>\n{tbl}")
        elif not ib_entries and not ib_err:
            out.append("no positions in either book")
        out.append(f"<i>{'live prices' if mkt_open else 'session close vs prev close'}"
                   f" · TOTAL = account P&amp;L (matches /pnl, deposits excluded); "
                   f"rows = per-position price moves</i>")
        return "\n".join(out)

    async def _cmd_status(self):
        socket_ok, data_ok = await self._real_connectivity()
        ib_state = ("✅ connected" if (socket_ok and data_ok)
                    else "🔴 socket up but DATA FEED DOWN — try /reconnect" if socket_ok
                    else "❌ disconnected")
        try:
            h = requests.get(SIGNAL_HEALTH_URL, timeout=5).json()
            sig = "✅ fresh" if not h.get("is_stale") else "⚠️ STALE"
        except Exception:
            sig = "❌ unreachable"
        vs, rv = (self.compute_vol_scale() if VOL_SCALING else (1.0, None))
        left = self._rebal_left()
        rebal_line = (f"Rebalance — book {self._tranche['next_tranche']}/{TRANCHES} rebuilds in {left}d (every {TRANCHE_STRIDE})\n"
                      if TRANCHES > 1 else
                      f"Rebalance — day {self._trading_days_since_rebal}/{REBAL_DAYS}, next in {left}d\n")
        return (self._tg_header("🩺 STATUS", self.is_market_open()) + "\n" +
                f"IBKR — {ib_state} <i>({self.account_id})</i>\n"
                f"Signals — {sig}\n"
                + rebal_line +
                f"Vol-scale — {vs:.2f}" + (f" <i>(realized vol {rv:.0%})</i>" if rv else " <i>(ramp-up)</i>"))

    def _cmd_signals(self):
        try:
            data = requests.get(SIGNAL_URL, timeout=10).json()
            sigs = data.get("signals", []) if isinstance(data, dict) else data
            buys = sorted([s for s in sigs if s.get("signal") == "BUY"],
                          key=lambda s: -s.get("probability", 0))
            rows = [f"{'#':>2} │ {'SYM':<6}│{'CONV':>5}", "─" * 3 + "┼" + "─" * 7 + "┼" + "─" * 5]
            rows += [f"{i:>2} │ {s['symbol']:<6}│{s.get('probability', 0):>5.2f}"
                     for i, s in enumerate(buys[:15], 1)]
            return (self._tg_header("🎯 TOP SIGNALS") +
                    f"{len(buys)} BUY signals · top {min(15, len(buys))}\n\n"
                    + self._tg_table(rows))
        except Exception as e:
            import html as _h
            return f"⚠️ signals error: {_h.escape(str(e))}"

    def _cmd_rebal(self):
        if TRANCHES > 1:
            st = self._tranche
            c = min(int(st.get("stride_counter", 0)), TRANCHE_STRIDE)
            bar = "▰" * c + "▱" * (TRANCHE_STRIDE - c)
            books = "\n".join(f"book {t}: {len(b)} names" for t, b in sorted(st["books"].items()))
            return (self._tg_header("🔄 TRANCHE REBALANCE") + "\n" + self._tg_table([bar]) + "\n"
                    f"Day <b>{c}</b> of {TRANCHE_STRIDE} — book <b>{st['next_tranche']}</b>/{TRANCHES} "
                    f"rebuilds in <b>{self._rebal_left()}</b> trading days\n"
                    f"<i>last: book {st.get('last_tranche')} on {st.get('last_tranche_rebal')}"
                    f"{'' if st.get('initialized') else ' · transition pending'}</i>\n" + books)
        left = max(0, REBAL_DAYS - self._trading_days_since_rebal)
        done = min(self._trading_days_since_rebal, REBAL_DAYS)
        bar = "▰" * done + "▱" * (REBAL_DAYS - done)
        return (self._tg_header("🔄 REBALANCE") + "\n" +
                self._tg_table([bar]) + "\n"
                f"Day <b>{self._trading_days_since_rebal}</b> of {REBAL_DAYS} — next in <b>{left}</b> trading days\n"
                f"<i>last: {self._last_rebal_date} · both books rebalance together</i>")

    async def _cmd_data(self):
        try:
            from data_freshness_check import check_all, format_report
            checks, _ = await asyncio.to_thread(check_all)
            return format_report(checks)
        except Exception as e:
            return f"data check error: {e}"

    async def _real_connectivity(self):
        """True data-path test, TWO stages. reqCurrentTime only proves engine<->Gateway
        — the Gateway answers it LOCALLY and it can pass while the Gateway's own login
        to IBKR is dead (phone-login session steal, 2026-07-12 incident: /status said
        connected while every data request hung). reqPositions must round-trip to
        IBKR's servers, so it is the actual uplink proof."""
        socket_ok = self.ib.isConnected()
        data_ok = False
        if socket_ok:
            for attempt in range(2):  # retry once — a single transient timeout shouldn't read as "down"
                try:
                    await asyncio.wait_for(self.ib.reqCurrentTimeAsync(), timeout=6)
                    await asyncio.wait_for(self.ib.reqPositionsAsync(), timeout=8)
                    data_ok = True
                    break
                except Exception:
                    await asyncio.sleep(0.5)
        return socket_ok, data_ok

    async def _cmd_connection(self):
        socket_ok, data_ok = await self._real_connectivity()
        hb = time.time() - getattr(self, "_last_progress", time.time())
        if socket_ok and data_ok:
            return (f"🟢 CONNECTION HEALTHY\nSocket: connected\nData feed: LIVE (round-trip OK)\n"
                    f"Loop heartbeat: {hb:.0f}s ago\nAccount: {self.account_id}")
        if socket_ok and not data_ok:
            return ("🔴 DATA FEED DOWN (Error-1100 state)\nSocket: 'connected' but NOT responding —\n"
                    "the Gateway lost its uplink to IBKR (usually: you're logged in elsewhere).\n"
                    "→ Log out of IBKR on phone/web, then send /reconnect. If it persists, the\n"
                    "Gateway itself needs a restart (which needs your 2FA).")
        return ("🔴 DISCONNECTED\nSocket: down. The engine auto-reconnects; send /reconnect to force it.")

    async def _detect_capital_flow(self, nav=None):
        """DISABLED 2026-07-13 — no-op. The cash-reconciliation auto-detect MIS-FIRED:
        on 7/13 it recorded the day's /deploy stock PURCHASES ($1,455.97 of buys) as a
        phantom DEPOSIT, because the fills weren't cleanly netted against the close-
        snapshot cash baseline (which itself gets overwritten by restarts / the EOD
        re-fire). A wrong flow corrupts EVERY P&L number (showed -2,629 instead of the
        real -1,173). Distinguishing a deposit from a trade reliably needs perfect fill
        accounting the snapshot baseline can't guarantee, so this is OFF. Manual
        /deposit is the sole path (reliable); record_nav's >5% NAV-jump alert nudges you
        if a deposit is unrecorded. Kept as a no-op so existing call sites stay harmless."""
        return
        try:  # noqa: unreachable — retained for reference / possible robust rebuild
            prevsnap = self._load_close_snapshot()
            if not prevsnap or prevsnap.get("cash") is None:
                return
            s = await self._ibkr_snapshot()
            from ib_insync import ExecutionFilter
            fills = await self.ib.reqExecutionsAsync(ExecutionFilter())  # today's, server-side
            net = 0.0
            for f in fills:
                side = 1 if f.execution.side == "SLD" else -1
                net += side * f.execution.shares * f.execution.price
                if getattr(f, "commissionReport", None) and f.commissionReport.commission:
                    net -= f.commissionReport.commission
            from zoneinfo import ZoneInfo
            today = datetime.now(ZoneInfo("US/Eastern")).date().isoformat()
            # subtract flows ALREADY recorded since the snapshot (manual /deposit,
            # weekend detection, prior restart) — only the UNEXPLAINED residue is new
            already = self._flow_between(prevsnap.get("date", ""), today)
            flow = (s["cash"] - prevsnap["cash"]) - net - already
            nav_ref = nav or s.get("nav") or 1
            if abs(flow) < max(400.0, 0.012 * nav_ref):
                return
            import json
            flows = self._load_flows()
            flows.append([today, round(flow, 2)])
            CAPITAL_FLOWS_FILE.parent.mkdir(exist_ok=True)
            with open(CAPITAL_FLOWS_FILE, "w") as fh:
                json.dump(flows, fh)
            kind = "deposit" if flow > 0 else "withdrawal"
            send_telegram(f"💵 Detected a {kind} of ${abs(flow):,.0f} today (cash reconciliation "
                          f"vs yesterday's close; all fills accounted). Auto-recorded — "
                          f"vol-scaling and P&amp;L stay flow-adjusted.\n"
                          f"Wrong? undo with /deposit {-round(flow)}"
                          + ("\n🚀 /deploy puts it to work now (else next rebalance)."
                             if flow > 0 else ""))
            log.info(f"Capital flow auto-detected and recorded: {flow:+,.0f}")
        except Exception as e:
            log.warning(f"capital-flow detection skipped: {e}")

    async def _deploy_plan(self):
        """Pro-rata top-up plan: bring CURRENT holdings to the SAME closed-loop target
        the rebalance uses (EFFECTIVE_LEVERAGE x vol_scale x NAV) without changing
        names or relative weights — weights already respect every cap, and scaling
        with NAV keeps them identical, so caps stay respected by construction.
        DEPLOY-ONLY: never sells (derisking belongs to stops/rebalance/vol-scale).
        Exists so deposited cash doesn't idle until the next rebalance (up to 20td)."""
        s = await self._ibkr_snapshot()
        nav, gross = s["nav"], s["gross"]
        items = [it for it in s["items"] if it.position > 0 and it.marketValue > 0]
        vs, _ = self.compute_vol_scale()
        cd, _ = self.compute_credit_derisk()
        vs = vs * cd   # combined scale: vol-scaling x credit gate (same target the rebalance uses)
        target_gross = nav * EFFECTIVE_LEVERAGE * vs
        deficit = target_gross - gross
        plan = []
        if items and deficit > max(500.0, 0.02 * nav):
            allocs = []
            for it in items:
                px = it.marketValue / it.position
                want = deficit * (it.marketValue / gross)
                q = int(want // px)
                allocs.append([it.contract.symbol, q, px, want - q * px])
            spent = sum(q * px for _, q, px, _ in allocs)
            allocs.sort(key=lambda a: -a[3])   # largest rounding remainder first
            for a in allocs:                   # spend the integer-share residue
                if spent + a[2] <= deficit:
                    a[1] += 1
                    spent += a[2]
            plan = [(sym, q, q * px) for sym, q, px, _ in allocs if q > 0]
        return s, vs, target_gross, deficit, plan

    async def _cmd_deploy(self, arg=None):
        """Owner-only (default-deny). /deploy = preview the top-up; /deploy go =
        execute it (market hours + healthy uplink only; plan expires in 10 min)."""
        if arg == "go":
            pend = getattr(self, "_pending_deploy", None)
            if not pend or time.time() - pend[0] > 600:
                return ("⚠️ No fresh deploy plan. Send /deploy first (plans expire "
                        "after 10 min so you never execute stale prices).")
            if not self.is_market_open():
                return "⚠️ Market is closed — /deploy go only works during regular hours."
            socket_ok, data_ok = await self._real_connectivity()
            if not (socket_ok and data_ok):
                return "🔴 IBKR uplink not healthy — fix the connection first (/connection)."
            plan = pend[1]
            self._pending_deploy = None
            placed, est = 0, 0.0
            for sym, qty, dollars in plan:
                try:
                    await self.buy_position(sym, qty, reason="deploy idle cash")
                    placed += 1
                    est += dollars
                except Exception as e:
                    log.error(f"deploy: BUY {qty} {sym} failed: {e}")
            return (f"✅ Deploy executed: {placed}/{len(plan)} orders placed, "
                    f"~${est:,.0f} put to work. Stops, vol-scaling and the rebalance "
                    f"schedule are untouched; EOD reconciliation accounts the fills.")
        # preview
        try:
            await self._detect_capital_flow()   # ledger any fresh deposit first
            s, vs, target_gross, deficit, plan = await self._deploy_plan()
        except Exception as e:
            return f"⚠️ can't build plan: {self._ib_err_text(e)}"
        lev_now = s["gross"] / s["nav"] if s["nav"] else 0
        head = (self._tg_header("🚀 DEPLOY IDLE CASH", self.is_market_open()) +
                f"Book {lev_now:.2f}x vs target {EFFECTIVE_LEVERAGE * vs:.2f}x "
                f"<i>(scale {vs:.2f} = vol-scale × credit gate)</i>\n")
        if not plan:
            left = self._rebal_left()
            why = ("gap under the $500 / 2% NAV floor" if deficit > 0
                   else "book is at/above target")
            return head + (f"Nothing to deploy — {why}.\n"
                           f"<i>Next rebalance sizes everything in {left} trading days.</i>")
        self._pending_deploy = (time.time(), plan)
        rows = [f"{'SYM':<6}│{'+QTY':>5} │{'≈$':>7}", "─" * 6 + "┼" + "─" * 6 + "┼" + "─" * 8]
        rows += [f"{sym:<6}│{q:>5} │{d:>7,.0f}" for sym, q, d in plan[:25]]
        tot = sum(d for _, _, d in plan)
        rows.append("─" * 6 + "┼" + "─" * 6 + "┼" + "─" * 8)
        rows.append(f"{'ALL':<6}│{sum(q for _, q, _ in plan):>5} │{tot:>7,.0f}")

        # IBKR PRE-VALIDATION: run every order through the real margin engine as a
        # what-if (no execution, works with the market closed) — "will IBKR block
        # this?" answered by IBKR itself, before /deploy go exists as an option.
        def _f(x):
            try:
                v = float(str(x).split()[0].replace(",", ""))
                return v if abs(v) < 1e6 else 0.0   # IBKR "unset" sentinel = DBL_MAX
            except (ValueError, IndexError):
                return 0.0
        ok, rejected, commissions, margin_chg = 0, [], 0.0, 0.0
        try:
            for sym, qty, _ in plan:
                try:
                    c = Stock(sym, "SMART", "USD")
                    await self.ib.qualifyContractsAsync(c)
                    o = MarketOrder("BUY", qty)
                    o.tif = "DAY"   # match buy_position exactly — without it IBKR emits
                                    # 10349 ("TIF set to DAY by preset") and the whatIf dies
                    st = await asyncio.wait_for(self.ib.whatIfOrderAsync(c, o), timeout=10)
                    if st and (st.initMarginChange or st.maintMarginChange):
                        ok += 1
                        comm = _f(getattr(st, "commission", 0)) or _f(getattr(st, "maxCommission", 0))
                        commissions += comm
                        margin_chg += _f(st.initMarginChange)
                    else:
                        rejected.append(sym)
                        log.warning(f"deploy whatIf {sym}: empty OrderState {st}")
                except Exception as e:
                    rejected.append(sym)
                    log.warning(f"deploy whatIf {sym} failed: {e}")
            avail = 0.0
            try:
                summ = await self.get_account_summary()
                avail = float(summ.get("AvailableFunds", 0) or 0)
            except Exception:
                pass
            if rejected:
                pre = (f"⚠️ IBKR pre-check: {ok}/{len(plan)} orders validated; "
                       f"NOT validated: {', '.join(rejected[:6])} — investigate before go")
            else:
                pre = (f"✅ IBKR margin engine pre-validated all {ok} orders "
                       f"(est. commissions ${commissions:,.2f}; margin impact "
                       f"${margin_chg:,.0f} vs ${avail:,.0f} available)")
        except Exception as e:
            pre = f"⚠️ pre-check unavailable: {self._ib_err_text(e)}"

        return (head + f"Top-up ${deficit:,.0f} pro-rata into {len(plan)} of "
                f"{len(s['items'])} held names (same weights, no new names):\n\n"
                + self._tg_table(rows) + f"\n\n{pre}"
                + "\n\n➡️ <b>send /deploy go</b> to execute (valid 10 min)"
                + ("" if self.is_market_open() else "\n<i>market closed — you can "
                   "preview now, execute during regular hours</i>"))

    def _ib_err_text(self, e):
        """Friendly error for IBKR panels: right after /reconnect (or any Gateway blip)
        the socket is briefly down while the engine re-handshakes — say so instead of a
        raw exception. (2026-07-12: /daily said 'not connected' 30s after a successful
        /reconnect and read as a hidden bug; it was the normal ~30s re-sync window.)"""
        import html as _h
        msg = _h.escape(str(e) or type(e).__name__)
        if not (self.ib and self.ib.isConnected()):
            return f"{msg} <i>(engine reconnecting — normal for ~30s after /reconnect; retry shortly)</i>"
        return msg

    def _cmd_deposit(self, arg=None):
        """Owner-only (default-deny): record a capital flow so vol-scaling and P&L
        treat it as a flow, not a return. Positive = deposit, negative = withdrawal.
        Record it the day the money lands in the account."""
        from zoneinfo import ZoneInfo
        parts = str(arg).split() if arg else []
        try:
            amt = float(parts[0].replace(",", "").replace("$", "").strip())
        except (IndexError, ValueError):
            flows = self._load_flows()
            total = sum(a for _, a in flows)
            hist = "\n".join(f"  {d}  ${a:+,.0f}" for d, a in flows[-5:]) or "  (none)"
            return ("Usage: <code>/deposit 10000</code> — record money added today\n"
                    "<code>/deposit -5000</code> — record a withdrawal\n"
                    "<code>/deposit 2700 2026-07-10</code> — backdate to landing day\n\n"
                    f"<b>Recorded flows</b> (last 5):\n{hist}\n"
                    f"<i>Total net: ${total:+,.0f} · initial capital ${IBKR_INITIAL_CAPITAL:,.0f}</i>\n"
                    f"<i>EOD auto-detection is on — manual entries are for corrections.</i>")
        if abs(amt) < 1 or abs(amt) > 10_000_000:
            return f"⚠️ ${amt:,.0f} looks wrong — not recorded. Sanity range: $1 to $10M."
        import json
        today = datetime.now(ZoneInfo("US/Eastern")).date().isoformat()
        if len(parts) > 1:
            try:
                from datetime import date as _date
                today = _date.fromisoformat(parts[1]).isoformat()
            except ValueError:
                return f"⚠️ bad date '{parts[1]}' — use YYYY-MM-DD. Not recorded."
        flows = self._load_flows()
        flows.append([today, amt])
        flows.sort(key=lambda x: x[0])   # keep chronological for _flow_between windows
        CAPITAL_FLOWS_FILE.parent.mkdir(exist_ok=True)
        with open(CAPITAL_FLOWS_FILE, "w") as f:
            json.dump(flows, f)
        if self.portfolio_peak > 0:
            self.portfolio_peak += amt   # a flow is not a gain/drawdown (scaler currently inert)
        kind = "Deposit" if amt >= 0 else "Withdrawal"
        total = sum(a for _, a in flows)
        return (f"✅ {kind} of ${abs(amt):,.0f} recorded for {today}.\n"
                f"Vol-scaling and P&amp;L are flow-adjusted from here.\n"
                f"The cash deploys at the next rebalance automatically — "
                f"or send /deploy to put it to work now.\n"
                f"<i>Total net flows: ${total:+,.0f} · initial ${IBKR_INITIAL_CAPITAL:,.0f}</i>")

    def _gateway_port_open(self):
        """True if the IB Gateway API port accepts a TCP connection (Gateway logged
        in). If False, the Gateway itself is down — restarting the engine won't help."""
        import socket
        try:
            with socket.create_connection((IB_HOST, IB_PORT), timeout=5):
                return True
        except Exception:
            return False

    def _restart_gateway(self):
        """Restart the IB Gateway docker container -> re-triggers IBKR login/2FA.
        Engine runs as 'ubuntu' (in the docker group). Returns (ok, message)."""
        import subprocess
        try:
            r = subprocess.run(["docker", "restart", IB_GATEWAY_CONTAINER],
                               capture_output=True, text=True, timeout=90)
            if r.returncode == 0:
                return True, (r.stdout or "").strip()
            return False, ((r.stderr or r.stdout) or "").strip()[:300]
        except Exception as e:
            return False, str(e)[:300]

    async def _connect_with_retry(self):
        """Startup connect that RETRIES (with the same 2FA escalation as a mid-session
        disconnect) instead of fatal-crashing into a ~1/sec PM2 restart loop when the
        Gateway is down. Stays alive so /reconnect stays reachable."""
        attempt = 0
        while True:
            try:
                await self.connect()
                self._on_reconnect()   # clears outage state; confirms recovery if escalated
                return
            except Exception as e:
                attempt += 1
                self._last_progress = time.time()   # keep the watchdog calm
                self._on_disconnect_detected()      # silent <15min; one 2FA alert after
                log.error(f"Startup connect failed (attempt {attempt}): {e} — retrying in 30s")
                await asyncio.sleep(30)

    async def _ibkr_alive(self):
        """Actively verify IBKR is REALLY working: Gateway port open AND a live server
        request returns. A dead login (you logged in elsewhere) keeps the port open but
        times out on data — only a Gateway relogin fixes that. Uses a throwaway read-only
        connection (separate clientId) so it never disturbs the engine's own connection."""
        if not self._gateway_port_open():
            return False
        probe = IB()
        try:
            await asyncio.wait_for(
                probe.connectAsync(IB_HOST, IB_PORT, clientId=IB_CLIENT_ID + 90,
                                   readonly=True, timeout=8), timeout=10)
            await asyncio.wait_for(probe.reqCurrentTimeAsync(), timeout=6)  # only returns if the session is live
            return True
        except Exception:
            return False
        finally:
            try:
                probe.disconnect()
            except Exception:
                pass

    async def _cmd_reconnect(self):
        # "Reconnect any issue": probe whether IBKR is REALLY working (port open AND data
        # flowing), not just whether the port is open. A dead login (logged in elsewhere)
        # leaves the port open but times out on data — the only fix is a Gateway relogin.
        # So restart the Gateway whenever IBKR isn't truly alive (port closed OR session
        # dead); only do a plain engine restart when IBKR genuinely is alive.
        if not await self._ibkr_alive():
            ok, msg = await asyncio.to_thread(self._restart_gateway)
            if ok:
                return ("🔄 IBKR was down (Gateway closed or login dead) — restarting the\n"
                        "Gateway now. 📲 Approve the IBKR Mobile (IB Key) 2FA on your phone if\n"
                        "it asks. The engine auto-connects once it's back — /connection in ~90s.")
            return (f"⚠️ Gateway restart FAILED:\n{msg}\n"
                    f"Restart it manually on the server: docker restart {IB_GATEWAY_CONTAINER}")
        # IBKR is genuinely healthy -> engine-side stale socket -> clean engine restart.
        threading.Timer(2.0, lambda: os._exit(1)).start()
        return ("🔄 IBKR is healthy — restarting just the engine for a clean reconnect —\n"
                "give it ~45s, then send /connection to confirm.")

    async def _telegram_poll_loop(self):
        """Long-poll Telegram for /commands and reply. Read-only; never crashes the engine.
        Uses asyncio.to_thread so blocking HTTP never stalls the trading loop."""
        if not TELEGRAM_TOKEN or not TELEGRAM_CHAT:
            return
        base = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
        offset = None
        try:  # skip backlog so a restart doesn't replay old commands
            r = await asyncio.to_thread(requests.get, f"{base}/getUpdates", params={"timeout": 0}, timeout=10)
            ups = r.json().get("result", [])
            if ups:
                offset = ups[-1]["update_id"] + 1
        except Exception:
            pass
        # seed the allowlist file with the primary chat so it exists + is easy to extend
        af = Path(__file__).resolve().parent / "data" / "telegram_allowed.json"
        if not af.exists() and TELEGRAM_CHAT:
            try:
                import json
                json.dump([str(TELEGRAM_CHAT)], open(af, "w"))
            except Exception:
                pass
        log.info("Telegram command bot started (read-only, multi-user allowlist)")
        while self.running:
            try:
                params = {"timeout": 25}
                if offset is not None:
                    params["offset"] = offset
                r = await asyncio.to_thread(requests.get, f"{base}/getUpdates", params=params, timeout=35)
                allowed = self._tg_allowed_chats()
                for up in r.json().get("result", []):
                    offset = up["update_id"] + 1
                    msg = up.get("message") or up.get("edited_message") or {}
                    chat_id = str((msg.get("chat") or {}).get("id", ""))
                    text = (msg.get("text") or "").strip()
                    if not text.startswith("/"):
                        continue
                    if chat_id not in allowed:
                        # tell them their ID so an admin can authorize them, and log it
                        log.info(f"Telegram: unauthorized chat {chat_id} sent '{text}'")
                        await asyncio.to_thread(
                            self._tg_send_raw,
                            f"🔒 Not authorized to use this bot.\nYour chat ID is: {chat_id}\nAsk the owner to add it.",
                            chat_id)
                        continue
                    try:
                        reply = await self._handle_command(text, chat_id)
                    except Exception as e:
                        reply = f"⚠️ command error: {e}"
                    await asyncio.to_thread(self._tg_send_raw, reply, chat_id)
            except Exception as e:
                log.warning(f"Telegram poll error: {e}")
                await asyncio.sleep(5)

    def _ensure_telegram_task(self):
        """Start (or restart) the Telegram poll loop and KEEP A REFERENCE to it. asyncio only holds weak references
        to tasks: the old bare create_task() let the GC destroy the loop mid-await ("Task was destroyed but it is
        pending!", 2026-09-27/28) and /commands went silent until a process restart. Called at startup and every cycle."""
        t = getattr(self, "_tg_task", None)
        if t is None or t.done():
            if t is not None:
                try:
                    exc = t.exception() if not t.cancelled() else "cancelled"
                except Exception as e:
                    exc = e
                log.warning(f"Telegram poll loop was not running ({exc}) — restarting it")
            self._tg_task = asyncio.create_task(self._telegram_poll_loop())

    async def run(self):
        """Main loop."""
        # Init outage tracking + start the Telegram bot BEFORE connecting, so /reconnect
        # stays reachable even if the Gateway is down at startup (when you most need it).
        self._disconnect_since = None   # outage tracking for escalating alerts
        self._escalated = False
        self._last_progress = time.time()
        self.running = True             # set BEFORE telegram task: its loop is `while self.running`
        self._ensure_telegram_task()
        # Robust startup connect: retry with backoff + 2FA escalation instead of fatal
        # crash-looping (the ~1/sec PM2 restart loop that spams alerts) when Gateway down.
        await self._connect_with_retry()

        log.info("=" * 60)
        log.info("  IBKR Trading Engine v12 Started")
        log.info(f"  Account: {self.account_id}")
        log.info(f"  Port: {IB_PORT} ({'LIVE' if IB_PORT == 4001 else 'PAPER'})")
        log.info(f"  Max positions: {MAX_POSITIONS}")
        log.info(f"  Position cap: {POSITION_CAP:.0%}")
        log.info(f"  Trailing stop: {TRAILING_STOP:.0%}")
        log.info(f"  Leverage: adaptive -> {EFFECTIVE_LEVERAGE:.2f}x effective target (mult ceiling {LEVERAGE:.2f}x)")
        log.info(f"  Rebalance: every 20 trading days")
        log.info(f"  Rebalance check interval: {REBALANCE_INTERVAL}s")
        log.info(f"  Short sleeve: {'ENABLED' if SHORT_ENABLED else 'DISABLED'}")
        if SHORT_ENABLED:
            log.info(f"  Short allocation: {SHORT_ALLOCATION:.0%}")
            log.info(f"  Short max positions: {SHORT_MAX_POSITIONS}")
            log.info(f"  Short hold days: {SHORT_HOLD_DAYS}")
        log.info("=" * 60)

        summary = await self.get_account_summary()
        log.info(f"NAV: ${summary.get('NetLiquidation', 0):,.0f}")
        log.info(f"Cash: ${summary.get('TotalCashValue', 0):,.0f}")
        self.record_nav(summary.get("NetLiquidation", 0))  # seed NAV history for vol-scaling
        # If today's close already happened and its snapshot isn't captured, seed it so
        # /portfolio and /pnl show it immediately (refreshed exactly at 4pm). ONLY on a
        # trading day after 16:00 — a weekend/pre-market restart must NOT replace the
        # last real close: a Sunday restart once clobbered Friday's snapshot with
        # deposit-inflated values, which would have broken flow detection AND let the
        # deposit read as a +7% return (2026-07-12).
        try:
            from zoneinfo import ZoneInfo
            now_et = datetime.now(ZoneInfo("US/Eastern"))
            if (not self.is_market_open() and self._is_trading_day()
                    and now_et.hour >= 16):
                snap = self._load_close_snapshot()
                if not snap or snap.get("date") != datetime.now().date().isoformat():
                    await self._record_close_snapshot()
        except Exception:
            pass
        if VOL_SCALING:
            vs, rv = self.compute_vol_scale()
            log.info(f"Vol-scaling: {'ON' if VOL_SCALING else 'off'} target={VOL_TARGET:.0%} "
                     f"lookback={VOL_LOOKBACK}d | current scale={vs:.2f}"
                     + (f" (realized vol {rv:.0%})" if rv else " (ramp-up: <20 NAV days)"))

        self.running = True
        cycle = 0
        self._start_watchdog()          # force-restart if the loop ever hangs (Error 1100 etc.)
        # (outage tracking + Telegram bot already started at the top of run())

        # One-time self-test: if the sentinel file exists, run every command once
        # (logs + sends results), then delete the sentinel so it never repeats.
        selftest = Path(__file__).resolve().parent / "data" / ".tg_selftest"
        if selftest.exists():
            try:
                selftest.unlink()
            except Exception:
                pass
            for c in ["/status", "/connection", "/portfolio", "/pnl", "/daily", "/positions", "/alpaca", "/signals", "/rebal", "/data", "/help"]:
                try:
                    # render as the OWNER chat so /help includes the owner-only section
                    out = await self._handle_command(c, TELEGRAM_CHAT)
                    log.info(f"SELFTEST {c} ->\n{out}")
                    await asyncio.to_thread(self._tg_send_raw, out)
                except Exception as e:
                    log.error(f"SELFTEST {c} FAILED: {e}")

        while self.running:
            try:
                cycle += 1
                self._last_progress = time.time()   # watchdog heartbeat — proves the loop is alive
                self._ensure_telegram_task()          # restart the /command listener if it ever died

                # Connection health: check the socket every cycle AND the real DATA FEED
                # about once a minute. A dead login (you logged in elsewhere) keeps the
                # socket up but the feed dead, so socket-only checks miss it — meaning no
                # alert fired when the market was closed. _real_connectivity round-trips to
                # IBKR (retries once so a transient blip won't false-fire).
                if (cycle % 6 == 1) or not self.ib.isConnected():
                    socket_ok, data_ok = await self._real_connectivity()
                else:
                    socket_ok, data_ok = True, True
                if not (socket_ok and data_ok):
                    log.warning(f"IB unhealthy (socket={socket_ok} data={data_ok}) — reconnecting...")
                    self._on_disconnect_detected()  # silent for brief blips; escalates (2FA alert) if >15 min
                    try:
                        await self.connect()
                        self.ib.reqGlobalCancel()
                        await asyncio.sleep(2)
                        log.info("Reconnected successfully — cancelled pending orders")
                        self._on_reconnect()
                        self._reconnect_failures = 0
                    except Exception as ce:
                        # CONNECTION WATCHDOG (2026-08-11). The loop-progress watchdog above
                        # deliberately does NOT catch this: its docstring notes "reconnect
                        # loops keep the heartbeat fresh, so this won't false-fire" — a
                        # reconnect loop IS progress, so a PERSISTENTLY failing one spins
                        # forever without restarting. Observed 2026-08-11 01:05-01:11: the
                        # engine held a live socket from an earlier session, its health check
                        # read socket=False, and every retry hit "Error 326: client id already
                        # in use" — against its OWN zombie connection. It could not self-heal,
                        # and would have been unable to trade the 20-day rebalance at the open.
                        # A manual `pm2 restart ibkr-engine` cleared it instantly (the clientId
                        # frees when the process dies), so escalate to exactly that.
                        # Counts only CONSECUTIVE failures and resets on success, so ordinary
                        # transients are untouched — the nightly IB Gateway restart recovers in
                        # one retry (19:59 -> 20:00), far below the threshold.
                        self._reconnect_failures = getattr(self, "_reconnect_failures", 0) + 1
                        log.error(f"Reconnect failed: {ce} "
                                  f"(consecutive={self._reconnect_failures}/{RECONNECT_FAIL_LIMIT})")
                        if self._reconnect_failures >= RECONNECT_FAIL_LIMIT:
                            log.error(f"CONNECTION WATCHDOG: {self._reconnect_failures} consecutive "
                                      f"reconnect failures — force-restarting for a clean clientId")
                            send_telegram(
                                f"🔴 IBKR engine cannot reconnect ({self._reconnect_failures} tries, "
                                f"~{self._reconnect_failures} min). Usually a wedged clientId "
                                f"(Error 326) against a stale session. Auto-restarting; "
                                f"reply /status in ~1 min to confirm.")
                            os._exit(1)   # PM2 restarts -> fresh process -> clientId released
                        await asyncio.sleep(60)
                        continue

                # Daily end-of-day summary at 4:05 PM ET. Checked BEFORE the market-open
                # branch: the signal server's market_open flag can lag the real close by
                # ~30 min (seen 2026-07-09: EOD fired 16:30, polluting the close mark with
                # after-hours drift), so this must not depend on reaching the closed branch.
                if not hasattr(self, '_eod_sent_today'):
                    # Seed from the persisted close snapshot so a restart AFTER the 16:05
                    # EOD does NOT re-fire it and clobber the frozen 4pm close with
                    # after-hours drift (7/13 incident: 34,685 -> 34,597 on restart).
                    _snap = self._load_close_snapshot()
                    self._eod_sent_today = _snap.get("date") if _snap else None
                from zoneinfo import ZoneInfo
                now_et = datetime.now(ZoneInfo("US/Eastern"))
                today_str = now_et.strftime("%Y-%m-%d")
                if (now_et.hour == 16 and now_et.minute >= 5
                        and self._eod_sent_today != today_str
                        and self._is_trading_day()):
                    self._eod_sent_today = today_str
                    try:
                        summary = await self.get_account_summary()
                        nav = summary.get("NetLiquidation", 0)
                        hist = self._load_nav_history()
                        prev = [p for p in hist if p[0] != today_str and p[1]]  # yesterday's close BEFORE recording today
                        # ROBUST deposit auto-detect (dailyPnL residual): a deposit is the
                        # NAV change NOT explained by IBKR's own market P&L. Trades are
                        # NAV-neutral and captured in dailyPnL, so they leave ZERO residual
                        # — immune to the misfire that broke the old fill-based detector.
                        # Feeds the flow ledger so VOL-SCALING excludes deposits (P&L
                        # display already uses dailyPnL directly). No manual /deposit needed.
                        try:
                            dp = getattr(self, "_pnl_obj", None)
                            if dp is not None and dp.dailyPnL is not None and dp.dailyPnL == dp.dailyPnL and prev:
                                from datetime import date as _date
                                gap = (_date.fromisoformat(today_str) - _date.fromisoformat(prev[-1][0])).days
                                # subtract flows ALREADY recorded since the last close (e.g. a
                                # weekend deposit already on the ledger) so it isn't re-counted
                                deposit = (nav - prev[-1][1]) - float(dp.dailyPnL) \
                                    - self._flow_between(prev[-1][0], today_str)
                                already = any(d == today_str for d, _ in self._load_flows())
                                if gap <= 4 and not already and abs(deposit) >= max(400.0, 0.01 * nav):
                                    import json as _json
                                    fl = self._load_flows(); fl.append([today_str, round(deposit, 2)])
                                    CAPITAL_FLOWS_FILE.parent.mkdir(exist_ok=True)
                                    _json.dump(fl, open(CAPITAL_FLOWS_FILE, "w"))
                                    _k = "deposit" if deposit > 0 else "withdrawal"
                                    send_telegram(f"💵 Auto-detected a {_k} of ${abs(deposit):,.0f} "
                                                  f"(NAV change minus IBKR market P&amp;L) — recorded for "
                                                  f"vol-scaling. Wrong? /deposit {-round(deposit)}")
                                    log.info(f"EOD deposit auto-detected: {deposit:+,.0f}")
                        except Exception as _e:
                            log.warning(f"deposit auto-detect skipped: {_e}")
                        self.record_nav(nav, at_close=True)  # authoritative 4pm close mark
                        close_pnl = await self._record_close_snapshot()  # close mark + broker P&L
                        n_pos = len(self.positions)
                        msg = f"📊 Daily Close ({today_str})\nNAV ${nav:,.0f}"
                        # Today = broker dailyPnL (matches /pnl and /daily EXACTLY). The old
                        # nav-vs-nav_history calc drifted whenever the recorded prior close
                        # differed from IBKR's own dailyPnL baseline (seen 2026-07-14: this
                        # summary showed +1,185 vs /pnl's +998 — a $187 baseline gap). Fall
                        # back to the nav-history delta only if dailyPnL is unavailable.
                        if close_pnl is not None:
                            base = (nav - close_pnl) or nav
                            msg += (f" | {'🟩' if close_pnl >= 0 else '🟥'} Today ${close_pnl:+,.0f} "
                                    f"({close_pnl / base * 100:+.2f}%)")
                        elif prev and prev[-1][1]:
                            d = nav - prev[-1][1]
                            msg += f" | {'🟩' if d >= 0 else '🟥'} Today ${d:+,.0f} ({d/prev[-1][1]*100:+.2f}%)"
                        msg += f" | {n_pos} pos"
                        try:  # top movers of the day (by $ impact on the book)
                            s = await self._ibkr_snapshot()
                            bars = self._alpaca_daily_bars([it.contract.symbol for it in s["items"]])
                            mv = []
                            for it in s["items"]:
                                b = bars.get(it.contract.symbol) or {}
                                if b.get("close") and b.get("prev"):
                                    mv.append((it.contract.symbol, (b["close"] - b["prev"]) * it.position,
                                               (b["close"] / b["prev"] - 1) * 100))
                            if mv:
                                mv.sort(key=lambda x: x[1])
                                lo, hi = mv[0], mv[-1]
                                msg += (f"\n🏆 {hi[0]} ${hi[1]:+,.0f} ({hi[2]:+.1f}%)"
                                        f"\n💥 {lo[0]} ${lo[1]:+,.0f} ({lo[2]:+.1f}%)")
                        except Exception:
                            pass
                        msg += "\nSend /daily for the full per-position breakdown."
                        send_telegram(msg)
                    except Exception as e:
                        log.warning(f"EOD summary failed: {e}")  # was silent — made it diagnosable

                if not self.is_market_open():
                    if cycle % 60 == 1:  # log once per ~10 min
                        log.info("Market closed — waiting...")
                    await asyncio.sleep(10)
                    continue

                # One-time daily "market OPEN" announcement (parallel to the Alpaca engine).
                from zoneinfo import ZoneInfo
                _td = datetime.now(ZoneInfo("US/Eastern")).strftime("%Y-%m-%d")
                if getattr(self, "_open_announced", None) != _td:
                    self._open_announced = _td
                    try:
                        await self.update_positions()
                        nav = (await self.get_account_summary()).get("NetLiquidation", 0)
                        left = self._rebal_left()
                        send_telegram(
                            f"🟢 IBKR market OPEN ({_td}) — engine live, holding "
                            f"{len(self.positions)} positions, NAV ${nav:,.0f}.\n"
                            f"Monitoring trailing stops; next rebalance in {left} trading days.")
                    except Exception:
                        send_telegram(f"🟢 IBKR market OPEN ({_td}) — engine live.")

                # Check trailing stops every cycle (long positions)
                await self.check_trailing_stops()

                # Check short exits every cycle
                if SHORT_ENABLED:
                    await self.check_short_exits()

                # Rebalance periodically
                should_rebalance = (
                    self.last_rebalance is None or
                    (datetime.now() - self.last_rebalance).total_seconds() >= REBALANCE_INTERVAL
                )

                if should_rebalance:
                    # Stamp now so we re-evaluate at most every REBALANCE_INTERVAL — rebalance()
                    # only updates last_rebalance on a REAL rebalance, so without this the check
                    # fires every cycle. The 20-trading-day gate inside still controls actual trades.
                    self.last_rebalance = datetime.now()
                    log.info(f"--- Cycle {cycle}: Rebalance check ---")
                    await self.rebalance()

                    # Process short events
                    if SHORT_ENABLED:
                        await self.process_short_events()

                    # Log status
                    summary = await self.get_account_summary()
                    nav = summary.get("NetLiquidation", 0)
                    cash = summary.get("TotalCashValue", 0)
                    log.info(f"NAV: ${nav:,.0f} | Cash: ${cash:,.0f} | "
                             f"Long: {len(self.positions)} | Short: {len(self.short_positions)}")

                await asyncio.sleep(10)

            except KeyboardInterrupt:
                log.info("Shutting down...")
                self.running = False
            except Exception as e:
                log.error(f"Error in main loop: {e}")
                # Auto-reconnect if connection dropped
                if not self.ib.isConnected():
                    log.warning("IB connection lost — reconnecting in 30s...")
                    self._on_disconnect_detected()  # silent for brief blips; escalates if >15 min
                    await asyncio.sleep(30)
                    try:
                        await self.connect()
                        # Cancel any pending orders from before disconnect
                        self.ib.reqGlobalCancel()
                        await asyncio.sleep(2)
                        log.info("Reconnected successfully — cancelled pending orders")
                        self._on_reconnect()
                    except Exception as ce:
                        log.error(f"Reconnect failed: {ce}")
                else:
                    send_telegram(f"⚠️ IBKR Engine error: {e}")
                    await asyncio.sleep(30)

        self.ib.disconnect()
        log.info("IBKR Engine stopped")


if __name__ == "__main__":
    engine = IBKREngine()
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(engine.run())
    except KeyboardInterrupt:
        log.info("Stopped by user")
    except Exception as e:
        log.error(f"Fatal error: {e}")
        send_telegram(f"🔴 IBKR Engine CRASHED: {e}")
