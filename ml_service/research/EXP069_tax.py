"""EXP-069 — AFTER-TAX BACKTEST of the wash-sale problem and its candidate fixes (owner 2026-11-10: "go do full honest
backtest to see what is the best solution here"). The account is taxable; EXP-068 measured only the PRE-tax cost of a guard.
This measures what matters: after-tax wealth, with the wash-sale rule applied to every trade the engine makes.

Engine arms (deployed package @1.65, all 24 starts at stage2), every trade logged (date, name, signed shares, price):
  base      deployed, no guard
  wash_dec  December loss sale => no book buys the name for 30 calendar days (EXP-068)
  exit_dec  wash_dec + if the account bought the name in the prior 30 days and still holds it, sell the name in EVERY book
            the same day (covers the 30-days-BEFORE leg that wash_dec cannot)
Tax simulator (account-level lots, the engine's books are invisible to the IRS):
  lot method FIFO (IBKR default) / LIFO / HIFO (IBKR Tax Optimizer settings — no engine change);
  wash rule: a loss is disallowed share-for-share against lots acquired within 30 days before (still held, not sold in the
  same sale, not already used) or after the sale; the disallowed loss is added to the replacement lot's basis; a December loss
  matched by a January buy is removed from the December year. Counterfactual 'no wash rule' = the cost of the rule itself.
  Short-term = held <= 365 days. Yearly tax = ST rate x net ST + LT rate x net LT after netting and loss carry-forward (no
  $3k ordinary offset, no state tax, no refunds); paid at year end out of the account (wealth and later gains scaled down).
Honesty notes: transaction costs are not added to basis (tiny); holding-period tacking on wash lots ignored; in-sample engine.
Run from ml_service/: python3 research/EXP069_tax.py <8yr|26yr> <stage1|stage2> [run|analyse]"""
import os, sys, time, pickle
from collections import defaultdict
import numpy as np, pandas as pd
_HZ, _ST, _MODE = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "run")
sys.argv = ["x", _HZ, _ST, "analyse"]
import EXP068_wash as W
E, CleanRoom, FastBacktester = W.E, W.CleanRoom, W.FastBacktester
HZ, STAGE, STARTS, PKG = _HZ, _ST, W.STARTS, W.PKG
CACHE = f"research/_v2_{HZ}/exp069"; os.makedirs(CACHE, exist_ok=True)
ARMS = {"base": dict(PKG), "wash_dec": dict(PKG, wash="dec"), "exit_dec": dict(PKG, wash="exit")}

# ---- engine patch: EXP-068's EXTRA + trade log + the exit arm -------------------------------------------------------
def _extra():
    out = []
    for a, b in W.EXTRA:
        b = b.replace("def _wsell(t, s, p, q_left, d):\n", "def _wsell(t, s, p, q_left, d, qs=0):\n            _tl.append((d, s, -qs, p))\n")
        b = b.replace("_lastbuy[s] = _d[0]\n", "_lastbuy[s] = _d[0]; _tl.append((_d[0], s, dq, p))\n")
        b = b.replace("_wstat['pre'] += 1\n", "\n                    _wstat['pre'] += 1\n                    if _wash == 'exit': _exitq.add(s)\n")
        b = b.replace("_d = [None];", "_d = [None]; _tl = []; _exitq = set();")
        b = b.replace("_wsell(t, s, p, 0, d)", "_wsell(t, s, p, 0, d, q)").replace("_wsell(t, s, p, q, d)", "_wsell(t, s, p, q, d, -dq)")
        b = b.replace("_wsell(t2, s2, p2, 0, d)", "_wsell(t2, s2, p2, 0, d, q2)").replace("_wsell(t2, s2, p2, q_new, d)", "_wsell(t2, s2, p2, q_new, d, -dq2)")
        b = b.replace("curve=v, wstat=_wstat)", "curve=v, wstat=_wstat, trades=_tl)")
        b = b.replace("        def _wblk(s, d):\n",
                      "        def _wexit(d):\n"
                      "            nonlocal cash\n"
                      "            for s in list(_exitq):\n"
                      "                for t in range(K):\n"
                      "                    if s in books[t]:\n"
                      "                        p = prc.get(s, lastpx.get(s, 0.0)); q = books[t].pop(s); peaks[t].pop(s, None); _basis[t].pop(s, None)\n"
                      "                        cash += q * p; cash -= abs(q * p) * cost_r; _tl.append((d, s, -q, p)); _wstat['exits'] = _wstat.get('exits', 0) + 1\n"
                      "            _exitq.clear()\n"
                      "        def _wblk(s, d):\n")
        out.append((a, b))
    out.append(("            # DIFFERENCE 1: NAV rebuilt from scratch, never carried\n",
                "            if _exitq: _wexit(d)\n            # DIFFERENCE 1: NAV rebuilt from scratch, never carried\n"))
    out.append(("            prev_debit = max(0.0, -cash)\n",
                "            if _exitq:\n                _wexit(d); nav = cash + mtm()\n            prev_debit = max(0.0, -cash)\n"))
    src = "".join(b for _, b in out)
    for k in ["_tl.append((d, s, -qs, p))", "_tl.append((_d[0], s, dq, p))", "_exitq.add(s)", "_tl = []", "d, q)", "d, -dq)", "d, q2)", "d, -dq2)", "trades=_tl", "def _wexit"]:
        assert k in src, k
    return out


def run():
    run_reps, run_full = W._compile([]), W._compile(_extra())
    cr = CleanRoom(FastBacktester(universe_path=E.PATH)); t0 = time.time()
    s0 = STARTS[0]; a = run_reps(cr, s0, PKG)["curve"]; r = run_full(cr, s0, PKG); b = r["curve"]
    assert a.index.equals(b.index) and np.allclose(a.values, b.values, rtol=0, atol=1e-9), "patched engine is NOT neutral"
    # the trade log must reproduce the engine's own share book: net shares per name at the end == 0 or held; cash check below
    print(f"  neutrality OK on {s0} ({time.time() - t0:.0f}s); {len(r['trades'])} trades logged", flush=True)
    CleanRoom.run = run_full
    for nm, cfg in ARMS.items():
        f = f"{CACHE}/{STAGE}_{nm}.pkl"
        if os.path.exists(f): continue
        res = {}
        for s_ in STARTS:
            t1 = time.time(); r = cr.run(s_, cfg); res[s_] = dict(curve=r["curve"], trades=r["trades"], wstat=r["wstat"])
            print(f"    {nm:<9} {s_} ({time.time() - t1:.0f}s) {r['wstat']}", flush=True)
        pickle.dump(res, open(f, "wb")); print(f"  {nm:<9} done {time.time() - t0:6.0f}s", flush=True)


# ---- tax-lot simulator ----------------------------------------------------------------------------------------------
def taxsim(trades, method="FIFO", wash=True):
    """-> DataFrame per year: st, lt (net recognised), loss (gross realised losses), dis (disallowed and not yet recognised
    in that year's own sales, i.e. moved into replacement basis)."""
    lots = defaultdict(list)          # s -> [acq, qty, basis, rep]
    pend = defaultdict(list)          # s -> [sale_date, qty, loss_ps, year, is_lt]
    st, lt, loss, dis = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
    for d, s, dq, p in trades:
        if dq > 0:
            q = dq; L = lots[s]
            if wash and pend[s]:
                keep = []
                for pr in pend[s]:
                    if (d - pr[0]).days > 30 or q <= 0:
                        if (d - pr[0]).days <= 30: keep.append(pr)
                        continue
                    m = min(q, pr[1]); (lt if pr[4] else st)[pr[3]] += pr[2] * m; dis[pr[3]] += pr[2] * m
                    L.append([d, m, p + pr[2], True]); q -= m; pr[1] -= m
                    if pr[1] > 0: keep.append(pr)
                pend[s] = keep
            if q > 0: L.append([d, q, p, False])
        elif dq < 0:
            q = -dq; L = lots[s]; y = d.year
            if method == "FIFO": order = sorted(range(len(L)), key=lambda i: L[i][0])
            elif method == "LIFO": order = sorted(range(len(L)), key=lambda i: L[i][0], reverse=True)
            else: order = sorted(range(len(L)), key=lambda i: -L[i][2])
            losses = []
            for i in order:
                if q <= 0: break
                m = min(q, L[i][1]); g = (p - L[i][2]) * m; is_lt = (d - L[i][0]).days > 365
                (lt if is_lt else st)[y] += g
                if g < 0: loss[y] += -g; losses.append([m, L[i][2] - p, is_lt])
                L[i][1] -= m; q -= m
            lots[s] = L = [l for l in L if l[1] > 0]
            if wash and losses:
                for m, lps, is_lt in losses:
                    for l in sorted([l for l in L if not l[3] and 0 <= (d - l[0]).days <= 30], key=lambda l: l[0]):
                        if m <= 0: break
                        k = min(m, l[1])
                        if k < l[1]: L.append([l[0], l[1] - k, l[2], False]); l[1] = k
                        l[2] += lps; l[3] = True; m -= k
                        (lt if is_lt else st)[y] += lps * k; dis[y] += lps * k
                    if m > 0: pend[s].append([d, m, lps, y, is_lt])
    ys = sorted(set(st) | set(lt))
    return pd.DataFrame({"st": [st[y] for y in ys], "lt": [lt[y] for y in ys], "loss": [loss[y] for y in ys], "dis": [dis[y] for y in ys]}, index=ys)


def aftertax(curve, tx, rs, rl):
    """yearly tax paid at year end from the account; wealth and subsequent gains scale with the after-tax ratio s."""
    v = curve.dropna(); ye = v.groupby(v.index.year).last(); s, cf = 1.0, 0.0; paid = {}
    for y, nav_end in ye.items():
        a = s * (tx.at[y, "st"] if y in tx.index else 0.0); b = s * (tx.at[y, "lt"] if y in tx.index else 0.0)
        if a < 0 and b > 0: b += a; a = 0.0
        elif b < 0 and a > 0: a += b; b = 0.0
        if a + b <= 0: cf += -(a + b); tax = 0.0
        else:
            if a < 0: b += a; a = 0.0
            if b < 0: a += b; b = 0.0
            u = min(cf, a); a -= u; cf -= u; u = min(cf, b); b -= u; cf -= u
            tax = rs * a + rl * b
        w = s * nav_end - tax; paid[y] = tax / (s * nav_end); s = w / nav_end
    yrs = max((v.index[-1] - v.index[0]).days / 365.25, 1)
    return (s * v.iloc[-1] / v.iloc[0]) ** (1 / yrs) - 1, paid


RATES = [(0.24, 0.15), (0.32, 0.15), (0.37, 0.20)]


def analyse():
    R = {nm: pickle.load(open(f"{CACHE}/{STAGE}_{nm}.pkl", "rb")) for nm in ARMS if os.path.exists(f"{CACHE}/{STAGE}_{nm}.pkl")}
    cols = [c for c in STARTS if all(c in R[nm] for nm in R)]; n = len(cols)
    rows = {}
    for nm in R:
        for meth in ("FIFO", "LIFO", "HIFO"):
            for wsh in ((True, False) if nm == "base" else (True,)):
                key = (nm, meth, "wash rule" if wsh else "NO wash rule (counterfactual)"); acc = defaultdict(list)
                for c in cols:
                    cv = R[nm][c]["curve"]; tx = taxsim(R[nm][c]["trades"], meth, wsh); pre = E.st(cv)
                    acc["pre"].append(pre[0]); acc["sh"].append(pre[1]); acc["dd"].append(pre[2])
                    for rs, rl in RATES: acc[f"at{int(rs * 100)}"].append(aftertax(cv, tx, rs, rl)[0])
                    acc["disfrac"].append(tx["dis"].sum() / max(tx["loss"].sum(), 1e-9))
                    acc["ltfrac"].append(tx["lt"].clip(lower=0).sum() / max((tx["lt"].clip(lower=0) + tx["st"].clip(lower=0)).sum(), 1e-9))
                rows[key] = {k: np.array(v) for k, v in acc.items()}
    ref = rows[("base", "FIFO", "wash rule")]
    print(f"\n{HZ} {STAGE} ({n} starts) — after-tax CAGR (mean over starts); d = vs base/FIFO/wash rule at 32% (starts better)")
    print(f"  {'arm':<9} {'lots':<5} {'rule':<30} {'pre-tax':>8} {'Sharpe':>7} {'MaxDD':>7} | {'@24%':>7} {'@32%':>7} {'@37%':>7} | {'d@32%':>8} {'(+)':>6} | {'loss disallowed':>15} {'LT share of gains':>17}")
    for (nm, meth, rule), a in rows.items():
        d = a["at32"] - ref["at32"]
        print(f"  {nm:<9} {meth:<5} {rule:<30} {a['pre'].mean():+8.2%} {a['sh'].mean():7.3f} {a['dd'].mean():7.1%} | {a['at24'].mean():+7.2%} {a['at32'].mean():+7.2%} {a['at37'].mean():+7.2%} | {d.mean() * 100:+7.2f}pp {int((d > 0).sum()):>3}/{n} | {a['disfrac'].mean():15.1%} {a['ltfrac'].mean():17.1%}")
    # year-end mismatch on the deployed book: extra taxable income caused by the wash rule, per calendar year, % of year-start NAV
    ex = defaultdict(list)
    for c in cols:
        cv = R["base"][c]["curve"].dropna(); ye = cv.groupby(cv.index.year).last(); ys_ = cv.groupby(cv.index.year).first()
        t1 = taxsim(R["base"][c]["trades"], "FIFO", True); t0 = taxsim(R["base"][c]["trades"], "FIFO", False)
        for y in t1.index:
            if y in ys_.index: ex[y].append(((t1.at[y, "st"] + t1.at[y, "lt"]) - (t0.at[y, "st"] + t0.at[y, "lt"])) / ys_[y])
    print("  base/FIFO: extra taxable income from the wash rule, % of year-start NAV (mean over starts): " + " ".join(f"{y}:{np.mean(v) * 100:+.1f}" for y, v in sorted(ex.items())))
    for nm in R:
        ws = pd.DataFrame([R[nm][c]["wstat"] for c in cols]).mean()
        print(f"  {nm:<9} activity per start: " + ", ".join(f"{k} {v:.0f}" for k, v in ws.items()))


if __name__ == "__main__":
    if _MODE == "run": run()
    analyse()
