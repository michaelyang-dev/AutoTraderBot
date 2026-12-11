"""EXP-070 — IBKR design vs the Alpaca paper mirror's design (owner 2026-12-10: "check if this strategy is actually better
than the alpaca one ... are we using the best optimal strategy right now").

Both live engines trade the SAME v12 signals with the same 1.65x base leverage, vol-scaling (target 0.2235), 15% cap and 40%
stop (server/tradingEngine.js RISK + VOL_TARGET; legacy JS momentum/MR/mega-cap have 0 slots). The structural difference:
  ibkr    4 books x NAV/4, one rebuilt every 5 sessions (deployed package, tranches=4, stride=5)
  alpaca  1 book, the whole NAV rebuilt every 20 sessions (tranches=1, stride=20)
Everything else identical (same compiled clean-room engine = EXP-059 reps, same 24 monthly starts, same data, END 2026-08-31).
Fractional vs whole shares is NOT modelled here (the clean room trades integer shares at research scale for both arms).
Cross-check: the ibkr arm must reproduce EXP-069's stage2 base curves exactly (different patch set, neutrality-asserted).
Run from ml_service/: python3 research/EXP070_books.py <8yr|26yr> [run|analyse]"""
import os, sys, time, pickle
import numpy as np, pandas as pd
HZ = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else "run"
sys.argv = ["x", HZ, "stage2", "analyse"]
sys.path.insert(0, "research")
import EXP068_wash as W
E, CleanRoom, FastBacktester = W.E, W.CleanRoom, W.FastBacktester
STARTS, PKG = E.STARTS, W.PKG
CACHE = f"research/_v2_{HZ}/exp070"; os.makedirs(CACHE, exist_ok=True)
ARMS = {"ibkr": dict(PKG), "alpaca": dict(PKG, tranches=1, tranche_stride=20)}
assert PKG["tranches"] == 4 and PKG["tranche_stride"] == 5 and PKG["leverage"] == 1.65


def run():
    CleanRoom.run = W._compile([])
    cr = CleanRoom(FastBacktester(universe_path=E.PATH)); t0 = time.time()
    for nm, cfg in ARMS.items():
        f = f"{CACHE}/{nm}.pkl"
        if os.path.exists(f): continue
        res = {}
        for s_ in STARTS:
            t1 = time.time(); res[s_] = cr.run(s_, cfg)["curve"]
            print(f"    {nm:<7} {s_} ({time.time() - t1:.0f}s)", flush=True)
        pickle.dump(res, open(f, "wb")); print(f"  {nm} done {time.time() - t0:.0f}s", flush=True)


def analyse():
    R = {nm: pickle.load(open(f"{CACHE}/{nm}.pkl", "rb")) for nm in ARMS}
    ref = f"research/_v2_{HZ}/exp069/stage2_base.pkl"
    if os.path.exists(ref):
        B = pickle.load(open(ref, "rb")); bad = 0
        for s_ in STARTS:
            a, b = R["ibkr"][s_], B[s_]["curve"]
            bad += not (a.index.equals(b.index) and np.allclose(a.values, b.values, rtol=0, atol=1e-6))
        print(f"cross-check vs EXP-069 base: {len(STARTS) - bad}/{len(STARTS)} starts identical")
    M = {nm: pd.DataFrame({s_: E.st(R[nm][s_]) for s_ in STARTS}, index=["cagr", "sharpe", "maxdd"]).T for nm in ARMS}
    a, b = M["ibkr"], M["alpaca"]
    print(f"\n{HZ}: {len(STARTS)} monthly starts, END {E.END.date()} — mean (sd across starts)")
    for nm, m in M.items():
        print(f"  {nm:<7} CAGR {m.cagr.mean():+.2%} ({m.cagr.std() * 100:.2f}pp)  Sharpe {m.sharpe.mean():.3f}  MaxDD {m.maxdd.mean():.1%}"
              f" (worst {m.maxdd.min():.1%})")
    d = a - b
    print(f"  ibkr - alpaca: dCAGR {d.cagr.mean() * 100:+.2f}pp ({(d.cagr > 0).sum()}/{len(d)} better), dSharpe {d.sharpe.mean():+.3f}"
          f" ({(d.sharpe > 0).sum()}/{len(d)}), dMaxDD {d.maxdd.mean() * 100:+.2f}pp ({(d.maxdd > 0).sum()}/{len(d)} shallower)")
    allb = ((d.cagr > 0) & (d.sharpe > 0) & (d.maxdd > 0)).sum(); allw = ((d.cagr < 0) & (d.sharpe < 0) & (d.maxdd < 0)).sum()
    print(f"  all three better {allb}/{len(d)}, all three worse {allw}/{len(d)}")
    # calendar years (mean over starts of each year's return) + year-concentration check on the CAGR gap
    Y = {nm: pd.DataFrame({s_: E.yearly(R[nm][s_]) for s_ in STARTS}).mean(axis=1) for nm in ARMS}
    dy = (Y["ibkr"] - Y["alpaca"]).dropna()
    print("  yearly return gap ibkr-alpaca (pp, mean over starts): " + ", ".join(f"{y}:{v * 100:+.1f}" for y, v in dy.items()))
    print(f"  years ibkr ahead {(dy > 0).sum()}/{len(dy)}; mean yearly gap {dy.mean() * 100:+.2f}pp; "
          f"without best 1/2/3 years {dy.drop(dy.nlargest(1).index).mean() * 100:+.2f} / {dy.drop(dy.nlargest(2).index).mean() * 100:+.2f}"
          f" / {dy.drop(dy.nlargest(3).index).mean() * 100:+.2f}pp; without worst 1 {dy.drop(dy.nsmallest(1).index).mean() * 100:+.2f}pp")
    # realised drawdown depth of each design in the worst episodes
    for nm in ARMS:
        dd = pd.concat({s_: R[nm][s_] / R[nm][s_].cummax() - 1 for s_ in STARTS}, axis=1)
        print(f"  {nm:<7} share of days >=25% below peak {(dd <= -0.25).mean().mean():.1%}; >=35% {(dd <= -0.35).mean().mean():.1%}")


if __name__ == "__main__":
    run() if MODE == "run" else None
    analyse()
