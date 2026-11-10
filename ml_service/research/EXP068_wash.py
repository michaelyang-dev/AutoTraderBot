"""EXP-068 — WASH-SALE GUARD (owner 2026-11-10: "have you backtested this to make sure that it doesn't cost much?").

The account is taxable. A loss sale followed by a re-buy of the same name within 30 days is a wash sale: the loss is deferred
into the replacement lot. The strategy's overlapping books re-buy stopped/dropped names constantly. Proposed live rule: for a
LOSS sale dated in December, no book may buy that name for 30 calendar days (so the loss stays in the current tax year).
Arms on the deployed package at the live 1.65x base (same PKG/cache as EXP-067, base curve reused):
  base      deployed (no guard)
  wash_dec  guard on loss sales dated in December (block lasts 30 calendar days => through ~Jan 30)
  wash_all  the same guard every month (upper bound: the full return cost of never re-buying a loss-sold name within 30 days)
Mechanics in the clean room: average cost basis per (book, name); a sale below basis in a guarded month records the date; at a
rebuild a blocked name not held by the book is dropped from the signal set (weights renormalised, closed-loop sizing as usual)
and a blocked name the book still holds is kept but not topped up. Stops/drops/trims are never blocked (the guard only blocks
BUYS). Neutrality: with wash=None the patched engine reproduces the reps-only curve exactly (asserted).
Run from ml_service/: python3 research/EXP068_wash.py <8yr|26yr> <stage1|stage2> [run|analyse] [arm ...]"""
import ast, inspect, os, sys, textwrap, time
import numpy as np, pandas as pd
HZ = sys.argv[1]; STAGE = sys.argv[2]; MODE = sys.argv[3] if len(sys.argv) > 3 else "run"; ONLY = sys.argv[4:]; sys.argv = ["x", HZ]
import EXP057_final_on_v2 as E
import VERIFY2_cleanroom as V
from VERIFY2_cleanroom import CleanRoom
from main_production_backtest import FastBacktester
STARTS = E.STARTS[0::3] if STAGE == "stage1" else E.STARTS
CACHE = f"research/_v2_{HZ}/exp068"; os.makedirs(CACHE, exist_ok=True)
BASE67 = f"research/_v2_{HZ}/exp067/{STAGE}_base.parquet"
PKG = dict(E.FIN, leverage=1.65, cap=0.15, overlay_down=True, mom_equal=True, mom_w=0.80, val_w=0.15, lv_w=0.05)
ARMS = {"base": dict(PKG),
        "wash_dec": dict(PKG, wash="dec"),
        "wash_all": dict(PKG, wash="all")}
EXTRA = [
    ("        stop = float(cfg.get('stop', 0.40)); vol_stop_k = cfg.get('vol_stop'); stop_of = {}\n",
     "        stop = float(cfg.get('stop', 0.40)); vol_stop_k = cfg.get('vol_stop'); stop_of = {}\n"
     "        _wash = cfg.get('wash'); _wdays = int(cfg.get('wash_days', 30)); _wmon = range(1, 13) if _wash == 'all' else (12,)\n"
     "        _basis = [dict() for _ in range(K)]; _lossd = {}; _lastbuy = {}; _d = [None]; _wstat = dict(loss=0, blk=0, blkheld=0, sells=0, pre=0)\n"
     "        def _wsell(t, s, p, q_left, d):\n"
     "            b = _basis[t].get(s); _wstat['sells'] += 1\n"
     "            if q_left <= 0: _basis[t].pop(s, None)\n"
     "            if _wash and b is not None and p < b and d.month in _wmon:\n"
     "                _lossd[s] = d; _wstat['loss'] += 1\n"
     "                if s in _lastbuy and (d - _lastbuy[s]).days <= _wdays and any(s in books[t2] for t2 in range(K)): _wstat['pre'] += 1\n"
     "        def _wbuyb(t, s, cur, dq, p):\n"
     "            b = _basis[t].get(s, p); _basis[t][s] = (cur * b + dq * p) / (cur + dq); _lastbuy[s] = _d[0]\n"
     "        def _wblk(s, d):\n"
     "            return bool(_wash) and s in _lossd and (d - _lossd[s]).days <= _wdays\n"),
    ("        for i, d in enumerate(dates):\n", "        for i, d in enumerate(dates):\n            _d[0] = d\n"),
    # stop sale
    ("                            q = books[t].pop(s); peaks[t].pop(s, None)\n"
     "                            gross_ = q * p\n",
     "                            q = books[t].pop(s); peaks[t].pop(s, None); _wsell(t, s, p, 0, d)\n"
     "                            gross_ = q * p\n"),
    # blocked names leave the signal set before sizing (weights renormalised)
    ("                mult = lev * dr\n"
     "                tgt = {}\n",
     "                if _wash:\n"
     "                    _blk = [s for s in base if _wblk(s, d) and books[t].get(s, 0) <= 0]\n"
     "                    if _blk:\n"
     "                        _wstat['blk'] += len(_blk); base = {s: w for s, w in base.items() if s not in _blk}\n"
     "                        _tb = sum(base.values()); base = {s: w / _tb for s, w in base.items()} if _tb > 0 else {}\n"
     "                mult = lev * dr\n"
     "                tgt = {}\n"),
    # rebuild drop
    ("                        q = books[t].pop(s); peaks[t].pop(s, None)\n"
     "                        cash += q * p\n",
     "                        q = books[t].pop(s); peaks[t].pop(s, None); _wsell(t, s, p, 0, d)\n"
     "                        cash += q * p\n"),
    # rebuild trade: no top-up of a blocked held name; basis bookkeeping
    ("                    cur = books[t].get(s, 0)\n"
     "                    dq = q - cur\n",
     "                    cur = books[t].get(s, 0)\n"
     "                    if _wash and cur > 0 and q > cur and _wblk(s, d):\n"
     "                        _wstat['blkheld'] += 1; q = cur\n"
     "                    dq = q - cur\n"),
    ("                    cash -= dq * p\n"
     "                    cash -= abs(dq * p) * cost_r\n"
     "                    if q > 0:\n",
     "                    cash -= dq * p\n"
     "                    cash -= abs(dq * p) * cost_r\n"
     "                    if dq > 0: _wbuyb(t, s, cur, dq, p)\n"
     "                    elif dq < 0: _wsell(t, s, p, q, d)\n"
     "                    if q > 0:\n"),
    # exit_all sale (not in PKG, kept consistent)
    ("                                    p2 = prc.get(s2, lastpx.get(s2, 0.0)); q2 = books[t2].pop(s2); peaks[t2].pop(s2, None)\n",
     "                                    p2 = prc.get(s2, lastpx.get(s2, 0.0)); q2 = books[t2].pop(s2); peaks[t2].pop(s2, None); _wsell(t2, s2, p2, 0, d)\n"),
    # overlay trims
    ("                                    cash -= dq2 * p2; cash -= abs(dq2 * p2) * cost_r\n",
     "                                    cash -= dq2 * p2; cash -= abs(dq2 * p2) * cost_r\n"
     "                                    (_wbuyb(t2, s2, q_old, dq2, p2) if dq2 > 0 else _wsell(t2, s2, p2, q_new, d))\n"),
    ("                    dd=float(((v - v.cummax()) / v.cummax()).min()), curve=v)\n",
     "                    dd=float(((v - v.cummax()) / v.cummax()).min()), curve=v, wstat=_wstat)\n"),
]


def _compile(extra):
    tree = ast.parse(open("research/EXP059_frontier.py").read())
    eng = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_engine")
    node = next(n for n in ast.walk(eng) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "reps")
    src = inspect.getsource(CleanRoom.run)
    for a, b in ast.literal_eval(node.value) + extra:
        assert src.count(a) == 1, a[:90]
        src = src.replace(a, b)
    V.END = E.END; ns = dict(V.__dict__); assert ns["END"] == E.END
    exec(compile(textwrap.dedent(src), "<exp068>", "exec"), ns); return ns["run"]


def run():
    run_reps, run_full = _compile([]), _compile(EXTRA)
    cr = CleanRoom(FastBacktester(universe_path=E.PATH)); t0 = time.time()
    s0 = STARTS[0]; a = run_reps(cr, s0, PKG)["curve"]; b = run_full(cr, s0, PKG)["curve"]
    assert a.index.equals(b.index) and np.allclose(a.values, b.values, rtol=0, atol=1e-9), "patched engine is NOT neutral with default flags"
    print(f"  neutrality OK on {s0} ({time.time() - t0:.0f}s): identical curve with default flags", flush=True)
    if os.path.exists(BASE67):
        B = pd.read_parquet(BASE67); assert np.allclose(B[s0].dropna().values, a.values, rtol=0, atol=1e-6), "EXP-067 base cache != today's reps curve"
        print("  EXP-067 base cache reproduced on the first start — reused as 'base'", flush=True)
    CleanRoom.run = run_full
    for nm, cfg in ARMS.items():
        if ONLY and nm not in ONLY: continue
        if nm == "base" and os.path.exists(BASE67): continue
        f = f"{CACHE}/{STAGE}_{nm}.parquet"
        if os.path.exists(f): continue
        curves, stats = {}, {}
        for s_ in STARTS:
            t1 = time.time(); r = cr.run(s_, cfg); curves[s_] = r["curve"]; stats[s_] = r["wstat"]
            print(f"    {nm:<9} {s_} ({time.time() - t1:.0f}s) {r['wstat']}", flush=True)
        pd.DataFrame(curves).to_parquet(f); pd.DataFrame(stats).T.to_csv(f.replace('.parquet', '_wstat.csv'))
        print(f"  {nm:<9} done {time.time() - t0:6.0f}s", flush=True)


def analyse():
    bf = BASE67 if os.path.exists(BASE67) else f"{CACHE}/{STAGE}_base.parquet"
    B = pd.read_parquet(bf); cols = [c for c in B.columns if c in STARTS]; b = np.array([E.st(B[c]) for c in cols])
    vb = np.mean([B[c].dropna().pct_change().std() * np.sqrt(252) for c in cols])
    print(f"\n{HZ} {STAGE} ({len(cols)} starts) — BASE package @1.65 (no guard): {b[:, 0].mean():+.2%} / {b[:, 1].mean():.3f} / {b[:, 2].mean():.1%} vol {vb:.1%}")
    rng = np.random.default_rng(1)
    for nm in ARMS:
        if nm == "base": continue
        f = f"{CACHE}/{STAGE}_{nm}.parquet"
        if not os.path.exists(f): continue
        A = pd.read_parquet(f); a = np.array([E.st(A[c]) for c in cols]); d = a - b
        va = np.mean([A[c].dropna().pct_change().std() * np.sqrt(252) for c in cols])
        yl = [E.yearly(B[c]) for c in cols]; ya = [E.yearly(A[c]) for c in cols]; ys = sorted(set().union(*[set(x) for x in yl]))
        dy = {y: np.mean([xa[y] - xb[y] for xa, xb in zip(ya, yl) if y in xa and y in xb]) for y in ys}; wins = sum(1 for y in ys if dy[y] > 0)
        shd = []
        for _ in range(600):
            c = cols[rng.integers(0, len(cols))]; rb = B[c].dropna().pct_change().dropna(); ra = A[c].dropna().pct_change().dropna(); j = rb.index.intersection(ra.index); x, y = rb[j].values, ra[j].values
            idx = rng.integers(0, len(x) - 60, size=len(x) // 60 + 1); sel = np.concatenate([np.arange(i, i + 60) for i in idx])[:len(x)]
            shd.append(y[sel].mean() / y[sel].std() * np.sqrt(252) - x[sel].mean() / x[sel].std() * np.sqrt(252))
        shd = np.array(shd); n = len(cols)
        st = pd.read_csv(f.replace('.parquet', '_wstat.csv'), index_col=0)
        print(f"  {nm:<9} {a[:, 0].mean():+.2%} / {a[:, 1].mean():.3f} / {a[:, 2].mean():.1%} vol {va:.1%} | dCAGR {d[:, 0].mean() * 100:+.2f}pp ({int((d[:, 0] > 0).sum())}/{n}) dSharpe {d[:, 1].mean():+.3f} ({int((d[:, 1] > 0).sum())}/{n}) dMaxDD {d[:, 2].mean() * 100:+.2f}pp ({int((d[:, 2] > 0).sum())}/{n}) | years {wins}/{len(ys)} | P(dSharpe>0) {np.mean(shd > 0):.0%}")
        print(f"  {'':<9} per start (mean): guarded loss sales {st['loss'].mean():.0f}, blocked buys {st['blk'].mean():.0f}, blocked top-ups {st['blkheld'].mean():.0f}, all sells {st['sells'].mean():.0f}; guarded losses with a replacement lot bought in the prior 30d and still held (NOT protected) {st['pre'].mean() if 'pre' in st else float('nan'):.0f}")
        print(f"  {'':<9} years: " + " ".join(f"{y}:{v * 100:+.1f}" for y, v in dy.items()))


if __name__ == "__main__":
    if MODE == "run": run()
    analyse()
