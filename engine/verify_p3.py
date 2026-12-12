"""Independent verification of the P3 escalation-span predicate (ICSC 2027 paper #62).

Re-derives both readings with a full pair enumeration written separately
from engine/run_p3.py, compares alert sets anchor by anchor, checks the subset
relation, and computes the count-matched comparison for both readings with the
same threshold and tie rule that run_p3.py uses for the history-only reading.

Inputs : $ISEQL_DATA (train_enriched.parquet), $ISEQL_OUT/ref.parquet (engine/ref_pandas.py)
         and $ISEQL_OUT/p3_alert_history.npy, p3_alert_anchor.npy (corrected engine/run_p3.py).
         Optional: $ISEQL_OUT_ORIG with the same two files written by the run_p3.py released
         before the correction, to document the one-anchor discrepancy.
Outputs: printed report; $ISEQL_OUT/p3_verify_*.npy / .csv
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd

DATA = os.environ.get('ISEQL_DATA', 'data/train_enriched.parquet')
OUT = os.environ.get('ISEQL_OUT', 'engine/out')
W, P, RATIO = 3600, 0.8, 10.0
ref = pd.read_parquet(os.path.join(OUT, 'ref.parquet'))
g = ref.card1.to_numpy(); t = ref.dt.to_numpy().astype(np.int64)
amt = ref.amt.to_numpy().astype(float); day = ref.day.to_numpy().astype(np.int64)
y = ref.isFraud.to_numpy().astype(int); test = day >= 150
esc = pd.read_parquet(DATA, columns=['escalation_ratio_1h']).escalation_ratio_1h.to_numpy()
fail = []
def check(cond, msg):
    print(('  PASS  ' if cond else '  FAIL  ') + msg)
    if not cond: fail.append(msg)

# group index: rows of each card1, in time order (stable on original row order)
order = np.lexsort((np.arange(len(t)), t, g))
gs = g[order]; cut = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
grp = {gs[a]: order[a:b] for a, b in zip(cut[:-1], cut[1:])}

def qualifies(ti, tk, lo, hi):
    """span [ti,tk] ends in [lo,hi] and >= 80% of its chronons lie in [lo,hi]."""
    if not (lo <= tk <= hi): return False
    L = tk - ti + 1
    inside = min(tk, hi) - max(ti, lo) + 1
    return inside >= P * L

CUT = 2 * W + 900   # 8100 s: loose, safe bound (a qualifying span starts no earlier than t-4501)

def eval_anchor(i, reading, strict_pairs=True, wlen=W):
    """Full pair enumeration (numpy outer comparison) over events in [t-8100, t).
    reading 'H': both events strictly before the anchor, window [t-wlen, t-1].
    reading 'A': as H, plus spans closed by the anchor itself, window [t-wlen, t].
    Events sharing the anchor's timestamp are excluded (strictly earlier history)."""
    rows = grp[g[i]]; ta = t[i]
    hist = rows[(t[rows] < ta) & (t[rows] >= ta - CUT)]
    ev_t = t[hist]; ev_a = amt[hist]; hi = ta - 1
    if reading == 'A':
        ev_t = np.r_[ev_t, ta]; ev_a = np.r_[ev_a, amt[i]]; hi = ta
    lo = ta - wlen
    m = len(ev_t)
    if m < 2: return 0, None
    J, K = np.triu_indices(m, 1)          # j listed before k (time order, stable)
    ti, tk = ev_t[J], ev_t[K]
    ok = ev_a[K] > RATIO * ev_a[J]
    if strict_pairs: ok &= ti < tk
    L = tk - ti + 1
    inside = np.minimum(tk, hi) - np.maximum(ti, lo) + 1
    ok &= (tk >= lo) & (tk <= hi) & (inside >= P * L)
    n = int(ok.sum())
    return n, None

# Anchors with no prior event in [t-8100, t) have zero spans under both readings.
test_rows = np.flatnonzero(test)
def has_recent(i):
    rows = grp[g[i]]; ts = t[rows]
    return ((ts < t[i]) & (ts >= t[i] - CUT)).any()
cand = np.array([i for i in test_rows if has_recent(i)])
print('test-month anchors %d, with a prior event in the last 8100 s: %d' % (len(test_rows), len(cand)))

res = {}
for name, kw in [('H', dict(reading='H')), ('A', dict(reading='A')),
                 ('H_loose', dict(reading='H', strict_pairs=False)),
                 ('A_loose', dict(reading='A', strict_pairs=False)),
                 ('A_3599', dict(reading='A', wlen=W - 1))]:
    n = np.zeros(len(t), np.int64)
    for i in cand: n[i] = eval_anchor(i, **kw)[0]
    res[name] = n

H = (res['H'] > 0) & test; A = (res['A'] > 0) & test
base = y[test].mean()
def stats(m): k = int(m.sum()); tp = int(y[m].sum()); return k, tp, (tp / k) / base if k else float('nan')

print('\n1. Reproduction of the recorded counts (full enumeration, strict t_i < t_k)')
for lbl, m, exp in [('history-only', H, (2444, 68)), ('anchor-closing', A, (3676, 120))]:
    k, tp, lift = stats(m)
    print('  %-15s alerts %5d  fraud+ %4d  lift %.3f' % (lbl, k, tp, lift))
    check((k, tp) == exp, '%s alerts/fraud+ = %s' % (lbl, exp))

print('\n2. Agreement with engine/run_p3.py (corrected), anchor by anchor')
eh = np.load(os.path.join(OUT, 'p3_alert_history.npy')) & test
ea = np.load(os.path.join(OUT, 'p3_alert_anchor.npy')) & test
check(np.array_equal(eh, H), 'history-only alert set identical (%d mismatches)' % int((eh != H).sum()))
check(np.array_equal(ea, A), 'anchor-closing alert set identical (%d mismatches)' % int((ea != A).sum()))
ORIG = os.environ.get('ISEQL_OUT_ORIG')
if ORIG:
    oh = np.load(os.path.join(ORIG, 'p3_alert_history.npy')) & test
    oa = np.load(os.path.join(ORIG, 'p3_alert_anchor.npy')) & test
    ids = ref.TransactionID.to_numpy()
    print('  released (uncorrected) run_p3.py: history-only %d alerts, differs on TransactionID %s; anchor-closing differs on %d'
          % (int(oh.sum()), list(ids[oh != H]), int((oa != A).sum())))
for nm, expect in [('H', 1), ('A', 0)]:     # the released code admitted tied pairs
    m = res[nm + '_loose'] > 0
    d = int(((m != (res[nm] > 0)) & test).sum())
    check(d == expect, 'reading %s: admitting tied pairs t_i = t_k changes %d alert(s) (expected %d)' % (nm, d, expect))

print('\n3. Subset relation and the differing anchors')
check(not (H & ~A).any(), 'every history-only alert is an anchor-closing alert (H \\ A = %d)' % int((H & ~A).sum()))
diff = H ^ A
check(int(diff.sum()) == 1232, 'readings differ on %d anchors' % int(diff.sum()))
check(int((A & ~H).sum()) == 1232, 'all differing anchors are anchor-closing only (%d)' % int((A & ~H).sum()))
# every A-only anchor must owe its alert to a span that the anchor closes
only = np.flatnonzero(A & ~H)
closed_by_anchor = sum(1 for i in only if eval_anchor(i, 'A')[0] > eval_anchor(i, 'H')[0])
check(closed_by_anchor == len(only), 'each anchor-closing-only alert has a span ending at the anchor (%d/%d)'
      % (closed_by_anchor, len(only)))
ko, tpo, lo_ = stats(A & ~H)
print('  anchor-closing-only anchors: %d, fraud+ %d, lift %.3f' % (ko, tpo, lo_))

print('\n4. Count-matched statistic comparison (rule of run_p3.py, applied to each reading)')
print('   threshold = (k+1)-th largest test-month statistic, k = number of span alerts;')
print('   alert if statistic >= threshold, so tied values at the threshold are all included.')
s_test = np.sort(esc[test])[::-1]
rows_out = []
for lbl, S in [('history-only', H), ('anchor-closing', A)]:
    k = int(S.sum()); thr = s_test[min(k, len(s_test) - 1)]
    B = (esc >= thr) & test
    both, so, to = int((S & B).sum()), int((S & ~B).sum()), int((B & ~S).sum())
    jac = both / max(1, int((S | B).sum()))
    nz_nospan = int(((esc > 0) & ~S & test).sum()); span_zero = int(((esc == 0) & S & test).sum())
    kb, tpb, liftb = stats(B)
    ties = int((esc[test] == thr).sum())
    print('  %-15s k %5d thr %.4f (values at thr: %d)  stat alerts %5d fraud+ %4d lift %.3f'
          % (lbl, k, thr, ties, kb, tpb, liftb))
    print('  %-15s common N=%d  span-only I=%d  stat-only J=%d  Jaccard %.3f  | stat>0,no span %d | span,stat=0 %d'
          % ('', both, so, to, jac, nz_nospan, span_zero))
    rows_out.append(dict(reading=lbl, span_alerts=k, threshold=float(thr), values_at_threshold=ties,
                         stat_alerts=kb, stat_fraud=tpb, stat_lift=round(liftb, 3), common_N=both,
                         span_only_I=so, stat_only_J=to, jaccard=round(jac, 3),
                         stat_nonzero_no_span=nz_nospan, span_with_zero_stat=span_zero))
    if lbl == 'history-only':
        check((kb, both, so, to) == (2445, 1587, 857, 858), 'history-only count-matched 2445 / 1587 / 857 / 858')
        check((nz_nospan, span_zero) == (15653, 63), 'history-only 15,653 / 63')
        thr_h = thr; B_h = B
    else:
        check(both + so == k and both + to == kb, 'anchor-closing: N+I = span alerts, N+J = statistic alerts')
kb = int(B_h.sum()); both = int((A & B_h).sum())
print('  anchor-closing at the history-only threshold %.4f: stat alerts %d, common %d, span-only %d, stat-only %d, Jaccard %.3f'
      % (thr_h, kb, both, int(A.sum()) - both, kb - both, both / (int(A.sum()) + kb - both)))
rows_out.append(dict(reading='anchor-closing, history-only threshold', span_alerts=int(A.sum()), threshold=float(thr_h),
                     values_at_threshold=int((esc[test] == thr_h).sum()), stat_alerts=kb, stat_fraud=int(y[B_h].sum()),
                     common_N=both, span_only_I=int(A.sum()) - both, stat_only_J=kb - both,
                     jaccard=round(both / (int(A.sum()) + kb - both), 3)))
pd.DataFrame(rows_out).to_csv(os.path.join(OUT, 'p3_verify_countmatched.csv'), index=False)

print('\n5. Sensitivity of the anchor-closing window boundary (not used in the paper)')
A9 = (res['A_3599'] > 0) & test
k9, tp9, l9 = stats(A9)
print('  [t-3599, t] instead of [t-3600, t]: alerts %d fraud+ %d lift %.3f; differs from [t-3600,t] on %d anchors'
      % (k9, tp9, l9, int((A9 ^ A).sum())))

np.save(os.path.join(OUT, 'p3_verify_history.npy'), H); np.save(os.path.join(OUT, 'p3_verify_anchor.npy'), A)
ids = ref.TransactionID.to_numpy()
pd.DataFrame({'TransactionID': ids[only]}).to_csv(os.path.join(OUT, 'p3_anchor_only_ids.csv'), index=False)
print('\n%d check(s) failed' % len(fail) if fail else '\nall checks passed')
sys.exit(1 if fail else 0)
