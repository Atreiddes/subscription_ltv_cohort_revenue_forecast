import pandas as pd
import numpy as np
from scipy.special import betaln
from scipy.optimize import minimize, curve_fit
import warnings
warnings.filterwarnings("ignore")

# ---
# LOAD DATA
# ---

df = pd.read_csv("transactions_dataset_before_july15.csv",
                 parse_dates=["actual_transaction_date", "install_date"])
df = df.drop_duplicates(subset="hashed_event_id", keep="first")

rev = df[df.event_name.isin(["pay", "refund"])].copy()
rev["install_day"] = rev["install_date"].dt.normalize()
rev["tx_day"] = rev["actual_transaction_date"].dt.normalize()
rev["cohort_age"] = (rev["tx_day"] - rev["install_day"]).dt.days
rev["cohort_week"] = rev["cohort_age"] // 7

all_users = df.drop_duplicates("hashed_user_id").copy()
all_users["install_day"] = all_users["install_date"].dt.normalize()
pay_events = rev[rev.event_name == "pay"]

MAX_WEEKS = 55
MAX_DAY = 840
HORIZON = 240
cutoff = pd.Timestamp("2025-07-01")

print(f"Loaded: {len(rev)} revenue events, {len(all_users)} users")


# ---
# SHARED HELPERS
# ---

def sbg_ll(params, nae, nl):
    a, b = params
    if a <= 0 or b <= 0: return 1e12
    T = len(nl); ll = 0.0; blab = betaln(a, b)
    for t in range(T):
        st = np.exp(betaln(a, b+t) - blab)
        st1 = np.exp(betaln(a, b+t+1) - blab)
        if nl[t] > 0: ll += nl[t] * np.log(max(st - st1, 1e-15))
    sT = np.exp(betaln(a, b+T) - blab)
    if len(nae) > 0 and nae[-1] > 0 and sT > 1e-15: ll += nae[-1] * np.log(sT)
    return -ll

def sbg_surv(a, b, t):
    return np.exp(betaln(a, b+t) - betaln(a, b))

def fit_sbg(ret_arr, a0=0.5, b0=5.0):
    N = 10000; na = N*ret_arr; nl = np.maximum(na[:-1]-na[1:], 0); nae = na[1:]
    r = minimize(sbg_ll, [a0,b0], args=(nae,nl), method="Nelder-Mead",
                 options={"maxiter":5000,"xatol":1e-8,"fatol":1e-8})
    if not r.success:
        r = minimize(sbg_ll, [a0,b0], args=(nae,nl), method="L-BFGS-B",
                     bounds=[(0.001,50),(0.001,200)])
    return r.x[0], r.x[1]

def get_csizes(users_df, before, minsize=30):
    cs = users_df[users_df.install_day < before].groupby("install_day")["hashed_user_id"].nunique()
    return cs[cs >= minsize]

def fit_sbg_from_pay(pay_data, csizes, tc):
    p = pay_data[(pay_data.install_day.isin(csizes.index)) & (pay_data.tx_day < tc)]
    if len(p) == 0: return (0.5, 5.0)
    pi = p.groupby(["install_day","cohort_week"])["hashed_user_id"].nunique()
    rn, rd = np.zeros(MAX_WEEKS), np.zeros(MAX_WEEKS)
    for iday, cs in csizes.items():
        mw = max(0, ((tc - iday).days)//7 - 1)
        if mw < 1: continue
        for w in range(mw+1):
            try: n = pi.loc[(iday, w)]
            except KeyError: n = 0
            rn[w] += n; rd[w] += cs
    rr = np.where(rd>0, rn/rd, 0); cv = rr[0]
    if cv > 0:
        sr = rr/cv; om = rd>0; lw = int(np.max(np.where(om)[0])) if om.any() else 0
        if lw >= 4:
            try: return fit_sbg(sr[:lw+1])
            except: pass
    return (0.5, 5.0)

def add_sbg_tail(rpud, mx_d, a, b):
    if mx_d < 7: return rpud
    ta = np.mean(rpud[max(mx_d-6,0):mx_d+1])
    ts = float(sbg_surv(a, b, max(mx_d//7, 1)))
    if ts > 1e-10 and ta > 0:
        for d in range(mx_d+1, MAX_DAY+1):
            rpud[d] = ta * float(sbg_surv(a, b, d//7)) / ts
    return rpud


# ---
# METHOD 1: BASELINE - average daily RPUD (no weighting, no sBG)
# ---

def method_baseline(tc):
    csizes = get_csizes(all_users, tc)
    r = rev[(rev.install_day.isin(csizes.index)) & (rev.tx_day < tc) & (rev.install_day < tc)]
    rbcd = r.groupby(["install_day","cohort_age"]).agg(total_rev=("price","sum")).reset_index()
    rbcd = rbcd.merge(csizes.rename("csize").reset_index(), on="install_day")
    rbcd["max_d"] = ((tc - rbcd["install_day"]).dt.days) - 1
    rbcd = rbcd[(rbcd.cohort_age <= rbcd.max_d) & (rbcd.cohort_age >= 0)]

    # Simple unweighted RPUD
    rev_by_age = rbcd.groupby("cohort_age")["total_rev"].sum()
    day_rev = np.zeros(MAX_DAY+1)
    for d, v in rev_by_age.items():
        d = int(d)
        if 0 <= d <= MAX_DAY: day_rev[d] = v

    day_obs = np.zeros(MAX_DAY+1)
    for iday, cs in csizes.items():
        md = min(int((tc - iday).days - 1), MAX_DAY)
        if md >= 0: day_obs[:md+1] += cs

    rpud = np.where(day_obs > 0, day_rev / day_obs, 0.0)
    mx_d = int(np.max(np.where(day_obs > 0)[0])) if np.any(day_obs > 0) else 0

    # No sBG tail, use last observed value flat
    if mx_d > 6:
        tail_val = np.mean(rpud[max(mx_d-6,0):mx_d+1])
        rpud[mx_d+1:] = tail_val

    return rpud


# ---
# METHOD 2: sBG + daily RPUD (recency halflife=90)
# ---

def method_sbg_daily(tc, halflife=90):
    decay = np.log(2) / halflife
    csizes = get_csizes(all_users, tc)
    r = rev[(rev.install_day.isin(csizes.index)) & (rev.tx_day < tc) & (rev.install_day < tc)]
    rbcd = r.groupby(["install_day","cohort_age"]).agg(total_rev=("price","sum")).reset_index()
    rbcd = rbcd.merge(csizes.rename("csize").reset_index(), on="install_day")
    rbcd["max_d"] = ((tc - rbcd["install_day"]).dt.days) - 1
    rbcd = rbcd[(rbcd.cohort_age <= rbcd.max_d) & (rbcd.cohort_age >= 0)]

    if len(rbcd) == 0: return np.zeros(MAX_DAY+1)

    rbcd["w"] = np.exp(-decay * (tc - rbcd["install_day"]).dt.days)
    rbcd["w_rev"] = rbcd["total_rev"] * rbcd["w"]
    w_rev = rbcd.groupby("cohort_age")["w_rev"].sum()

    day_rev = np.zeros(MAX_DAY+1)
    for d, v in w_rev.items():
        d = int(d);
        if 0 <= d <= MAX_DAY: day_rev[d] = v

    day_obs = np.zeros(MAX_DAY+1)
    for iday, cs in csizes.items():
        md = min(int((tc - iday).days - 1), MAX_DAY)
        if md < 0: continue
        w = np.exp(-decay * (tc - iday).days)
        day_obs[:md+1] += cs * w

    rpud = np.where(day_obs > 0, day_rev / day_obs, 0.0)
    mx_d = int(np.max(np.where(day_obs > 0)[0])) if np.any(day_obs > 0) else 0

    a, b = fit_sbg_from_pay(pay_events[pay_events.install_day < tc], csizes, tc)
    return add_sbg_tail(rpud, mx_d, a, b)


# ---
# METHOD 3: sBG + weekly RPUD (recency halflife=90)
# ---

def method_sbg_weekly(tc, halflife=90):
    decay = np.log(2) / halflife
    csizes = get_csizes(all_users, tc)
    r = rev[(rev.install_day.isin(csizes.index)) & (rev.tx_day < tc) & (rev.install_day < tc)].copy()
    r["cohort_week"] = r["cohort_age"] // 7

    rbcw = r.groupby(["install_day","cohort_week"]).agg(total_rev=("price","sum")).reset_index()
    rbcw = rbcw.merge(csizes.rename("csize").reset_index(), on="install_day")
    rbcw["max_w"] = ((tc - rbcw["install_day"]).dt.days) // 7 - 1
    rbcw = rbcw[(rbcw.cohort_week <= rbcw.max_w) & (rbcw.cohort_week >= 0)]

    if len(rbcw) == 0: return np.zeros(MAX_DAY+1)

    rbcw["w"] = np.exp(-decay * (tc - rbcw["install_day"]).dt.days)
    rbcw["w_rev"] = rbcw["total_rev"] * rbcw["w"]
    w_rev_wk = rbcw.groupby("cohort_week")["w_rev"].sum()

    MAX_W = MAX_DAY // 7 + 1
    wk_rev = np.zeros(MAX_W)
    for wk, v in w_rev_wk.items():
        wk = int(wk)
        if 0 <= wk < MAX_W: wk_rev[wk] = v

    wk_obs = np.zeros(MAX_W)
    for iday, cs in csizes.items():
        mw = min((tc - iday).days // 7 - 1, MAX_W - 1)
        if mw < 0: continue
        w = np.exp(-decay * (tc - iday).days)
        wk_obs[:mw+1] += cs * w

    rpuw = np.where(wk_obs > 0, wk_rev / wk_obs, 0.0)  # rev per user per WEEK
    mx_w = int(np.max(np.where(wk_obs > 0)[0])) if np.any(wk_obs > 0) else 0

    # sBG tail for weeks
    a, b = fit_sbg_from_pay(pay_events[pay_events.install_day < tc], csizes, tc)
    if mx_w > 1:
        ta = np.mean(rpuw[max(mx_w-2,0):mx_w+1])
        ts = float(sbg_surv(a, b, max(mx_w, 1)))
        if ts > 1e-10 and ta > 0:
            for w in range(mx_w+1, MAX_W):
                rpuw[w] = ta * float(sbg_surv(a, b, w)) / ts

    # Convert weekly RPUD to daily RPUD array (spread evenly within each week)
    rpud = np.zeros(MAX_DAY+1)
    for w in range(MAX_W):
        daily_val = rpuw[w] / 7.0
        d_start = w * 7
        d_end = min(d_start + 7, MAX_DAY + 1)
        rpud[d_start:d_end] = daily_val

    return rpud


# ---
# METHOD 4: POWER-LAW FIT on cumulative revenue curve
# ---

def method_power_law(tc, halflife=90):
    # Get the daily RPUD from method 2 as base
    rpud_base = method_sbg_daily(tc, halflife)
    mx_d = min(int(np.max(np.where(rpud_base > 0)[0])) if np.any(rpud_base > 0) else 0,
               HORIZON + 50)
    if mx_d < 14: return rpud_base

    # Build cumulative curve from empirical part only
    cum = np.cumsum(rpud_base[:mx_d+1])
    t = np.arange(1, mx_d+2).astype(float)

    # Fit: cum(t) = a * t^b (power law)
    def plaw(t, a, b):
        return a * np.power(t, b)

    try:
        # Use only well-observed days (skip first 2 days, use every 7th for speed)
        idx = np.arange(2, len(t), 1)
        popt, _ = curve_fit(plaw, t[idx], cum[idx], p0=[5, 0.5], maxfev=10000,
                            bounds=([0, 0.01], [100, 1.0]))

        # Generate full cumulative curve
        t_full = np.arange(1, MAX_DAY+2).astype(float)
        cum_full = plaw(t_full, *popt)
        # Convert back to daily RPUD
        rpud = np.zeros(MAX_DAY+1)
        rpud[0] = cum_full[0]
        rpud[1:] = np.diff(cum_full)
        rpud = np.maximum(rpud, 0)  # no negative RPUD
        return rpud
    except Exception:
        return rpud_base


# ---
# METHOD 5: sBG + daily RPUD (recency halflife=60, more aggressive)
# ---

def method_sbg_daily_60(tc):
    return method_sbg_daily(tc, halflife=60)


# ---
# METHOD 6: NO RECENCY (uniform weighting)
# ---

def method_no_recency(tc):
    return method_sbg_daily(tc, halflife=99999)


# ---
# CROSS-VALIDATION
# ---

print("\n" + "=" * 70)
print("COHORT-LEVEL CV")
print("=" * 70)

cv_folds = [
    ("2025-03-01", "2025-03-15", "Mar'25"),
    ("2025-04-01", "2025-04-15", "Apr'25"),
    ("2025-05-01", "2025-05-15", "May'25"),
    ("2025-06-01", "2025-06-15", "Jun'25"),
]

methods = {
    "1_baseline":        method_baseline,
    "2_sbg_daily_90":    lambda tc: method_sbg_daily(tc, 90),
    "3_sbg_weekly_90":   lambda tc: method_sbg_weekly(tc, 90),
    "4_power_law":       method_power_law,
    "5_sbg_daily_60":    method_sbg_daily_60,
    "6_no_recency":      method_no_recency,
}

results = {m: [] for m in methods}

for coh_start_str, coh_end_str, fold_name in cv_folds:
    coh_start = pd.Timestamp(coh_start_str)
    coh_end = pd.Timestamp(coh_end_str)

    # Validation cohorts and their actual revenue
    val_users = all_users[
        (all_users.install_day >= coh_start) & (all_users.install_day <= coh_end)
    ]
    val_csizes = val_users.groupby("install_day")["hashed_user_id"].nunique()

    cohorts = []
    for d in sorted(val_csizes.index):
        sz = int(val_csizes[d])
        obs_days = min((cutoff - d).days, HORIZON)
        if obs_days < 7: continue
        act = float(rev[(rev.install_day == d) & (rev.tx_day < cutoff)]["price"].sum())
        if act > 0:
            cohorts.append({"day": d, "size": sz, "actual": act, "obs_days": obs_days})

    if not cohorts:
        print(f"\n--- {fold_name}: no valid cohorts ---")
        continue

    print(f"\n--- {fold_name} ({len(cohorts)} cohorts, obs_days={cohorts[0]['obs_days']}-{cohorts[-1]['obs_days']}) ---")

    for m_name, m_fn in methods.items():
        rpud = m_fn(coh_start)

        errs = []
        for c in cohorts:
            pred = c["size"] * float(rpud[:c["obs_days"]].sum())
            err = (pred - c["actual"]) / c["actual"] * 100
            errs.append({"pred": pred, "actual": c["actual"], "err": err})

        preds = np.array([e["pred"] for e in errs])
        acts = np.array([e["actual"] for e in errs])
        err_pcts = np.array([e["err"] for e in errs])

        mape = float(np.mean(np.abs(err_pcts)))
        bias = float(np.mean(err_pcts))
        total_err = (preds.sum() - acts.sum()) / acts.sum() * 100

        results[m_name].append({
            "fold": fold_name, "mape": mape, "bias": bias, "total_err": total_err,
        })

    # Print fold
    print(f"  {'Method':<22s} | {'MAPE':>7s} | {'Bias':>8s} | {'TotErr':>8s}")
    print("  " + "-" * 52)
    for m in methods:
        r = results[m][-1]
        print(f"  {m:<22s} | {r['mape']:>6.1f}% | {r['bias']:>+7.1f}% | {r['total_err']:>+7.1f}%")


# ---
# SUMMARY
# ---

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  {'Method':<22s} | {'MAPE':>8s} | {'Bias':>8s} | {'TotErr':>8s} | {'|Bias|':>7s}")
print("  " + "-" * 62)

summary = []
for m in methods:
    rs = results[m]
    avg_mape = np.mean([r["mape"] for r in rs])
    avg_bias = np.mean([r["bias"] for r in rs])
    avg_terr = np.mean([r["total_err"] for r in rs])
    abs_bias = abs(avg_bias)
    print(f"  {m:<22s} | {avg_mape:>7.1f}% | {avg_bias:>+7.1f}% | {avg_terr:>+7.1f}% | {abs_bias:>6.1f}%")
    summary.append({"method": m, "mape": avg_mape, "bias": avg_bias, "terr": avg_terr})

best_mape = min(summary, key=lambda x: x["mape"])
best_bias = min(summary, key=lambda x: abs(x["bias"]))
print(f"\n  BEST MAPE: {best_mape['method']} ({best_mape['mape']:.1f}%)")
print(f"  BEST |Bias|: {best_bias['method']} ({best_bias['bias']:+.1f}%)")


# ---
# FINAL FORECASTS
# ---

print("\n" + "=" * 70)
print("FINAL FORECASTS (July 1-15, cumulative 240-day)")
print("=" * 70)

july_users = all_users[
    (all_users.install_day >= "2025-07-01") & (all_users.install_day <= "2025-07-15")
]
july_csizes = july_users.groupby("install_day")["hashed_user_id"].nunique()
total_users = int(july_csizes.sum())

print(f"\n  {'Method':<22s} | {'CumRPUD':>8s} | {'Total Rev':>10s}")
print("  " + "-" * 47)

for m_name, m_fn in methods.items():
    rpud = m_fn(cutoff)
    cum = float(rpud[:HORIZON].sum())
    total = total_users * cum
    print(f"  {m_name:<22s} | {cum:>8.2f} | ${total:>10,.0f}")

# Test validation (partial, July 1-15)
print(f"\n--- Test validation (July 1-15 partial) ---")
actual_july = rev[(rev.install_day >= "2025-07-01") & (rev.install_day <= "2025-07-15")]

print(f"  {'Method':<22s} | {'MAPE':>7s} | {'Bias':>8s} | {'TotErr':>8s}")
print("  " + "-" * 52)

for m_name, m_fn in methods.items():
    rpud = m_fn(cutoff)
    errs = []
    for d in sorted(july_csizes.index):
        sz = int(july_csizes[d])
        obs = (pd.Timestamp("2025-07-15") - d).days
        if obs < 0: continue
        pred = sz * float(rpud[:obs+1].sum())
        act = float(actual_july[
            (actual_july.install_day == d) & (actual_july.tx_day <= pd.Timestamp("2025-07-15"))
        ]["price"].sum())
        if act > 0:
            errs.append((pred - act) / act * 100)

    if errs:
        mape = np.mean(np.abs(errs))
        bias = np.mean(errs)
        print(f"  {m_name:<22s} | {mape:>6.1f}% | {bias:>+7.1f}% | {'':>8s}")

print("\nDone.")
