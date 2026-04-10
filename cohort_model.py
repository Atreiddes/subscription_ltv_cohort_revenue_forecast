import pandas as pd
import numpy as np
from scipy.special import betaln
from scipy.optimize import minimize
import json
import warnings
warnings.filterwarnings("ignore")

# ---
# CONSTANTS
# ---

MAX_WEEKS = 55
MAX_FORECAST_DAY = 840
FORECAST_HORIZON = 240
RECENCY_HALFLIFE = 30

# ---
# sBG MODEL FUNCTIONS
# ---

def sbg_log_likelihood(params, n_active_end, n_lost):
    a, b = params
    if a <= 0 or b <= 0:
        return 1e12
    T = len(n_lost)
    ll = 0.0
    betaln_ab = betaln(a, b)
    for t in range(T):
        s_t = np.exp(betaln(a, b + t) - betaln_ab)
        s_t1 = np.exp(betaln(a, b + t + 1) - betaln_ab)
        p_churn = s_t - s_t1
        if n_lost[t] > 0:
            ll += n_lost[t] * np.log(max(p_churn, 1e-15))
    s_T = np.exp(betaln(a, b + T) - betaln_ab)
    if len(n_active_end) > 0 and n_active_end[-1] > 0 and s_T > 1e-15:
        ll += n_active_end[-1] * np.log(s_T)
    return -ll


def sbg_survival(a, b, t):
    return np.exp(betaln(a, b + t) - betaln(a, b))


def fit_sbg(retention_rate_arr, a0=0.5, b0=5.0):
    N = 10000
    n_active = N * retention_rate_arr
    n_lost = np.maximum(n_active[:-1] - n_active[1:], 0)
    n_active_end = n_active[1:]
    result = minimize(
        sbg_log_likelihood, x0=[a0, b0], args=(n_active_end, n_lost),
        method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-8},
    )
    if not result.success:
        result = minimize(
            sbg_log_likelihood, x0=[a0, b0], args=(n_active_end, n_lost),
            method="L-BFGS-B", bounds=[(0.001, 50), (0.001, 200)],
        )
    return result.x[0], result.x[1]


# ---
# HELPER: BUILD RPUD CURVE (recency-weighted, unconditional)
# ---

def fit_power_law_tail(rpud, mx_d, min_week=10):
    weekly_rpud = []
    weekly_t = []
    for w in range(min_week, mx_d // 7 + 1):
        d_start = w * 7
        d_end = min((w + 1) * 7, mx_d + 1)
        chunk = rpud[d_start:d_end]
        if len(chunk) > 0 and np.mean(chunk) > 1e-8:
            weekly_rpud.append(np.mean(chunk))
            weekly_t.append(w)
    if len(weekly_t) < 5:
        return None, None
    log_t = np.log(np.array(weekly_t))
    log_r = np.log(np.array(weekly_rpud))
    coeffs = np.polyfit(log_t, log_r, 1)
    gamma = -coeffs[0]
    C = np.exp(coeffs[1])
    return C, gamma


def build_rpud(rbcd_data, csizes, train_cutoff, halflife=RECENCY_HALFLIFE,
               sbg_params=None, bdw_params=None):
    decay = np.log(2) / halflife

    rbcd_ = rbcd_data.merge(csizes.rename("csize").reset_index(), on="install_day")
    rbcd_["max_d"] = ((train_cutoff - rbcd_["install_day"]).dt.days) - 1
    rbcd_ = rbcd_[(rbcd_.cohort_age <= rbcd_.max_d) & (rbcd_.cohort_age >= 0)]

    if len(rbcd_) == 0:
        return np.zeros(MAX_FORECAST_DAY + 1), 0

    rbcd_["days_ago"] = (train_cutoff - rbcd_["install_day"]).dt.days
    rbcd_["w"] = np.exp(-decay * rbcd_["days_ago"])
    rbcd_["w_rev"] = rbcd_["total_rev"] * rbcd_["w"]

    w_rev_by_age = rbcd_.groupby("cohort_age")["w_rev"].sum()
    day_rev_w = np.zeros(MAX_FORECAST_DAY + 1)
    for d_age, v in w_rev_by_age.items():
        d_age = int(d_age)
        if 0 <= d_age <= MAX_FORECAST_DAY:
            day_rev_w[d_age] = v

    day_obs_w = np.zeros(MAX_FORECAST_DAY + 1)
    for iday, cs in csizes.items():
        md = min(int((train_cutoff - iday).days - 1), MAX_FORECAST_DAY)
        if md < 0:
            continue
        w = np.exp(-decay * (train_cutoff - iday).days)
        day_obs_w[:md + 1] += cs * w

    rpud = np.where(day_obs_w > 0, day_rev_w / day_obs_w, 0.0)
    mx_d = int(np.max(np.where(day_obs_w > 0)[0])) if np.any(day_obs_w > 0) else 0

    # Tail extrapolation: power-law (better fit for long tails than sBG)
    # Falls back to sBG if power-law fit fails
    tail_done = False
    if mx_d > 70:
        C, gamma = fit_power_law_tail(rpud, mx_d)
        if C is not None and gamma > 0:
            for d in range(mx_d + 1, MAX_FORECAST_DAY + 1):
                w = d // 7
                if w > 0:
                    rpud[d] = C * (w ** (-gamma))
            tail_done = True

    if not tail_done and bdw_params is not None and mx_d > 6:
        a, b, c = bdw_params
        tail_avg = np.mean(rpud[max(mx_d - 6, 0):mx_d + 1])
        tail_wk = mx_d // 7
        tail_surv = float(bdw_survival(a, b, c, max(tail_wk, 1)))
        if tail_surv > 1e-10 and tail_avg > 0:
            for d in range(mx_d + 1, MAX_FORECAST_DAY + 1):
                rpud[d] = tail_avg * float(bdw_survival(a, b, c, d // 7)) / tail_surv
            tail_done = True

    if not tail_done and sbg_params is not None and mx_d > 6:
        a, b = sbg_params
        tail_avg = np.mean(rpud[max(mx_d - 6, 0):mx_d + 1])
        tail_wk = mx_d // 7
        tail_surv = float(sbg_survival(a, b, max(tail_wk, 1)))
        if tail_surv > 1e-10 and tail_avg > 0:
            for d in range(mx_d + 1, MAX_FORECAST_DAY + 1):
                rpud[d] = tail_avg * float(sbg_survival(a, b, d // 7)) / tail_surv

    return rpud, mx_d


def fit_sbg_from_data(pay_data, csizes, train_cutoff, fallback_params=(0.5, 5.0)):
    p = pay_data[(pay_data.install_day.isin(csizes.index)) & (pay_data.tx_day < train_cutoff)]
    if len(p) == 0:
        return fallback_params
    pi = p.groupby(["install_day", "cohort_week"])["hashed_user_id"].nunique()
    rn = np.zeros(MAX_WEEKS)
    rd = np.zeros(MAX_WEEKS)
    for iday, cs in csizes.items():
        mw = max(0, ((train_cutoff - iday).days) // 7 - 1)
        if mw < 1:
            continue
        for w in range(mw + 1):
            try:
                np_ = pi.loc[(iday, w)]
            except KeyError:
                np_ = 0
            rn[w] += np_
            rd[w] += cs
    rr = np.where(rd > 0, rn / rd, 0)
    cv_rate = rr[0]
    if cv_rate > 0:
        sr = rr / cv_rate
        om = rd > 0
        lw = int(np.max(np.where(om)[0])) if om.any() else 0
        if lw >= 4:
            try:
                return fit_sbg(sr[:lw + 1])
            except Exception:
                pass
    return fallback_params


# ---
# LOAD & CLEAN DATA
# ---

print("=" * 60)
print("Loading data...")

df = pd.read_csv(
    "transactions_dataset_before_july15.csv",
    parse_dates=["actual_transaction_date", "install_date"],
)
before = len(df)
df = df.drop_duplicates(subset="hashed_event_id", keep="first")
print(f"Removed {before - len(df)} duplicate events")

rev = df[df.event_name.isin(["pay", "refund"])].copy()
rev["install_day"] = rev["install_date"].dt.normalize()
rev["tx_day"] = rev["actual_transaction_date"].dt.normalize()
rev["cohort_age"] = (rev["tx_day"] - rev["install_day"]).dt.days
rev["cohort_week"] = rev["cohort_age"] // 7

all_users = df.drop_duplicates("hashed_user_id").copy()
all_users["install_day"] = all_users["install_date"].dt.normalize()

pay_events = rev[rev.event_name == "pay"]
print(f"Revenue events: {len(rev)}, Users: {len(all_users)}, "
      f"Countries: {all_users.hashed_country.nunique()}")


# ---
# GLOBAL sBG FIT + RPUD CURVE
# ---

cutoff = pd.Timestamp("2025-07-01")

cohort_sizes = (
    all_users[all_users.install_day < cutoff]
    .groupby("install_day")["hashed_user_id"].nunique()
)
cohort_sizes = cohort_sizes[cohort_sizes >= 30]

rev_train = rev[(rev.install_day < cutoff) & (rev.tx_day < cutoff)]
pay_train = pay_events[(pay_events.install_day < cutoff) & (pay_events.tx_day < cutoff)]

# Weekly retention for sBG
pay_counts_idx = pay_train.groupby(["install_day", "cohort_week"])["hashed_user_id"].nunique()

ret_num = np.zeros(MAX_WEEKS)
ret_den = np.zeros(MAX_WEEKS)
for iday, csize in cohort_sizes.items():
    max_w = max(0, ((cutoff - iday).days) // 7 - 1)
    if max_w < 1:
        continue
    for w in range(max_w + 1):
        try:
            n_pay = pay_counts_idx.loc[(iday, w)]
        except KeyError:
            n_pay = 0
        ret_num[w] += n_pay
        ret_den[w] += csize

retention_rate = np.where(ret_den > 0, ret_num / ret_den, 0)
conversion_rate = retention_rate[0]
print(f"Conversion rate: {conversion_rate:.4f}")

sbg_ret = retention_rate / max(conversion_rate, 0.001)
obs_mask = ret_den > 0
last_obs_w = int(np.max(np.where(obs_mask)[0])) if obs_mask.any() else 0

alpha_g, beta_g = fit_sbg(sbg_ret[:last_obs_w + 1])
print(f"Global sBG: alpha={alpha_g:.4f}, beta={beta_g:.4f}")

# Fit sBG on recent cohorts only (last 90 days)
recent_start = cutoff - pd.Timedelta(days=90)
recent_csizes = cohort_sizes[cohort_sizes.index >= recent_start]
if len(recent_csizes) >= 20:
    r_ret_num = np.zeros(MAX_WEEKS)
    r_ret_den = np.zeros(MAX_WEEKS)
    for iday, csize in recent_csizes.items():
        max_w = max(0, ((cutoff - iday).days) // 7 - 1)
        if max_w < 1:
            continue
        for w in range(max_w + 1):
            try:
                n_pay = pay_counts_idx.loc[(iday, w)]
            except KeyError:
                n_pay = 0
            r_ret_num[w] += n_pay
            r_ret_den[w] += csize
    r_ret_rate = np.where(r_ret_den > 0, r_ret_num / r_ret_den, 0)
    r_conv = r_ret_rate[0]
    if r_conv > 0.01:
        r_sbg_ret = r_ret_rate / r_conv
        r_obs = r_ret_den > 0
        r_last_w = int(np.max(np.where(r_obs)[0])) if r_obs.any() else 0
        if r_last_w >= 4:
            try:
                alpha_recent, beta_recent = fit_sbg(r_sbg_ret[:r_last_w + 1])
                print(f"Recent sBG (90d): alpha={alpha_recent:.4f}, beta={beta_recent:.4f}, "
                      f"conv={r_conv:.4f}")
                # Use recent params for RPUD building (more representative of July)
                alpha_g, beta_g = alpha_recent, beta_recent
            except Exception:
                pass

# Beta-discrete-Weibull (BdW)
def bdw_survival(a, b, c, t):
    t_arr = np.asarray(t, dtype=float)
    return np.exp(betaln(a, b + t_arr**c) - betaln(a, b))

def bdw_log_likelihood(params, n_active_end, n_lost):
    a, b, c = params
    if a <= 0 or b <= 0 or c <= 0.1 or c > 3:
        return 1e12
    T = len(n_lost)
    ll = 0.0
    betaln_ab = betaln(a, b)
    for t in range(T):
        s_t = np.exp(betaln(a, b + t**c) - betaln_ab)
        s_t1 = np.exp(betaln(a, b + (t + 1)**c) - betaln_ab)
        p_churn = s_t - s_t1
        if n_lost[t] > 0 and p_churn > 1e-15:
            ll += n_lost[t] * np.log(p_churn)
        elif n_lost[t] > 0:
            return 1e12
    s_T = np.exp(betaln(a, b + T**c) - betaln_ab)
    if len(n_active_end) > 0 and n_active_end[-1] > 0 and s_T > 1e-15:
        ll += n_active_end[-1] * np.log(s_T)
    return -ll

def fit_bdw(retention_rate_arr, a0=None, b0=None):
    if a0 is None:
        a0, b0 = alpha_g, beta_g
    N = 10000
    n_active = N * retention_rate_arr
    n_lost = np.maximum(n_active[:-1] - n_active[1:], 0)
    n_active_end = n_active[1:]
    result = minimize(
        bdw_log_likelihood, x0=[a0, b0, 1.0], args=(n_active_end, n_lost),
        method="Nelder-Mead", options={"maxiter": 10000, "xatol": 1e-8, "fatol": 1e-8},
    )
    if result.success and result.x[2] > 0.1:
        return result.x[0], result.x[1], result.x[2]
    return a0, b0, 1.0

# Fit BdW on global retention
try:
    alpha_bdw, beta_bdw, c_bdw = fit_bdw(sbg_ret[:last_obs_w + 1])
    print(f"BdW: alpha={alpha_bdw:.4f}, beta={beta_bdw:.4f}, c={c_bdw:.4f}")
    use_bdw = abs(c_bdw - 1.0) > 0.05  # use BdW only if c differs from 1 (sBG)
except Exception:
    use_bdw = False
    c_bdw = 1.0

# Pre-compute grouped revenue data (used by build_rpud)
rbcd_global = (
    rev_train.groupby(["install_day", "cohort_age"])
    .agg(total_rev=("price", "sum"))
    .reset_index()
)

rpud_array, max_rpud_day = build_rpud(
    rbcd_global, cohort_sizes, cutoff, RECENCY_HALFLIFE,
    sbg_params=(alpha_g, beta_g),
    bdw_params=(alpha_bdw, beta_bdw, c_bdw) if use_bdw else None
)

survival_comparison = []
print(f"\nRPUD (recency-weighted, halflife={RECENCY_HALFLIFE}d): days 0-{max_rpud_day}")
print(f"{'Day':>5} | {'Wk':>3} | {'Ret':>7} | {'sBG':>7} | {'RPUD':>7}")
for d in [0, 1, 6, 7, 8, 13, 14, 21, 28, 35, 70, 140, 210]:
    if d <= max_rpud_day:
        w = d // 7
        rr = retention_rate[w] if w < MAX_WEEKS and ret_den[w] > 0 else 0
        emp_s = sbg_ret[w] if w < MAX_WEEKS and ret_den[w] > 0 else 0
        sbg_s = 1.0 if w == 0 else float(sbg_survival(alpha_g, beta_g, w))
        print(f"  {d:3d}  | {w:>3d} | {rr:.4f} | {sbg_s:.4f} | {rpud_array[d]:.4f}")
        if d in [0, 7, 14, 21, 35, 70, 140, 210]:
            survival_comparison.append({
                "week": int(w), "empirical": round(float(emp_s), 4),
                "sbg": round(sbg_s, 4), "retention_rate": round(float(rr), 4),
            })


# ---
# COUNTRY-LEVEL sBG + COUNTRY-SPECIFIC RPUD
# ---

print("\n--- Country models ---")

country_user_counts = (
    all_users[all_users.install_day < cutoff]
    .groupby("hashed_country")["hashed_user_id"].nunique()
)
three_months_ago = cutoff - pd.Timedelta(days=90)
recent_rev = rev_train[rev_train.tx_day >= three_months_ago]
country_rev_total = recent_rev.groupby("hashed_country")["price"].sum()
total_rev_recent = country_rev_total.sum()
country_share_hist = (country_rev_total / total_rev_recent).to_dict()

# Pre-compute per-country grouped revenue for efficiency
rbcd_by_country = (
    rev_train.groupby(["hashed_country", "install_day", "cohort_age"])
    .agg(total_rev=("price", "sum"))
    .reset_index()
)

SHRINKAGE_K = 500
country_fit_info = []
country_sbg_params = {}
country_rpud_arrays = {}

for country in country_user_counts[country_user_counts >= 200].index:
    n_users = country_user_counts[country]
    w_shrink = n_users / (n_users + SHRINKAGE_K)

    c_users = all_users[(all_users.install_day < cutoff) & (all_users.hashed_country == country)]
    c_sizes = c_users.groupby("install_day")["hashed_user_id"].nunique()
    c_sizes = c_sizes[c_sizes >= 5]

    c_pay = pay_train[pay_train.hashed_country == country]
    c_pay_idx = c_pay.groupby(["install_day", "cohort_week"])["hashed_user_id"].nunique()

    c_ret_num = np.zeros(MAX_WEEKS)
    c_ret_den = np.zeros(MAX_WEEKS)
    n_cohorts = 0
    for iday, cs in c_sizes.items():
        max_w = max(0, ((cutoff - iday).days) // 7 - 1)
        if max_w < 1:
            continue
        n_cohorts += 1
        for w in range(max_w + 1):
            try:
                np_ = c_pay_idx.loc[(iday, w)]
            except KeyError:
                np_ = 0
            c_ret_num[w] += np_
            c_ret_den[w] += cs

    if n_cohorts < 10:
        continue
    c_ret_rate = np.where(c_ret_den > 0, c_ret_num / c_ret_den, 0)
    c_conv = c_ret_rate[0]
    if c_conv < 0.01:
        continue
    c_sbg_ret = c_ret_rate / c_conv
    c_obs = c_ret_den > 0
    c_last_w = int(np.max(np.where(c_obs)[0])) if c_obs.any() else 0
    if c_last_w < 4:
        continue

    try:
        a_c, b_c = fit_sbg(c_sbg_ret[:c_last_w + 1])
        a_f = w_shrink * a_c + (1 - w_shrink) * alpha_g
        b_f = w_shrink * b_c + (1 - w_shrink) * beta_g
        country_sbg_params[country] = (a_f, b_f)

        # Build country-specific RPUD using pre-computed data
        c_rbcd = rbcd_by_country[rbcd_by_country.hashed_country == country][
            ["install_day", "cohort_age", "total_rev"]
        ]
        c_rpud, _ = build_rpud(c_rbcd, c_sizes, cutoff, RECENCY_HALFLIFE,
                               sbg_params=(a_f, b_f))
        country_rpud_arrays[country] = c_rpud

        country_fit_info.append({
            "country": country, "users": int(n_users),
            "alpha_raw": round(float(a_c), 4), "beta_raw": round(float(b_c), 4),
            "alpha_shrunk": round(float(a_f), 4), "beta_shrunk": round(float(b_f), 4),
            "weight": round(float(w_shrink), 3),
            "conversion": round(float(c_conv), 4),
            "revenue_share": round(float(country_share_hist.get(country, 0)) * 100, 2),
            "cum_rpud_240": round(float(c_rpud[:FORECAST_HORIZON].sum()), 2),
        })
    except Exception:
        pass

n_individual = len(country_fit_info)
print(f"Countries with individual RPUD: {n_individual}")
cum_rpud_240 = float(rpud_array[:FORECAST_HORIZON].sum())
for ci in sorted(country_fit_info, key=lambda x: -x["users"])[:8]:
    print(f"  {ci['country']}: n={ci['users']}, share={ci['revenue_share']:.1f}%, "
          f"cum_rpud={ci['cum_rpud_240']:.2f} (global={cum_rpud_240:.2f})")


# ---
# SOURCE-LEVEL RPUD (acquisition channel)
# ---

print("\n--- Source models ---")

source_rpud_arrays = {}
source_user_counts = (
    all_users[all_users.install_day < cutoff]
    .groupby("hashed_source")["hashed_user_id"].nunique()
)

rbcd_by_source = (
    rev_train.groupby(["hashed_source", "install_day", "cohort_age"])
    .agg(total_rev=("price", "sum"))
    .reset_index()
)

for source in source_user_counts[source_user_counts >= 500].index:
    s_users = all_users[(all_users.install_day < cutoff) & (all_users.hashed_source == source)]
    s_sizes = s_users.groupby("install_day")["hashed_user_id"].nunique()
    s_sizes = s_sizes[s_sizes >= 5]
    if len(s_sizes) < 20:
        continue
    s_rbcd = rbcd_by_source[rbcd_by_source.hashed_source == source][
        ["install_day", "cohort_age", "total_rev"]
    ]
    s_rpud, _ = build_rpud(s_rbcd, s_sizes, cutoff, RECENCY_HALFLIFE,
                            sbg_params=(alpha_g, beta_g))
    source_rpud_arrays[source] = s_rpud
    s_cum = float(s_rpud[:FORECAST_HORIZON].sum())
    print(f"  {source}: n={source_user_counts[source]}, cum_rpud={s_cum:.2f} (global={cum_rpud_240:.2f})")

print(f"Sources with individual RPUD: {len(source_rpud_arrays)}")


# ---
# COHORT-LEVEL CROSS-VALIDATION
# ---

print("\n--- Cohort-level CV ---")

cv_folds = [
    ("2025-03-01", "2025-03-15", "March 2025"),
    ("2025-04-01", "2025-04-15", "April 2025"),
    ("2025-05-01", "2025-05-15", "May 2025"),
    ("2025-06-01", "2025-06-15", "June 2025"),
]

cv_results = []

for coh_start_str, coh_end_str, fold_name in cv_folds:
    coh_start = pd.Timestamp(coh_start_str)
    coh_end = pd.Timestamp(coh_end_str)

    # Train: all cohorts before fold start
    fold_csizes = (
        all_users[all_users.install_day < coh_start]
        .groupby("install_day")["hashed_user_id"].nunique()
    )
    fold_csizes = fold_csizes[fold_csizes >= 30]
    if len(fold_csizes) < 10:
        continue

    # Build RPUD from pre-fold data
    fold_rbcd = (
        rev[(rev.install_day < coh_start) & (rev.tx_day < coh_start)]
        .groupby(["install_day", "cohort_age"])
        .agg(total_rev=("price", "sum"))
        .reset_index()
    )
    fold_sbg = fit_sbg_from_data(
        pay_events[pay_events.install_day < coh_start], fold_csizes, coh_start,
        fallback_params=(alpha_g, beta_g)
    )
    fold_rpud, _ = build_rpud(fold_rbcd, fold_csizes, coh_start, RECENCY_HALFLIFE,
                              sbg_params=fold_sbg)

    # Validation cohorts
    val_users = all_users[
        (all_users.install_day >= coh_start) & (all_users.install_day <= coh_end)
    ]
    val_csizes = val_users.groupby("install_day")["hashed_user_id"].nunique()

    errors = []
    for d in sorted(val_csizes.index):
        sz = int(val_csizes[d])
        max_obs = min((cutoff - d).days, FORECAST_HORIZON)
        if max_obs < 1:
            continue
        pred_cum = float(sz) * float(fold_rpud[:max_obs].sum())
        act_cum = float(rev[
            (rev.install_day == d) & (rev.tx_day < cutoff)
        ]["price"].sum())
        if act_cum > 0:
            errors.append({"predicted": pred_cum, "actual": act_cum,
                           "err_pct": (pred_cum - act_cum) / act_cum * 100})

    if errors:
        preds = np.array([e["predicted"] for e in errors])
        actuals = np.array([e["actual"] for e in errors])
        err_pcts = np.array([e["err_pct"] for e in errors])
        mape = float(np.mean(np.abs(err_pcts)))
        bias = float(np.mean(err_pcts))
        rmse = float(np.sqrt(np.mean((preds - actuals) ** 2)))
        mae = float(np.mean(np.abs(preds - actuals)))
        total_p, total_a = float(preds.sum()), float(actuals.sum())
        total_err = (total_p - total_a) / total_a * 100

        cv_results.append({
            "fold": fold_name, "mape": round(mape, 1), "bias": round(bias, 1),
            "rmse": round(rmse, 1), "mae": round(mae, 1),
            "total_pred": round(total_p, 0), "total_actual": round(total_a, 0),
            "total_err_pct": round(total_err, 1), "n_days": len(errors),
        })
        print(f"  {fold_name}: MAPE={mape:.1f}%, Bias={bias:+.1f}%, "
              f"RMSE={rmse:.0f}, Total err={total_err:+.1f}%")


# ---
# BIAS CORRECTION: CV + RPUD trend extrapolation
# ---

# CV correction: weighted average of last 2 folds
if len(cv_results) >= 2:
    combined_err = 0.7 * cv_results[-1]["total_err_pct"] + 0.3 * cv_results[-2]["total_err_pct"]
    cv_correction = 1 / (1 + combined_err / 100)
    print(f"\nCV correction (weighted May+June): {cv_correction:.4f} "
          f"(May={cv_results[-2]['total_err_pct']:+.1f}%, June={cv_results[-1]['total_err_pct']:+.1f}%)")
elif cv_results:
    last_fold = cv_results[-1]
    cv_correction = last_fold["total_actual"] / last_fold["total_pred"] if last_fold["total_pred"] > 0 else 1.0
    print(f"\nCV correction from {last_fold['fold']}: {cv_correction:.4f}")
else:
    cv_correction = 1.0

rpud_array *= cv_correction
for c in country_rpud_arrays:
    country_rpud_arrays[c] *= cv_correction
for s in source_rpud_arrays:
    source_rpud_arrays[s] *= cv_correction

# 2) Trend correction: extrapolate day-0 RPUD trend from last 3 months
trend_months = [cutoff - pd.Timedelta(days=d) for d in [90, 60, 30]]
trend_rpud0 = []
for ms in trend_months:
    me = ms + pd.Timedelta(days=29)
    m_users = all_users[(all_users.install_day >= ms) & (all_users.install_day < me)]
    m_sz = len(m_users)
    if m_sz < 30:
        continue
    m_rev = rev_train[(rev_train.install_day >= ms) & (rev_train.install_day < me) & (rev_train.cohort_age == 0)]
    trend_rpud0.append(m_rev["price"].sum() / m_sz)

trend_correction = 1.0
if len(trend_rpud0) >= 3:
    x_t = np.arange(len(trend_rpud0))
    coeffs = np.polyfit(x_t, trend_rpud0, 1)
    next_rpud0 = np.polyval(coeffs, len(trend_rpud0))
    current_rpud0 = rpud_array[0]
    if current_rpud0 > 0:
        trend_correction = float(np.clip(next_rpud0 / current_rpud0, 0.85, 1.25))
        print(f"Trend correction: {trend_rpud0} -> {next_rpud0:.4f}, scale={trend_correction:.4f}")
        rpud_array *= trend_correction
        for c in country_rpud_arrays:
            country_rpud_arrays[c] *= trend_correction
        for s in source_rpud_arrays:
            source_rpud_arrays[s] *= trend_correction

# 3) Conversion rate trend correction (separate from price trend)
conv_months = []
for d_ago in [180, 150, 120, 90, 60, 30]:
    ms = cutoff - pd.Timedelta(days=d_ago)
    me = ms + pd.Timedelta(days=29)
    m_users = all_users[(all_users.install_day >= ms) & (all_users.install_day < me)]
    m_sz = len(m_users)
    if m_sz < 30:
        continue
    m_payers = pay_train[
        (pay_train.install_day >= ms) & (pay_train.install_day < me) & (pay_train.cohort_week == 0)
    ]["hashed_user_id"].nunique()
    conv_months.append(m_payers / m_sz)

conv_correction = 1.0
if len(conv_months) >= 3:
    x_c = np.arange(len(conv_months))
    c_coeffs = np.polyfit(x_c, conv_months, 1)
    projected_conv = np.polyval(c_coeffs, len(conv_months))
    conv_correction = float(np.clip(projected_conv / conversion_rate, 0.95, 1.10))
    print(f"Conv trend: {[round(c, 4) for c in conv_months]} -> projected {projected_conv:.4f}")
    print(f"  vs model conv {conversion_rate:.4f}, correction={conv_correction:.4f}")
    rpud_array *= conv_correction
    for c in country_rpud_arrays:
        country_rpud_arrays[c] *= conv_correction
    for s in source_rpud_arrays:
        source_rpud_arrays[s] *= conv_correction

cum_rpud_240 = float(rpud_array[:FORECAST_HORIZON].sum())


# ---
# FINAL FORECAST (July 1-15 cohorts, cumulative 240-day revenue)
# ---

print(f"\n--- Final forecast (cumulative {FORECAST_HORIZON}-day revenue) ---")

july_users = all_users[
    (all_users.install_day >= "2025-07-01") & (all_users.install_day <= "2025-07-15")
]
july_csizes = july_users.groupby("install_day")["hashed_user_id"].nunique()
july_country_sizes = july_users.groupby(["install_day", "hashed_country"])["hashed_user_id"].nunique()
july_country_totals = july_users.groupby("hashed_country")["hashed_user_id"].nunique()
country_share = (july_country_totals / july_country_totals.sum()).to_dict()

# Per-user source mapping for July cohorts
july_user_source = july_users.set_index("hashed_user_id")["hashed_source"]
july_source_country = july_users.groupby(["install_day", "hashed_country", "hashed_source"])[
    "hashed_user_id"
].nunique()

print(f"Cohorts: {len(july_csizes)}, users: {int(july_csizes.sum())}")
print(f"Global cumulative RPUD ({FORECAST_HORIZON}d): {cum_rpud_240:.2f}")

# Forecast B: per cohort × country, blending country + source RPUD
forecast_b_data = []
for (d, country), size in july_country_sizes.items():
    c_rpud = country_rpud_arrays.get(country, rpud_array)

    # Blend with source-level RPUD if available
    try:
        sub_sources = july_source_country.loc[(d, country)]
        blended_cum = 0.0
        total_sub = 0
        for source, n in sub_sources.items():
            s_rpud = source_rpud_arrays.get(source, None)
            if s_rpud is not None:
                blended_cum += n * (float(c_rpud[:FORECAST_HORIZON].sum()) +
                                    float(s_rpud[:FORECAST_HORIZON].sum())) / 2
            else:
                blended_cum += n * float(c_rpud[:FORECAST_HORIZON].sum())
            total_sub += n
        c_rev = blended_cum
    except KeyError:
        c_rev = float(size) * float(c_rpud[:FORECAST_HORIZON].sum())

    if c_rev > 0.01:
        forecast_b_data.append({
            "date": d.strftime("%Y-%m-%d"),
            "hashed_country": country,
            "predicted_revenue": round(c_rev, 2),
        })

# Forecast A: sum of B per cohort date (A = sum(B) by design)
fb_df = pd.DataFrame(forecast_b_data)
forecast_a_data = []
for d in sorted(july_csizes.index):
    size = int(july_csizes[d])
    d_str = d.strftime("%Y-%m-%d")
    rev_pred = float(fb_df[fb_df.date == d_str]["predicted_revenue"].sum())
    forecast_a_data.append({
        "date": d_str,
        "predicted_revenue": round(rev_pred, 2),
        "cohort_size": size,
    })
    print(f"  {d_str}: {size} users, predicted={rev_pred:,.2f}")

total_forecast = sum(r["predicted_revenue"] for r in forecast_a_data)
print(f"Total forecast (A = sum(B)): {total_forecast:,.0f}")


# ---
# TEST VALIDATION (partial cumulative, July 1-15)
# ---

print("\n--- Test validation (partial cumulative) ---")

actual_july = rev[
    (rev.install_day >= "2025-07-01") & (rev.install_day <= "2025-07-15")
]

test_results = []
print(f"  {'Cohort':12s} | {'Size':>6s} | {'Obs':>4s} | {'Pred':>8s} | {'Actual':>8s} | {'Err%':>7s}")
print("  " + "-" * 55)

for d in sorted(july_csizes.index):
    size = int(july_csizes[d])
    max_obs_day = (pd.Timestamp("2025-07-15") - d).days
    if max_obs_day < 0:
        continue

    # Blended prediction: per country×source
    pred_partial = 0.0
    for (dd, country), csz in july_country_sizes.items():
        if dd != d:
            continue
        c_rpud = country_rpud_arrays.get(country, rpud_array)
        try:
            sub_src = july_source_country.loc[(d, country)]
            for source, n in sub_src.items():
                s_rpud = source_rpud_arrays.get(source, None)
                if s_rpud is not None:
                    pred_partial += n * (float(c_rpud[:max_obs_day + 1].sum()) +
                                         float(s_rpud[:max_obs_day + 1].sum())) / 2
                else:
                    pred_partial += n * float(c_rpud[:max_obs_day + 1].sum())
        except KeyError:
            pred_partial += csz * float(c_rpud[:max_obs_day + 1].sum())

    cohort_actual = actual_july[
        (actual_july.install_day == d) & (actual_july.tx_day <= pd.Timestamp("2025-07-15"))
    ]["price"].sum()

    if cohort_actual > 0:
        err = (pred_partial - float(cohort_actual)) / float(cohort_actual) * 100
        test_results.append({
            "date": d.strftime("%Y-%m-%d"),
            "cohort_size": size,
            "obs_days": max_obs_day + 1,
            "predicted": round(pred_partial, 2),
            "actual": round(float(cohort_actual), 2),
            "error_pct": round(err, 1),
        })
        print(f"  {d.strftime('%Y-%m-%d')} | {size:>6d} | {max_obs_day+1:>4d} | "
              f"{pred_partial:>8.0f} | {float(cohort_actual):>8.0f} | {err:>+6.1f}%")

if test_results:
    test_preds = np.array([r["predicted"] for r in test_results])
    test_actuals = np.array([r["actual"] for r in test_results])
    test_errs = np.array([r["error_pct"] for r in test_results])
    test_mape = float(np.mean(np.abs(test_errs)))
    test_bias = float(np.mean(test_errs))
    test_rmse = float(np.sqrt(np.mean((test_preds - test_actuals) ** 2)))
    test_total_pred = float(test_preds.sum())
    test_total_actual = float(test_actuals.sum())
    test_total_err = (test_total_pred - test_total_actual) / test_total_actual * 100
    print(f"\n  MAPE: {test_mape:.1f}%, Bias: {test_bias:+.1f}%, RMSE: {test_rmse:.0f}")
    print(f"  Total: pred={test_total_pred:,.0f}, actual={test_total_actual:,.0f}, err={test_total_err:+.1f}%")
else:
    test_mape = test_bias = test_rmse = 0
    test_total_pred = test_total_actual = 0
    test_total_err = 0

# Country validation
print("\n  Country validation (top 5):")
actual_july_c = actual_july.groupby("hashed_country")["price"].sum().sort_values(ascending=False)
country_val = []
for c in actual_july_c.head(10).index:
    act_c = float(actual_july_c[c])
    c_rpud = country_rpud_arrays.get(c, rpud_array)
    pred_c = 0.0
    for d in sorted(july_csizes.index):
        max_obs = (pd.Timestamp("2025-07-15") - d).days
        if max_obs < 0:
            continue
        try:
            c_size = float(july_country_sizes.loc[(d, c)])
        except KeyError:
            c_size = 0.0
        pred_c += c_size * float(c_rpud[:max_obs + 1].sum())

    err_c = (pred_c - act_c) / act_c * 100 if act_c > 0 else 0
    share_pct = float(july_country_totals.get(c, 0)) / float(july_country_totals.sum()) * 100
    country_val.append({
        "country": c, "predicted": round(pred_c, 0),
        "actual": round(act_c, 0), "error_pct": round(err_c, 1),
        "share_pct": round(share_pct, 1),
    })
    if len(country_val) <= 5:
        print(f"    {c}: share={share_pct:.1f}%, pred={pred_c:,.0f}, "
              f"actual={act_c:,.0f}, err={err_c:+.1f}%")


# ---
# BOOTSTRAP CI (recency-weighted cumulative RPUD)
# ---

N_BOOTSTRAP = 1000
np.random.seed(42)
decay_rate = np.log(2) / RECENCY_HALFLIFE

MAX_BOOT_DAY = 400
n_hist_cohorts = len(cohort_sizes)
cohort_idx_list = list(cohort_sizes.index)

boot_rpud_matrix = np.zeros((n_hist_cohorts, MAX_BOOT_DAY))
boot_mask_matrix = np.zeros((n_hist_cohorts, MAX_BOOT_DAY))
boot_sizes_arr = np.zeros(n_hist_cohorts)
boot_recency_arr = np.zeros(n_hist_cohorts)
boot_pay_matrix = np.zeros((n_hist_cohorts, MAX_WEEKS))
boot_pay_mask = np.zeros((n_hist_cohorts, MAX_WEEKS))

rev_by_iday_day = (
    rev_train.groupby(["install_day", "cohort_age"])
    .agg(total_rev=("price", "sum"))
    .reset_index()
)

print(f"\n--- Bootstrap ({N_BOOTSTRAP} iterations) ---")
print("  Precomputing...")

for ci, iday in enumerate(cohort_idx_list):
    sz = cohort_sizes[iday]
    boot_sizes_arr[ci] = sz
    boot_recency_arr[ci] = np.exp(-decay_rate * (cutoff - iday).days)
    max_d = min((cutoff - iday).days - 1, MAX_BOOT_DAY - 1)
    if max_d < 1:
        continue
    boot_mask_matrix[ci, :max_d + 1] = 1.0
    sub = rev_by_iday_day[rev_by_iday_day.install_day == iday]
    for _, row in sub.iterrows():
        d = int(row["cohort_age"])
        if 0 <= d <= max_d and d < MAX_BOOT_DAY:
            boot_rpud_matrix[ci, d] = row["total_rev"] / sz
    max_w = max(0, max_d // 7)
    boot_pay_mask[ci, :min(max_w + 1, MAX_WEEKS)] = 1.0
    for w in range(min(max_w + 1, MAX_WEEKS)):
        try:
            boot_pay_matrix[ci, w] = pay_counts_idx.loc[(iday, w)]
        except KeyError:
            pass

total_july_users = float(july_csizes.sum())
bootstrap_cum_rpud = np.zeros(N_BOOTSTRAP)

for b_iter in range(N_BOOTSTRAP):
    if (b_iter + 1) % 200 == 0:
        print(f"  {b_iter + 1}/{N_BOOTSTRAP}")

    idx = np.random.choice(n_hist_cohorts, size=n_hist_cohorts, replace=True)
    s_rpud = boot_rpud_matrix[idx]
    s_mask = boot_mask_matrix[idx]
    s_sizes = boot_sizes_arr[idx]
    s_recency = boot_recency_arr[idx]

    # Recency-weighted RPUD
    weights = s_sizes[:, None] * s_mask * s_recency[:, None]
    num = (s_rpud * weights).sum(axis=0)
    den = weights.sum(axis=0)
    b_rpud_short = np.where(den > 0, num / den, 0.0)

    valid_days = np.where(den > 0)[0]
    b_max_d = int(valid_days[-1]) if len(valid_days) > 0 else 0

    # sBG for tail
    s_pay = boot_pay_matrix[idx]
    s_pmask = boot_pay_mask[idx]
    b_ret_num = (s_pay * s_pmask).sum(axis=0)
    b_ret_den = (s_sizes[:, None] * s_pmask).sum(axis=0)
    b_rr = np.where(b_ret_den > 0, b_ret_num / b_ret_den, 0)
    b_conv = b_rr[0]

    b_a, b_b = alpha_g, beta_g
    if b_conv > 0 and b_max_d > 14:
        b_sr = b_rr / b_conv
        b_om = b_ret_den > 0
        b_lw = int(np.max(np.where(b_om)[0])) if b_om.any() else 1
        try:
            b_a, b_b = fit_sbg(b_sr[:b_lw + 1], a0=alpha_g, b0=beta_g)
        except Exception:
            pass

    b_rpud_full = np.zeros(MAX_FORECAST_DAY + 1)
    copy_len = min(b_max_d + 1, MAX_FORECAST_DAY + 1, MAX_BOOT_DAY)
    b_rpud_full[:copy_len] = b_rpud_short[:copy_len]

    if b_max_d > 6:
        tail_avg = np.mean(b_rpud_short[max(b_max_d - 6, 0):b_max_d + 1])
        tail_wk = b_max_d // 7
        tail_surv = float(sbg_survival(b_a, b_b, max(tail_wk, 1)))
        if tail_surv > 1e-10 and tail_avg > 0:
            for d in range(b_max_d + 1, MAX_FORECAST_DAY + 1):
                b_rpud_full[d] = tail_avg * float(sbg_survival(b_a, b_b, d // 7)) / tail_surv

    # Apply same corrections as point estimate (CV + trend + calibration)
    b_cum = float(b_rpud_full[:FORECAST_HORIZON].sum())
    if cv_correction != 1.0:
        b_cum *= cv_correction
    if trend_correction != 1.0:
        b_cum *= trend_correction
    if conv_correction != 1.0:
        b_cum *= conv_correction
    bootstrap_cum_rpud[b_iter] = b_cum

ci_80_lo = float(np.percentile(bootstrap_cum_rpud, 10))
ci_80_hi = float(np.percentile(bootstrap_cum_rpud, 90))
ci_95_lo = float(np.percentile(bootstrap_cum_rpud, 2.5))
ci_95_hi = float(np.percentile(bootstrap_cum_rpud, 97.5))

print(f"Cumulative RPUD ({FORECAST_HORIZON}d): point={cum_rpud_240:.2f}")
print(f"  80% CI: [{ci_80_lo:.2f}, {ci_80_hi:.2f}]")
print(f"  95% CI: [{ci_95_lo:.2f}, {ci_95_hi:.2f}]")
print(f"Total revenue 95% CI: [{total_july_users * ci_95_lo:,.0f}, {total_july_users * ci_95_hi:,.0f}]")


# ---
# RESIDUAL ANALYSIS
# ---

residual_data = []

# Historical cohort residuals (train period)
for coh_start_str, coh_end_str, obs_end_str in [
    ("2025-04-01", "2025-04-15", "2025-07-01"),
    ("2025-05-01", "2025-05-15", "2025-07-01"),
    ("2025-06-01", "2025-06-15", "2025-07-01"),
]:
    coh_start = pd.Timestamp(coh_start_str)
    coh_end = pd.Timestamp(coh_end_str)
    obs_end = pd.Timestamp(obs_end_str)
    res_users = all_users[
        (all_users.install_day >= coh_start) & (all_users.install_day <= coh_end)
    ]
    res_csizes = res_users.groupby("install_day")["hashed_user_id"].nunique()
    for d in sorted(res_csizes.index):
        sz = int(res_csizes[d])
        max_d = (obs_end - d).days
        pred_cum = float(sz) * float(rpud_array[:max_d + 1].sum())
        act_cum = float(rev[(rev.install_day == d) & (rev.tx_day <= obs_end)]["price"].sum())
        if act_cum > 0:
            residual_data.append({
                "date": d.strftime("%Y-%m-%d"), "predicted": round(pred_cum, 2),
                "actual": round(act_cum, 2), "residual": round(pred_cum - act_cum, 2),
                "period": "train",
            })

# Test residuals
for r in test_results:
    residual_data.append({
        "date": r["date"], "predicted": r["predicted"], "actual": r["actual"],
        "residual": round(r["predicted"] - r["actual"], 2), "period": "test",
    })

if residual_data:
    residuals = [r["residual"] for r in residual_data]
    print(f"\nResiduals ({len(residual_data)} points): mean={np.mean(residuals):+.1f}, "
          f"std={np.std(residuals):.1f}")


# ---
# EXPORT
# ---

print("\n--- Export ---")

# Forecast A CSV
forecast_a = pd.DataFrame([{"date": r["date"], "predicted_revenue": r["predicted_revenue"]}
                            for r in forecast_a_data])
forecast_a.to_csv("forecast_A_daily_revenue.csv", index=False)
print(f"forecast_A: {len(forecast_a)} rows, total={forecast_a.predicted_revenue.sum():,.0f}")

# Forecast B CSV
forecast_b = (
    pd.DataFrame(forecast_b_data).sort_values(["date", "hashed_country"]).reset_index(drop=True)
)
forecast_b.to_csv("forecast_B_daily_revenue_by_country.csv", index=False)
print(f"forecast_B: {len(forecast_b)} rows, total={forecast_b.predicted_revenue.sum():,.0f}")

# Heatmap data
heatmap_data = []
for ms in ["2024-07", "2024-08", "2024-09", "2024-10", "2024-11", "2024-12",
           "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]:
    ms_start = pd.Timestamp(ms + "-01")
    ms_end = ms_start + pd.offsets.MonthEnd(0)
    m_users = all_users[(all_users.install_day >= ms_start) & (all_users.install_day <= ms_end)]
    m_size = len(m_users)
    if m_size == 0:
        continue
    m_pay = pay_events[(pay_events.install_day >= ms_start) & (pay_events.install_day <= ms_end)]
    weeks_data = {}
    for w in range(50):
        if w * 7 > (cutoff - ms_end).days + 7:
            break
        n_p = m_pay[m_pay.cohort_week == w]["hashed_user_id"].nunique()
        weeks_data[str(w)] = round(n_p / m_size, 4)
    heatmap_data.append({"month": ms, "cohort_size": m_size, "weeks": weeks_data})

# Forecast with CI
forecast_ci_data = []
for r in forecast_a_data:
    sz = r["cohort_size"]
    forecast_ci_data.append({
        "date": r["date"],
        "predicted": round(r["predicted_revenue"], 0),
        "low80": round(sz * ci_80_lo, 0),
        "high80": round(sz * ci_80_hi, 0),
        "low95": round(sz * ci_95_lo, 0),
        "high95": round(sz * ci_95_hi, 0),
    })

# Report data JSON
report_data = {
    "model_params": {
        "alpha": round(float(alpha_g), 4), "beta": round(float(beta_g), 4),
        "conversion_rate": round(float(conversion_rate), 4),
        "max_empirical_day": int(max_rpud_day),
        "forecast_horizon_days": FORECAST_HORIZON,
        "cumulative_rpud_240": round(cum_rpud_240, 2),
        "recency_halflife": RECENCY_HALFLIFE,
    },
    "test_metrics": {
        "mape": round(test_mape, 1), "bias": round(test_bias, 1),
        "rmse": round(test_rmse, 0),
        "total_pred": round(test_total_pred, 0),
        "total_actual": round(test_total_actual, 0),
        "total_err_pct": round(test_total_err, 1),
    },
    "cv_results": cv_results,
    "test_daily": test_results,
    "survival_comparison": survival_comparison,
    "country_fit_info": sorted(country_fit_info, key=lambda x: -x["users"])[:15],
    "country_validation": country_val,
    "residuals": residual_data,
    "bootstrap_ci": {
        "n_iterations": N_BOOTSTRAP,
        "cum_rpud_80_ci": [round(ci_80_lo, 2), round(ci_80_hi, 2)],
        "cum_rpud_95_ci": [round(ci_95_lo, 2), round(ci_95_hi, 2)],
        "total_revenue_80_ci": [round(total_july_users * ci_80_lo, 0),
                                round(total_july_users * ci_80_hi, 0)],
        "total_revenue_95_ci": [round(total_july_users * ci_95_lo, 0),
                                round(total_july_users * ci_95_hi, 0)],
    },
    "forecast_with_ci": forecast_ci_data,
    "heatmap_data": heatmap_data,
    "data_summary": {
        "total_events": int(len(df)),
        "total_users": int(len(all_users)),
        "total_countries": int(all_users.hashed_country.nunique()),
        "date_range": f"{df.actual_transaction_date.min().strftime('%Y-%m-%d')} to "
                      f"{df.actual_transaction_date.max().strftime('%Y-%m-%d')}",
        "n_pay_events": int(len(pay_events)),
        "n_refund_events": int(len(rev[rev.event_name == 'refund'])),
        "n_cohorts": int(len(cohort_sizes)),
        "n_countries_individual_fit": n_individual,
        "july_cohorts": int(len(july_csizes)),
        "july_users": int(july_csizes.sum()),
    },
}

with open("report_data.json", "w") as f:
    json.dump(report_data, f, indent=2)
print("report_data.json saved")


# ---
# UPDATE report.html WITH NEW DATA
# ---

import re

try:
    with open("report.html", "r", encoding="utf-8") as f:
        html = f.read()

    # Replace embedded data between markers
    data_json = json.dumps(report_data, indent=2)
    s_marker = "/* DATA_START */"
    e_marker = "/* DATA_END */"
    si = html.find(s_marker)
    ei = html.find(e_marker)
    if si >= 0 and ei > si:
        replacement = s_marker + "\nconst data = " + data_json + ";\n" + e_marker
        html_new = html[:si] + replacement + html[ei + len(e_marker):]
    else:
        html_new = html

    if si >= 0 and ei > si:
        with open("report.html", "w", encoding="utf-8") as f:
            f.write(html_new)
        print("report.html updated with new data")
    else:
        print("report.html: DATA_START/DATA_END markers not found")
except FileNotFoundError:
    print("report.html not found, skipping")

print("\nDone.")
