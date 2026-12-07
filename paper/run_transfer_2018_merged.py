"""
run_transfer_2018_merged.py — اجرای اصلاح‌شده آزمون انتقال CICIDS2017 → CSE-CIC-IDS2018

تفاوت با نسخه قبلی (run_transfer_2018.py) این است که داده ۲۰۱۸ به‌صورت یک فایل
ادغام‌شده ۶٫۱ گیگابایتی بدون ستون Timestamp تحویل داده شده است. پس:

  ۱) فایل به‌صورت جریانی (chunked) خوانده می‌شود تا در ۳٫۵ گیگابایت RAM جا شود.
  ۲) مرز روزها از روی بلوک‌های پیوسته برچسب حمله بازسازی می‌شود (چون Timestamp نیست).
  ۳) هم‌ترازسازی نام ستون‌ها **پیش از** ساخت ویژگی اعمال می‌شود (اصلاح باگ خط ۲۸۷۶).
  ۴) همان پنجره با نام ویژگی‌های شمای ۲۰۱۸ هم ساخته می‌شود تا حالت «با باگ»
     روی داده واقعی ۲۰۱۸ قابل مقایسه باشد.

پنج بازنمایی، بوت‌استرپ خوشه‌ای بر اساس قطعه‌روز، بذر ۴۲.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schema_align import (  # noqa: E402
    IDS2018_TO_IDS2017,
    audit_alignment,
    normalize_raw_name,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = os.environ.get(
    "TEZ_BASE", "."
)  # ریشه داده خام؛ با متغیر محیطی TEZ_BASE جایگزین کنید
OUT_DIR = os.environ.get(
    "TEZ_OUT_DIR", os.path.dirname(os.path.abspath(__file__))
)  # محل نوشتن JSONها و کش؛ پیش‌فرض: کنار همین اسکریپت
CACHE_DEFAULT = os.environ.get("CACHE_DIR", os.path.join(OUT_DIR, "tr2018_cache"))
DIR_2017 = os.environ.get(
    "TEZ_DIR_2017", f"{BASE}/0_last/code/New folder/data/external/MachineLearningCVE"
)
PATH_2018 = os.environ.get("TEZ_PATH_2018", f"{BASE}/0_last/data/CIC-IDS2018.csv")
OUT_JSON = os.path.join(OUT_DIR, "transfer_2018_results.json")

WINDOW = 500
POS_THRESHOLD = 0.5
LABEL_COL = "Label"
LAMBDA = 1.0
N_BOOT = 2000
SEED = 42
CHUNK = 500_000
FLUSH_AT = 250_000

# فقط برای آزمون سلامت اسکریپت؛ در اجرای نهایی تنظیم نمی‌شود
SMOKE_ROWS = int(os.environ.get("SMOKE_ROWS", "0"))
SMOKE_BOOT = int(os.environ.get("SMOKE_BOOT", "0"))

TOTAL_ROWS_2018 = 16_137_183

# ---------------------------------------------------------------------------
# بازسازی مرز روزها
# ---------------------------------------------------------------------------
# فایل ادغام‌شده ستون Timestamp ندارد. اما هر خانواده حمله در یک بلوک پیوسته و
# مجزا قرار دارد (از تحلیل اندیس اولین/آخرین ظهور هر برچسب). با بریدن فایل در
# نقطه شروع هر بلوک حمله، قطعه‌هایی به دست می‌آید که تعداد سطرشان با تعداد سطر
# فایل‌های روزانه انتشار رسمی مطابقت می‌کند — که تأیید می‌کند فایل، همان ۱۰ فایل
# روزانه به ترتیب تاریخ است.
SEG_BOUNDS = [
    0,           # Wed-14-02  (FTP-BruteForce + SSH-Bruteforce)   → 1,044,796 سطر
    1_044_796,   # Thu-15-02  (DoS GoldenEye + Slowloris)         → 1,040,601
    2_085_397,   # Fri-16-02  (DoS SlowHTTPTest + Hulk)           → 1,048,540
    3_133_937,   # Thu-20-02  (DDoS LOIC-HTTP)                    → 7,889,509
    11_023_446,  # Wed-21-02  (DDoS LOIC-UDP + HOIC)              → 1,048,593
    12_072_039,  # Thu-22/Fri-23-02 (Brute Force Web/XSS/SQL)     → 2,463,780
    14_535_819,  # Wed-28-02/Thu-01-03 (Infilteration)            →   558,042
    15_093_861,  # Fri-02-03  (Bot)                               → 1,043,322
    TOTAL_ROWS_2018,
]
SEG_NAMES = [
    "seg1_Wed-14-02_bruteforce",
    "seg2_Thu-15-02_dos-goldeneye-slowloris",
    "seg3_Fri-16-02_dos-hulk-slowhttp",
    "seg4_Thu-20-02_ddos-loic-http",
    "seg5_Wed-21-02_ddos-hoic-loicudp",
    "seg6_Thu22-Fri23-02_web-attacks",
    "seg7_Wed28-02-Thu01-03_infiltration",
    "seg8_Fri-02-03_bot",
]

BASE_COLS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Max",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Packet Length Mean",
    "Average Packet Size",
]
BF_COLS = [
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Fwd Packet Length Max",
    "Packet Length Mean",
]
STAT_NAMES = ("mean", "std", "min", "max", "median", "q90")
DIST_NAMES = ("mad", "ks", "kl", "chi2", "jsd")
BENFORD = np.log10(1.0 + 1.0 / np.arange(1, 10))

IDS2017_TO_IDS2018 = {v: k for k, v in IDS2018_TO_IDS2017.items()}
NEEDED_2017 = list(dict.fromkeys(BASE_COLS + BF_COLS))
_D_RE = re.compile(r"_d\d$")


# ---------------------------------------------------------------------------
# ارقام و فاصله‌ها
# ---------------------------------------------------------------------------
def first_digits(v: np.ndarray) -> np.ndarray:
    """رقم نخست هر مقدار؛ ۰ برای مقادیر نامعتبر."""
    a = np.abs(v)
    ok = np.isfinite(a) & (a > 0)
    s = np.where(ok, a, 1.0)
    d = np.floor(s / np.power(10.0, np.floor(np.log10(s))))
    return np.where(ok, np.clip(d, 1, 9), 0).astype(np.int8)


def digit_hist(v: np.ndarray) -> np.ndarray:
    d = first_digits(v)
    return np.array([(d == k).sum() for k in range(1, 10)], dtype=np.int64)


def window_digit_dist(M: np.ndarray):
    d = first_digits(M)
    counts = np.stack([(d == k).sum(axis=1) for k in range(1, 10)], axis=1)
    n = counts.sum(axis=1, keepdims=True).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = np.where(n > 0, counts / np.maximum(n, 1), np.nan)
    return dist, n.ravel()


def distances(dist: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    eps = 1e-12
    o = np.clip(dist, eps, None)
    o = o / o.sum(axis=1, keepdims=True)
    r = np.clip(ref, eps, None)
    r = r / r.sum()
    m = 0.5 * (o + r)
    return {
        "mad": np.mean(np.abs(o - r), axis=1),
        "ks": np.max(np.abs(np.cumsum(o, axis=1) - np.cumsum(r)), axis=1),
        "kl": np.sum(o * np.log(o / r), axis=1),
        "chi2": np.sum((o - r) ** 2 / r, axis=1),
        "jsd": 0.5 * np.sum(o * np.log(o / m), axis=1)
        + 0.5 * np.sum(r * np.log(r / m), axis=1),
    }


# ---------------------------------------------------------------------------
# ساخت پنجره
# ---------------------------------------------------------------------------
def build_windows(df: pd.DataFrame, group: str, emp_ref: dict | None):
    """
    df ستون‌هایش با نام شمای ۲۰۱۷ است (پس از هم‌ترازسازی).
    خروجی: دیتافریم پنجره‌ها؛ نام ویژگی‌ها بر پایه نام‌های ۲۰۱۷.
    """
    n_win = len(df) // WINDOW
    if n_win == 0:
        return None
    cut = n_win * WINDOW

    lab = df[LABEL_COL].astype("string").fillna("").str.strip().str.upper()
    is_atk = (~lab.isin(["BENIGN", ""])).to_numpy().astype(np.float32)[:cut]
    share = is_atk.reshape(n_win, WINDOW).mean(axis=1)

    out: dict[str, np.ndarray] = {}
    for c in BASE_COLS:
        v = df[c].to_numpy(dtype=np.float64, copy=True)[:cut]
        v[~np.isfinite(v)] = np.nan
        M = v.reshape(n_win, WINDOW)
        out[f"{c}_mean"] = np.nanmean(M, axis=1)
        out[f"{c}_std"] = np.nanstd(M, axis=1)
        out[f"{c}_min"] = np.nanmin(M, axis=1)
        out[f"{c}_max"] = np.nanmax(M, axis=1)
        out[f"{c}_median"] = np.nanmedian(M, axis=1)
        out[f"{c}_q90"] = np.nanpercentile(M, 90, axis=1)

    for c in BF_COLS:
        v = df[c].to_numpy(dtype=np.float64, copy=True)[:cut]
        v[~np.isfinite(v)] = np.nan
        dist, nv = window_digit_dist(v.reshape(n_win, WINDOW))
        for i in range(9):
            out[f"bf_{c}_d{i + 1}"] = dist[:, i]
        out[f"bf_{c}_nvalid"] = nv
        for k, arr in distances(dist, BENFORD).items():
            out[f"bf_{c}_{k}"] = arr
        if emp_ref is not None:
            for k, arr in distances(dist, emp_ref[c]).items():
                out[f"emp_{c}_{k}"] = arr

    res = pd.DataFrame(out)
    res["__grp"] = group
    res["__share"] = share
    res["y"] = (share >= POS_THRESHOLD).astype(np.int8)
    return res


def buggy_rename_map(cols) -> dict[str, str]:
    """نام ویژگی در شمای ۲۰۱۸ (بازتولید حالت باگ)."""
    m = {}
    for col in cols:
        if col.startswith("__") or col == "y":
            continue
        if col.startswith(("bf_", "emp_")):
            pre, rest = col.split("_", 1)
            parts = rest.rsplit("_", 1)
            raw, suf = parts[0], parts[1]
            m[col] = f"{pre}_{IDS2017_TO_IDS2018.get(raw, raw)}_{suf}"
        else:
            parts = col.rsplit("_", 1)
            raw, suf = parts[0], parts[1]
            m[col] = f"{IDS2017_TO_IDS2018.get(raw, raw)}_{suf}"
    return m


# ---------------------------------------------------------------------------
# بارگذاری ۲۰۱۷
# ---------------------------------------------------------------------------
def load_2017(path: str) -> pd.DataFrame:
    hdr = [normalize_raw_name(c) for c in pd.read_csv(path, nrows=0).columns]
    want = set(NEEDED_2017) | {LABEL_COL}
    seen, idx = set(), []
    for i, c in enumerate(hdr):
        if c in want and c not in seen:
            seen.add(c)
            idx.append(i)
    df = pd.read_csv(path, usecols=idx, encoding="latin-1", low_memory=False)
    df.columns = [normalize_raw_name(c) for c in df.columns]
    for c in NEEDED_2017:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# بارگذاری جریانی ۲۰۱۸
# ---------------------------------------------------------------------------
def stream_2018(path: str, emp_ref: dict):
    hdr = list(pd.read_csv(path, nrows=0).columns)
    need18 = [IDS2017_TO_IDS2018.get(c, c) for c in NEEDED_2017]
    missing = [c for c in need18 if c not in hdr]
    if missing:
        raise ValueError(f"ستون‌های لازم در فایل ۲۰۱۸ نیست: {missing}")
    idx = [hdr.index(c) for c in need18] + [hdr.index(LABEL_COL)]
    dtypes = {c: np.float64 for c in need18}

    bounds = np.array(SEG_BOUNDS)
    parts, carry, cur_seg, start = [], [], None, 0
    n_rows = 0
    lab_counts: dict[str, int] = {}

    def flush(seg_id, keep_tail):
        """
        پنجره‌های کامل را می‌سازد. نکته: .copy() ضروری است — بدون آن، دنباله هر
        بلوک به بلوک والد ارجاع می‌دهد و یک زنجیره ارجاع رشدیابنده می‌سازد که
        حافظه را پر می‌کند (این خطا در اجرای اول همین اسکریپت رخ داد).
        """
        nonlocal carry
        if not carry:
            return
        blk = pd.concat(carry, ignore_index=True)
        nw = len(blk) // WINDOW
        if nw:
            w = build_windows(blk.iloc[: nw * WINDOW], SEG_NAMES[seg_id], emp_ref)
            if w is not None:
                parts.append(w)
        if keep_tail and nw * WINDOW < len(blk):
            carry = [blk.iloc[nw * WINDOW :].copy()]
        else:
            carry = []

    reader = pd.read_csv(
        path, usecols=idx, dtype=dtypes, chunksize=CHUNK, on_bad_lines="skip"
    )
    t0 = time.time()
    for chunk in reader:
        chunk.columns = [IDS2018_TO_IDS2017.get(c, c) for c in chunk.columns]
        n = len(chunk)
        n_rows += n
        vc = chunk[LABEL_COL].value_counts()
        for k, v in vc.items():
            lab_counts[k] = lab_counts.get(k, 0) + int(v)

        seg = np.searchsorted(bounds, np.arange(start, start + n), side="right") - 1
        start += n
        cutpts = np.flatnonzero(np.diff(seg)) + 1
        edges = [0, *cutpts.tolist(), n]
        for a, b in zip(edges[:-1], edges[1:]):
            s = int(seg[a])
            if cur_seg is None:
                cur_seg = s
            if s != cur_seg:
                flush(cur_seg, keep_tail=False)  # پنجره از مرز روز عبور نمی‌کند
                cur_seg = s
            carry.append(chunk.iloc[a:b].copy())
            if sum(len(x) for x in carry) >= FLUSH_AT:
                flush(cur_seg, keep_tail=True)
        if n_rows % 2_000_000 < CHUNK:
            print(f"    … {n_rows:,} سطر ({time.time() - t0:.0f}s)", flush=True)
        if SMOKE_ROWS and n_rows >= SMOKE_ROWS:
            break
    flush(cur_seg, keep_tail=False)

    te = pd.concat(parts, ignore_index=True)
    return te, n_rows, lab_counts


# ---------------------------------------------------------------------------
# مدل
# ---------------------------------------------------------------------------
def fit_logreg(X, y, lam=LAMBDA, iters=80):
    n, p = X.shape
    w_pos = 0.5 * n / max(int(y.sum()), 1)
    w_neg = 0.5 * n / max(int((1 - y).sum()), 1)
    sw = np.where(y == 1, w_pos, w_neg)
    Xb = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(p + 1)
    for _ in range(iters):
        eta = np.clip(Xb @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        var = np.maximum(mu * (1 - mu), 1e-9)
        W = sw * var
        z = eta + (y - mu) / var
        A = Xb.T @ (W[:, None] * Xb)
        A[1:, 1:] += lam * np.eye(p)
        b = Xb.T @ (W * z)
        try:
            new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(A, b, rcond=None)[0]
        if not np.all(np.isfinite(new)):
            break
        step = np.max(np.abs(new - beta))
        beta = new
        if step < 1e-9:
            break
    return beta


def predict(beta, X):
    eta = np.clip(np.hstack([np.ones((X.shape[0], 1)), X]) @ beta, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))


def average_precision(y, s):
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    yy = y[order].astype(np.float64)
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float(np.sum(prec * yy) / yy.sum())


def roc_auc(y, s):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), dtype=np.float64)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i : j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prf1(y, s, thr):
    p = s >= thr
    tp = int((p & (y == 1)).sum())
    fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    tn = int((~p & (y == 0)).sum())
    fpr = fp / max(fp + tn, 1)
    if tp == 0:
        return 0.0, 0.0, 0.0, fpr
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 2 * prec * rec / (prec + rec), prec, rec, fpr


def group_kfold(groups, k):
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    load = np.zeros(k)
    assign = {}
    for i in order:
        f = int(np.argmin(load))
        assign[uniq[i]] = f
        load[f] += counts[i]
    fid = np.array([assign[g] for g in groups])
    return [(np.flatnonzero(fid != f), np.flatnonzero(fid == f)) for f in range(k)]


def pick_threshold_oof(X, y, groups, k=5):
    """آستانه فقط از داده آموزش، با اعتبارسنجی گروهی خارج-از-تاشو."""
    oof = np.full(len(y), np.nan)
    for tr_i, va_i in group_kfold(groups, k):
        if y[tr_i].sum() == 0 or y[va_i].sum() == 0:
            continue
        b = fit_logreg(X[tr_i], y[tr_i])
        oof[va_i] = predict(b, X[va_i])
    m = np.isfinite(oof)
    if m.sum() < 10:
        return 0.5
    cand = np.unique(np.quantile(oof[m], np.linspace(0.005, 0.995, 300)))
    return float(max(cand, key=lambda t: prf1(y[m], oof[m], t)[0]))


def clustered_bootstrap(y, s, groups, thr, n_boot, rng):
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    aps, f1s = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        yy, ss = y[ii], s[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        aps.append(average_precision(yy, ss))
        f1s.append(prf1(yy, ss, thr)[0])
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(aps), q(f1s)


# ---------------------------------------------------------------------------
# بازنمایی‌ها
# ---------------------------------------------------------------------------
def cols_base(d):
    return [
        c for c in d.columns
        if not c.startswith(("bf_", "emp_", "__")) and c != "y"
    ]


def cols_bf_theory(d):
    return [
        c for c in d.columns
        if c.startswith("bf_") and c.rsplit("_", 1)[-1] in DIST_NAMES
    ]


def cols_bf_digits(d):
    return [c for c in d.columns if c.startswith("bf_") and _D_RE.search(c)]


def cols_bf_emp(d):
    return [
        c for c in d.columns
        if c.startswith("emp_") and c.rsplit("_", 1)[-1] in DIST_NAMES
    ]


REPRESENTATIONS = {
    "خط پایه": lambda d: cols_base(d),
    "فقط بنفورد": lambda d: cols_bf_theory(d),
    "ترکیبی نظری": lambda d: cols_base(d) + cols_bf_theory(d),
    "ترکیبی ارقام خام": lambda d: cols_base(d) + cols_bf_digits(d),
    "ترکیبی تجربی": lambda d: cols_base(d) + cols_bf_emp(d),
}


def evaluate(tr, te, cols_fn, zero_fill, rng, n_boot):
    tr_cols = cols_fn(tr)
    Xtr = np.nan_to_num(
        tr[tr_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    n_missing = sum(1 for c in tr_cols if c not in te.columns)
    if zero_fill:
        raw = te.reindex(columns=tr_cols, fill_value=0.0)
    else:
        if n_missing:
            raise ValueError(f"{n_missing} ستون در مجموعه آزمون نیست — هم‌ترازی ناقص")
        raw = te.reindex(columns=tr_cols)
    Xte = np.nan_to_num(raw.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    ytr = tr["y"].to_numpy()
    yte = te["y"].to_numpy()
    gtr = tr["__grp"].to_numpy()
    gte = te["__grp"].to_numpy()

    thr = pick_threshold_oof(Xtr, ytr, gtr)
    beta = fit_logreg(Xtr, ytr)
    ste = predict(beta, Xte)
    f1, prec, rec, fpr = prf1(yte, ste, thr)
    ap = average_precision(yte, ste)
    auc = roc_auc(yte, ste)
    (ap_lo, ap_hi), (f1_lo, f1_hi) = clustered_bootstrap(
        yte, ste, gte, thr, n_boot, rng
    )

    # درون‌دامنه: leave-one-group-out روی ۲۰۱۷
    oof = np.full(len(ytr), np.nan)
    for tr_i, va_i in group_kfold(gtr, len(np.unique(gtr))):
        if ytr[tr_i].sum() == 0 or ytr[va_i].sum() == 0:
            continue
        b = fit_logreg(Xtr[tr_i], ytr[tr_i])
        oof[va_i] = predict(b, Xtr[va_i])
    m = np.isfinite(oof)

    return {
        "n_features": len(tr_cols),
        "n_zero_filled": int(n_missing),
        "threshold": round(thr, 4),
        "AP": round(ap, 3),
        "AP_CI": [round(ap_lo, 3), round(ap_hi, 3)],
        "F1": round(f1, 3),
        "F1_CI": [round(f1_lo, 3), round(f1_hi, 3)],
        "ROC_AUC": round(auc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "FPR": round(fpr, 3),
        "in_domain_2017_AP": round(average_precision(ytr[m], oof[m]), 3),
        "in_domain_2017_F1": round(prf1(ytr[m], oof[m], thr)[0], 3),
    }


# ---------------------------------------------------------------------------
def stage_ref(cache):
    """گذر ۱ — برآورد مرجع تجربی از جریان‌های خوش‌خیم ۲۰۱۷."""
    files = sorted(f for f in os.listdir(DIR_2017) if f.lower().endswith(".csv"))
    print("گذر ۱ — برآورد مرجع تجربی از جریان‌های خوش‌خیم ۲۰۱۷")
    acc = {c: np.zeros(9, dtype=np.int64) for c in BF_COLS}
    n_flows = 0
    for f in files:
        df = load_2017(os.path.join(DIR_2017, f))
        n_flows += len(df)
        lab = df[LABEL_COL].astype("string").fillna("").str.strip().str.upper()
        ben = df.loc[lab == "BENIGN"]
        for c in BF_COLS:
            acc[c] += digit_hist(ben[c].to_numpy(dtype=np.float64))
        del df, ben
    emp_ref = {}
    for c in BF_COLS:
        tot = acc[c].sum()
        emp_ref[c] = acc[c] / tot if tot else BENFORD.copy()
    print(f"  جریان‌های ۲۰۱۷ خوانده‌شده: {n_flows:,}")
    print("  مرجع تجربی (رقم ۱..۹) برای Flow Duration:")
    print("   ", np.round(emp_ref["Flow Duration"], 4).tolist())
    print("    بنفورد نظری:", np.round(BENFORD, 4).tolist())
    mad = np.mean([np.mean(np.abs(emp_ref[c] - BENFORD)) for c in BF_COLS])
    print(f"    MAD مرجع تجربی از بنفورد نظری (میانگین ۸ ستون): {mad:.4f}")
    with open(f"{cache}/ref.pkl", "wb") as fh:
        pickle.dump({"emp_ref": emp_ref, "n_flows_2017": n_flows, "files": files}, fh)


def stage_train(cache):
    """گذر ۲ — ساخت پنجره‌های آموزش ۲۰۱۷."""
    with open(f"{cache}/ref.pkl", "rb") as fh:
        ref = pickle.load(fh)
    emp_ref, files = ref["emp_ref"], ref["files"]
    print("گذر ۲ — ساخت پنجره‌های آموزش ۲۰۱۷")
    parts = []
    for f in files:
        df = load_2017(os.path.join(DIR_2017, f))
        w = build_windows(df, f, emp_ref)
        parts.append(w)
        print(f"  {f[:44]:<44} {len(df):>8} جریان → {len(w):>5} پنجره")
        del df
    tr = pd.concat(parts, ignore_index=True)
    print(f"  مجموع پنجره آموزش: {len(tr)}   شیوع مثبت: {tr['y'].mean():.3f}")
    tr.to_pickle(f"{cache}/train.pkl")


def stage_test(cache):
    """گذر ۳ — خواندن جریانی داده ۲۰۱۸."""
    with open(f"{cache}/ref.pkl", "rb") as fh:
        emp_ref = pickle.load(fh)["emp_ref"]
    print("گذر ۳ — خواندن جریانی CSE-CIC-IDS2018 (۶٫۱ گیگابایت)")
    te, n_rows, lab = stream_2018(PATH_2018, emp_ref)
    print(f"  سطرهای خوانده‌شده: {n_rows:,}")
    print(f"  پنجره‌های ساخته‌شده: {len(te):,}")
    print(f"  شیوع پنجره مثبت: {te['y'].mean():.3f}")
    print(f"  سهم پنجره‌های با حداقل یک حمله: {(te['__share'] > 0).mean():.3f}")
    atk = sum(v for k, v in lab.items() if str(k).strip().upper() != "BENIGN")
    print(f"  نرخ جریان حمله در سطح جریان: {atk / n_rows:.4f}")
    print("  پنجره به تفکیک قطعه‌روز:")
    for g, sub in te.groupby("__grp"):
        print(f"    {g:<40} {len(sub):>6} پنجره   شیوع مثبت {sub['y'].mean():.3f}")
    te.to_pickle(f"{cache}/test.pkl")
    with open(f"{cache}/test_meta.pkl", "wb") as fh:
        pickle.dump({"n_rows_2018": n_rows, "label_counts": lab}, fh)


def stage_eval(cache, n_boot):
    """ارزیابی پنج بازنمایی در دو حالت."""
    rng = np.random.default_rng(SEED)
    with open(f"{cache}/ref.pkl", "rb") as fh:
        ref = pickle.load(fh)
    with open(f"{cache}/test_meta.pkl", "rb") as fh:
        meta = pickle.load(fh)
    tr = pd.read_pickle(f"{cache}/train.pkl")
    te_fix = pd.read_pickle(f"{cache}/test.pkl")

    hdr18 = [normalize_raw_name(c) for c in pd.read_csv(PATH_2018, nrows=0).columns]
    hdr17 = [
        normalize_raw_name(c)
        for c in pd.read_csv(os.path.join(DIR_2017, ref["files"][0]), nrows=0).columns
    ]
    rep = audit_alignment(hdr17, hdr18)
    print("ممیزی هم‌ترازی شما (نام ستون خام):")
    print(rep.summary())
    print()

    te_bug = te_fix.rename(columns=buggy_rename_map(te_fix.columns))
    conditions = [
        ("اصلاح‌شده (هم‌ترازی نام‌ها پیش از ویژگی‌سازی)", te_fix, False),
        ("با باگ (reindex fill_value=0.0)", te_bug, True),
    ]
    results = {}
    for cname, te, zf in conditions:
        results[cname] = {}
        for rname, fn in REPRESENTATIONS.items():
            t0 = time.time()
            try:
                results[cname][rname] = evaluate(tr, te, fn, zf, rng, n_boot)
            except ValueError as e:
                results[cname][rname] = {"error": str(e)}
            print(f"  [{cname[:12]}] {rname:<20} {time.time() - t0:5.1f}s", flush=True)

    for cname, _, _ in conditions:
        print("\n" + "=" * 104)
        print(f"### {cname}")
        print("=" * 104)
        print(
            f"{'بازنمایی':<20}{'#ویژگی':>7}{'صفرشده':>8}{'AP':>7}{'AP CI95':>17}"
            f"{'F1':>7}{'F1 CI95':>17}{'AUC':>7}{'دقت':>7}{'بازخوانی':>9}"
        )
        print("-" * 104)
        for rname in REPRESENTATIONS:
            r = results[cname][rname]
            if "error" in r:
                print(f"{rname:<20}  خطا: {r['error']}")
                continue
            print(
                f"{rname:<20}{r['n_features']:>7}{r['n_zero_filled']:>8}"
                f"{r['AP']:>7}{str(r['AP_CI']):>17}{r['F1']:>7}"
                f"{str(r['F1_CI']):>17}{r['ROC_AUC']:>7}"
                f"{r['precision']:>7}{r['recall']:>9}"
            )

    print("\n" + "=" * 104)
    print("درون‌دامنه ۲۰۱۷ (leave-one-file-out) در برابر انتقال به ۲۰۱۸:")
    print("-" * 104)
    key = conditions[0][0]
    for rname in REPRESENTATIONS:
        r = results[key][rname]
        if "error" in r:
            continue
        print(
            f"{rname:<20} ۲۰۱۷: AP {r['in_domain_2017_AP']:>6}  F1 "
            f"{r['in_domain_2017_F1']:>6}   →  ۲۰۱۸: AP {r['AP']:>6}  F1 {r['F1']:>6}"
        )
    print("=" * 104)

    payload = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "balanced logistic regression (IRLS + L2), numpy",
        "seed": SEED,
        "window": WINDOW,
        "pos_threshold": POS_THRESHOLD,
        "n_boot": n_boot,
        "train_files_2017": ref["files"],
        "n_flows_2017": int(ref["n_flows_2017"]),
        "n_train_windows": int(len(tr)),
        "train_prevalence": float(tr["y"].mean()),
        "ids2018_path": PATH_2018,
        "n_rows_2018": int(meta["n_rows_2018"]),
        "n_test_windows": int(len(te_fix)),
        "test_prevalence": float(te_fix["y"].mean()),
        "ids2018_label_counts": {str(k): int(v) for k, v in meta["label_counts"].items()},
        "segments": SEG_NAMES,
        "segment_bounds": SEG_BOUNDS,
        "segment_window_counts": {
            g: {"n_windows": int(len(s)), "prevalence": float(s["y"].mean())}
            for g, s in te_fix.groupby("__grp")
        },
        "alignment_coverage_before": rep.coverage_before,
        "alignment_coverage_after": rep.coverage_after,
        "empirical_reference": {c: ref["emp_ref"][c].tolist() for c in BF_COLS},
        "benford_theoretical": BENFORD.tolist(),
        "results": results,
    }
    with open(OUT_JSON, "w", encoding="utf8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\nذخیره شد: {OUT_JSON}")


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    cache = CACHE_DEFAULT
    os.makedirs(cache, exist_ok=True)
    n_boot = SMOKE_BOOT or N_BOOT
    t0 = time.time()
    if stage in ("ref", "all"):
        stage_ref(cache)
    if stage in ("train", "all"):
        stage_train(cache)
    if stage in ("test", "all"):
        stage_test(cache)
    if stage in ("eval", "all"):
        stage_eval(cache, n_boot)
    print(f"زمان مرحله «{stage}»: {time.time() - t0:.0f} ثانیه")


if __name__ == "__main__":
    main()


