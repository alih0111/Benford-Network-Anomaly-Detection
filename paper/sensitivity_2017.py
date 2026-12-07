"""sensitivity_2017.py — حساسیت نتیجه درون‌دامنه CICIDS2017 به آستانه برچسب پنجره.

پایان‌نامه سه هدف را تعریف کرده است: سهم حمله به‌طور سخت‌گیرانه بیش از ۰، ۱ یا ۵
درصد؛ در پنجره ۵۰۰جریانی یعنی دست‌کم ۱، ۶ و ۲۶ جریان حمله. پیکربندی منتخب «بیش از ۵
درصد» است و آزمون انتقال ۲۰۱۸ فقط با همین آستانه منتخب اجرا می‌شود و دست‌نخورده
می‌ماند؛ این اسکریپت هیچ‌چیزی از ۲۰۱۸ را لمس نمی‌کند.

پروتکل: پنج فولد منبع‌محور روی ۲۰۱۷، پیش‌بینی خارج از فولد برای هر پنجره، رگرسیون
لجستیک متوازن (numpy/IRLS)، بوت‌استرپ خوشه‌ای فایل‌محور با ۲٬۰۰۰ بازنمونه، و بوت‌استرپ
جفتی برای اختلاف AP نسبت به خط پایه. آستانه تصمیم از همان پیش‌بینی‌های خارج از فولد و
با بیشینه‌سازی F1 انتخاب می‌شود (بند تفکیک تساوی: precision سپس نزدیکی به ۰٫۵)؛ چون
این قاعده برای هر پنج بازنمایی و هر سه آستانه یکسان است، مقایسه منصفانه می‌ماند، اما
F1 گزارش‌شده کمی خوش‌بین است. AP آستانه‌آزاد است و از این موضوع مصون می‌ماند.

اجرا:  python3 sensitivity_2017.py <آستانه>      مثلاً 0.0 یا 0.01 یا 0.05
خروجی: sensitivity_2017_thr{tag}.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_transfer_2018_merged as M  # noqa: E402

CACHE = M.CACHE_DEFAULT
N_BOOT = 2000
N_FOLDS = 5
ANCHOR = "ترکیبی نظری"
BASELINE = "خط پایه"


def pick_threshold(y: np.ndarray, s: np.ndarray) -> float:
    cand = np.unique(np.quantile(s, np.linspace(0.005, 0.995, 300)))
    best, key = 0.5, (-1.0, -1.0, -1.0)
    for t in cand:
        f1, prec, _, _ = M.prf1(y, s, t)
        k = (round(f1, 6), round(prec, 6), -abs(t - 0.5))
        if k > key:
            best, key = float(t), k
    return best


def oof_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """پیش‌بینی خارج از فولد؛ جایگذاری و مقیاس‌بندی فقط روی بخش آموزش هر فولد."""
    oof = np.full(len(y), np.nan)
    for tr_i, va_i in M.group_kfold(groups, N_FOLDS):
        if y[tr_i].sum() == 0 or y[va_i].sum() == 0:
            continue
        mu, sd = X[tr_i].mean(0), X[tr_i].std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        beta = M.fit_logreg((X[tr_i] - mu) / sd, y[tr_i])
        oof[va_i] = M.predict(beta, (X[va_i] - mu) / sd)
    return oof


def main(thr_share: float) -> None:
    tag = f"{thr_share:.4f}".rstrip("0").rstrip(".").replace(".", "p") or "0"
    out_path = os.path.join(M.OUT_DIR, f"sensitivity_2017_thr{tag}.json")

    d = pd.read_pickle(f"{CACHE}/train.pkl")
    y = (d["__share"] > thr_share).to_numpy().astype(np.int8)
    groups = d["__grp"].to_numpy()
    min_flows = int(np.floor(thr_share * 500)) + 1
    print(f"آستانه: سهم حمله > {thr_share:.2%}  (دست‌کم {min_flows} جریان از ۵۰۰)")
    print(f"۲۰۱۷: {len(d):,} پنجره، {len(np.unique(groups))} فایل منبع، "
          f"شیوع {y.mean():.4f}", flush=True)

    scores, thrs, payload = {}, {}, {}
    for name, fn in M.REPRESENTATIONS.items():
        t0 = time.time()
        X = np.nan_to_num(d[fn(d)].to_numpy(dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        oof = oof_scores(X, y, groups)
        m = np.isfinite(oof)
        t = pick_threshold(y[m], oof[m])
        f1, prec, rec, fpr = M.prf1(y[m], oof[m], t)
        ap = M.average_precision(y[m], oof[m])
        auc = M.roc_auc(y[m], oof[m])
        rng = np.random.default_rng(M.SEED)
        (ap_lo, ap_hi), (f1_lo, f1_hi) = M.clustered_bootstrap(
            y[m], oof[m], groups[m], t, N_BOOT, rng)
        scores[name], thrs[name] = oof, t
        payload[name] = {
            "n_features": int(X.shape[1]), "threshold": round(t, 4),
            "AP": round(ap, 3), "AP_CI": [round(ap_lo, 3), round(ap_hi, 3)],
            "F1": round(f1, 3), "F1_CI": [round(f1_lo, 3), round(f1_hi, 3)],
            "ROC_AUC": round(auc, 3), "precision": round(prec, 3),
            "recall": round(rec, 3), "FPR": round(fpr, 3),
        }
        print(f"  {name:<20} {time.time()-t0:6.1f}s  AP {ap:.3f}  F1 {f1:.3f}  "
              f"AUC {auc:.3f}  P {prec:.3f}  R {rec:.3f}  FPR {fpr:.3f}", flush=True)

    # ---------------- بوت‌استرپ جفتی: اختلاف AP نسبت به خط پایه ----------------
    rng = np.random.default_rng(M.SEED)
    names = list(M.REPRESENTATIONS)
    m = np.all([np.isfinite(scores[n]) for n in names], axis=0)
    yy_all, gg = y[m], groups[m]
    uniq = np.unique(gg)
    idx_by = {u: np.flatnonzero(gg == u) for u in uniq}
    boot = {n: [] for n in names}
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[u] for u in pick])
        yy = yy_all[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        for n in names:
            boot[n].append(M.average_precision(yy, scores[n][m][ii]))
    boot = {n: np.asarray(v) for n, v in boot.items()}
    paired = {}
    for n in names:
        if n == BASELINE:
            continue
        dif = boot[n] - boot[BASELINE]
        paired[n] = {
            "dAP_vs_baseline": round(float(np.mean(dif)), 3),
            "CI95": [round(float(np.percentile(dif, 2.5)), 3),
                     round(float(np.percentile(dif, 97.5)), 3)],
            "win_rate": round(float((dif > 0).mean()), 3),
        }
        print(f"  ΔAP {n:<18} نسبت به خط پایه {paired[n]['dAP_vs_baseline']:+.3f}  "
              f"CI95 [{paired[n]['CI95'][0]:+.3f}, {paired[n]['CI95'][1]:+.3f}]  "
              f"برد {paired[n]['win_rate']:.1%}", flush=True)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "dataset": "CICIDS2017 (درون‌دامنه، خارج از فولد)",
            "note": "آزمون انتقال ۲۰۱۸ فقط با آستانه منتخب بیش از ۵٪ اجرا شده و "
                    "این تحلیل حساسیت آن را تغییر نمی‌دهد.",
            "pos_share_threshold": thr_share, "min_attack_flows": min_flows,
            "n_windows": int(len(d)), "n_source_files": int(len(np.unique(groups))),
            "prevalence": round(float(y.mean()), 4), "n_folds": N_FOLDS,
            "n_boot": N_BOOT, "model": "رگرسیون لجستیک متوازن (numpy/IRLS)",
            "results": payload, "paired_vs_baseline": paired,
        }, fh, ensure_ascii=False, indent=2)
    print("نوشته شد:", out_path)


if __name__ == "__main__":
    main(float(sys.argv[1]))
