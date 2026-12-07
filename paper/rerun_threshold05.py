"""rerun_threshold05.py — بازاجرای ارزیابی انتقال با قاعده برچسب‌گذاری خودِ پایان‌نامه.

پایان‌نامه پنجره را وقتی مثبت می‌داند که سهم جریان‌های حمله **بیش از ۵ درصد**
باشد (یعنی دست‌کم ۲۶ جریان از ۵۰۰). اجرای قبلی من آستانه ۵۰ درصد داشت. چون
سهم حمله هر پنجره (`__share`) در کش نگه داشته شده، برچسب‌ها بدون بازخوانی
فایل ۶ گیگابایتی قابل بازتولیدند و فقط ارزیابی دوباره اجرا می‌شود.

خروجی: transfer_2018_results_thr05.json
"""
from __future__ import annotations
import json, os, pickle, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_transfer_2018_merged as M
from schema_align import audit_alignment, normalize_raw_name

CACHE = M.CACHE_DEFAULT
OUT = os.path.join(M.OUT_DIR, "transfer_2018_results_thr05.json")
THR_SHARE = 0.05          # پنجره مثبت = سهم حمله بیش از ۵٪
N_BOOT = 2000


def relabel(d):
    d = d.copy()
    d["y"] = (d["__share"] > THR_SHARE).astype(np.int8)
    return d


def main():
    rng = np.random.default_rng(M.SEED)
    with open(f"{CACHE}/ref.pkl", "rb") as fh:
        ref = pickle.load(fh)
    with open(f"{CACHE}/test_meta.pkl", "rb") as fh:
        meta = pickle.load(fh)
    tr = relabel(pd.read_pickle(f"{CACHE}/train.pkl"))
    te_fix = relabel(pd.read_pickle(f"{CACHE}/test.pkl"))
    print(f"آموزش ۲۰۱۷: {len(tr):,} پنجره، شیوع {tr['y'].mean():.3f}")
    print(f"آزمون ۲۰۱۸: {len(te_fix):,} پنجره، شیوع {te_fix['y'].mean():.3f}\n")

    hdr18 = [normalize_raw_name(c) for c in pd.read_csv(M.PATH_2018, nrows=0).columns]
    hdr17 = [normalize_raw_name(c) for c in
             pd.read_csv(os.path.join(M.DIR_2017, ref["files"][0]), nrows=0).columns]
    rep = audit_alignment(hdr17, hdr18)
    print("ممیزی هم‌ترازی شما:"); print(rep.summary()); print()

    te_bug = te_fix.rename(columns=M.buggy_rename_map(te_fix.columns))
    conditions = [("اصلاح‌شده", te_fix, False), ("با باگ", te_bug, True)]
    results = {}
    for cname, te, zf in conditions:
        results[cname] = {}
        for rname, fn in M.REPRESENTATIONS.items():
            t0 = time.time()
            try:
                results[cname][rname] = M.evaluate(tr, te, fn, zf, rng, N_BOOT)
            except ValueError as e:
                results[cname][rname] = {"error": str(e)}
            print(f"  [{cname}] {rname:<20} {time.time()-t0:5.1f}s", flush=True)

    for cname, _, _ in conditions:
        print("\n" + "=" * 108)
        print(f"### {cname}   (پنجره مثبت = سهم حمله > ۵٪)")
        print("=" * 108)
        print(f"{'بازنمایی':<20}{'#ویژگی':>7}{'صفرشده':>8}{'AP':>7}{'AP CI95':>17}"
              f"{'F1':>7}{'F1 CI95':>17}{'AUC':>7}{'دقت':>7}{'بازخوانی':>9}{'FPR':>7}")
        print("-" * 108)
        for rname in M.REPRESENTATIONS:
            r = results[cname][rname]
            if "error" in r:
                print(f"{rname:<20}  خطا: {r['error']}"); continue
            print(f"{rname:<20}{r['n_features']:>7}{r['n_zero_filled']:>8}{r['AP']:>7}"
                  f"{str(r['AP_CI']):>17}{r['F1']:>7}{str(r['F1_CI']):>17}"
                  f"{r['ROC_AUC']:>7}{r['precision']:>7}{r['recall']:>9}{r['FPR']:>7}")

    print("\n" + "=" * 108)
    print("درون‌دامنه ۲۰۱۷ (leave-one-file-out) در برابر انتقال به ۲۰۱۸:")
    for rname in M.REPRESENTATIONS:
        r = results["اصلاح‌شده"][rname]
        print(f"{rname:<20} ۲۰۱۷: AP {r['in_domain_2017_AP']:>6}  F1 {r['in_domain_2017_F1']:>6}"
              f"   →  ۲۰۱۸: AP {r['AP']:>6}  F1 {r['F1']:>6}")
    print("=" * 108)

    payload = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "برچسب پنجره مطابق پیکربندی منتخب پایان‌نامه: سهم حمله بیش از ۵ درصد",
        "model": "balanced logistic regression (IRLS + L2), numpy",
        "digit_mode": "رقم نخست (یک‌رقمی)",
        "seed": M.SEED, "window": M.WINDOW, "pos_share_threshold": THR_SHARE,
        "n_boot": N_BOOT,
        "n_flows_2017": int(ref["n_flows_2017"]),
        "n_train_windows": int(len(tr)), "train_prevalence": float(tr["y"].mean()),
        "n_rows_2018": int(meta["n_rows_2018"]),
        "n_test_windows": int(len(te_fix)), "test_prevalence": float(te_fix["y"].mean()),
        "ids2018_label_counts": {str(k): int(v) for k, v in meta["label_counts"].items()},
        "segment_window_counts": {
            g: {"n_windows": int(len(s)), "prevalence": float(s["y"].mean()),
                "n_positive": int(s["y"].sum())}
            for g, s in te_fix.groupby("__grp")},
        "alignment_coverage_before": rep.coverage_before,
        "alignment_coverage_after": rep.coverage_after,
        "results": results,
    }
    with open(OUT, "w", encoding="utf8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\nذخیره شد: {OUT}")


if __name__ == "__main__":
    main()
