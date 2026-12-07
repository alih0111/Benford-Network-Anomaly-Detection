"""بوت‌استرپ جفتی و تفکیک روزانه با قاعده برچسب‌گذاری پایان‌نامه (سهم حمله > ۵٪)."""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_transfer_2018_merged as M
from paired_compare_thr05_helper import fit_and_score

CACHE = M.CACHE_DEFAULT
OUT = os.path.join(M.OUT_DIR, "transfer_2018_paired_thr05.json")
N_BOOT, ANCHOR, THR_SHARE = 4000, "ترکیبی نظری", 0.05


def relabel(d):
    d = d.copy(); d["y"] = (d["__share"] > THR_SHARE).astype(np.int8); return d


def main():
    rng = np.random.default_rng(M.SEED)
    tr = relabel(pd.read_pickle(f"{CACHE}/train.pkl"))
    te = relabel(pd.read_pickle(f"{CACHE}/test.pkl"))
    y, g = te["y"].to_numpy(), te["__grp"].to_numpy()

    scores, thrs = {}, {}
    for name, fn in M.REPRESENTATIONS.items():
        scores[name], thrs[name] = fit_and_score(tr, te, fn)
        print(f"  برازش {name}  (آستانه {thrs[name]:.4f})", flush=True)

    uniq = np.unique(g)
    idx_by = {u: np.flatnonzero(g == u) for u in uniq}
    names = list(M.REPRESENTATIONS)
    boot_ap = {n: [] for n in names}; boot_f1 = {n: [] for n in names}
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[u] for u in pick])
        yy = y[ii]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        for n in names:
            ss = scores[n][ii]
            boot_ap[n].append(M.average_precision(yy, ss))
            boot_f1[n].append(M.prf1(yy, ss, thrs[n])[0])
    boot_ap = {n: np.array(v) for n, v in boot_ap.items()}
    boot_f1 = {n: np.array(v) for n, v in boot_f1.items()}
    n_eff = len(boot_ap[ANCHOR])

    out = {"anchor": ANCHOR, "pos_share_threshold": THR_SHARE,
           "n_clusters": int(len(uniq)), "n_boot_effective": int(n_eff),
           "thresholds": {n: round(float(thrs[n]), 5) for n in names},
           "comparisons": {}}
    print("\n" + "=" * 92)
    print(f"بوت‌استرپ جفتی خوشه‌ای — مرجع «{ANCHOR}» — پنجره مثبت = سهم حمله > ۵٪")
    print(f"تعداد خوشه: {len(uniq)}   تکرار مؤثر: {n_eff}")
    print("=" * 92)
    print(f"{'در برابر':<20}{'ΔAP':>8}{'ΔAP CI95':>20}{'برد٪':>7}"
          f"{'ΔF1':>8}{'ΔF1 CI95':>20}{'برد٪':>7}")
    print("-" * 92)
    for n in names:
        if n == ANCHOR: continue
        dap = boot_ap[ANCHOR] - boot_ap[n]; df1 = boot_f1[ANCHOR] - boot_f1[n]
        rec = {"delta_AP_mean": round(float(dap.mean()), 3),
               "delta_AP_CI": [round(float(np.percentile(dap, 2.5)), 3),
                               round(float(np.percentile(dap, 97.5)), 3)],
               "win_rate_AP": round(float((dap > 0).mean()), 3),
               "delta_F1_mean": round(float(df1.mean()), 3),
               "delta_F1_CI": [round(float(np.percentile(df1, 2.5)), 3),
                               round(float(np.percentile(df1, 97.5)), 3)],
               "win_rate_F1": round(float((df1 > 0).mean()), 3)}
        out["comparisons"][n] = rec
        print(f"{n:<20}{rec['delta_AP_mean']:>8}{str(rec['delta_AP_CI']):>20}"
              f"{rec['win_rate_AP']:>7}{rec['delta_F1_mean']:>8}"
              f"{str(rec['delta_F1_CI']):>20}{rec['win_rate_F1']:>7}")

    # مقایسه جفتی مهم دیگر: خط پایه در برابر «فقط بنفورد» و ارقام خام در برابر نظری
    print("\nمقایسه جفتی همه بازنمایی‌ها با خط پایه (ΔAP):")
    for n in names:
        if n == "خط پایه": continue
        d = boot_ap[n] - boot_ap["خط پایه"]
        ci = [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
        out.setdefault("vs_baseline", {})[n] = {
            "delta_AP_mean": round(float(d.mean()), 3), "delta_AP_CI": ci,
            "win_rate_AP": round(float((d > 0).mean()), 3)}
        print(f"  {n:<20} +{d.mean():.3f}  {ci}  برد {100*(d>0).mean():.1f}٪")

    print("\n" + "=" * 92)
    print("AP به تفکیک قطعه‌روز")
    print("=" * 92)
    print(f"{'قطعه‌روز':<40}" + "".join(f"{n[:14]:>15}" for n in names))
    print("-" * 92)
    per_day = {}
    for u in uniq:
        ii = idx_by[u]
        if y[ii].sum() == 0 or y[ii].sum() == len(ii):
            print(f"{u:<40}{'— تک‌کلاسه، حذف —':>40}"); continue
        row = {n: round(M.average_precision(y[ii], scores[n][ii]), 3) for n in names}
        per_day[u] = row
        print(f"{u:<40}" + "".join(f"{row[n]:>15}" for n in names))
    out["per_day_AP"] = per_day
    print("=" * 92)
    with open(OUT, "w", encoding="utf8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"\nذخیره شد: {OUT}")


if __name__ == "__main__":
    main()
