"""
schema_align.py — هم‌ترازسازی شمای ویژگی میان CICIDS2017 و CSE-CIC-IDS2018

مشکلی که این ماژول حل می‌کند
-----------------------------
در app_unified_experiments_fixed.py خط ۲۸۷۶:

    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0.0)

اگر شمای ستون‌های آموزش و آزمون یکی نباشد، این خط ستون‌های گم‌شده را
بی‌صدا با صفر پر می‌کند. CICIDS2017 نام بلند دارد ("Total Fwd Packets")
و CSE-CIC-IDS2018 نام کوتاه ("Tot Fwd Pkts")، پس در آزمون انتقال
اکثر ویژگی‌ها صفر می‌شوند و مدل روی نویز ارزیابی می‌شود.

این ماژول سه چیز می‌دهد:
  1) نگاشت نام ستون‌ها از شمای ۲۰۱۸ به شمای ۲۰۱۷
  2) audit_alignment() — گزارش تشخیصی: چند ستون هم‌تراز شد، چند تا صفر می‌شد
  3) align_strict() — جانشین امن reindex که در صورت عدم تطابق خطا می‌دهد

هشدار مهم
---------
نگاشت زیر بر پایه نام‌گذاری استاندارد CICFlowMeter در انتشار عمومی
CSE-CIC-IDS2018 نوشته شده است. نسخه‌های بازتوزیع‌شده این مجموعه‌داده
نام‌های متفاوتی دارند. پیش از اتکا به آن، حتماً audit_alignment() را
روی فایل واقعی خودت اجرا کن و خروجی unmapped_test_columns را بخوان.
هرچه در آن فهرست ماند، یعنی نگاشت ناقص است.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd


# ---------------------------------------------------------------------------
# ۱) نگاشت نام ستون: کلید = نام در CSE-CIC-IDS2018، مقدار = نام معادل در CICIDS2017
# ---------------------------------------------------------------------------
IDS2018_TO_IDS2017: Dict[str, str] = {
    "Dst Port": "Destination Port",
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk",
    "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk",
    "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
    # این‌ها در دو شما یکسان‌اند و فقط برای کامل بودن مستند شده‌اند:
    # Flow Duration, Flow IAT Mean/Std/Max/Min, Fwd IAT Mean/Std/Max/Min,
    # Bwd IAT Mean/Std/Max/Min, Fwd/Bwd PSH Flags, Fwd/Bwd URG Flags,
    # Down/Up Ratio, Active Mean/Std/Max/Min, Idle Mean/Std/Max/Min, Label
}

# پسوندهایی که کد تجمیع پنجره به نام ستون خام اضافه می‌کند
# (از app_unified_experiments_fixed.py خطوط ۲۵۲۲–۲۵۲۳)
AGG_SUFFIXES: Tuple[str, ...] = (
    "_mean", "_std", "_min", "_max", "_median", "_sum", "_q90", "_count", "_nunique",
)

# الگوی نام ویژگی‌های بنفورد (خطوط ۲۵۸۵–۲۶۰۴)
_BF_PREFIX = "bf_"
_BF_SUFFIX_RE = re.compile(
    r"_(score|mad|ks|kl|chi2|p|n_valid|chi2_reliable|entropy|d\d{1,2})$"
)


def normalize_raw_name(name: str) -> str:
    """فاصله‌های اضافی را حذف و فاصله‌های داخلی را یکدست می‌کند."""
    return re.sub(r"\s+", " ", str(name)).strip()


def _split_agg(col: str) -> Tuple[str, str]:
    """نام تجمیعی را به (ستون خام، پسوند) تجزیه می‌کند."""
    for suf in sorted(AGG_SUFFIXES, key=len, reverse=True):
        if col.endswith(suf):
            return col[: -len(suf)], suf
    return col, ""


def _split_benford(col: str) -> Tuple[str, str] | None:
    """نام ویژگی بنفورد را به (ستون خام، پسوند) تجزیه می‌کند، یا None."""
    if not col.startswith(_BF_PREFIX):
        return None
    body = col[len(_BF_PREFIX):]
    m = _BF_SUFFIX_RE.search(body)
    if not m:
        return body, ""
    return body[: m.start()], m.group(0)


def translate_feature_name(col: str, mapping: Dict[str, str]) -> str:
    """
    یک نام ویژگی مشتق‌شده را از شمای ۲۰۱۸ به شمای ۲۰۱۷ ترجمه می‌کند.
    هم ویژگی‌های تجمیعی (X_mean) و هم ویژگی‌های بنفورد (bf_X_mad) را می‌فهمد.
    """
    col = normalize_raw_name(col)

    bf = _split_benford(col)
    if bf is not None:
        raw, suffix = bf
        raw_norm = normalize_raw_name(raw)
        # ممکن است خودِ raw یک نام تجمیعی باشد
        base, agg = _split_agg(raw_norm)
        translated = mapping.get(base, base)
        return f"{_BF_PREFIX}{translated}{agg}{suffix}"

    base, agg = _split_agg(col)
    translated = mapping.get(base, base)
    return f"{translated}{agg}"


# ---------------------------------------------------------------------------
# ۲) گزارش تشخیصی
# ---------------------------------------------------------------------------
@dataclass
class AlignmentReport:
    n_train_cols: int
    n_test_cols: int
    matched_before: List[str] = field(default_factory=list)
    matched_after: List[str] = field(default_factory=list)
    zero_filled_before: List[str] = field(default_factory=list)
    zero_filled_after: List[str] = field(default_factory=list)
    unmapped_test_columns: List[str] = field(default_factory=list)

    @property
    def coverage_before(self) -> float:
        return len(self.matched_before) / max(self.n_train_cols, 1)

    @property
    def coverage_after(self) -> float:
        return len(self.matched_after) / max(self.n_train_cols, 1)

    def summary(self) -> str:
        lines = [
            "=" * 66,
            "گزارش هم‌ترازی شمای ویژگی (آموزش ۲۰۱۷ ← آزمون ۲۰۱۸)",
            "=" * 66,
            f"تعداد ستون آموزش : {self.n_train_cols}",
            f"تعداد ستون آزمون : {self.n_test_cols}",
            "",
            "--- پیش از هم‌ترازسازی (وضعیت فعلی کد) ---",
            f"ستون‌های منطبق      : {len(self.matched_before)} "
            f"({self.coverage_before:6.1%} از فضای ویژگی)",
            f"ستون‌های صفرشده     : {len(self.zero_filled_before)}",
            "",
            "--- پس از هم‌ترازسازی ---",
            f"ستون‌های منطبق      : {len(self.matched_after)} "
            f"({self.coverage_after:6.1%} از فضای ویژگی)",
            f"ستون‌های صفرشده     : {len(self.zero_filled_after)}",
        ]
        if self.zero_filled_after:
            lines += [
                "",
                "ستون‌هایی که هنوز صفر می‌شوند (باید بررسی شوند):",
            ]
            lines += [f"    - {c}" for c in self.zero_filled_after[:40]]
            if len(self.zero_filled_after) > 40:
                lines.append(f"    ... و {len(self.zero_filled_after) - 40} مورد دیگر")
        if self.unmapped_test_columns:
            lines += [
                "",
                "ستون‌های آزمون که در نگاشت نبودند (نگاشت را کامل کن):",
            ]
            lines += [f"    - {c}" for c in self.unmapped_test_columns[:40]]
            if len(self.unmapped_test_columns) > 40:
                lines.append(f"    ... و {len(self.unmapped_test_columns) - 40} مورد دیگر")
        lines.append("=" * 66)
        return "\n".join(lines)


def audit_alignment(
    train_columns: Sequence[str],
    test_columns: Sequence[str],
    mapping: Dict[str, str] | None = None,
) -> AlignmentReport:
    """
    بدون تغییر دادن داده، گزارش می‌دهد که reindex فعلی چه چیزی را صفر می‌کند
    و هم‌ترازسازی چقدر آن را جبران می‌کند.

    این تابع را اول اجرا کن. اگر coverage_before پایین باشد،
    نتایج انتقال فعلی بی‌اعتبارند.
    """
    mapping = IDS2018_TO_IDS2017 if mapping is None else mapping

    tr = [normalize_raw_name(c) for c in train_columns]
    te = [normalize_raw_name(c) for c in test_columns]
    tr_set, te_set = set(tr), set(te)

    matched_before = sorted(tr_set & te_set)
    zero_before = sorted(tr_set - te_set)

    te_translated = {translate_feature_name(c, mapping) for c in te}
    matched_after = sorted(tr_set & te_translated)
    zero_after = sorted(tr_set - te_translated)

    # ستون‌های خام آزمون که در نگاشت نیستند و در شمای آموزش هم پیدا نمی‌شوند
    unmapped: List[str] = []
    for c in te:
        bf = _split_benford(c)
        raw = bf[0] if bf is not None else c
        base, _ = _split_agg(normalize_raw_name(raw))
        if base not in mapping and base not in {
            _split_agg(_split_benford(t)[0] if _split_benford(t) else t)[0] for t in tr
        }:
            unmapped.append(base)

    return AlignmentReport(
        n_train_cols=len(tr_set),
        n_test_cols=len(te_set),
        matched_before=matched_before,
        matched_after=matched_after,
        zero_filled_before=zero_before,
        zero_filled_after=zero_after,
        unmapped_test_columns=sorted(set(unmapped)),
    )


# ---------------------------------------------------------------------------
# ۳) هم‌ترازسازی و جانشین امن reindex
# ---------------------------------------------------------------------------
def harmonize_raw_frame(
    df: pd.DataFrame,
    mapping: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    نام ستون‌های خام یک دیتافریم ۲۰۱۸ را به شمای ۲۰۱۷ برمی‌گرداند.
    این را **پیش از** پنجره‌بندی و استخراج ویژگی صدا بزن، تا همه نام‌های
    مشتق‌شده از ابتدا هم‌تراز ساخته شوند. این مسیر بر align_strict ترجیح دارد.
    """
    mapping = IDS2018_TO_IDS2017 if mapping is None else mapping
    out = df.copy()
    out.columns = [
        mapping.get(normalize_raw_name(c), normalize_raw_name(c)) for c in out.columns
    ]
    return out


def align_strict(
    X_test: pd.DataFrame,
    train_columns: Sequence[str],
    mapping: Dict[str, str] | None = None,
    max_zero_fill_ratio: float = 0.02,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    جانشین امن این خط:
        X_te = X_te.reindex(columns=X_tr.columns, fill_value=0.0)

    تفاوت‌ها:
      * ابتدا نام ستون‌ها را ترجمه می‌کند
      * اگر سهم ستون‌های صفرشده از max_zero_fill_ratio بیشتر شود، خطا می‌دهد
        به‌جای اینکه بی‌صدا ادامه دهد
      * گزارش می‌دهد چه چیزی صفر شد

    max_zero_fill_ratio=0.02 یعنی حداکثر ۲ درصد ستون‌ها اجازه دارند
    صفر شوند. برای آزمون انتقالی که ادعای علمی روی آن بنا می‌شود،
    مقدار درست عملاً صفر است.
    """
    mapping = IDS2018_TO_IDS2017 if mapping is None else mapping
    tr = [normalize_raw_name(c) for c in train_columns]

    X = X_test.copy()
    X.columns = [translate_feature_name(c, mapping) for c in X.columns]
    X = X.loc[:, ~X.columns.duplicated(keep="first")]

    missing = [c for c in tr if c not in set(X.columns)]
    ratio = len(missing) / max(len(tr), 1)

    if verbose:
        print(
            f"[align_strict] {len(tr) - len(missing)}/{len(tr)} ستون هم‌تراز شد "
            f"({1 - ratio:.1%})؛ {len(missing)} ستون صفر می‌شود."
        )
        if missing:
            print("[align_strict] نمونه ستون‌های صفرشده: " + ", ".join(missing[:10]))

    if ratio > max_zero_fill_ratio:
        raise ValueError(
            f"هم‌ترازی شمای ویژگی ناکافی است: {len(missing)} از {len(tr)} ستون "
            f"({ratio:.1%}) در داده آزمون وجود ندارد و با صفر پر می‌شد.\n"
            f"سقف مجاز {max_zero_fill_ratio:.1%} است.\n"
            f"نمونه ستون‌های گم‌شده: {missing[:15]}\n"
            "نگاشت IDS2018_TO_IDS2017 را کامل کن، یا harmonize_raw_frame() را "
            "پیش از استخراج ویژگی روی داده خام صدا بزن.\n"
            "ادامه دادن با این وضعیت، نتیجه آزمون انتقال را بی‌اعتبار می‌کند."
        )

    return X.reindex(columns=tr, fill_value=0.0)


# ---------------------------------------------------------------------------
# اجرای مستقل برای تشخیص سریع روی هدر فایل‌ها
# ---------------------------------------------------------------------------
def _read_header(path: str) -> List[str]:
    return list(pd.read_csv(path, nrows=0).columns)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="گزارش هم‌ترازی شمای ستون میان یک فایل ۲۰۱۷ و یک فایل ۲۰۱۸"
    )
    ap.add_argument("train_csv", help="مسیر یک فایل CICIDS2017")
    ap.add_argument("test_csv", help="مسیر یک فایل CSE-CIC-IDS2018")
    args = ap.parse_args()

    tr_cols = _read_header(args.train_csv)
    te_cols = _read_header(args.test_csv)

    rep = audit_alignment(tr_cols, te_cols)
    print(rep.summary())

    if rep.coverage_before < 0.9:
        print(
            "\nنتیجه: با کد فعلی، بخش بزرگی از ویژگی‌ها در آزمون انتقال صفر "
            "می‌شوند. اعداد اسلاید ۲۱ باید پس از اصلاح بازتولید شوند."
        )
