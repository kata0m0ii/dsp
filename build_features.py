# -*- coding: utf-8 -*-
"""
Home Credit feature engineering
輸入：dataset/ 下的 8 個原始 CSV
輸出：
  dataset/home_credit_aggregated_train.parquet
  dataset/home_credit_aggregated_test.parquet
  dataset/feature_manifest.csv

注意：
1. 所有歷史資料只在 SK_ID_CURR 層級彙整後才合併回主表。
2. Bureau Balance 的 12 個月窗口先在 MONTHS_BALANCE 層級篩選，
   不會錯把 DAYS_CREDIT 當成月狀態的時間窗口。
3. Installments 未付款列保留為未付款，不會被當成準時付款。
"""

from pathlib import Path
import gc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("default")

DATA_DIR = Path("./dataset")
OUTPUT_TRAIN = DATA_DIR / "home_credit_aggregated_train.parquet"
OUTPUT_TEST = DATA_DIR / "home_credit_aggregated_test.parquet"
OUTPUT_APP_TRAIN = DATA_DIR / "home_credit_application_only_train.parquet"
OUTPUT_APP_TEST = DATA_DIR / "home_credit_application_only_test.parquet"
MANIFEST_PATH = DATA_DIR / "feature_manifest.csv"

# 月份窗口定義：包含 MONTHS_BALANCE=0 的最近六個月，即 -5,-4,-3,-2,-1,0。
MONTH_WINDOW_6M_MIN = -5
# 最近 12 個月，包含 MONTHS_BALANCE=0，因此使用 -11..0 共 12 個月。
MONTH_WINDOW_12M_MIN = -11
DAY_WINDOW_12M_MIN = -365

CSV_FILES = [
    "application_train.csv", "application_test.csv", "bureau.csv",
    "bureau_balance.csv", "previous_application.csv",
    "POS_CASH_balance.csv", "credit_card_balance.csv",
    "installments_payments.csv",
]


def require_files():
    missing = [str(DATA_DIR / f) for f in CSV_FILES if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            "找不到以下原始資料檔，請確認八個 CSV 都放在 ./dataset/：\n" +
            "\n".join(missing)
        )


def read_csv(name, **kwargs):
    path = DATA_DIR / name
    print(f"[讀取] {path}")
    return pd.read_csv(path, **kwargs)


def safe_divide(numerator, denominator):
    """分母為 0 或缺失時回傳 NaN；不使用 epsilon 製造極端比例。"""
    den = denominator.replace(0, np.nan)
    return numerator / den


def reduce_memory(df):
    """只縮小數值欄位型別，不改變類別欄位內容。"""
    for col in df.select_dtypes(include=["int64"]).columns:
        cmin, cmax = df[col].min(), df[col].max()
        if pd.isna(cmin) or pd.isna(cmax):
            continue
        if cmin >= np.iinfo(np.int32).min and cmax <= np.iinfo(np.int32).max:
            df[col] = df[col].astype(np.int32)
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def aggregate_table(df, group_var, prefix, categorical_max_levels=20):
    """
    將一張歷史表彙整到 group_var 層級。

    數值欄位：
      - mean/max/min/std：一般數值欄位
      - sum：僅針對 AMT_、CNT_、SK_DPD 等具加總意義的欄位
      - count：非缺失值筆數
    類別欄位：
      - 只對類別數量 <= categorical_max_levels 的欄位做 one-hot 比例/次數
      - 額外將缺失視為一個類別
    不會對 SK_ID 欄位做統計。
    """
    if group_var not in df.columns:
        raise KeyError(f"{prefix}: 找不到分組欄位 {group_var}")

    work = df.copy()
    work = work.drop(columns=[
        c for c in work.columns
        if c != group_var and ("SK_ID" in c or c.endswith("_ID"))
    ], errors="ignore")

    numeric_cols = [
        c for c in work.select_dtypes(include=[np.number]).columns
        if c != group_var
    ]
    categorical_cols = [
        c for c in work.select_dtypes(include=["object", "category", "bool"]).columns
        if c != group_var
    ]

    pieces = []

    # 每個 group 的原始記錄數量，和各欄位非缺失 count 不同。
    row_count = work.groupby(group_var, observed=True).size().rename(
        f"{prefix}_RECORD_COUNT"
    ).to_frame()
    pieces.append(row_count)

    if numeric_cols:
        grouped = work.groupby(group_var, observed=True)[numeric_cols]
        mean_df = grouped.mean().add_prefix(f"{prefix}_").add_suffix("_MEAN")
        max_df = grouped.max().add_prefix(f"{prefix}_").add_suffix("_MAX")
        min_df = grouped.min().add_prefix(f"{prefix}_").add_suffix("_MIN")
        std_df = grouped.std().add_prefix(f"{prefix}_").add_suffix("_STD")
        count_df = grouped.count().add_prefix(f"{prefix}_").add_suffix("_COUNT")
        pieces.extend([mean_df, max_df, min_df, std_df, count_df])

        sum_cols = [
            c for c in numeric_cols
            if c.startswith(("AMT_", "CNT_")) or c in ("SK_DPD", "SK_DPD_DEF")
        ]
        if sum_cols:
            sum_df = work.groupby(group_var, observed=True)[sum_cols].sum(min_count=1)
            sum_df = sum_df.add_prefix(f"{prefix}_").add_suffix("_SUM")
            pieces.append(sum_df)

    if categorical_cols:
        cat = work[categorical_cols].copy()
        eligible = [
            c for c in categorical_cols
            if cat[c].nunique(dropna=True) <= categorical_max_levels
        ]
        for col in eligible:
            # 明確保留缺失類別，避免 dummy_na=False 把缺失資訊消失。
            values = cat[col].astype("string").fillna("__MISSING__")
            dummies = pd.get_dummies(values, prefix=f"{prefix}_{col}", dtype=np.uint8)
            dummies[group_var] = work[group_var].to_numpy()
            grouped_dummy = dummies.groupby(group_var, observed=True).sum()
            totals = grouped_dummy.sum(axis=1).replace(0, np.nan)
            proportions = grouped_dummy.div(totals, axis=0)
            grouped_dummy.columns = [f"{c}_COUNT" for c in grouped_dummy.columns]
            proportions.columns = [f"{c}_RATIO" for c in proportions.columns]
            pieces.extend([grouped_dummy, proportions])

    result = pd.concat(pieces, axis=1).reset_index()
    if result[group_var].duplicated().any():
        raise AssertionError(f"{prefix}: 聚合後 {group_var} 仍有重複值")
    return result


def merge_features(base, features, key="SK_ID_CURR", name="feature"):
    """安全 left join：檢查右表唯一性且保證主表列數不變。"""
    if key not in base.columns or key not in features.columns:
        raise KeyError(f"{name}: merge key {key} 不存在")
    if features[key].duplicated().any():
        raise AssertionError(f"{name}: 右側特徵表的 {key} 不唯一")
    before = len(base)
    out = base.merge(features, on=key, how="left", validate="one_to_one")
    if len(out) != before:
        raise AssertionError(f"{name}: merge 後列數改變 {before} -> {len(out)}")
    return out


def build_main_tables():
    train = read_csv("application_train.csv")
    test = read_csv("application_test.csv")

    if train["SK_ID_CURR"].duplicated().any() or test["SK_ID_CURR"].duplicated().any():
        raise AssertionError("application_train/test 的 SK_ID_CURR 必須唯一")
    if "TARGET" not in train.columns:
        raise KeyError("application_train.csv 缺少 TARGET")
    if "TARGET" in test.columns:
        test = test.drop(columns=["TARGET"])

    # 365243 是 DAYS_EMPLOYED 欄位的特殊編碼，不可對所有欄位全域替換。
    for frame in (train, test):
        if "DAYS_EMPLOYED" in frame.columns:
            frame["DAYS_EMPLOYED_ANOM"] = (
                frame["DAYS_EMPLOYED"] == 365243
            ).astype("int8")
            frame["DAYS_EMPLOYED"] = frame["DAYS_EMPLOYED"].replace(365243, np.nan)

    return train, test


def build_bureau_features():
    bureau = read_csv("bureau.csv")
    # 這些是日期/時間差欄位；365243 在此代表特殊缺失編碼，不應全表盲目替換。
    for col in ["DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT"]:
        if col in bureau.columns:
            bureau[col] = bureau[col].replace(365243, np.nan)
    bb = read_csv("bureau_balance.csv")

    # 全期間月狀態聚合。
    bb_all = aggregate_table(bb, "SK_ID_BUREAU", "BB_ALL")

    # 最近 12 個月的月狀態：先依 MONTHS_BALANCE 篩選，再聚合。
    bb_recent = bb.loc[bb["MONTHS_BALANCE"] >= MONTH_WINDOW_12M_MIN].copy()
    bb_12m = aggregate_table(bb_recent, "SK_ID_BUREAU", "BB_12M")

    bureau = bureau.merge(bb_all, on="SK_ID_BUREAU", how="left", validate="one_to_one")
    bureau = bureau.merge(bb_12m, on="SK_ID_BUREAU", how="left", validate="one_to_one")
    del bb, bb_all, bb_recent, bb_12m
    gc.collect()

    # 這裡的 12M 是「最近 365 天內開立/起始的 bureau 記錄」，
    # 和上面的 BB_12M（月狀態窗口）是兩個不同概念。
    bureau_recent_credit = bureau.loc[bureau["DAYS_CREDIT"] >= DAY_WINDOW_12M_MIN].copy()

    all_features = aggregate_table(bureau, "SK_ID_CURR", "BUREAU_ALL")
    recent_features = aggregate_table(
        bureau_recent_credit, "SK_ID_CURR", "BUREAU_CREDIT_OPENED_12M"
    )
    del bureau, bureau_recent_credit
    gc.collect()
    return all_features, recent_features


def build_previous_features():
    prev = read_csv("previous_application.csv")
    special_day_cols = [
        "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"
    ]
    for col in special_day_cols:
        if col in prev.columns:
            prev[col] = prev[col].replace(365243, np.nan)

    if {"AMT_APPLICATION", "AMT_CREDIT"}.issubset(prev.columns):
        prev["APP_CREDIT_DIFF"] = prev["AMT_APPLICATION"] - prev["AMT_CREDIT"]
        prev["APP_CREDIT_RATIO"] = safe_divide(
            prev["AMT_APPLICATION"], prev["AMT_CREDIT"]
        )

    all_features = aggregate_table(prev, "SK_ID_CURR", "PREV_ALL")
    recent = prev.loc[prev["DAYS_DECISION"] >= DAY_WINDOW_12M_MIN].copy()
    recent_features = aggregate_table(recent, "SK_ID_CURR", "PREV_DECISION_12M")
    del prev, recent
    gc.collect()
    return all_features, recent_features


def build_installment_features():
    ins = read_csv("installments_payments.csv")

    paid = ins["DAYS_ENTRY_PAYMENT"].notna()
    raw_dpd = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]

    ins["IS_PAID"] = paid.astype("int8")
    ins["IS_UNPAID"] = (~paid).astype("int8")
    # clip 不會把 NaN 轉成 0；未付款列仍然是 NaN。
    ins["DPD"] = raw_dpd.clip(lower=0)
    ins["IS_LATE"] = ((raw_dpd > 0) & paid).astype("int8")
    ins["IS_LATE_AMONG_PAID"] = np.where(paid, (raw_dpd > 0).astype("int8"), np.nan)

    if {"AMT_PAYMENT", "AMT_INSTALMENT"}.issubset(ins.columns):
        ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
        ins["PAYMENT_RATIO"] = safe_divide(
            ins["AMT_PAYMENT"], ins["AMT_INSTALMENT"]
        )

    all_features = aggregate_table(ins, "SK_ID_CURR", "INS_ALL")
    recent = ins.loc[ins["DAYS_INSTALMENT"] >= DAY_WINDOW_12M_MIN].copy()
    recent_features = aggregate_table(recent, "SK_ID_CURR", "INS_DUE_12M")
    del ins, recent
    gc.collect()
    return all_features, recent_features


def build_pos_features():
    pos = read_csv("POS_CASH_balance.csv")
    pos["POS_IS_LATE"] = (pos["SK_DPD"] > 0).astype("int8")
    if {"CNT_INSTALMENT_FUTURE", "CNT_INSTALMENT"}.issubset(pos.columns):
        pos["POS_REMAINING_RATIO"] = safe_divide(
            pos["CNT_INSTALMENT_FUTURE"], pos["CNT_INSTALMENT"]
        )

    all_features = aggregate_table(pos, "SK_ID_CURR", "POS_ALL")
    recent = pos.loc[pos["MONTHS_BALANCE"] >= MONTH_WINDOW_6M_MIN].copy()
    recent_features = aggregate_table(recent, "SK_ID_CURR", "POS_MONTH_6M")
    del pos, recent
    gc.collect()
    return all_features, recent_features


def build_credit_card_features():
    cc = read_csv("credit_card_balance.csv")
    if {"AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"}.issubset(cc.columns):
        cc["CC_UTILIZATION"] = safe_divide(
            cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"]
        )
    if {"AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT"}.issubset(cc.columns):
        cc["CC_ATM_DRAWING_RATIO"] = safe_divide(
            cc["AMT_DRAWINGS_ATM_CURRENT"], cc["AMT_DRAWINGS_CURRENT"]
        )

    all_features = aggregate_table(cc, "SK_ID_CURR", "CC_ALL")
    recent = cc.loc[cc["MONTHS_BALANCE"] >= MONTH_WINDOW_6M_MIN].copy()
    recent_features = aggregate_table(recent, "SK_ID_CURR", "CC_MONTH_6M")
    del cc, recent
    gc.collect()
    return all_features, recent_features


def build_features_for_frame(frame, feature_tables):
    out = frame.copy()
    for name, feature_df in feature_tables:
        out = merge_features(out, feature_df, "SK_ID_CURR", name)
    out = out.replace([np.inf, -np.inf], np.nan)
    return reduce_memory(out)


def main():
    require_files()
    train, test = build_main_tables()

    # 保留只有 application 主表的版本，供 Stage 3 做多表特徵消融。
    app_train_out = train.copy()
    app_test_out = test.copy()

    feature_tables = []
    for name, builder in [
        ("bureau_all", build_bureau_features),
        ("previous_application", build_previous_features),
        ("installments", build_installment_features),
        ("pos_cash", build_pos_features),
        ("credit_card", build_credit_card_features),
    ]:
        print(f"\n[特徵工程] {name}")
        feature_tables.extend([(f"{name}_{i}", table) for i, table in enumerate(builder())])

    train_out = build_features_for_frame(train, feature_tables)
    test_out = build_features_for_frame(test, feature_tables)

    # train/test 必須具有相同特徵欄位（TARGET 只存在 train）。
    train_features = [c for c in train_out.columns if c != "TARGET"]
    test_features = list(test_out.columns)
    missing_in_test = sorted(set(train_features) - set(test_features))
    extra_in_test = sorted(set(test_features) - set(train_features))
    if missing_in_test or extra_in_test:
        raise AssertionError(
            f"Train/Test 欄位不一致。test 缺少={missing_in_test[:10]}, "
            f"test 多出={extra_in_test[:10]}"
        )

    # 欄位順序統一；TARGET 留在 train 最後。
    test_out = test_out[train_features]
    train_out = train_out[train_features + ["TARGET"]]

    OUTPUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    train_out.to_parquet(OUTPUT_TRAIN, index=False)
    test_out.to_parquet(OUTPUT_TEST, index=False)
    app_train_out.to_parquet(OUTPUT_APP_TRAIN, index=False)
    app_test_out.to_parquet(OUTPUT_APP_TEST, index=False)

    manifest = pd.DataFrame({
        "feature": train_features,
        "dtype": [str(train_out[c].dtype) for c in train_features],
        "missing_rate_train": [train_out[c].isna().mean() for c in train_features],
    })
    manifest.to_csv(MANIFEST_PATH, index=False)

    print("\n完成。")
    print(f"Train: {train_out.shape} -> {OUTPUT_TRAIN}")
    print(f"Test : {test_out.shape} -> {OUTPUT_TEST}")
    print(f"Application-only train: {app_train_out.shape} -> {OUTPUT_APP_TRAIN}")
    print(f"Application-only test : {app_test_out.shape} -> {OUTPUT_APP_TEST}")
    print(f"Feature manifest -> {MANIFEST_PATH}")
    print("注意：這是特徵工程輸出；模型端仍須在每個 CV fold 的訓練資料內 fit 前處理。")


if __name__ == "__main__":
    main()
