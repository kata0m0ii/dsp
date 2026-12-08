一、資料合併與特徵工程
1. 歷史資料聚合
- 以 SK_ID_CURR 作為最終申請人識別欄位，將歷史交易紀錄聚合至申請人層級。
- 數值特徵計算 Mean、Max、Min、Std、Count。
- 特定金額及數量欄位（AMT_、CNT_、SK_DPD、SK_DPD_DEF）額外計算 Sum。
- 低基數類別特徵將缺失值轉為 __MISSING__，再計算各類別的 Count 與 Ratio。
- 額外計算每位申請人的歷史紀錄數量（Record Count），與各欄位的非缺失 Count 區分。
2. Bureau 與 Bureau Balance
- 先將 bureau_balance 依 SK_ID_BUREAU 聚合，分別建立全期間與最近 12 個月的特徵。
- 將兩組聚合結果 Left Join 合併至 bureau。
- 再將合併後的 bureau 依 SK_ID_CURR 聚合至申請人層級。
3. 時間窗口特徵
- Bureau Balance：最近 12 個月（MONTHS_BALANCE >= -11）。
- Bureau：最近 365 天內開立的信用紀錄（DAYS_CREDIT >= -365）。
- Previous Application：最近 365 天內的申請紀錄（DAYS_DECISION >= -365）。
- Installments：最近 365 天內的應付款紀錄（DAYS_INSTALMENT >= -365）。
- POS 與 Credit Card：最近六個月（MONTHS_BALANCE >= -5）。
- 同時保留各歷史資料表的全期間聚合特徵。
- 上述條件為程式實際使用的下界篩選條件，並未額外設定 <= 0 的上界。
4. 額外衍生特徵與特殊值處理
- Main Table： 將 DAYS_EMPLOYED 的 365243 特殊編碼轉為 NaN，並建立 DAYS_EMPLOYED_ANOM 標記。
- Bureau： 將 DAYS_CREDIT_ENDDATE、DAYS_ENDDATE_FACT 的 365243 轉為 NaN。
- Previous Application： 將 DAYS_FIRST_DRAWING、DAYS_FIRST_DUE、DAYS_LAST_DUE_1ST_VERSION、DAYS_LAST_DUE、DAYS_TERMINATION 的 365243 轉為 NaN。
- Installments：
  - 建立付款狀態（IS_PAID / IS_UNPAID）。
  - 計算逾期天數（DPD），未付款紀錄保留為 NaN。
  - 建立逾期狀態（IS_LATE / IS_LATE_AMONG_PAID）。
  - 計算付款差異：PAYMENT_DIFF = AMT_INSTALMENT - AMT_PAYMENT。
  - 計算付款比例：PAYMENT_RATIO = AMT_PAYMENT / AMT_INSTALMENT。
- POS： 建立逾期狀態（POS_IS_LATE），並計算剩餘分期比例（POS_REMAINING_RATIO）。
- Credit Card： 計算信用額度使用率及 ATM 提領比例。
- Previous Application： 計算申請金額與核准金額差異（APP_CREDIT_DIFF）及比例（APP_CREDIT_RATIO）。
5. 合併回 Application
- 將各歷史資料表聚合成每位申請人一筆資料。
- 以 SK_ID_CURR 對 Application 主表進行 Left Join。
- 使用 One-to-One validation 確保合併不會增加申請人筆數。
- 沒有歷史紀錄的欄位保留為 NaN，不在資料合併階段進行全域補值。
- 額外保留 Application-only 資料，供後續消融實驗比較。
- 合併後的資料列順序承接 Application 主表的順序。
6. 最終資料
- Train：307,511 位申請人。
- Test：48,744 位申請人。
- 每位申請人一列，並保留 SK_ID_CURR 作為識別欄位。
- TARGET 僅存在於 Training，作為預測目標。


二、Fold 切分
1. 切分時機
- 完成所有歷史資料聚合與合併後，才進行 Fold 切分。
- 使用合併後 Parquet 資料集的列順序進行切分；該順序承接 Application 主表的順序。
- 以申請人為單位切分，而非以歷史交易紀錄為單位。
2. 切分方法
- 使用 StratifiedKFold(n_splits=5, shuffle=True, random_state=42)。
- 使用 TARGET 作為分層依據，維持各 Fold 的正負樣本比例。
3. 每個 Fold 的資料分配
- 每次使用 4 個 Fold 作為 Training。
- 剩餘 1 個 Fold 作為 Validation。
- 每位申請人恰好在一個 Fold 中作為 Validation。
- 五個 Fold 輪流作為 Validation，最終每位申請人都會取得一筆 Out-of-Fold（OOF）預測。


三、每個 Fold 的前處理（每個 Fold 皆獨立執行）
1. Missing-value filtering
- 只根據 Training 移除缺失比例超過 85% 的特徵。
- Validation 使用 Training 決定的特徵欄位，不自行重新篩選。
2. Constant feature filtering
- 只根據 Training 移除只有一種有效取值的特徵。
- 全部為缺失值的特徵也會被移除。
- Validation 使用 Training 決定的欄位集合。
3. Numerical encoding 與 Missing-value handling
- 一般 LightGBM / XGBoost：數值特徵轉換為 float32，保留 NaN，直接交由模型處理，不進行中位數補值或標準化。
- Logistic Regression：使用 Training 的中位數補值，再執行 StandardScaler 標準化。
- Decision Tree / Random Forest：使用 Training 的中位數補值，不進行標準化。
- SMOTENC：數值特徵使用 Training 的中位數補值與 StandardScaler 標準化。
4. Categorical encoding
- 一般 LightGBM / XGBoost 及傳統模型使用 One-Hot Encoding，設定 dummy_na=True，保留類別缺失資訊。
- One-Hot Encoding 的類別欄位結構只由 Training 建立。
- Validation 使用 Training 建立的特徵欄位進行對齊；Training 未出現的未知類別不會新增欄位，對應位置補 0。
- SMOTENC 使用不同的類別編碼流程：先以 OrdinalEncoder 編碼類別特徵，完成 SMOTENC 後再進行 One-Hot Encoding。
5. Feature selection（Gain > 0）
- 分別使用對應的 Boosting 模型作為 Feature Selector：
  - LightGBM 實驗：使用 150-estimator LightGBM。
  - XGBoost 實驗：使用 150-estimator XGBoost。
- Selector 僅使用該 Fold 的 Training data 訓練。
- 根據各特徵的 Gain Importance，保留 Gain > 0 的特徵。
- 將相同的特徵集合套用於 Training 和 Validation。
- LightGBM 與 XGBoost 分別建立自己的特徵選擇結果，不共用同一組特徵。
- SMOTENC 實驗不額外套用此 Gain 特徵選擇流程。
6. Sampling & Prior Correction
- 所有重採樣只對 Training 執行，Validation 保留原始資料及類別比例。
- SMOTENC：每個 Fold 最多使用 40,000 筆 Training 資料進行分層抽樣，再執行 SMOTENC；因此屬於資源限制下的 SMOTENC 實驗，而非使用完整 Training Fold。
- Logistic Regression、Decision Tree、Random Forest：分別設有資源控制抽樣上限，僅使用 Training 資料抽樣。
- 類別加權及重採樣的 Boosting 模型使用 Prior-shift correction，根據原始 Training 與調整後 Training 的正樣本比例修正預測機率。
- Prior-shift correction 主要套用於 class_weight、RUS、ROS、Multi-RUS、SMOTENC 與 BMA-RUS 等方法；Baseline 不需要此校正。
- 此校正是基於類別先驗機率偏移的近似修正，並不等同於 Probability Calibration。


四、實驗設計補充說明
1. Multi-RUS
- 每個 Fold 分別建立五組獨立的 1:1 Random Under-Sampling Training 資料。
- 各自訓練一個 Boosting 模型。
- 分別對預測機率進行 Prior-shift correction，再平均五個模型的預測機率。
- 此方法是多個 RUS 模型的預測平均，不是 Bayesian Model Averaging。
2. Application-only vs Multi-table
- 使用相同的 5-fold 切分，比較只使用 Application 主表特徵與使用多張歷史表格聚合特徵的模型表現。
- LightGBM 與 XGBoost 均進行比較。
3. Temporal Leakage 注意事項
- 本研究同時使用全期間聚合特徵及指定時間窗口特徵。
- 指定時間窗口有助於觀察近期歷史紀錄，但目前不應宣稱所有全期間歷史資料都已依申請時間嚴格截斷。
- 因此，不能僅憑窗口特徵的存在，就認定已完全排除時間資訊洩漏。