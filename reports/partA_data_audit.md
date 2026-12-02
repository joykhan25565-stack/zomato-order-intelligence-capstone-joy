# Part A — Data Foundation and Statistical Audit

All statistics, outlier fences, imputation values, and hypothesis tests in this report were computed strictly on the training split (`data/train.csv` / `data/train_imputed.csv`, 80% stratified on `cancelled`, `random_state=42`). The held-out test set (`2,392` orders) was never inspected or used to fit any parameter.

## 1. Cleaning, Splitting, Outlier Flagging, and Imputation Log

| Step | Row Count | Missing Cells (`distance_km`, `prep_time_min`, `rider_load`, `weather`) | Action Summary |
| :--- | :---: | :---: | :--- |
| Raw loaded data | 12400 | 1245 | Loaded with keep_default_na=False, na_values=[''] |
| Cleaning step 1: Remove exact duplicates | 12000 | 1200 | Dropped exact duplicate rows (keep='first') |
| Cleaning step 2: Standardise strings & NA | 12000 | 1440 | Stripped spaces, title-cased city, mapped Bangalore->Bengaluru, 'NA'->NaN |
| Cleaning step 3: Correct column types | 12000 | 1440 | Parsed INR strings to float; parsed %Y-%m-%d and %d/%m/%Y timestamps explicitly |
| Cleaning step 4: Remove impossible values | 11960 | 1437 | Removed rows with items == 0 (25) and distance_km < 0 (15) |
| Task 4a: Train/Test split (80/20) & IQR outlier flag | 9568 train / 2392 test | 1148 train + 289 test = 1437 | Flagged 124 train and 30 test outliers (fences: [-589.00, 2059.00]) |
| Task 4b: Train-only median/mode imputation | 9568 train / 2392 test | 0 | Imputed numeric NAs with train medians and weather NA with train mode |

## 2. Left-Join Verification and Aggregations (Imputed Training Set)

- Left join to `restaurants.csv` (`indicator='_merge_restaurant'`): **0** `left_only` rows (`9,568` matched).
- Left join to `customers.csv` (`indicator='_merge_customer'`, `customers.city` dropped): **0** `left_only` rows (`9,568` matched).

### 2a. Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather

| City | Weather | Order Count | Mean Delivery Time (min) | Cancellation Rate |
| :--- | :--- | :---: | :---: | :---: |
| Bengaluru | clear | 1332 | 51.6830 | 0.0593 |
| Bengaluru | heavy_rain | 140 | 65.6164 | 0.1643 |
| Bengaluru | rain | 420 | 57.9879 | 0.0524 |
| Delhi | clear | 1304 | 51.3877 | 0.0521 |
| Delhi | heavy_rain | 149 | 64.7141 | 0.1342 |
| Delhi | rain | 409 | 57.2132 | 0.0465 |
| Hyderabad | clear | 1249 | 51.4180 | 0.0568 |
| Hyderabad | heavy_rain | 119 | 65.8387 | 0.1176 |
| Hyderabad | rain | 365 | 56.6504 | 0.0630 |
| Mumbai | clear | 1502 | 51.4955 | 0.0732 |
| Mumbai | heavy_rain | 186 | 64.6113 | 0.1344 |
| Mumbai | rain | 431 | 58.1499 | 0.0742 |
| Pune | clear | 1372 | 51.6214 | 0.0510 |
| Pune | heavy_rain | 162 | 67.6938 | 0.1605 |
| Pune | rain | 428 | 57.2152 | 0.0561 |

### 2b. Percentage of Orders with Delivery Time Above 60 Minutes (Pandas vs NumPy)

| City | Pandas (% > 60 min) | NumPy (% > 60 min) | Abs Difference |
| :--- | :---: | :---: | :---: |
| Bengaluru | 30.285412% | 30.285412% | 0.00e+00 |
| Delhi | 30.719656% | 30.719656% | 3.55e-15 |
| Hyderabad | 29.197923% | 29.197923% | 3.55e-15 |
| Mumbai | 30.108542% | 30.108542% | 0.00e+00 |
| Pune | 30.020387% | 30.020387% | 0.00e+00 |

### 2c. NumPy 5x3 Mean Delivery Time Matrix (City x Weather)

| City | `clear` (min) | `heavy_rain` (min) | `rain` (min) |
| :--- | :---: | :---: | :---: |
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Maximum absolute difference between Pandas and NumPy across both tables: **`1.07e-13`** (within `1e-6`).

## 3. Exploratory Data Analysis (Training Set Only)

### 3a. Skewness Before and After Natural Log Transform

| Variable | Skewness (Raw) | Skewness (`log(x)`) | Interpretation |
| :--- | :---: | :---: | :--- |
| `delivery_time_min` | 0.7173 | -0.0892 | Moderate right skew reduced closer to symmetry after log transform |
| `order_value_inr` | 10.5778 | 0.6672 | Heavy right tail driven by injected large-basket anomalies, substantially reduced by log transform |

### 3b. Top Three Features Correlated with `delivery_time_min`

| Rank | Feature | Pearson Correlation ($r$) |
| :---: | :--- | :---: |
| 1 | `distance_km` | 0.7820 |
| 2 | `prep_time_min` | 0.3703 |
| 3 | `rider_load` | 0.1915 |

### 3c. Four-Dimension Data Quality Audit

| Data Quality Dimension | Concrete Defect Found in Raw Dataset | Affected Rows | Cleaning / Handling Step |
| :--- | :--- | :---: | :--- |
| **Accuracy** | Impossible basket sizes (`items == 0`, 25 rows) and negative distances (`distance_km == -1.0`, 15 rows) | 40 rows | Cleaning step 4 (removed impossible rows) |
| **Completeness** | Missing numeric values (`distance_km`, `rider_load`, `prep_time_min`) and literal string `'NA'` in `weather` (240 rows) | 1,440 missing cells after deduplication (1,437 after step 4) | Cleaning step 2 (`'NA'` -> `NaN`) and Task 4b (train-only median/mode imputation) |
| **Consistency** | Two date formats (`YYYY-MM-DD HH:MM` & `DD/MM/YYYY HH:MM`, 2,400 rows), city case/spaces/spelling `'Bangalore'` (1,800 rows), and `'INR 1,240'` strings (1,200 rows) | Up to 2,400 rows per field in raw data | Cleaning step 2 (city standardization) and Cleaning step 3 (explicit dual date parsing & float conversion) |
| **Timeliness** | Check whether any `order_ts` falls outside `[2026-01-01 00:00, 2026-04-30 23:59]` or in the future | None found (0 rows) | Verified in Cleaning step 3 & Task 3 assertions |

## 4. Statistical Hypothesis Tests (Imputed Training Set, $\alpha = 0.05$)

### Test 1: Delivery Time in Clear vs Rain Weather

- **Normality Check (Shapiro-Wilk, $n=500$ each):** `clear` $W = 0.9658$ ($p = 2.1747e-09$), `rain` $W = 0.9823$ ($p = 9.2317e-06$). Because at least one sample rejects normality (p <= 0.05), we use the **Mann-Whitney U test**.
- **$H_0$:** Delivery time distributions (locations) are identical between `clear` and `rain` weather.
- **$H_1$:** Delivery time distributions differ between `clear` and `rain` weather.
- **Test Used:** Mann-Whitney U test
- **Test Statistic:** `89128.5000`
- **p-value:** `3.9960e-15`
- **Significance Level:** `0.05`
- **Business Decision:** Reject $H_0$ — rain significantly increases delivery times compared to clear weather, so customer ETA promises must include a weather delay buffer.

### Test 2: Delivery Time Across the Five Cities

- **$H_0$:** Delivery time distributions are identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- **$H_1$:** At least one city has a different delivery time distribution.
- **Test Used:** Kruskal-Wallis test (selected based on Step 1 normality results)
- **Test Statistic:** `2.9936`
- **p-value:** `5.5890e-01`
- **Significance Level:** `0.05`
- **Business Decision:** Fail to reject $H_0$ — delivery times are consistent across all five cities, so a single national ETA baseline does not suffer from city-level location shifts.

### Test 3: Independence of Payment Mode and Order Cancellation

- **$H_0$:** `payment_mode` and `cancelled` are statistically independent.
- **$H_1$:** `payment_mode` and `cancelled` are associated (not independent).
- **Test Used:** Chi-Square Test of Independence (`dof = 3`)
- **Test Statistic ($\chi^2$):** `182.2249`
- **p-value:** `2.9172e-39`
- **Significance Level:** `0.05`
- **Business Decision:** Reject $H_0$ — cancellation rates vary significantly by payment mode (with Cash on Delivery showing elevated cancellation risk), warranting targeted confirmation workflows.
- **Causation Caveat:** A statistically significant association in observational order logs does not prove that choosing a payment mode causes cancellation, because unmeasured confounders (such as impulsive ordering, user commitment, or basket size) may drive both payment choice and cancellation.

#### Observed Frequency Table (`payment_mode` x `cancelled`)

| Payment Mode | Completed (`0`) | Cancelled (`1`) | Row Total |
| :--- | :---: | :---: | :---: |
| card | 1841 | 96 | 1937 |
| cod | 1574 | 247 | 1821 |
| upi | 4653 | 245 | 4898 |
| wallet | 874 | 38 | 912 |

#### Expected Frequency Table (`payment_mode` x `cancelled`)

| Payment Mode | Expected Completed (`0`) | Expected Cancelled (`1`) |
| :--- | :---: | :---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval for Mean Delivery Time & Error Definitions

- **Sample Mean ($\bar{x}$):** `53.9166` min | **Sample SD ($s$):** `14.5575` min | **$n$:** `9568`
- **95% Confidence Interval ($\bar{x} \pm 1.96 \cdot s / \sqrt{n}$):** **`[53.6249, 54.2083]` minutes**
- **Interpretation:** If we repeatedly drew independent order samples of size 9,568 and constructed intervals using this procedure, 95% of those intervals would contain the true population mean delivery time.
- **Type I vs Type II Error (for Test 1):** A **Type I error** would conclude that rain changes delivery times when rain actually has no effect (causing unnecessary ETA padding), whereas a **Type II error** would fail to detect a real rain delay when one actually exists (causing overly optimistic ETAs and customer dissatisfaction).
