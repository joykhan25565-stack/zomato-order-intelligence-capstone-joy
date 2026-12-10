# Model Card — Delivery ETA Predictor (`eta-ridge-v1.0.0`)
- **Intended Use:** Predict end-to-end delivery time (`delivery_time_min`) at checkout for customer ETA display and kitchen scheduling. Not intended for punitive rider actions.
- **Training Data:** `data/train.csv` (9,568 cleaned orders across 5 cities).
- **Overall Test Metric:** Test RMSE = `8.40 min` across 2,392 held-out orders.
- **Segment Performance (by Weather):**
| Weather Segment | Test Orders | Test RMSE |
| :--- | :---: | :---: |
| `clear` | 1670 | 8.55 min |
| `heavy_rain` | 184 | 7.87 min |
| `missing` | 46 | 8.65 min |
| `rain` | 492 | 8.05 min |
- **Limitations & Ethical Considerations:** Excludes post-checkout traffic incidents (`prep_time_min`, `rider_load` excluded to prevent leakage); static estimates can underpredict during sudden monsoon surges.
