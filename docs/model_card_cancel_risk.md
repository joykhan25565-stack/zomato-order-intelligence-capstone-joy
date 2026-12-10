# Model Card — Cancellation Risk Classifier (`cancel-logreg-v1.0.0`)
- **Intended Use:** Estimate cancellation probability at checkout to trigger cost-optimal confirmation nudges or support calls (`threshold = 0.12`).
- **Training Data:** `data/train.csv` (9,568 cleaned orders; binary `cancelled` target).
- **Overall Test Metric:** Test Precision-Recall AUC = `0.2563` across 2,392 held-out orders.
- **Segment Performance (by Weather):**
| Weather Segment | Test Orders | Cancellation Rate | Test PR-AUC |
| :--- | :---: | :---: | :---: |
| `clear` | 1670 | 6.11% | 0.2138 |
| `heavy_rain` | 184 | 15.22% | 0.4521 |
| `missing` | 46 | 4.35% | 0.5417 |
| `rain` | 492 | 5.08% | 0.1681 |
- **Limitations & Ethical Considerations:** Small positive sample counts per city create selection-ratio variance; interventions must remain supportive rather than restricting Cash-on-Delivery access.
