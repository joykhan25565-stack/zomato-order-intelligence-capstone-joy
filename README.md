# Zomato Order Intelligence Platform

An end-to-end, reproducible machine learning system for food-delivery operations: delivery-time (ETA) regression, cancellation-risk classification, neural-network challenger evaluation, customer segmentation, anomaly detection, item-based restaurant recommendation, a retrieval-augmented support assistant with guardrails, and a FastAPI serving layer with MLOps gates and drift monitoring.

## Data Dictionary (`data/orders.csv` and Supporting Files)

### `data/orders.csv` (12,400 raw rows; 11,960 cleaned rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `order_id` | `int` | Unique order identifier (`100001` to `112000`) |
| `customer_id` | `int` | Foreign key joining to `data/customers.csv` |
| `restaurant_id` | `int` | Foreign key joining to `data/restaurants.csv` |
| `order_ts` | `datetime` | Order placement timestamp (raw data mixes `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) |
| `city` | `str` | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) |
| `items` | `int` | Number of items in the basket (`>= 1` after cleaning) |
| `order_value_inr` | `float` | Total basket value in Indian Rupees (raw data includes `"INR 1,240"` formatted strings) |
| `distance_km` | `float` | Restaurant-to-customer distance in kilometres (`> 0` where present) |
| `prep_time_min` | `float` | Kitchen preparation time in minutes |
| `rider_load` | `float` | Active orders already assigned to the rider |
| `weather` | `str` | Weather condition (`clear`, `rain`, `heavy_rain`; raw string `"NA"` converted to `NaN`) |
| `payment_mode` | `str` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | `int` | Binary indicator (`1` if promo code applied, `0` otherwise) |
| `delivery_time_min` | `float` | Actual delivery duration in minutes (**Part B Stage 1 ETA target**) |
| `cancelled` | `int` | Binary indicator (`1` if cancelled, `0` otherwise; **Part B Stage 2 target**) |
| `refund_issued` | `int` | Post-outcome refund flag (`0`/`1`; excluded from predictive features due to target leakage) |

### Other Generated Files in `data/`
- `data/restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (`1`–`3`).
- `data/customers.csv`: 1,800 customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`.
- `data/interactions.csv`: 19,694 user-restaurant ratings (`1`–`5`) across a separate panel of 3,000 `user_id`s and 80 restaurants (~91.8% sparse).
- `data/tickets.csv`: 600 customer support tickets (`ticket_id`, `text`, `category`) across six balanced support categories.
- `data/help_center.json`: 18 official help-centre policy documents (`doc_id`, `text`) for retrieval-augmented generation.
- `data/golden_set.json`: 16 evaluation questions paired with their ground-truth `expected_doc_id`.
- `data/anomaly_truth.csv`: 120 `order_id`s with injected abnormal basket sizes (`25`–`39` items, `INR 14,000`–`40,000`) for scoring Part C anomaly detectors.

## Reproduction Commands (Run from Repository Root)

1. **Generate synthetic dataset (`seed=2026`):**
   ```bash
   python data/generate_data.py