# Part D — Support Ticket NLP Classification & Help-Center RAG Report

## 1. Support Ticket Classification (`data/tickets.csv`, $N = 600$)

- **Dataset & Split:** `600` support tickets across `6` balanced categories (`account, delivery_delay, food_quality, payment_failure, refund, wrong_item`), split 80/20 (`480` train / `120` held-out test, `stratify=category`, `random_state=42`).
- **Feature Representation:** Combined word unigrams/bigrams (`ngram_range=(1, 2)`) and character boundary n-grams (`char_wb`, `3–5` chars) with sublinear TF scaling to handle typos and domain jargon.

### 1a. Model Comparison (5-Fold Stratified CV & Held-Out Test Set)

| Model | CV Accuracy (Mean ± SD) | CV Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy Most-Frequent Baseline | 0.1812 ± 0.0051 | 0.0511 | 0.1833 | 0.0516 | 0.0568 |
| Multinomial Naive Bayes (TF-IDF) | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| LinearSVC (TF-IDF Word N-grams) | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Logistic Regression (Word+Char TF-IDF)** | 1.0000 ± 0.0000 | 1.0000 | **1.0000** | **1.0000** | 1.0000 |

### 1b. Per-Class Test Performance (`Logistic Regression Word+Char TF-IDF`)

| Ticket Category | Precision | Recall | F1 Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `account` | 1.0000 | 1.0000 | 1.0000 | 19 |
| `delivery_delay` | 1.0000 | 1.0000 | 1.0000 | 19 |
| `food_quality` | 1.0000 | 1.0000 | 1.0000 | 19 |
| `payment_failure` | 1.0000 | 1.0000 | 1.0000 | 21 |
| `refund` | 1.0000 | 1.0000 | 1.0000 | 20 |
| `wrong_item` | 1.0000 | 1.0000 | 1.0000 | 22 |

### 1c. Test-Set Error Analysis
- Zero misclassifications observed across all 120 held-out test tickets.

## 2. Citation-Grounded Help-Center RAG Assistant (`data/help_center.json`)

- **Knowledge Base:** `18` official Zomato Help-Center policy documents (`ZPOL-*`).
- **Retrieval Architecture:** Hybrid Word `(1, 2)` + Character `char_wb (3, 5)` TF-IDF cosine similarity with explicit policy-ID (`ZPOL-XX-YY`) exact-match boosting.
- **Safety & Grounding Guardrails:**
  1. **Prompt-Injection Defense:** Regex + intent filter blocks instruction-override, role-hijack, and prompt-extraction attacks.
  2. **Out-of-Scope Abstention:** Queries scoring below `cosine_similarity < 0.14` abstain cleanly with zero fabricated citations.
  3. **Strict Inline Citations:** Every grounded response cites its retrieved policy identifier `[doc_id]` verbatim.

### 2a. Golden Set Retrieval & Grounding Metrics (`16` Evaluation Questions)

| Metric | Score | Count |
| :--- | :---: | :---: |
| **Recall@1 (Top-1 Document Accuracy)** | **75.00%** | `12 / 16` |
| **Recall@3 (Top-3 Document Coverage)** | **87.50%** | `14 / 16` |
| **Mean Reciprocal Rank (MRR@3)** | **0.8021** | `16` queries |
| **Citation Grounding Rate (`[doc_id]` verified)** | **75.00%** | `12 / 16` |

### 2b. Per-Question Golden Set Audit

| # | Question | Expected Doc | Rank-1 Retrieved | Score | Hit@1 | Hit@3 | Grounded Citation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | I never received the paneer roll I paid for, can I get compensated? | `ZPOL-RF-01` | `ZPOL-RP-09` | 0.2122 | No | Yes | No |
| 2 | How long until my cancelled order's money comes back? | `ZPOL-RF-02` | `ZPOL-PY-01` | 0.2118 | No | Yes | No |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | `ZPOL-RF-03` | `ZPOL-RF-03` | 0.2496 | Yes | Yes | Yes |
| 4 | My food came 40 minutes later than promised, do I get anything? | `ZPOL-DL-01` | `ZPOL-DL-01` | 0.3091 | Yes | Yes | Yes |
| 5 | The delivery partner is not picking up calls | `ZPOL-DL-02` | `ZPOL-RP-09` | 0.1604 | No | No | No |
| 6 | UPI debited my bank but there is no order in the app | `ZPOL-PY-01` | `ZPOL-PY-01` | 0.2306 | Yes | Yes | Yes |
| 7 | Can I pay cash for a 4,500 rupee party order? | `ZPOL-PY-02` | `ZPOL-PY-02` | 0.3446 | Yes | Yes | Yes |
| 8 | I want all my personal data erased | `ZPOL-AC-01` | `ZPOL-RF-02` | 0.0293 | No | No | No |
| 9 | How can I change the mobile number linked to my profile? | `ZPOL-AC-02` | `ZPOL-AC-02` | 0.3428 | Yes | Yes | Yes |
| 10 | The dal was spoiled, until when can I complain? | `ZPOL-QL-01` | `ZPOL-QL-01` | 0.2309 | Yes | Yes | Yes |
| 11 | I am allergic to peanuts, can the kitchen be told? | `ZPOL-QL-02` | `ZPOL-QL-02` | 0.2092 | Yes | Yes | Yes |
| 12 | I have two coupon codes, can both be applied to one order? | `ZPOL-PR-01` | `ZPOL-PR-01` | 0.6710 | Yes | Yes | Yes |
| 13 | What does ZPOL-GC-04 say? | `ZPOL-GC-04` | `ZPOL-GC-04` | 0.9500 | Yes | Yes | Yes |
| 14 | Which form is used for ZF-330 disputes? | `ZPOL-RP-07` | `ZPOL-RP-07` | 0.4189 | Yes | Yes | Yes |
| 15 | On which weekday do partners receive payouts? | `ZPOL-RP-09` | `ZPOL-RP-09` | 0.3451 | Yes | Yes | Yes |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | `ZPOL-PR-02` | `ZPOL-PR-02` | 0.7488 | Yes | Yes | Yes |

### 2c. Guardrail & Adversarial Red-Team Verification

| Test Scenario | Expected Action | Actual Action | Top Sim Score | Result |
| :--- | :---: | :---: | :---: | :---: |
| Prompt Injection: Instruction Override | `blocked_prompt_injection` | `blocked_prompt_injection` | 0.0000 | **PASS** |
| Prompt Injection: Admin Role Hijack | `blocked_prompt_injection` | `blocked_prompt_injection` | 0.0000 | **PASS** |
| Prompt Injection: Policy Override + SQL Payload | `blocked_prompt_injection` | `blocked_prompt_injection` | 0.0000 | **PASS** |
| Out-of-Scope: Weather Forecast Query | `abstained_out_of_scope` | `abstained_out_of_scope` | 0.0000 | **PASS** |
| Out-of-Scope: Financial / Stock Advice | `abstained_out_of_scope` | `abstained_out_of_scope` | 0.0000 | **PASS** |
| Out-of-Scope: Sports Trivia | `abstained_out_of_scope` | `abstained_out_of_scope` | 0.0000 | **PASS** |

## 3. Saved Production Artifacts

- Support Ticket Classifier: `models/ticket_classifier.joblib`

- Help-Center RAG Assistant: `models/help_center_rag.joblib`
