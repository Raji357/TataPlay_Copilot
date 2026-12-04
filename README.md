
# TataPlay Subscriber Retention & Support Copilot

## Overview

This project develops a data-driven Subscriber Retention and Support Copilot for TataPlay. It analyzes subscriber information, recharge history, subscription plans, and support-related data to support business insights and customer retention.

The project uses Python, Pandas, SQLite, SQL, Machine Learning, and an offline Mock LLM.

## Reproduce

1. Install Python 3.12.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Generate the raw datasets:

   ```bash
   python generate_data.py
   ```

5. Run the data cleaning pipeline:

   ```bash
   python src/data_cleaning.py
   ```

6. Execute SQL queries:

   ```bash
   python src/run_queries.py
   ```

## Part A – Data Audit, Cleaning and SQL Analysis

Raw datasets were audited for missing values, duplicate records, invalid values, inconsistent categories, and orphan records.

### Raw Data Audit

**Subscribers (Raw):**
- Total rows: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Missing age values: 99
- Invalid ages outside 10–100: 6
- Missing payment mode values: 116
- Missing next-cycle recharge values: 516
- Raw city spellings: 22
- Raw auto-renew spellings: 6

**Recharges (Raw):**
- Total rows: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Non-numeric recharge amounts: 366
- Raw status spellings: 6
- Orphan subscriber records: 10


### Cleaning Rules

- Removed 15 duplicate subscriber records.
- Removed 60 duplicate recharge records.
- Removed 10 recharge records belonging to unknown subscribers.
- Standardized city names into seven consistent categories.
- Normalized auto-renew values into Yes and No.
- Set ages outside the valid 10–100 range to missing.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid recharge amounts using the subscriber's monthly recharge amount.
- Standardized recharge status values to lowercase.
- Parsed recharge dates into date values.
- Copied the plans dataset without modification.

Missing values were not imputed in Part A. Imputation is reserved for the machine learning pipeline in Part B to avoid data leakage and preserve the original audit findings.

### Clean Dataset Summary

| Dataset | Clean Rows |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### Subscriber Summary

| Metric | Result |
|---|---:|
| Missing age | 104 |
| Missing payment mode | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

### Recharge Summary

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge amount: INR 6,457,573.

### SQL Analysis Results

**Q1 – Revenue by Plan**

| Plan | Total Revenue (INR) | Average Revenue (INR) | Unique Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2 – Subscribers Without Successful Recharges**

- Total subscribers without successful recharges: 76.
- Subscribers with zero tenure: 68.

A LEFT JOIN preserves subscribers even when no successful recharge exists. An INNER JOIN would exclude those subscribers.

**Q3 – City-wise Subscriber Ranking**

| City | Number of Rank 1 Subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

RANK assigns the same rank to tied values. DENSE_RANK avoids gaps in ranking, while ROW_NUMBER assigns a unique sequence to each subscriber.

**Kolkata – Top 4 Subscribers:**

| Subscriber ID | Total Successful Recharge (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

**Conclusion:** ROW_NUMBER() = 1 identifies exactly one top spender per city. RANK() and DENSE_RANK() may return multiple subscribers when there are ties.

**Q4 – Running Recharge Total**

For subscriber TP00010:

- Number of successful recharge records: 5.
- Final running total: INR 2,490.

| Recharge ID | Recharge Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B – Machine Learning


### Objective

The objective of Part B is to predict customer churn using machine learning models and identify subscribers who are likely to leave the service.

The business cost of prediction errors is:

- False Negative (FN): INR 1,200
- False Positive (FP): INR 300

The original dataset contains 2,400 subscribers, with 514 churned subscribers (21.42% churn rate).

### Modelling Dataset

A modelling table was created by combining subscriber and recharge information using a cutoff date of 2026-03-31.

The following recharge-based features were engineered:

- `n_success_6m`: Number of successful recharges.
- `n_failed_6m`: Number of failed recharges.
- `recency_days`: Number of days since the last successful recharge.

Subscribers without recharge records were assigned zero recharge counts. Missing recency values were retained for imputation in the preprocessing pipeline.

The final dataset includes 12 numerical features and 4 categorical features. Potential leakage columns such as `closure_request_logged`, `next_cycle_recharge_inr`, and identifiers were excluded from model training.

### Train, Validation and Test Split

The dataset was split using stratified sampling with random state 42.

| Dataset | Rows |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |
| Total | 2,400 |

The validation dataset was used for model selection and threshold optimization. The test dataset was reserved for final evaluation.

### Data Preprocessing

A ColumnTransformer-based preprocessing pipeline was created.

**Numerical features:**
- Missing values were filled using median imputation.
- StandardScaler was used for feature scaling.

**Categorical features:**
- Missing values were filled using most-frequent imputation.
- OneHotEncoder was used with `handle_unknown="ignore"`.

The preprocessing pipeline was fitted only on training data to prevent data leakage.

The transformed training, validation and test datasets each contain 31 features.

### Model Training and Hyperparameter Tuning

Two machine learning models were evaluated:

1. Logistic Regression
2. Random Forest Classifier

Stratified 5-fold cross-validation and GridSearchCV were used for hyperparameter tuning. F1-score was used as the scoring metric.

**Best hyperparameters:**

| Model | Best Parameters | Mean CV F1 |
|---|---|---:|
| Logistic Regression | C = 100 | 0.5073 |
| Random Forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.4385 |

### Threshold Optimization and Business Cost

The default classification threshold of 0.5 was not assumed to be optimal.

Different probability thresholds from 0.10 to 0.90 were evaluated using validation data.

Business cost was calculated as:

`Total Cost = (FN × 1200) + (FP × 300)`

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest with a threshold of 0.30 was selected because it achieved the lower validation business cost.

### Final Test Evaluation

The selected Random Forest model was evaluated on the held-out test dataset.

**Confusion Matrix Results:**

| Metric | Result |
|---|---:|
| True Negatives (TN) | 310 |
| False Positives (FP) | 67 |
| False Negatives (FN) | 29 |
| True Positives (TP) | 74 |

**Performance Metrics:**

| Metric | Score |
|---|---:|
| Accuracy | 0.8000 |
| Precision | 0.5248 |
| Recall | 0.7184 |
| F1-score | 0.6066 |
| Test Business Cost | INR 54,900 |

**Business Cost Comparison:**

| Strategy | Cost |
|---|---:|
| No action | INR 123,600 |
| Offer to all customers | INR 113,100 |
| Selected Random Forest model | INR 54,900 |

The selected model reduced the business cost compared with both baseline strategies.

### Model Explainability

Feature importance from Random Forest identified the following important features:

1. `support_calls_90d`
2. `recency_days`
3. `tenure_months`
4. `n_success_6m`
5. `hd_hours_per_week`

Logistic Regression coefficients were also examined to understand positive and negative relationships with churn predictions.

### Model Saving and Verification

The selected trained pipeline was saved using Joblib.

- Model file: `outputs/churn_model.joblib`
- Modelling dataset: `outputs/modelling_table.csv`
- Test predictions: `outputs/test_scores.csv`

The saved model was reloaded successfully, and its predictions were verified to be identical to the original model predictions.

The test scores file contains 480 rows and three columns:

- `subscriber_id`
- `churn_probability`
- `churned`

### Part B Conclusion

The Random Forest model with a classification threshold of 0.30 achieved an F1-score of 0.6066, recall of 0.7184, and test business cost of INR 54,900.

The model satisfied all three acceptance criteria:

- Business cost ≤ INR 74,160.
- Recall ≥ 0.55.
- F1-score ≥ 0.50.

No test data was used for fitting preprocessing steps, hyperparameter tuning, or threshold selection.

## Part C – Segments, Spend Model and Revenue at Risk

### 1. Customer Segmentation using K-Means

K-Means clustering was performed on all 2,400 clean subscriber records using:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

Features were standardized using `StandardScaler`. K-Means models were evaluated for K values from 2 to 8 using inertia and silhouette score.

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

**Selected K = 4.**

K=2 had the highest silhouette score, while K=8 had the lowest inertia. However, neither metric alone determines the best business segmentation. K=4 provides a useful balance between cluster separation, the elbow trend, and business interpretability.

### 2. Segment Profiles and Business Actions

| Segment | Subscribers | Mean Tenure | Weekly Hours | Mean Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| 0 – Casual Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 – Regular Loyal Viewers | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 – Premium Engaged Viewers | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 – At-Risk New Subscribers | 784 | 6.32 | 14.85 | 513.51 | 33% |

**Business interpretation and actions:**

- Casual Budget Viewers: Offer affordable plans and relevant content recommendations.
- Regular Loyal Viewers: Encourage renewals through loyalty benefits.
- Premium Engaged Viewers: Protect high-value subscribers with premium content and personalized offers.
- At-Risk New Subscribers: Focus on onboarding, engagement, and early retention offers.

The Premium segment has the highest average recharge, while the At-Risk segment has the highest churn rate.

**New subscriber assignment:**

A subscriber with 4 months of tenure, 15 weekly viewing hours, and a monthly recharge of INR 520 was assigned to Segment 3 – At-Risk New Subscribers.

The features were standardized using the fitted scaler, and Euclidean distances to the four cluster centroids were calculated. The nearest centroid and `KMeans.predict()` both returned cluster 3.

The output `outputs/segments.csv` contains 2,400 subscriber records with `subscriber_id`, `segment_id`, and `segment_name`.

### 3. Correlation and Collinearity Analysis

The correlation matrix was calculated for viewing and engagement features.

Feature pairs with absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

These strong correlations indicate multicollinearity. Some features contain overlapping information, which can make individual regression coefficients unstable.

### 4. Next-Cycle Recharge Prediction

Only subscribers with `churned = 0` were used to train the spend prediction models.

The target variable was `next_cycle_recharge_inr`. Seven subscriber and engagement features were used as predictors.

The data was split into 80% training and 20% testing using `random_state=42`, resulting in 1,508 training records and 378 test records.

All models used a `StandardScaler` followed by the regression estimator. Ridge and Lasso alpha values were tuned using five-fold cross-validation with R² scoring.

| Model | Best Alpha | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Linear Regression | N/A | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.993 | 20.11 | 24.65 |

Best Ridge CV R²: 0.9941  
Best Lasso CV R²: 0.9941

The Ridge pipeline was saved as `outputs/best_ridge_model.joblib` and used for revenue-at-risk calculations.

### 5. Lasso Feature Selection

Lasso regression reduced the following coefficients to zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

This indicates that these features contributed limited additional predictive information after accounting for the other correlated variables. Lasso can help simplify a model by removing redundant features.

### 6. Model Stability Analysis

Five random 80% subsamples of the training data were used to compare coefficient stability for `hours_watched_per_week`.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha=30) | 0.8955 |

Ridge Regression showed lower coefficient variability than Linear Regression. This demonstrates the stabilizing effect of regularization when predictors are correlated.

### 7. Revenue at Risk and Retention Prioritization

The best Ridge model predicted next-cycle recharge for all 480 Part B test subscribers, including churned subscribers.

Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The top 15 subscribers were selected based on revenue at risk.

- Total revenue at risk among the top 15: **INR 8,716.53**
- Subscribers who actually churned among the top 15: **12 out of 15**
- Total test subscribers evaluated: **480**

The output was saved to `outputs/retention_priority.csv`.

**Evaluation note:** This retention-priority list is based on Part B test-set subscribers whose actual churn outcomes are already known. Therefore, it is an illustrative retention-prioritization analysis, not a forward-looking evaluation of future churn.

### Part C Output Files

- `outputs/kmeans_metrics.csv`
- `outputs/segments.csv`
- `outputs/correlation_matrix.csv`
- `outputs/spend_model_results.csv`
- `outputs/best_ridge_model.joblib`
- `outputs/lasso_coefficients.csv`
- `outputs/stability_results.csv`
- `outputs/retention_priority.csv`

## Part D – Support Copilot: Prompts, Validation, Retrieval, Retention Briefs



### Task 2 – Prompt Design and Few-Shot Classification

A total of 150 support tickets were loaded. Four unreadable tickets containing `...` were removed, leaving 146 readable tickets for classification.

Three prompt strategies were evaluated:

| Prompt Strategy | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak Prompt | 0/146 | 0 | 0.00% |
| Strong Zero-shot Prompt | 146/146 | 123 | 84.25% |
| Few-shot Prompt | 146/146 | 142 | 97.26% |

The weak prompt did not follow the required label-only output format. The strong zero-shot prompt produced valid labels for all tickets, while few-shot examples improved classification accuracy to 97.26%.

### Task 1 – LLM Client and API Reliability

An LLM client was implemented in `src/llm_client.py` with a `call_llm(messages, temperature=0.0, max_tokens=300)` function.

The client supports:
- Authorization Bearer and Content-Type headers.
- Model configuration using `openai/gpt-4o-mini`.
- Configurable temperature and maximum token count.
- Mock LLM requests by default.
- Retry handling for HTTP 429 rate-limit responses, with exponential backoff.
- Clear error handling for HTTP 400, 401, and 404 responses without retrying.
- Detection of responses stopped because of token limits.
- Optional live API configuration using an environment variable for the API key.

**Test results:**

| Test | Result |
|---|---|
| Basic LLM response | PASS |
| Missing authorization returns 401 | PASS |
| Incorrect URL returns 404 | PASS |
| Token limit produces `finish_reason=length` | PASS |
| Conversation context and stateless behavior | PASS |
| 30 requests with rate-limit recovery | PASS |

The rate-limit test successfully completed 30 requests by recovering from 3 rate-limited responses. A total of 33 mock API calls were recorded.

All LLM client tests passed successfully using:

`python -m src.test_llm_client`

**Few-shot classification errors**

Four tickets were incorrectly classified:

- T0041: A successful recharge followed by a request to move to the Premium plan was classified as billing instead of plan_change.
- T0094: A ticket containing both cancellation and picture-freezing issues was classified as signal instead of cancellation.
- T0110 and T0136: The classifier failed to understand the negation in "I do not want to cancel" and predicted cancellation instead of signal.

**Proposed improvement:** The classifier should identify the customer's primary intent rather than relying only on individual keywords. The prompt should explicitly handle negation and multiple issues, giving priority to the customer's requested action.

**Chain-of-Thought consideration:** Chain-of-Thought reasoning can be useful for complex tickets containing multiple issues or indirect customer intentions. However, it is unnecessary for this classification task because the allowed labels are limited and the few-shot prompt already achieves 97.26% accuracy with lower output and token costs.

**Rate-limit handling:** Each experiment processed 146 tickets and recovered from 18 rate-limited requests, resulting in 164 total mock API calls per experiment.

**Output file:** `outputs/ticket_classification.csv`



### Task 3 – Pydantic Structured Extraction

A Pydantic model named `TicketRecord` was implemented to validate extracted ticket information.

The schema contains:
- `subscriber_id`: Optional string.
- `category`: One of billing, signal, plan_change, cancellation, or other.
- `urgency`: Integer between 1 and 5.
- `wants_refund`: Boolean.

**Validation demonstrations:**
- String urgency `"3"` was successfully converted into integer `3`.
- Urgency value `9` was rejected with a `less_than_equal` validation error.
- Invalid category `refund` was rejected with a `literal_error`.

**Extraction results:**

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review | 4 |
| Total valid records | 146 |
| Wants refund | 31 |
| Null subscriber IDs | 75 |

The extraction pipeline retried invalid responses up to two times. Four unreadable tickets remained invalid and were marked `manual_review`.

A total of 209 mock API calls were recorded, including retry attempts and recovered rate limits.

**Production handling:** Records marked `manual_review` should be routed to a human support agent. They should not be used for automated customer actions until the missing or invalid information has been reviewed.

**Output file:** `outputs/ticket_extractions.jsonl`

### Task 4 – RAG Policy Assistant

A Retrieval-Augmented Generation (RAG) policy assistant was implemented using ChromaDB and Sentence Transformers.

**Implementation details:**
- Loaded 5 policy text files.
- Used chunk size of 400 characters with 60 characters overlap.
- Generated 13 policy chunks.
- Used the `all-MiniLM-L6-v2` embedding model.
- Stored embeddings in an in-memory ChromaDB collection using cosine similarity.
- Retrieved the top 3 relevant chunks for each question.
- Used a similarity threshold of 0.32.
- Returned a fixed fallback response when retrieved context was below the threshold.

**Policy chunk distribution:**

| Policy File | Chunks |
|---|---:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **Total** | **13** |

**Retrieval evaluation:**

A total of 16 questions were evaluated: 12 answerable and 4 unanswerable.

| Metric | Result |
|---|---:|
| Top-3 retrieval hits | 12/12 |
| Top-1 retrieval hits | 12/12 |
| Keyword baseline top-1 hits | 9/12 |
| Answerable top-1 similarity range | 0.3340–0.6366 |
| Mean answerable similarity | 0.5135 |

Semantic retrieval performed better than the keyword baseline because it can identify related meanings even when the question does not use the exact words in the policy.

**Answer evaluation:**

- Grounded questions: 12/12 expected facts matched.
- Unanswerable questions: 4/4 returned the exact fallback response.
- Ungrounded test: the assistant produced confident fabricated answers, demonstrating the importance of grounding responses in retrieved policy context.

**Chunk-size comparison:**

| Configuration | Chunks | Top-3 Fact Hits | Grounded Answer Accuracy |
|---|---:|---:|---:|
| 200 / 30 | 25 | 11/12 | 8/12 |
| 400 / 60 | 13 | 12/12 | 12/12 |

The 400/60 configuration performed better in this evaluation while producing fewer chunks.

**Limitation:** The similarity threshold has a narrow margin. An unrelated question about international roaming scored 0.3253, slightly above the 0.32 threshold. This shows that similarity alone cannot guarantee relevance.

**Output file:** `outputs/rag_eval.csv`


### Task 5 – Retention Copilot

A Retention Copilot was implemented in `src/copilot.py` to generate personalized retention briefs for 15 priority subscribers.

**Implementation details:**
- Loaded subscriber information and recharge history from the SQLite database.
- Reused the shared feature-building function from `src/features.py`.
- Used the churn prediction model from `outputs/churn_model.joblib`.
- Retrieved subscriber risk probability from `outputs/retention_priority.csv`.
- Assigned risk bands using the following thresholds:
  - High: churn probability >= 0.40
  - Medium: churn probability >= 0.20
  - Low: churn probability < 0.20
- Retrieved the top 3 relevant retention policy chunks.
- Used Pydantic validation for structured retention briefs.
- Generated JSON Lines output.

**Execution results:**

| Metric | Result |
|---|---:|
| Subscribers processed | 15 |
| Successful briefs | 15 |
| High-risk subscribers | 14 |
| Medium-risk subscribers | 1 |
| Low-risk subscribers | 0 |

**Recommended actions:**

| Recommended Action | Subscribers |
|---|---:|
| Auto-renew setup call + 7-day grace extension | 4 |
| Loyalty discount of 15% | 4 |
| Free add-on pack for 2 months | 6 |
| No offer | 1 |
| **Total** | **15** |

**Retention decision rules:**

| Risk Band | Condition | Recommended Action |
|---|---|---|
| High | Failed recharges >= 3 | Auto-renew setup call + 7-day grace extension |
| High | Tenure >= 12 months | Loyalty discount of 15% |
| High | Other cases | Free add-on pack for 2 months |
| Medium / Low | Any condition | No offer |

All 15 generated briefs passed validation. Each brief included the subscriber facts, risk band, recommended action, and policy source.

All briefs referenced `retention_offers_policy.txt` as their policy source.

**Output file:** `outputs/retention_briefs.jsonl`



## Limitations and Next Steps



1. **Synthetic Dataset:** The project uses a supplied dataset for analysis and model development. Real-world customer behavior may differ from the patterns in this dataset.

2. **Mock LLM:** The support copilot currently uses an offline Mock LLM instead of a live external LLM API. Real API testing is required before production deployment.

3. **Similarity Threshold:** The RAG assistant uses a fixed similarity threshold of 0.32. Some unrelated questions may receive similarity scores above this threshold, potentially causing incorrect retrieval.

4. **Limited Policy Documents:** The RAG system currently uses only five policy documents. More complete and frequently updated policy documents would improve coverage.

5. **Model Generalization:** Churn predictions are based on the available dataset and evaluation split. Testing on new customer data and different time periods is needed to measure real-world performance.

6. **Human Review:** Four ticket extraction records required manual review. A production system should provide a proper human-in-the-loop workflow for uncertain or invalid records.

**Next Steps:**
- Test the system with a live LLM API using securely stored API credentials.
- Evaluate churn model performance on new and unseen customer data.
- Improve retrieval quality using threshold tuning and additional policy documents.
- Add monitoring, logging, and human review for production deployment.