
# Part D – Task 5: Retention Brief Generation

## 1. Objective

The objective of this task is to build a customer retention copilot that generates personalized retention briefs for the top 15 high-priority Tata Play subscribers.

The system combines:
- SQLite customer data retrieval
- Churn prediction using the trained machine learning model
- Customer segmentation
- Retrieval-Augmented Generation (RAG)
- LLM-based retention brief generation
- Pydantic validation
- JSONL output generation

## 2. Implementation

### 2.1 Subscriber Data Retrieval

- Retrieved subscriber information from `data/tataplay.db`.
- Retrieved recharge history from the SQLite `recharges` table.
- Used the shared feature engineering function from `src/features.py`.
- Used cutoff date: 31 March 2026.
- Computed successful and failed recharge counts and recency features.

### 2.2 Churn Probability Verification

- Loaded the trained model from `outputs/churn_model.joblib`.
- Re-scored each subscriber using the same feature set used in Part B.
- Compared the recalculated churn probability with the saved probability in `outputs/retention_priority.csv`.
- Verified that probabilities matched up to four decimal places.

### 2.3 Risk Classification

Subscribers were classified into risk bands:

| Risk Band | Churn Probability |
|---|---|
| High | >= 0.40 |
| Medium | >= 0.20 and < 0.40 |
| Low | < 0.20 |

### 2.4 Customer Segmentation

- Retrieved subscriber segment information from `outputs/segments.csv`.
- Included segment information in the retention brief context.

### 2.5 RAG Policy Retrieval

- Reused the policy retrieval pipeline from Part D.
- Retrieved the top 3 relevant policy chunks for each subscriber.
- Constructed the retrieval query using risk band, tenure, and failed recharge count.
- Included retrieved policy context in the LLM prompt.
- Used `retention_offers_policy.txt` as the required policy source.

### 2.6 LLM Retention Brief Generation

The LLM generated structured retention recommendations based on subscriber facts and retrieved policy context.

Retention rules:

1. High risk with 3 or more failed recharges: recommend an auto-renew setup call and grace extension.
2. High risk with tenure of 12 months or more: recommend a 15% loyalty discount.
3. Other High risk subscribers: recommend a free add-on pack for 2 months.
4. Medium or Low risk subscribers: recommend no retention offer.

### 2.7 Pydantic Validation

Created a `RetentionBrief` schema with:

- subscriber_id
- risk_band
- recommended_action
- policy_source

Implemented response parsing and one retry for invalid LLM responses.

Validated:
- Subscriber ID consistency
- Risk band consistency
- Required policy source
- Existence of the policy source file

## 3. Results

Successfully generated retention briefs for all 15 priority subscribers.

### Risk Distribution

| Risk Band | Subscribers |
|---|---:|
| High | 14 |
| Medium | 1 |
| Low | 0 |
| **Total** | **15** |

### Recommended Action Distribution

| Recommended Action | Count |
|---|---:|
| Auto-renew setup call + 7-day grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |
| **Total** | **15** |

## 4. Output File

Generated output:

`outputs/retention_briefs.jsonl`

Each JSONL record contains:

- Subscriber facts
- Churn probability
- Risk band
- Tenure
- Failed recharge count
- Customer segment
- Validated retention brief

## 5. Verification

| Verification | Result |
|---|---|
| Python syntax check | Passed |
| Module import test | Passed |
| Single subscriber test | Passed |
| Churn probability verification | Passed for all 15 successful briefs |
| LLM generation | Successful for all 15 |
| Pydantic validation | Passed for all 15 |
| Unique subscriber count | 15 |
| Total JSONL records | 15 |
| Final output validation | Passed |

## 6. Limitations

1. **LLM dependency:** The quality and consistency of generated retention briefs depend on the configured LLM. Even with structured validation, the system cannot guarantee that every recommendation is commercially optimal.

2. **Policy retrieval limitations:** RAG quality depends on policy document coverage, chunk size, overlap, and retrieval similarity. Relevant policy information may not always appear in the top 3 retrieved chunks.

3. **Rule-based recommendations:** Retention recommendations use predefined business rules. They do not dynamically optimize discounts or estimate the financial impact of each offer.

4. **Historical data limitation:** Churn probabilities and subscriber features depend on the available historical dataset and the cutoff date of 31 March 2026. Changes after that date are not reflected.

5. **Mock LLM limitation:** Results generated through the offline mock LLM may not represent the quality or variability of a production LLM.

6. **Operational limitation:** The generated briefs are recommendations. Actual retention actions require business approval and integration with customer support or recharge systems.

## 7. Conclusion

Part D Task 5 was successfully implemented.

The system generated and validated 15 personalized retention briefs using SQLite, machine learning, customer segmentation, RAG, an LLM, and Pydantic.

All 15 subscriber records were successfully saved in JSONL format and passed final output validation.
