# ResolveAI

An NLP complaint-triage prototype using TF-IDF, logistic regression or multinomial naive Bayes, cosine similarity, a FastAPI inference API and a responsive web interface. No paid APIs.

## Quick start
Python 3.11–3.13:
```bash
pip install -r requirements.txt
python train.py --demo
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 or /docs. Use fictional or anonymized inputs. The application does not persist complaints. Only load trusted locally trained joblib artifacts.

## Real data
Download the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) CSV to data/complaints.csv. Required columns: Product, Consumer complaint narrative.
```bash
python train.py --data data/complaints.csv --max-rows 30000
python -m pytest -q
```
Remove short narratives and exact normalized duplicates; exclude rare classes and sample per class. Stratified 60/20/20 split, fit TF-IDF only on training text, choose model by validation macro F1, evaluate once on held-out test. Similarity uses TF-IDF cosine similarity, not transformers. Priority is a keyword heuristic, not a learned urgency model. Low-confidence and unknown text require human review.

## Observed local demo results
60 authored synthetic complaints, 36/12/12 split, six classes. Logistic regression selected (validation tie). Test accuracy and macro F1 83.33% (10/12 correct); majority baseline 16.67%. Four API/fixture tests passed on the original package. These figures are not real complaint-routing performance.

## API
GET /api/info: evaluation metrics. POST /api/predict: JSON with text and optional candidates (list of comparison texts). GET /docs: OpenAPI docs.

## Limitations
Real-data evaluation, temporal/near-duplicate-aware splitting, probability calibration, operational department mapping, case persistence, analytics, authentication and live deployment remain outstanding. Do not send sensitive customer information to a public demo or use for automated financial/legal decisions.

## Interview topics
TF-IDF, logistic regression vs naive Bayes, class imbalance, macro F1, cosine similarity and vocabulary leakage.
