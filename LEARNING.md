# Learn ResolveAI
## Architecture
Historical CFPB extract -> pandas cleaning and deduplication -> sampled classes -> stratified train/validation/test split -> TF-IDF -> logistic regression and multinomial naive Bayes -> validation macro F1 selection -> held-out test -> model export -> browser inference. FastAPI remains available locally.
## Interview guide
1. TF-IDF: sublinear term frequency times inverse document frequency; L2-normalized vectors.
2. Fit vocabulary only on training data to avoid leakage.
3. Logistic regression converts linear class scores to probabilities; useful for sparse text.
4. Naive Bayes estimates token likelihoods and class priors; assumes conditional independence.
5. Macro F1 averages each class's F1, weighting minority classes equally.
6. The dot product of L2-normalized vectors is cosine similarity.
7. Human review is important because scores are uncalibrated and categories may shift. Urgency is a heuristic.
8. Pages exports IDF, vocabulary and weights. JavaScript reconstructs features; CI verifies numerical parity and tests Chromium.
9. Improvements: temporal split, near-duplicate grouping, calibration, multilingual features and validated priority prediction.
## Study order
Read fetch_cfpb.py, train.py, app.py, export_model.py, site/inference.mjs, tests/test_app.py and .github/workflows/pages.yml. Be transparent about AI-assisted development and practice explaining and modifying the code independently.
