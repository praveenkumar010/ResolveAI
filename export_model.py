"""Export fitted TF-IDF and linear classifier without publishing raw complaints."""
import json
from pathlib import Path
import joblib
b=joblib.load("artifacts/model.joblib")
model=b["model"];v=model.steps[0][1];clf=model.steps[1][1]
if b["metrics"]["selected_model"]=="logistic_regression":
    kind="logistic";coef=clf.coef_;intercept=clf.intercept_
else:
    kind="nb";coef=clf.feature_log_prob_;intercept=clf.class_log_prior_
data={"kind":kind,"classes":model.classes_.tolist(),"vocab":{word:int(index) for word,index in v.vocabulary_.items()},"idf":v.idf_.tolist(),"coef":coef.tolist(),"intercept":intercept.tolist(),"metrics":b["metrics"]}
out=Path("site");out.mkdir(exist_ok=True)
(out/"model.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":")))
texts=["My credit card was charged twice.","The debt collector calls my office.","A late mortgage payment was not credited.","My student loan payment was misapplied.","My checking account overdraft fee is wrong.","The transfer never arrived.","The credit report shows an account I never opened.","My car loan has an incorrect balance.","I am unable to repay a payday loan.","zzzz qqqq unknownword","Repeated repeated WORDS and punctuation!","Please review unauthorized charges on my account."]
Path("parity.json").write_text(json.dumps([{"text":t,"probs":p.tolist()} for t,p in zip(texts,model.predict_proba(texts))],allow_nan=False))
