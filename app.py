from pathlib import Path
import re
import joblib
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from sklearn.metrics.pairwise import cosine_similarity
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='ResolveAI',version='0.1.0')
class Complaint(BaseModel):
    text:str=Field(min_length=10,max_length=5000)
    candidates:list[str]=Field(default_factory=list,max_length=20)

def bundle():
    p=ROOT/'artifacts/model.joblib'
    if not p.exists(): raise HTTPException(503,'Train the model first with python train.py --demo or --data PATH')
    return joblib.load(p)
@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')
@app.get('/api/info')
def info(): return {'metrics':bundle()['metrics']}
@app.post('/api/predict')
def predict(payload:Complaint):
    if len(payload.text.strip())<10 or any(len(x)>5000 for x in payload.candidates): raise HTTPException(422,'Complaint must contain at least 10 characters; candidates limited to 5000 each')
    b=bundle(); m=b['model']; probs=m.predict_proba([payload.text])[0]; order=probs.argsort()[::-1]; i=order[0]; confidence=float(probs[i]); vect=m.steps[0][1]; query=vect.transform([payload.text]); oov=query.nnz==0
    similar=[]
    if payload.candidates:
        vals=cosine_similarity(query,vect.transform(payload.candidates))[0]
        similar=[{'candidate_index':int(j)+1,'cosine_similarity':round(float(vals[j]),3)} for j in vals.argsort()[::-1][:5] if vals[j]>0]
    urgent=bool(re.search(r'\b(fraud|unauthorized|foreclosure|identity theft|threat|stolen)\b',payload.text,re.I))
    return {'category':str(m.classes_[i]),'model_score':round(confidence,3),'needs_review':oov or confidence<.65 or urgent,'suggested_priority':'review urgently' if urgent else 'standard review','priority_note':'Keyword heuristic, not a trained urgency model. All decisions require human review.','top_categories':[{'category':str(m.classes_[j]),'score':round(float(probs[j]),3)} for j in order[:3]],'similar_candidates':similar,'source':b['metrics']['data_source'],'note':'Uncalibrated score; category is a suggested routing label, not a final decision.'}
