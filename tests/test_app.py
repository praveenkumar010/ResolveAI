from fastapi.testclient import TestClient
from app import app
from train import fixture
c=TestClient(app)
def test_home_and_docs():
    assert c.get('/').status_code==200 and 'ResolveAI' in c.get('/').text
    assert c.get('/openapi.json').status_code==200

def test_prediction_similarity_and_urgency():
    t='There is an unauthorized charge on my credit card'; r=c.post('/api/predict',json={'text':t,'candidates':[t,'Mortgage escrow issue']}); assert r.status_code==200
    d=r.json(); assert d['category'] in c.get('/api/info').json()['metrics']['classes']
    assert d['similar_candidates'][0]=={'candidate_index':1,'cosine_similarity':1.0}
    assert d['needs_review'] and d['suggested_priority']=='review urgently'

def test_invalid_inputs_and_unknown_text():
    assert c.post('/api/predict',json={'text':'hi'}).status_code==422
    assert c.post('/api/predict',json={'text':' '*12}).status_code==422
    r=c.post('/api/predict',json={'text':'zzzzzz qqqqqqqq'}); assert r.status_code==200 and r.json()['needs_review']

def test_fixture_has_unique_examples():
    d=fixture(); assert d.text.is_unique and d.label.nunique()==6
