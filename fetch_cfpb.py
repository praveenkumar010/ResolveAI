"""Download a bounded sample from the public CFPB API; never commit narratives."""
import csv,json,time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen,Request
URL='https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/'
PRODUCTS=['Credit card','Checking or savings account','Debt collection','Mortgage','Credit reporting or other personal consumer reports','Money transfer, virtual currency, or money service']
rows=[]
for product in PRODUCTS:
    params={'format':'json','size':500,'frm':0,'has_narrative':'true','product':product,'no_aggs':'true','no_highlight':'true','sort':'created_date_desc'}
    with urlopen(Request(URL+'?'+urlencode(params),headers={'User-Agent':'ResolveAI research prototype (public portfolio)'}),timeout=60) as response:
        payload=json.load(response)
    hits=payload['hits']['hits']
    for hit in hits:
        s=hit['_source']; text=s.get('complaint_what_happened')
        if isinstance(text,str) and len(text.strip())>=20:
            rows.append({'Product':s.get('product',product),'Consumer complaint narrative':text})
    time.sleep(.3)
if len(rows)<120 or len({r['Product'] for r in rows})<2:
    raise RuntimeError('Insufficient public narrative data returned; no synthetic fallback')
Path('data').mkdir(exist_ok=True)
with open('data/complaints.csv','w',newline='',encoding='utf-8') as file:
    writer=csv.DictWriter(file,fieldnames=['Product','Consumer complaint narrative']); writer.writeheader(); writer.writerows(rows)
print(f'Downloaded {len(rows)} public narratives; data not committed')
