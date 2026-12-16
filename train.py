"""Train complaint routing models using a local CFPB export or authored synthetic fixtures."""
import argparse,json,re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score,accuracy_score,classification_report
ROOT=Path(__file__).resolve().parent
EXAMPLES={
'Credit card':['My card has an unauthorized purchase','The card issuer charged an unexpected annual fee','I dispute a credit card charge','My credit card interest rate increased without notice','My card payment was posted late','The credit limit was reduced without explanation','A replacement credit card never arrived','A merchant refunded my card but the credit is missing','My credit card reward points disappeared','I cannot close my credit card account'],
'Checking or savings account':['My checking account was frozen','I cannot access my savings balance','The bank charged an overdraft fee','My bank deposit is missing','The ATM retained my debit card','My savings account was closed unexpectedly','Direct deposit has not appeared in my checking account','I was charged a monthly bank account fee','My bank withdrawal was declined','My account statement shows a wrong balance'],
'Debt collection':['A debt collector keeps calling my workplace','A collection agency is demanding a debt I do not owe','I requested proof of a collection debt','The collector is threatening legal action','A paid debt is still being collected','A debt collector contacted my relatives','A collection notice has the wrong amount','I am receiving calls for someone else’s debt','A collector refuses to verify the debt','My debt settlement was not recorded by the collection company'],
'Mortgage':['My mortgage servicer lost my monthly payment','The lender denied my mortgage modification','My home loan escrow is incorrect','My mortgage interest rate changed unexpectedly','The mortgage company is threatening foreclosure','My mortgage refinance closing was delayed','Property taxes were not paid from mortgage escrow','I cannot obtain a mortgage payoff statement','The home loan servicer misapplied my payment','My mortgage application was rejected without explanation'],
'Credit reporting':['My credit report shows an account that is not mine','The credit bureau will not correct an error','A paid balance is still on my credit report','My credit file has incorrect personal details','An unauthorized credit inquiry appeared','I disputed a credit report entry but it remains','My credit score dropped due to inaccurate reporting','The bureau mixed up my credit file with another person','A closed account is listed as open on my credit report','My credit freeze was not removed as requested'],
'Money transfer':['My wire transfer never reached the recipient','Money was deducted but the transfer failed','An international remittance is delayed','My payment app sent funds to the wrong person','A transfer service charged an unexpected fee','My electronic money transfer is pending','The recipient did not receive the mobile wallet payment','I cannot cancel a duplicate money transfer','A remittance provider refuses to refund a failed transfer','The payment service reversed a completed money transfer']}

def clean(text): return re.sub(r'\s+',' ',str(text)).strip().lower()
def load_data(path,max_rows):
    cols=['Consumer complaint narrative','Product']; df=pd.read_csv(path,usecols=cols).dropna().rename(columns={cols[0]:'text',cols[1]:'label'})
    df['text']=df.text.map(clean); df=df[df.text.str.len()>=20].drop_duplicates('text'); counts=df.label.value_counts(); df=df[df.label.isin(counts[counts>=20].index)]
    labels=df.label.nunique(); quota=max(20,max_rows//max(1,labels)); df=pd.concat([g.sample(min(len(g),quota),random_state=42) for _,g in df.groupby('label')],ignore_index=True)
    if df.label.nunique()<2: raise ValueError('Need at least two products with sufficient unique narratives')
    return df

def fixture(): return pd.DataFrame([(clean(t),label) for label,ts in EXAMPLES.items() for t in ts],columns=['text','label'])

def train(df,source,out):
    out.mkdir(parents=True,exist_ok=True); tr,rest=train_test_split(df,test_size=.4,stratify=df.label,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=rest.label,random_state=43)
    models={name:make_pipeline(TfidfVectorizer(ngram_range=(1,2),max_features=60000,sublinear_tf=True,min_df=1 if source.startswith("synthetic") else 5),clf) for name,clf in [('logistic_regression',LogisticRegression(max_iter=500,class_weight='balanced')),('multinomial_nb',MultinomialNB(alpha=.5))]}; vals={}
    for name,m in models.items():
        m.fit(tr.text,tr.label); vals[name]=float(f1_score(va.label,m.predict(va.text),average='macro',zero_division=0))
    name=max(vals,key=vals.get); model=models[name]; pred=model.predict(te.text)
    metrics={'data_source':source,'selected_model':name,'validation_macro_f1':vals,'test_macro_f1':float(f1_score(te.label,pred,average='macro',zero_division=0)),'test_accuracy':float(accuracy_score(te.label,pred)),'test_majority_baseline_accuracy':float((te.label==tr.label.mode().iloc[0]).mean()),'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),'classes':sorted(df.label.unique().tolist()),'class_report':classification_report(te.label,pred,output_dict=True,zero_division=0),'limitations':'Random stratified split; exact normalized duplicates removed for CFPB, near-duplicates and temporal drift not addressed. Probabilities are not calibrated.'}
    joblib.dump({'model':model,'metrics':metrics},out/'model.joblib',compress=3); (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps({k:v for k,v in metrics.items() if k!='class_report'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--data',type=Path); g.add_argument('--demo',action='store_true'); p.add_argument('--max-rows',type=int,default=30000); p.add_argument('--out',type=Path,default=ROOT/'artifacts'); a=p.parse_args(); train(fixture() if a.demo else load_data(a.data,a.max_rows),'synthetic authored complaints' if a.demo else f'CFPB user-provided {a.data.name}',a.out)
