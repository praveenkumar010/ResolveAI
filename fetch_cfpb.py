"""Fetch a historical public CFPB extract distributed with the smltar textbook.
Never commit complaint narratives or redistribute raw data in artifacts.
Source: https://github.com/EmilHvitfeldt/smltar/blob/master/data/complaints.csv.gz
"""
from pathlib import Path
from urllib.request import urlopen, Request
import shutil
import pandas as pd

URL = "https://raw.githubusercontent.com/EmilHvitfeldt/smltar/master/data/complaints.csv.gz"
Path("data").mkdir(exist_ok=True)
archive = Path("data/complaints.csv.gz")
with urlopen(Request(URL, headers={"User-Agent":"ResolveAI portfolio benchmark"}), timeout=120) as response, archive.open("wb") as dest:
    shutil.copyfileobj(response, dest)
columns = pd.read_csv(archive, nrows=0).columns
normalized = {str(c).lower().strip().replace(" ", "_"): c for c in columns}
label = normalized["product"]
text = normalized["consumer_complaint_narrative"]
data = pd.read_csv(archive, usecols=[label, text]).dropna()
data = data.rename(columns={label:"Product", text:"Consumer complaint narrative"})
data = data[data["Consumer complaint narrative"].str.len() >= 20]
if len(data) < 120 or data.Product.nunique() < 2:
    raise RuntimeError("Historical extract has insufficient narrative data")
data.to_csv("data/complaints.csv", index=False)
print(f"Loaded {len(data)} historical public complaints across {data.Product.nunique()} products")
