"""Run a locked post-development holdout for one task."""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evoworld_lean import EvoWorldLean
from evoworld_lean.model import DATASETS

def file_sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<22),b""): h.update(block)
    return h.hexdigest()
def load(path):
    if path.suffix.lower()==".csv":
        # Keep the locked holdout entry point independent of pandas.  The
        # audited workstation has a NumPy/numexpr ABI mismatch in pandas, and
        # a standard-library reader is sufficient for the raw benchmark CSV.
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows=csv.reader(handle)
            header=next(rows, None)
            if not header: raise ValueError("CSV is empty")
            date_idx=next((i for i,v in enumerate(header) if v.lower()=="date"), None)
            values=[[float(v) for i,v in enumerate(row) if i!=date_idx] for row in rows if row]
        return np.asarray(values,dtype="f")
    with np.load(path,allow_pickle=False) as z:
        x=z["data"] if "data" in z else z["values"]
        return x[:,:,0] if x.ndim==3 else x
def main():
    p=argparse.ArgumentParser();p.add_argument("--task",required=True,choices=tuple(DATASETS));p.add_argument("--input",required=True,type=Path);p.add_argument("--output",required=True,type=Path);p.add_argument("--start",type=int);p.add_argument("--horizon",type=int);a=p.parse_args()
    meta=DATASETS[a.task];m=EvoWorldLean(a.task);x=np.ascontiguousarray(load(a.input),dtype="f")
    if x.ndim!=2 or x.shape[1]!=m.channels: raise ValueError(f"Expected [time,{m.channels}], got {x.shape}")
    start=meta["end_test"] if a.start is None else a.start; h=m.horizons[-1] if a.horizon is None else a.horizon
    if h not in m.horizons: raise ValueError(f"horizon must be one of {m.horizons}")
    if start<meta["end_test"]: raise ValueError("Blind holdout must start after archived test boundary")
    if start+h>len(x): raise ValueError("Input does not contain requested blind future")
    # The production stream has a hash-locked training prefix.  Warm it up
    # using only real observations up to the blind origin, then score the
    # single forecast issued at that origin.  Passing x[:start] directly to
    # ``start`` would bypass the stream contract because ``start`` accepts the
    # exact training prefix only.
    pred=m.start(x[:meta["end_train"]])
    for row in x[meta["end_train"]:start]:
        pred=m.update(row)
    pred=np.asarray(pred, dtype=np.float64)
    err=np.asarray(pred[:h]-x[start:start+h],dtype=np.float64)
    # Match evoworld_lean.engine.corrections.metrics: average over contiguous
    # 12-step blocks independently for each channel.
    e=err.T[None]
    level=float(np.mean(e.reshape(1,m.channels,-1,12).mean(-1)**2))
    mse=float(np.mean(err**2))
    record={"task":a.task,"start":start,"horizon":h,"end_train":int(meta["end_train"]),"end_test":int(meta["end_test"]),"source_file":str(a.input),"source_sha256":file_sha256(a.input),"rows":int(len(x)),"channels":int(x.shape[1]),"metrics":{"MSE":mse,"MAE":float(np.mean(np.abs(err))),"level12":level,"wave12":mse-level},"selection":"frozen EvoWorldLean, no blind-holdout tuning"}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(a.output)
if __name__=="__main__": main()
