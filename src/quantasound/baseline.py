"""Multi-output Random Forest baseline using handcrafted log-Mel statistics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from .dataset import ManifestAudioDataset, load_manifest, load_taxonomy


def summarize_log_mel(features: np.ndarray) -> np.ndarray:
    """Summarize (1, mel, time) features using time statistics per Mel band."""
    values=np.asarray(features,dtype=np.float32)
    if values.ndim!=3 or values.shape[0]!=1:
        raise ValueError("Expected one-channel (1, mel, time) log-Mel features")
    values=values[0]
    return np.concatenate([values.mean(axis=1),values.std(axis=1),
                           np.percentile(values,10,axis=1),np.percentile(values,90,axis=1)])


def collect_complete(dataset: ManifestAudioDataset) -> tuple[np.ndarray,np.ndarray,int]:
    xs=[];ys=[];excluded=0
    for i in range(len(dataset)):
        features,target,observed=dataset[i]
        if not bool(observed.all()):
            excluded+=1;continue
        xs.append(summarize_log_mel(features.numpy()));ys.append(target.numpy())
    if not xs: raise ValueError("No fully observed rows available for Random Forest baseline")
    return np.stack(xs),np.stack(ys).astype(np.int8),excluded


def run_baseline(manifest: Path,taxonomy_path: Path,output_path: Path,seed: int=42,
                 n_estimators:int=200) -> dict:
    records=load_manifest(manifest);taxonomy=load_taxonomy(taxonomy_path)
    splits={name:ManifestAudioDataset(records,taxonomy,name,manifest.parent) for name in ("train","validation","test")}
    X={};y={};excluded={}
    for name,dataset in splits.items():
        X[name],y[name],excluded[name]=collect_complete(dataset)
    model=RandomForestClassifier(n_estimators=n_estimators,random_state=seed,n_jobs=-1,
                                 class_weight=None,max_features="sqrt")
    model.fit(X["train"],y["train"])
    val_prob=model.predict_proba(X["validation"])
    if isinstance(val_prob,list):
        columns=[]
        for j,part in enumerate(val_prob):
            indices=np.where(np.asarray(model.classes_[j])==1)[0]
            columns.append(part[:,int(indices[0])] if len(indices) else np.zeros(len(X["validation"])))
        val_prob=np.column_stack(columns)
    thresholds=[]
    grid=np.arange(.1,.91,.05)
    for j in range(y["validation"].shape[1]):
        if y["validation"][:,j].sum()==0: thresholds.append(.5);continue
        scores=[f1_score(y["validation"][:,j],val_prob[:,j]>=t,zero_division=0) for t in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    probs=model.predict_proba(X["test"])
    if isinstance(probs,list):
        columns=[]
        for j,part in enumerate(probs):
            indices=np.where(np.asarray(model.classes_[j])==1)[0]
            columns.append(part[:,int(indices[0])] if len(indices) else np.zeros(len(X["test"])))
        probs=np.column_stack(columns)
    truth=y["test"].astype(bool);pred=probs>=np.asarray(thresholds)[None,:]
    per=[];aps=[]
    for j,row in enumerate(taxonomy):
        precision,recall,f1,support=precision_recall_fscore_support(truth[:,j],pred[:,j],average="binary",zero_division=0)
        ap=float(average_precision_score(truth[:,j],probs[:,j])) if truth[:,j].sum() else None
        per.append({"class_id":row["class_id"],"display_name":row["display_name"],"precision":float(precision),
                    "recall":float(recall),"f1":float(f1),"support":int(truth[:,j].sum()),"average_precision":ap})
        if ap is not None:aps.append(ap)
    report={"baseline":"RandomForestClassifier on log-Mel mean/std/10th/90th percentile features",
            "fit_scope":"fully observed rows only; weak rows excluded",
            "excluded_weak_rows_by_split":excluded,"rows_by_split":{k:len(v) for k,v in X.items()},
            "n_estimators":n_estimators,"seed":seed,
            "test_micro_f1":float(f1_score(truth,pred,average="micro",zero_division=0)),
            "test_macro_f1":float(f1_score(truth,pred,average="macro",zero_division=0)),
            "test_hamming_loss":float(np.mean(truth!=pred)),
            "test_exact_match":float(np.mean(np.all(truth==pred,axis=1))),
            "test_mean_average_precision":float(np.mean(aps)) if aps else None,
            "thresholds":thresholds,"per_class":per}
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def main()->None:
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--taxonomy",type=Path,default=root/"data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--output",type=Path,default=root/"artifacts/random_forest_baseline.json")
    parser.add_argument("--seed",type=int,default=42);parser.add_argument("--trees",type=int,default=200)
    args=parser.parse_args()
    print(json.dumps(run_baseline(args.manifest,args.taxonomy,args.output,args.seed,args.trees),indent=2))


if __name__=="__main__":main()
