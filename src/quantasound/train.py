"""Train QuantaSoundCNN from random initialization using local labeled audio."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support, average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from .model import QuantaSoundCNN


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, thresholds: torch.Tensor, device: torch.device) -> dict:
    model.eval(); truths=[]; probabilities=[]
    with torch.no_grad():
        for features, targets in loader:
            logits=model(features.to(device))
            truths.append(targets.numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    if not truths: raise ValueError("Evaluation split is empty")
    y=np.concatenate(truths); p=np.concatenate(probabilities); pred=p >= thresholds.cpu().numpy()
    per_precision,per_recall,per_f1,support=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
    ap=[]
    for j in range(y.shape[1]):
        ap.append(float(average_precision_score(y[:,j],p[:,j])) if y[:,j].sum() else None)
    valid=[value for value in ap if value is not None]
    return {"micro_f1":float(f1_score(y,pred,average="micro",zero_division=0)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "hamming_loss":float(hamming_loss(y,pred)),
            "exact_match":float(np.mean(np.all(y==pred,axis=1))),
            "mean_average_precision":float(np.mean(valid)) if valid else None,
            "per_class":[{"precision":float(per_precision[i]),"recall":float(per_recall[i]),
                          "f1":float(per_f1[i]),"support":int(support[i]),"average_precision":ap[i]}
                         for i in range(y.shape[1])],
            "thresholds":thresholds.tolist()}


def run(manifest: Path, taxonomy_path: Path, output_dir: Path, epochs: int = 20,
        batch_size: int = 32, learning_rate: float = 1e-3, seed: int = 42) -> dict:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs and batch size must be positive, and learning rate must be positive")
    seed_everything(seed)
    taxonomy=load_taxonomy(taxonomy_path); records=load_manifest(manifest)
    train_set=ManifestAudioDataset(records,taxonomy,"train",manifest.parent)
    val_set=ManifestAudioDataset(records,taxonomy,"validation",manifest.parent)
    test_set=ManifestAudioDataset(records,taxonomy,"test",manifest.parent)
    if not train_set or not val_set or not test_set:
        raise ValueError("Manifest must contain non-empty train, validation, and test splits")
    train_loader=DataLoader(train_set,batch_size=batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_set,batch_size=batch_size,shuffle=False,num_workers=0)
    test_loader=DataLoader(test_set,batch_size=batch_size,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=QuantaSoundCNN(len(taxonomy)).to(device)
    criterion=nn.BCEWithLogitsLoss(); optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    best=float("inf"); best_state=None; patience=5; stale=0; history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        for features,targets in train_loader:
            features,targets=features.to(device),targets.to(device)
            optimizer.zero_grad(set_to_none=True); loss=criterion(model(features),targets)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        model.eval(); val_losses=[]
        with torch.no_grad():
            for features,targets in val_loader:
                val_losses.append(float(criterion(model(features.to(device)),targets.to(device)).cpu()))
        val_loss=float(np.mean(val_losses)); history.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"validation_loss":val_loss})
        if val_loss < best:
            best=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else:
            stale+=1
            if stale >= patience: break
    assert best_state is not None
    model.load_state_dict(best_state)
    # Thresholds are selected on validation predictions only.
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for features,targets in val_loader:
            ys.append(targets.numpy()); ps.append(torch.sigmoid(model(features.to(device))).cpu().numpy())
    y=np.concatenate(ys); p=np.concatenate(ps)
    grid=np.arange(0.1,0.91,0.05)
    thresholds=[]
    for j in range(y.shape[1]):
        if y[:,j].sum()==0: thresholds.append(0.5); continue
        scores=[f1_score(y[:,j],p[:,j]>=threshold,zero_division=0) for threshold in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    threshold_tensor=torch.tensor(thresholds)
    validation_metrics=evaluate(model,val_loader,threshold_tensor,device)
    test_metrics=evaluate(model,test_loader,threshold_tensor,device)
    output_dir.mkdir(parents=True,exist_ok=True)
    torch.save({"model_state_dict":best_state,"num_classes":len(taxonomy),
                "class_ids":[r["class_id"] for r in taxonomy],
                "display_names":[r["display_name"] for r in taxonomy],
                "thresholds":thresholds,"feature_config":{"sample_rate":16000,"duration_s":4.0,
                "n_fft":1024,"hop_length":256,"n_mels":128},"seed":seed,
                "initialization":"random","pretrained_weights":False},output_dir/"quantasound_cnn.pt")
    report={"best_validation_loss":best,"epochs_run":len(history),"history":history,
            "validation_metrics":validation_metrics,"test_metrics":test_metrics,
            "device":str(device),"seed":seed,"pretrained_weights":False,"model":"QuantaSoundCNN"}
    (output_dir/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def main() -> None:
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--taxonomy",type=Path,default=root/"data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--output-dir",type=Path,default=root/"artifacts/model")
    parser.add_argument("--epochs",type=int,default=20); parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--learning-rate",type=float,default=1e-3); parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    report=run(args.manifest,args.taxonomy,args.output_dir,args.epochs,args.batch_size,args.learning_rate,args.seed)
    print(json.dumps({k:v for k,v in report.items() if k!="history"},indent=2))


if __name__=="__main__": main()
