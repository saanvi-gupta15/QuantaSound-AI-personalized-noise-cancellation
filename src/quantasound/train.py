"""Train QuantaSoundCNN from random initialization using local labeled audio."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support, average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from .model import QuantaSoundCNN


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class FeatureCacheDataset(Dataset):
    """Disk-backed float16 feature cache; labels retain the manifest's mask."""

    def __init__(self, source: ManifestAudioDataset, directory: Path, split: str,
                 manifest_digest: str, taxonomy_digest: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        metadata_path=directory/f"{split}.json"
        paths={name:directory/f"{split}_{name}.dat" for name in ("x","y","mask")}
        identity={"manifest_sha256":manifest_digest,"taxonomy_sha256":taxonomy_digest,
                  "examples":len(source),"classes":len(source.class_ids)}
        metadata=json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        if any(metadata.get(key)!=value for key,value in identity.items()) or not all(p.is_file() for p in paths.values()):
            first,_,_=source[0]
            shape=(len(source),*first.shape)
            x=np.memmap(paths["x"],dtype=np.float16,mode="w+",shape=shape)
            y=np.memmap(paths["y"],dtype=np.uint8,mode="w+",shape=(len(source),len(source.class_ids)))
            mask=np.memmap(paths["mask"],dtype=np.uint8,mode="w+",shape=(len(source),len(source.class_ids)))
            for index in range(len(source)):
                features,target,observed=source[index]
                x[index]=features.numpy().astype(np.float16)
                y[index]=target.numpy().astype(np.uint8)
                mask[index]=observed.numpy().astype(np.uint8)
                if (index+1)%250==0:
                    print(f"Cached {split}: {index+1}/{len(source)}",flush=True)
            x.flush(); y.flush(); mask.flush()
            metadata={**identity,"feature_shape":shape}
            metadata_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        self.shape=tuple(metadata["feature_shape"])
        self.x=np.memmap(paths["x"],dtype=np.float16,mode="r",shape=self.shape)
        self.y=np.memmap(paths["y"],dtype=np.uint8,mode="r",shape=(len(source),len(source.class_ids)))
        self.mask=np.memmap(paths["mask"],dtype=np.uint8,mode="r",shape=(len(source),len(source.class_ids)))

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: int):
        return (torch.from_numpy(np.asarray(self.x[index],dtype=np.float32)),
                torch.from_numpy(np.asarray(self.y[index],dtype=np.float32)),
                torch.from_numpy(np.asarray(self.mask[index],dtype=np.float32)))


def evaluate(model: nn.Module, loader: DataLoader, thresholds: torch.Tensor, device: torch.device) -> dict:
    model.eval(); truths=[]; probabilities=[]; masks=[]; batch_latencies=[]; examples=0
    with torch.no_grad():
        for features, targets, observed in loader:
            if device.type == "cuda": torch.cuda.synchronize(device)
            started=time.perf_counter()
            logits=model(features.to(device))
            if device.type == "cuda": torch.cuda.synchronize(device)
            batch_latencies.append((time.perf_counter()-started)*1000/max(1,len(features)))
            examples+=len(features)
            truths.append(targets.numpy())
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            masks.append(observed.numpy().astype(bool))
    if not truths: raise ValueError("Evaluation split is empty")
    y=np.concatenate(truths); p=np.concatenate(probabilities); mask=np.concatenate(masks)
    pred=p >= thresholds.cpu().numpy(); per_class=[]; aps=[]; flat_y=[]; flat_pred=[]
    for j in range(y.shape[1]):
        known=mask[:,j]
        if not known.any():
            per_class.append({"precision":None,"recall":None,"f1":None,"support":0,"average_precision":None})
            aps.append(None); continue
        precision,recall,f1,support=precision_recall_fscore_support(y[known,j],pred[known,j],average="binary",zero_division=0)
        ap=float(average_precision_score(y[known,j],p[known,j])) if y[known,j].sum() else None
        tn=int(np.sum((y[known,j]==0)&(~pred[known,j])))
        fp=int(np.sum((y[known,j]==0)&pred[known,j]))
        fn=int(np.sum((y[known,j]==1)&(~pred[known,j])))
        tp=int(np.sum((y[known,j]==1)&pred[known,j]))
        per_class.append({"precision":float(precision),"recall":float(recall),"f1":float(f1),"support":int(y[known,j].sum()),"average_precision":ap,
                          "confusion_matrix":{"tn":tn,"fp":fp,"fn":fn,"tp":tp}})
        aps.append(ap); flat_y.extend(y[known,j].tolist()); flat_pred.extend(pred[known,j].tolist())
    valid_ap=[value for value in aps if value is not None]
    scored_f1=[row["f1"] for row in per_class if row["f1"] is not None]
    all_known=mask.all(axis=1)
    exact=float(np.mean(np.all(y[all_known]==pred[all_known],axis=1))) if all_known.any() else None
    result={"micro_f1":float(f1_score(flat_y,flat_pred,zero_division=0)) if flat_y else None,
            "macro_f1":float(np.mean(scored_f1)) if scored_f1 else None,
            "hamming_loss":float(np.mean(np.asarray(flat_y)!=np.asarray(flat_pred))) if flat_y else None,
            "exact_match_fully_observed_rows":exact,
            "mean_average_precision":float(np.mean(valid_ap)) if valid_ap else None,
            "per_class":per_class,"thresholds":thresholds.tolist()}
    result["inference_latency_ms_per_clip_mean"]=float(np.mean(batch_latencies)) if batch_latencies else None
    result["inference_latency_ms_per_clip_p95"]=float(np.percentile(batch_latencies,95)) if batch_latencies else None
    result["evaluation_examples"]=examples
    result["peak_cuda_memory_mb"]=(torch.cuda.max_memory_allocated(device)/(1024**2) if device.type=="cuda" else None)
    return result


def run(manifest: Path, taxonomy_path: Path, output_dir: Path, epochs: int = 20,
        batch_size: int = 32, learning_rate: float = 1e-3, seed: int = 42,
        max_pos_weight: float | None = None, balanced_sampling: bool = False,
        cache_features: bool = False) -> dict:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs and batch size must be positive, and learning rate must be positive")
    seed_everything(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output_dir.mkdir(parents=True, exist_ok=True)
    taxonomy=load_taxonomy(taxonomy_path); records=load_manifest(manifest)
    train_set=ManifestAudioDataset(records,taxonomy,"train",manifest.parent)
    val_set=ManifestAudioDataset(records,taxonomy,"validation",manifest.parent)
    test_set=ManifestAudioDataset(records,taxonomy,"test",manifest.parent)
    if not train_set or not val_set or not test_set:
        raise ValueError("Manifest must contain non-empty train, validation, and test splits")
    if cache_features:
        manifest_digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        taxonomy_digest=hashlib.sha256(taxonomy_path.read_bytes()).hexdigest()
        cache_root=output_dir/"feature_cache"
        train_data=FeatureCacheDataset(train_set,cache_root,"train",manifest_digest,taxonomy_digest)
        val_data=FeatureCacheDataset(val_set,cache_root,"validation",manifest_digest,taxonomy_digest)
        test_data=FeatureCacheDataset(test_set,cache_root,"test",manifest_digest,taxonomy_digest)
    else:
        train_data,val_data,test_data=train_set,val_set,test_set
    positive_counts={class_id:sum(class_id in row["labels"] for row in train_set.records)
                     for class_id in train_set.class_ids}
    observed_counts={class_id:sum(class_id in row.get("observed_labels", train_set.class_ids)
                                  for row in train_set.records)
                     for class_id in train_set.class_ids}
    if max_pos_weight is not None and max_pos_weight < 1:
        raise ValueError("max_pos_weight must be at least one")
    pos_weight=torch.tensor([
        min(max_pos_weight, max(1.0, (observed_counts[class_id]-positive_counts[class_id]) /
                                 max(1, positive_counts[class_id])))
        if max_pos_weight is not None else 1.0
        for class_id in train_set.class_ids],dtype=torch.float32)
    sampler=None
    if balanced_sampling:
        highest=max(positive_counts.values(), default=1)
        sample_weights=[max((min(4.0,(highest/max(1,positive_counts[class_id]))**0.5)
                             for class_id in row["labels"]),default=1.0)
                        for row in train_set.records]
        sampler=WeightedRandomSampler(sample_weights,num_samples=len(train_set),replacement=True)
    train_loader=DataLoader(train_data,batch_size=batch_size,shuffle=sampler is None,
                            sampler=sampler,num_workers=0)
    val_loader=DataLoader(val_data,batch_size=batch_size,shuffle=False,num_workers=0)
    test_loader=DataLoader(test_data,batch_size=batch_size,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=QuantaSoundCNN(len(taxonomy)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    best=float("inf"); best_state=None; best_optimizer_state=None; patience=5; stale=0; history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        for features,targets,observed in train_loader:
            features,targets,observed=features.to(device),targets.to(device),observed.to(device)
            optimizer.zero_grad(set_to_none=True)
            elementwise=nn.functional.binary_cross_entropy_with_logits(
                model(features),targets,reduction="none",pos_weight=pos_weight.to(device))
            if max_pos_weight is not None or balanced_sampling:
                known=observed.sum(dim=1)>0
                loss=((elementwise*observed).sum(dim=1)/observed.sum(dim=1).clamp_min(1))[known].mean()
            else:
                loss=(elementwise*observed).sum()/observed.sum().clamp_min(1)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
        model.eval(); val_losses=[]
        with torch.no_grad():
            for features,targets,observed in val_loader:
                observed=observed.to(device)
                elementwise=nn.functional.binary_cross_entropy_with_logits(
                    model(features.to(device)),targets.to(device),reduction="none",
                    pos_weight=pos_weight.to(device))
                if max_pos_weight is not None or balanced_sampling:
                    known=observed.sum(dim=1)>0
                    val_loss=((elementwise*observed).sum(dim=1)/observed.sum(dim=1).clamp_min(1))[known].mean()
                else:
                    val_loss=(elementwise*observed).sum()/observed.sum().clamp_min(1)
                val_losses.append(float(val_loss.cpu()))
        val_loss=float(np.mean(val_losses)); history.append({"epoch":epoch+1,"train_loss":float(np.mean(losses)),"validation_loss":val_loss})
        print(json.dumps(history[-1]), flush=True)
        (output_dir / "epoch_progress.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_loss < best:
            best=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_optimizer_state=copy.deepcopy(optimizer.state_dict()); stale=0
        else:
            stale+=1
            if stale >= patience: break
    assert best_state is not None
    model.load_state_dict(best_state)
    # Thresholds are selected on validation predictions only.
    model.eval(); ys=[]; ps=[]; masks=[]
    with torch.no_grad():
        for features,targets,observed in val_loader:
            ys.append(targets.numpy()); ps.append(torch.sigmoid(model(features.to(device))).cpu().numpy()); masks.append(observed.numpy().astype(bool))
    y=np.concatenate(ys); p=np.concatenate(ps); mask=np.concatenate(masks)
    grid=np.r_[np.arange(0.05,0.951,0.025),0.975,0.99,0.995,0.999]
    thresholds=[]
    for j in range(y.shape[1]):
        known=mask[:,j]
        if not known.any() or y[known,j].sum()==0: thresholds.append(0.5); continue
        scores=[f1_score(y[known,j],p[known,j]>=threshold,zero_division=0) for threshold in grid]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    threshold_tensor=torch.tensor(thresholds)
    validation_metrics=evaluate(model,val_loader,threshold_tensor,device)
    test_metrics=evaluate(model,test_loader,threshold_tensor,device)
    output_dir.mkdir(parents=True,exist_ok=True)
    torch.save({"model_state_dict":best_state,"optimizer_state_dict":best_optimizer_state,"num_classes":len(taxonomy),
                "class_ids":[r["class_id"] for r in taxonomy],
                "trained_class_ids":sorted({label for row in train_set.records for label in row["labels"]}),
                "display_names":[r["display_name"] for r in taxonomy],
                "thresholds":thresholds,"feature_config":{"sample_rate":16000,"duration_s":4.0,
                "n_fft":1024,"hop_length":256,"n_mels":128},"seed":seed,
                "initialization":"random","pretrained_weights":False,
                "training_manifest_sha256":__import__("hashlib").sha256(manifest.read_bytes()).hexdigest(),
                "taxonomy_sha256":__import__("hashlib").sha256(taxonomy_path.read_bytes()).hexdigest(),
                "max_pos_weight":max_pos_weight,"balanced_sampling":balanced_sampling,
                "cache_features":cache_features},
               output_dir/"quantasound_cnn.pt")
    report={"best_validation_loss":best,"epochs_run":len(history),"history":history,
            "validation_metrics":validation_metrics,"test_metrics":test_metrics,
            "device":str(device),"seed":seed,"pretrained_weights":False,"model":"QuantaSoundCNN",
            "max_pos_weight":max_pos_weight,"balanced_sampling":balanced_sampling,
            "cache_features":cache_features,
            "training_positive_counts":positive_counts,"training_observed_counts":observed_counts}
    (output_dir/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        fig,axis=plt.subplots(figsize=(8,4))
        axis.plot([row["epoch"] for row in history],[row["train_loss"] for row in history],label="Train")
        axis.plot([row["epoch"] for row in history],[row["validation_loss"] for row in history],label="Validation")
        axis.set(xlabel="Epoch",ylabel="Masked BCE loss",title="QuantaSound training history")
        axis.grid(alpha=0.25); axis.legend(); fig.tight_layout(); fig.savefig(output_dir/"loss_curves.png",dpi=150); plt.close(fig)
    except ImportError:
        report["loss_curve_plot"]="not generated: install matplotlib"
    return report


def main() -> None:
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--taxonomy",type=Path,default=root/"data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--output-dir",type=Path,default=root/"artifacts/model")
    parser.add_argument("--epochs",type=int,default=20); parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--learning-rate",type=float,default=1e-3); parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--max-pos-weight",type=float,default=None)
    parser.add_argument("--balanced-sampling",action="store_true")
    parser.add_argument("--cache-features",action="store_true")
    args=parser.parse_args()
    report=run(args.manifest,args.taxonomy,args.output_dir,args.epochs,args.batch_size,
               args.learning_rate,args.seed,args.max_pos_weight,args.balanced_sampling,
               args.cache_features)
    print(json.dumps({k:v for k,v in report.items() if k!="history"},indent=2))


if __name__=="__main__": main()
