"""One exploratory continuation of the existing focused model; no QS50 training."""
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo))
from src.quantasound.dataset import ManifestAudioDataset,load_manifest,load_taxonomy
from src.quantasound.model import QuantaSoundCNN
from src.quantasound.train import FeatureCacheDataset,evaluate

base_path=repo/"models/experimental/eleven_class_cnn.pt"
manifest_path=repo/"data/manifests/eleven_class_uploader_grouped_v1.jsonl"
taxonomy_path=repo/"data/taxonomy/eleven_class_taxonomy_v1.csv"
cache_dir=repo/"artifacts/eleven_class_uploader_grouped_v1/feature_cache"
output=repo/"artifacts/horn_lastblock_v1"
assert not output.exists()
output.mkdir(parents=True)
seed=2027
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
start=time.perf_counter(); process=psutil.Process(); peak_rss=process.memory_info().rss
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base_sha=sha(base_path)
assert base_sha=="cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38"
checkpoint=torch.load(base_path,map_location="cpu",weights_only=True)
manifest_sha=sha(manifest_path);taxonomy_sha=sha(taxonomy_path)
assert checkpoint["training_manifest_sha256"]==manifest_sha and checkpoint["taxonomy_sha256"]==taxonomy_sha
records=load_manifest(manifest_path);taxonomy=load_taxonomy(taxonomy_path)
assert not any(r["recording_id"].startswith("QS50-") for r in records)
for split in ("train","validation"):
    meta=json.loads((cache_dir/f"{split}.json").read_text())
    assert meta["manifest_sha256"]==manifest_sha and meta["taxonomy_sha256"]==taxonomy_sha
source={s:ManifestAudioDataset(records,taxonomy,s,manifest_path.parent) for s in ("train","validation")}
data={s:FeatureCacheDataset(source[s],cache_dir,s,manifest_sha,taxonomy_sha) for s in source}
assert len(data["train"])==2236 and len(data["validation"])==437
horn=checkpoint["class_ids"].index("/m/0912c9")
assert horn==7
y=np.asarray(data["train"].y,dtype=np.float32)
mask=np.asarray(data["train"].mask,dtype=np.float32)
positive=np.sum(y*mask,axis=0); negative=np.sum(mask,axis=0)-positive
assert int(positive[horn])==28
pos_weight=torch.tensor(np.clip(negative/np.maximum(positive,1),1,8),dtype=torch.float32)
class_weight=torch.ones(11);class_weight[horn]=3.0
sampler_weights=[8.0 if "/m/0912c9" in r["labels"] else 1.0 for r in source["train"].records]
sampler=WeightedRandomSampler(sampler_weights,num_samples=640,replacement=True,
                              generator=torch.Generator().manual_seed(seed))
train_loader=DataLoader(data["train"],batch_size=16,sampler=sampler,num_workers=0)
val_loader=DataLoader(data["validation"],batch_size=32,shuffle=False,num_workers=0)
thresholds=torch.tensor(checkpoint["thresholds"],dtype=torch.float32)
model=QuantaSoundCNN(11);model.load_state_dict(checkpoint["model_state_dict"])
base_metrics=evaluate(model,val_loader,thresholds,torch.device("cpu"))
print(json.dumps({"epoch":0,"horn":base_metrics["per_class"][horn],
                  "micro_f1":base_metrics["micro_f1"],"macro_f1":base_metrics["macro_f1"]}),flush=True)
for block in model.features[:3]:
    for p in block.parameters():p.requires_grad_(False)
optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4,weight_decay=1e-4)
history=[];best=None
for epoch in range(1,5):
    model.train()
    for block in model.features[:3]:block.eval()
    losses=[]
    for x,target,observed in train_loader:
        optimizer.zero_grad(set_to_none=True)
        logits=model(x)
        terms=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction="none",pos_weight=pos_weight)
        per_row=(terms*observed*class_weight).sum(dim=1)/observed.sum(dim=1).clamp_min(1)
        loss=per_row.mean()
        loss.backward();optimizer.step()
        losses.append(float(loss.detach()))
        peak_rss=max(peak_rss,process.memory_info().rss)
    metrics=evaluate(model,val_loader,thresholds,torch.device("cpu"))
    entry={"epoch":epoch,"train_loss":float(np.mean(losses)),"horn":metrics["per_class"][horn],
           "micro_f1":metrics["micro_f1"],"macro_f1":metrics["macro_f1"],
           "mean_average_precision":metrics["mean_average_precision"]}
    history.append(entry)
    key=(entry["horn"]["f1"],entry["micro_f1"],-entry["horn"]["confusion_matrix"]["fp"])
    if best is None or key>best["key"]:
        best={"key":key,"entry":entry,"state":copy.deepcopy(model.state_dict())}
    print(json.dumps(entry),flush=True)

selected=best["entry"]
base_horn=base_metrics["per_class"][horn]; trial_horn=selected["horn"]
fp=trial_horn["confusion_matrix"]["fp"];tn=trial_horn["confusion_matrix"]["tn"]
gate=(trial_horn["f1"]>base_horn["f1"] and fp/(fp+tn)<=0.10 and
      selected["micro_f1"]>=base_metrics["micro_f1"]-0.02 and
      selected["macro_f1"]>=base_metrics["macro_f1"]-0.02)
candidate=copy.deepcopy(checkpoint)
candidate.pop("optimizer_state_dict",None)
candidate["model_state_dict"]={k:v.detach().cpu().clone() for k,v in best["state"].items()}
candidate["initialization"]="continued_from_team_trained_focused_checkpoint"
candidate["last_block_horn_fine_tune"]={"base_checkpoint_sha256":base_sha,"seed":seed,
     "train_manifest_sha256":manifest_sha,"validation_only_selection":True,
     "qs50_used_for_training_or_selection":False,"selected_epoch":selected["epoch"],
     "sampled_rows_per_epoch":640,"horn_positive_sampler_weight":8,
     "horn_loss_multiplier":3,"learning_rate":1e-4,"validation_gate_passed":gate}
assert candidate["thresholds"]==checkpoint["thresholds"]
path=output/("eleven_class_horn_lastblock_candidate.pt" if gate else "eleven_class_horn_lastblock_rejected_trial.pt")
torch.save(candidate,path)
report={"status":"candidate_passed_validation_gate" if gate else "trained_trial_rejected_on_validation",
        "candidate_deployed":False,"base_checkpoint_sha256":base_sha,"trial_checkpoint_sha256":sha(path),
        "trial_checkpoint":str(path.relative_to(repo)),"qs50_used_for_training_or_selection":False,
        "test_features_or_predictions_used":False,"thresholds_unchanged":True,
        "train_positive_horn_rows":int(positive[horn]),"train_known_negative_horn_rows":int(negative[horn]),
        "base_validation":{"horn":base_horn,"micro_f1":base_metrics["micro_f1"],"macro_f1":base_metrics["macro_f1"]},
        "selected_validation":selected,"history":history,"validation_gate_passed":gate,
        "cpu_seconds":round(time.perf_counter()-start,3),"peak_process_rss_mb":round(peak_rss/2**20,1),
        "note":"Existing four-block CNN; first three blocks frozen, last block and classifier continued on train only; validation selects epoch. Source labels are weak."}
(output/"training_report.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({"status":report["status"],"selected_epoch":selected["epoch"],
                  "base_horn_f1":base_horn["f1"],"selected_horn_f1":trial_horn["f1"],
                  "selected_horn_tp":trial_horn["confusion_matrix"]["tp"],
                  "selected_horn_fp":fp,"cpu_seconds":report["cpu_seconds"],
                  "peak_process_rss_mb":report["peak_process_rss_mb"],
                  "trial_checkpoint_sha256":report["trial_checkpoint_sha256"]},indent=2),flush=True)
