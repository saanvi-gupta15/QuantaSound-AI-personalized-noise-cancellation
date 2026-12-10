"""Audit class coverage, label observability, groups, and manifest provenance."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quantasound.dataset import load_manifest, load_taxonomy
from quantasound.model import QuantaSoundCNN


def audit(manifest_path: Path, taxonomy_path: Path) -> dict:
    rows=load_manifest(manifest_path); taxonomy=load_taxonomy(taxonomy_path)
    classes={r["class_id"]:r["display_name"] for r in taxonomy}
    report={"recording_count":len(rows),"taxonomy_count":len(taxonomy),"splits":{},"classes":{},
            "provenance_missing":[],"label_completeness":dict(Counter(r["label_completeness"] for r in rows))}
    file_bytes=0;missing_audio=[]
    for row in rows:
        audio_path=Path(row["audio_uri"])
        if not audio_path.is_absolute():audio_path=manifest_path.parent/audio_path
        if audio_path.exists():file_bytes+=audio_path.stat().st_size
        else:missing_audio.append({"recording_id":row["recording_id"],"audio_uri":row["audio_uri"]})
    by_split=defaultdict(list)
    for row in rows: by_split[row["split"]].append(row)
    for split,items in by_split.items():
        report["splits"][split]={"recordings":len(items),"groups":len({r["group_id"] for r in items}),
                                 "datasets":dict(Counter(r.get("dataset","unknown") for r in items))}
    for row in rows:
        for field in ("dataset","source_id","license","audio_uri"):
            if not row.get(field):report["provenance_missing"].append({"recording_id":row["recording_id"],"field":field})
    for class_id,name in classes.items():
        positive=Counter();observed=Counter();positive_groups=defaultdict(set)
        for row in rows:
            split=row["split"]
            if class_id in row["labels"]:
                positive[split]+=1;positive_groups[split].add(row["group_id"])
            known=row["label_completeness"]=="complete" or class_id in row.get("observed_labels",[])
            if known:observed[split]+=1
        report["classes"][class_id]={"name":name,"positive_by_split":dict(positive),"observed_by_split":dict(observed),
                                     "train_positive":positive.get("train",0),
                                     "validation_positive":positive.get("validation",0),
                                     "test_positive":positive.get("test",0),
                                     "distinct_positive_groups_by_split":{split:len(groups) for split,groups in positive_groups.items()}}
    report["classes_without_train_positive"]=[k for k,v in report["classes"].items() if v["train_positive"]==0]
    report["classes_without_validation_positive"]=[k for k,v in report["classes"].items() if v["validation_positive"]==0]
    report["classes_without_test_positive"]=[k for k,v in report["classes"].items() if v["test_positive"]==0]
    report["supports_all_527_in_every_split"]=all(
        report["classes"][k][f"{split}_positive"]>0
        for k in classes for split in ("train","validation","test"))
    model=QuantaSoundCNN(len(taxonomy));parameters=sum(p.numel() for p in model.parameters())
    report["storage_and_compute_estimate"]={"source_audio_bytes_present":file_bytes,
        "source_audio_gib_present":round(file_bytes/(1024**3),4),"missing_audio_files":missing_audio,
        "model_parameter_count":parameters,"float32_weights_mb":round(parameters*4/(1024**2),2),
        "approx_adam_training_state_mb":round(parameters*16/(1024**2),2),
        "input_feature_batch_mb_at_batch32":round(32*128*251*4/(1024**2),2),
        "note":"Activation memory, optimizer/runtime overhead, dataloader buffers, and checkpoint serialization add to these lower-bound estimates; benchmark on the actual device."}
    return report


def main() -> None:
    root=ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--taxonomy",type=Path,default=root/"data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--output",type=Path,default=root/"artifacts/data_audit.json")
    args=parser.parse_args(); report=audit(args.manifest,args.taxonomy)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="classes"},indent=2))


if __name__=="__main__":main()
