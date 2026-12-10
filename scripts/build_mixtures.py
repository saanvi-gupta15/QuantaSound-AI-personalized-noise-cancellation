"""Generate reproducible multi-source WAV mixtures within existing data splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quantasound.data import mix_sources_at_snr
from quantasound.features import resample_mono


def read_source(row: dict, root: Path, duration_s: float) -> np.ndarray:
    path=Path(row["audio_uri"])
    if not path.is_absolute():path=root/path
    rate,audio=wavfile.read(path)
    if np.issubdtype(audio.dtype,np.integer):
        audio=audio.astype(np.float32)/max(abs(np.iinfo(audio.dtype).min),np.iinfo(audio.dtype).max)
    else:audio=audio.astype(np.float32)
    audio=resample_mono(audio,int(rate),16000)
    length=int(16000*duration_s)
    if len(audio)>=length:
        start=max(0,(len(audio)-length)//2)
        return audio[start:start+length]
    return np.pad(audio,(0,length-len(audio))).astype(np.float32)


def generate(source_manifest:Path,output_dir:Path,count_per_split:int=100,min_sources:int=2,max_sources:int=4,
             duration_s:float=4.0,snr_min_db:float=-5.0,snr_max_db:float=10.0,seed:int=42)->Path:
    if count_per_split<1 or min_sources<2 or max_sources<min_sources or duration_s<=0 or snr_min_db>snr_max_db:
        raise ValueError("Invalid mixture-generation settings")
    rows=[json.loads(line) for line in source_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_split={name:[r for r in rows if r.get("split")==name] for name in ("train","validation","test")}
    rng=np.random.default_rng(seed); output_dir.mkdir(parents=True,exist_ok=True)
    output_manifest=output_dir/"mixtures.jsonl"; results=[]
    for split,sources in by_split.items():
        if len(sources)<min_sources:
            raise ValueError(f"Need at least {min_sources} source recordings in {split}; found {len(sources)}")
        for index in range(count_per_split):
            number=int(rng.integers(min_sources,min(max_sources,len(sources))+1))
            selected=[sources[i] for i in rng.choice(len(sources),size=number,replace=False)]
            signals=[read_source(row,source_manifest.parent,duration_s) for row in selected]
            snrs=rng.uniform(snr_min_db,snr_max_db,size=number-1).tolist()
            mixture,scaled=mix_sources_at_snr(signals,snrs)
            ids=sorted(str(r["recording_id"]) for r in selected)
            digest=hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]
            recording_id=f"mix_{split}_{digest}"
            target=output_dir/f"{recording_id}.wav";wavfile.write(target,16000,mixture.astype(np.float32))
            positive=set().union(*(set(r["labels"]) for r in selected))
            is_complete=all(r["label_completeness"]=="complete" for r in selected)
            if is_complete:
                completeness="complete";observed=None
            else:
                completeness="weak"
                known_sets=[set(r.get("observed_labels",r["labels"])) for r in selected]
                observed=sorted(set.intersection(*known_sets)|positive)
            group_id=f"synthetic:{digest}"
            row={"recording_id":recording_id,"group_id":group_id,
                 "dataset":"QuantaSoundSyntheticMixtures","dataset_version":"1",
                 "source_id":digest,"audio_uri":target.name,"sample_rate":16000,"channels":1,
                 "duration_s":duration_s,"labels":sorted(positive),"label_completeness":completeness,
                 "license":"See source manifest; synthetic derivative",
                 "attribution":"; ".join(sorted({str(r.get('attribution') or r['dataset']) for r in selected})),
                 "split":split,"synthetic":True,"mixture_sources":ids,
                 "mixture_snr_db":snrs,"source_gains_rms":[float(np.sqrt(np.mean(s*s))) for s in scaled]}
            if observed is not None:row["observed_labels"]=observed
            results.append(row)
    output_manifest.write_text("".join(json.dumps(row)+"\n" for row in results),encoding="utf-8")
    return output_manifest


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,required=True,help="Source JSONL whose group-safe split is already assigned")
    parser.add_argument("--output-dir",type=Path,default=Path("data/generated"))
    parser.add_argument("--count-per-split",type=int,default=100)
    parser.add_argument("--min-sources",type=int,default=2);parser.add_argument("--max-sources",type=int,default=4)
    parser.add_argument("--duration",type=float,default=4.0)
    parser.add_argument("--snr-min-db",type=float,default=-5.0);parser.add_argument("--snr-max-db",type=float,default=10.0)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    path=generate(args.sources,args.output_dir,args.count_per_split,args.min_sources,args.max_sources,args.duration,
                  args.snr_min_db,args.snr_max_db,args.seed)
    print(f"Wrote mixture manifest: {path}")


if __name__=="__main__":main()
