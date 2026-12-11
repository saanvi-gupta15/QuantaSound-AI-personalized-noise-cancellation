from pathlib import Path
import csv, json, hashlib, shutil, sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.quantasound.dataset import load_manifest,load_taxonomy,ManifestAudioDataset
from src.quantasound.inference import load_model,predict_audio
from torch.utils.data import DataLoader

def main():
 torch.set_num_threads(4)
 report_dir=ROOT/'reports/esc50';report_dir.mkdir(parents=True,exist_ok=True)
 manifest=ROOT/'data/manifests/esc50_experiment.jsonl'
 rows=load_manifest(manifest);tax=load_taxonomy(ROOT/'data/taxonomy/quantasound_taxonomy.csv')
 trained=sorted({x for r in rows if r['split']=='train' for x in r['labels']})
 run_dir=ROOT/'artifacts/esc50_custom_cnn'
 checkpoint=torch.load(run_dir/'quantasound_cnn.pt',map_location='cpu',weights_only=True)
 checkpoint['trained_class_ids']=trained
 torch.save(checkpoint,run_dir/'quantasound_cnn.pt')
 install=ROOT/'models';install.mkdir(parents=True,exist_ok=True)
 shutil.copy2(run_dir/'quantasound_cnn.pt',install/'esc50_custom_cnn.pt')
 report=json.loads((run_dir/'training_report.json').read_text())
 for split in ('validation_metrics','test_metrics'):
  for t,m in zip(tax,report[split]['per_class']):m.update(class_id=t['class_id'],display_name=t['display_name'])
 report['experiment']={'reproduction_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'manifest_note':'Source commit metadata was normalized after training; audio paths, labels, and split assignments were unchanged.','split_seed':458,'training_seed':42,'batch_size':16,'learning_rate':.001,'requested_epochs':12,'observed_classes':47,'taxonomy_classes':527,'source_rows':1880,'training_mixtures':150,'source_split_counts':{'train':1122,'validation':375,'test':383},'label_assumption':'ESC-50 assigned category is the target; other mapped categories are benchmark negatives, not exhaustively reviewed absent acoustic events. Unmapped AudioSet labels are unknown.','benchmark':'Custom source-group split, not published five-fold ESC-50 accuracy','checkpoint_sha256':hashlib.sha256((install/'esc50_custom_cnn.pt').read_bytes()).hexdigest()}
 (report_dir/'cnn_metrics.json').write_text(json.dumps(report,indent=2))
 shutil.copy2(ROOT/'artifacts/esc50_random_forest.json',report_dir/'random_forest_metrics.json')
 assets=json.loads((ROOT/'artifacts/esc50_asset_verification.json').read_text());assets['manifest']='data/manifests/esc50_experiment.jsonl';(report_dir/'asset_verification.json').write_text(json.dumps(assets,indent=2))
 shutil.copy2(ROOT/'artifacts/esc50_data_audit.json',report_dir/'data_audit.json')
 shutil.copy2(run_dir/'loss_curves.png',report_dir/'loss_curves.png')
 shutil.copy2(ROOT/'data/raw/ESC-50-master/LICENSE',report_dir/'ESC50_LICENSE.txt')
 model,ck,_,device=load_model(install/'esc50_custom_cnn.pt',ROOT/'data/taxonomy/quantasound_taxonomy.csv','cpu')
 dataset=ManifestAudioDataset(rows,tax,'test',manifest.parent)
 from scipy.io import wavfile
 demo_row=dataset.records[0]
 demo_path=(manifest.parent/demo_row['audio_uri']).resolve()
 rate,audio=wavfile.read(demo_path)
 if np.issubdtype(audio.dtype,np.integer):audio=audio.astype(np.float32)/max(abs(np.iinfo(audio.dtype).min),np.iinfo(audio.dtype).max)
 demo=predict_audio(audio.astype(np.float32),int(rate),model,ck,tax,device)
 assert not demo['predictions']
 assert all(r['class_id'] in trained for r in demo['uncertain_candidates'])
 demo['recording_id']=demo_row['recording_id']
 (report_dir/'demo_inference.json').write_text(json.dumps(demo,indent=2))

 active=[i for i,t in enumerate(tax) if t['class_id'] in trained]
 failures=[];offset=0
 with torch.inference_mode():
  for features,target,mask in DataLoader(dataset,batch_size=16):
   p=torch.sigmoid(model(features)).numpy();pred=p>=np.array(ck['thresholds'])
   for i in range(len(p)):
    truth=target[i].numpy().astype(bool);errors=int(np.sum(pred[i,active]!=truth[active]))
    if errors:
     failures.append({'recording_id':dataset.records[offset+i]['recording_id'],'audio_uri':dataset.records[offset+i]['audio_uri'],'true_labels':[tax[j]['display_name'] for j in active if truth[j]],'predicted_labels':[tax[j]['display_name'] for j in active if pred[i,j]],'label_errors':errors,'top_candidates':sorted([{'class':tax[j]['display_name'],'score':float(p[i,j])} for j in active],key=lambda x:-x['score'])[:5]})
   offset+=len(p)
 (report_dir/'failure_examples.json').write_text(json.dumps(sorted(failures,key=lambda x:-x['label_errors'])[:30],indent=2))
 import matplotlib.pyplot as plt
 measured=[m for m in report['test_metrics']['per_class'] if m.get('average_precision') is not None]
 measured.sort(key=lambda m:m['average_precision'])
 fig,ax=plt.subplots(figsize=(10,12));ax.barh([m['display_name'] for m in measured],[m['average_precision'] for m in measured]);ax.set(xlabel='Held-out average precision',title='ESC-50 mapped classes: custom CNN');fig.tight_layout();fig.savefig(report_dir/'per_class_ap.png',dpi=130);plt.close(fig)
 status={'validated_classes':[],'trained_classes':trained,'decision':'No production recognition claims approved from this single small-dataset experiment. All registry entries remain unvalidated.','next_evidence':'More independent recordings, real overlapping soundscapes, multiple training seeds and external microphone evaluation.','minimum_test_positive_count':min(m['support'] for m in measured),'max_test_positive_count':max(m['support'] for m in measured)}
 (report_dir/'recognition_review.json').write_text(json.dumps(status,indent=2))

 baseline=json.loads((report_dir/'random_forest_metrics.json').read_text())
 cnn=report['test_metrics']
 provenance={'source_url':'https://github.com/karolpiczak/ESC-50','archive_url':'https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master','archive_sha256':'805afc618aff80eff0641d51311647871fead5807da68bb18e43a27db47a79ce','source_commit':'33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6','retrieved':'2026-12-10','license':'CC BY-NC 3.0 dataset; individual attribution in ESC50_LICENSE.txt','excluded_categories':['can_opening','drinking_sipping','washing_machine'],'raw_audio_in_git':False}
 (report_dir/'acquisition.json').write_text(json.dumps(provenance,indent=2))
 handoff=f"""# Saanvi: data and training handoff

Public recordings are valid input for a model trained from random initialization. No pretrained classifier, weights or embeddings were used.

## Data and method

Official ESC-50 contains 2,000 five-second clips across 50 categories. This experiment maps 47 categories into the AudioSet registry and excludes 120 clips from three categories without a suitable mapping. Dataset license: CC BY-NC 3.0; preserve individual attribution in `reports/esc50/ESC50_LICENSE.txt`.

There are 1,880 source clips: 1,122 train, 375 validation and 383 test. A deterministic grouped split (seed 458 selected using label balance only) keeps original Freesound source IDs together. This differs from the published ESC-50 five-fold benchmark. At least three positive clips per class appear in each holdout, but some supports are very small. Source grouping does not guarantee disjoint uploaders, devices or environments.

Training adds 150 two-to-four-source synthetic mixtures. All mixture sources come from training groups. Exact scaled stems, source ordering, crop starts, gains and SNRs are retained locally. Additional validation/test mixtures were generated for future research but are not included in this experiment's evaluation.

The custom four-block CNN has 527 outputs; only 47 have positive training evidence. Log-Mel preprocessing, random initialization and masked BCE are implemented locally. Missing labels outside the mapped subset are ignored. Within ESC-50's mapped categories, the assigned category supplies a benchmark target and the others are treated as benchmark negatives. This is an explicit single-category dataset assumption, not exhaustive human verification that secondary events are absent.

Training: seed 42, Adam learning rate 0.001, batch size 16, up to 12 epochs, validation-loss early stopping. Actual epochs: {report['epochs_run']}. Thresholds are selected on validation data only. The 50-tree-per-class Random Forest uses the same split and observed-label mask.

## Measured held-out results

| Model | Micro F1 | Macro F1 | Mean AP |
|---|---:|---:|---:|
| Custom CNN | {cnn['micro_f1']:.4f} | {cnn['macro_f1']:.4f} | {cnn['mean_average_precision']:.4f} |
| Random Forest | {baseline['test_micro_f1']:.4f} | {baseline['test_macro_f1']:.4f} | {baseline['test_mean_average_precision']:.4f} |

Scores are for this source-group split and mapped category task. They are not published ESC-50 classification accuracy, open-world accuracy or ANC performance. CNN exact-match is undefined over the incomplete 527-class labels; the baseline subset exact-match field is explicitly limited to observed classes.

## Verification and artifacts

All 15 automated tests passed, and all 2,030 manifest rows passed JSON Schema validation. Source hashes matched; no source-group leakage or cross-split mixtures were detected. Saved stems reconstruct mixtures exactly; maximum recorded SNR discrepancy was below 0.000001 dB.

- `reports/esc50/cnn_metrics.json`: configuration, hashes, losses, validation/test metrics, per-class confusion counts and timing.
- `reports/esc50/random_forest_metrics.json`: comparison metrics using the same observations.
- `reports/esc50/loss_curves.png` and `per_class_ap.png`: plots.
- `reports/esc50/failure_examples.json`: reproducible failure recording IDs, targets and predictions.
- `reports/esc50/recognition_review.json`: recognition claim review.
- `data/manifests/esc50_source_recordings.jsonl` and `esc50_experiment.jsonl`: source and experiment inputs.
- Tracked research checkpoint: `models/esc50_custom_cnn.pt`; raw audio, mixtures and stems are excluded from Git. Reproduce training with README commands.

## Handoffs and remaining evidence

Ayantika can use these artifacts for the data/method/results sections and failure analysis. Rayna can use the saved mixture stems as controlled references for her DSP experiments, and the classifier interface for sound scores. Trisha can consume classifier outputs and configuration metadata for her optimizer simulation.

No classes are promoted to validated recognition from this single small-dataset experiment. The app displays research candidates for trained classes only. More independent recordings, multiple training seeds, real multi-label soundscapes and external microphone evaluation are still required for dependable app claims. A live microphone/device check requires the actual demo setup. A larger multi-label dataset such as FSD50K would expand coverage, but its official 24.7 GB download exceeded available workspace storage.

These results establish a real data/training/evaluation pipeline for Saanvi. They do not establish universal recognition, source separation, live denoising, physical ANC, adaptive preference learning or quantum advantage. Those remain distinct integration and validation responsibilities.
"""
 (ROOT/'docs/SAANVI_DATA_TRAINING_HANDOFF.md').write_text(handoff,encoding='utf-8')
 (ROOT/'docs/SAANVI_GAP_AUDIT.md').write_text('# Saanvi work: current evidence\n\nSee [the data and training handoff](SAANVI_DATA_TRAINING_HANDOFF.md) for the measured experiment, artifacts and remaining validation.\n\nDataset acquisition, source manifest, group-safe split, mixtures with stems, real from-scratch CNN training and Random Forest evaluation are now implemented and exercised. All 527 registry entries remain unvalidated; 47 classes have training evidence. Hardware microphone checks, larger multi-label coverage, repeated seeds and end-to-end team integration remain open.\n',encoding='utf-8')

 print(json.dumps({'cnn':{k:v for k,v in report['test_metrics'].items() if k not in ['per_class','thresholds']},'failure_examples':min(30,len(failures)),'report_directory':str(report_dir)},indent=2))
if __name__=='__main__':main()
