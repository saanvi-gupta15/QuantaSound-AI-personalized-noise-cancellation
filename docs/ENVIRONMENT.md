# Reproducing Saanvi's ESC-50 work

The recorded development environment is Windows 11 (build 26300), Python 3.12.10, and PyTorch 2.14.1+cpu with CUDA unavailable. The CPU identifies as Intel64 Family 6 Model 154. The initial training run used seed 42, batch size 16, Adam learning rate 0.001, at most 12 epochs, and validation-loss checkpoint selection. The source-group split seed is 458; this seed selected label balance and did not inspect model test outcomes.

`requirements.txt` lists direct supported package ranges. `requirements-lock-win-py312.txt` records the 56 installed direct and active transitive package versions used for this Windows/Python 3.12 setup. It is a version-pinned environment snapshot, not a cross-platform wheel hash lock. The PyTorch package needs a CPU-compatible build on a machine without CUDA. Regenerate the snapshot with `python -m scripts.write_environment_lock` after intentional dependency updates.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock-win-py312.txt
python -m pip check
$env:PYTHONPATH='src;.'
python -m unittest discover -s tests
```

Raw ESC-50 recordings and generated mixtures remain outside Git. Follow the acquisition and manifest commands in the repository README before retraining or rerunning the mixture and seed evaluations. The tracked `models/esc50_custom_cnn.pt` checkpoint is sufficient for inference and the browser app without raw training audio. The source manifest, taxonomy, checkpoint, reports and scripts are versioned in the branch.

```powershell
python -m scripts.evaluate_esc50_mixtures
python -m scripts.repeat_seed_esc50
streamlit run app.py
```

The repeated-seed script saves candidate weights only under ignored `artifacts/`. It never overwrites the deployed checkpoint. All synthetic mixture metrics are labeled as synthetic; the ESC-50 single-category split is not an official five-fold benchmark and does not establish real-world recognition or cancellation performance.
