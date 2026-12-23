# Preserved, rejected Vehicle horn continuation trials

These two checkpoints are **research artifacts, not active recognition profiles**. The app and service still load `models/experimental/eleven_class_cnn.pt` for the focused profile. Neither trial trained on the 34 user-supplied diagnostic recordings. Both failed their prespecified validation gate, so their apparent gains on the ten exposed horn clips must not be used to select or deploy a model.

| Trial | SHA-256 | Decision |
|---|---|---|
| `FOCUSED_HORN_HEAD_REJECTED_TRIAL.pt` | `01c0c0f9171bf7a7b329eda58a857869d0e7ece2a10235b3d4e399e8a134feb8` | Rejected on validation |
| `FOCUSED_HORN_LASTBLOCK_REJECTED_TRIAL.pt` | `b07170d95334d35f48111c9b0d5dd8e9d1d0427fedd85e72539760a7b80e9b73` | Rejected on validation |

Training reports and diagnostic comparisons are in `docs/real_audio_34_v1/horn_trials/`. The existing head continuation script is `scripts/finetune_focused_horn_head.py`; the last-block trial script is `scripts/finetune_focused_horn_lastblock_trial.py` with only its repository path changed to a portable relative path. Running either script is a new experiment and is not part of this handoff.
