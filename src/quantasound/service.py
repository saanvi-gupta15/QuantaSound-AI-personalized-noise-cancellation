"""One public recognition interface over the preserved project checkpoints."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from .contracts import AudioPacket
from .full_clip_scan import scan_full_clip
from .inference import load_model, predict_for_processing

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "broad": {
        "checkpoint": "models/esc50_custom_cnn.pt",
        "taxonomy": "data/taxonomy/quantasound_taxonomy.csv",
        "sha256": "a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1",
        "trained_outputs": 47,
        "scope": "historical ESC-50 source-group research model",
    },
    "focused": {
        "checkpoint": "models/experimental/eleven_class_cnn.pt",
        "taxonomy": "data/taxonomy/eleven_class_taxonomy_v1.csv",
        "sha256": "cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38",
        "trained_outputs": 11,
        "scope": "uploader-grouped ESC-50/FSD50K weak-label research model",
        "threshold_report": "models/experimental/eleven_class_thresholds_validation_retuned_v1.json",
    },
}


@lru_cache(maxsize=2)
def get_profile_bundle(profile: str):
    if profile not in PROFILES:
        raise ValueError(f"Unknown recognition profile: {profile}")
    definition = PROFILES[profile]
    checkpoint = ROOT / definition["checkpoint"]
    with checkpoint.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != definition["sha256"]:
        raise ValueError(f"Checkpoint hash changed for {profile}; review the profile before use")
    bundle = load_model(checkpoint, ROOT / definition["taxonomy"], "cpu")
    if profile == "focused":
        report_path = ROOT / definition["threshold_report"]
        import json
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("weights_changed") is not False or report.get("parent_checkpoint_sha256") != actual:
            raise ValueError("Focused validation thresholds do not match the active checkpoint")
        threshold_map = report["thresholds_by_class"]
        taxonomy = bundle[2]
        bundle[1]["thresholds"] = [threshold_map[row["display_name"]] for row in taxonomy]
        bundle[1]["threshold_version"] = "focused-validation-retuned-v1"
    else:
        bundle[1]["threshold_version"] = "checkpoint-saved-v1"
    return bundle


def predict_sound_context(packet: AudioPacket, profile: str = "broad") -> dict:
    """Return the existing SoundContext v1 for one first-four-second window."""
    if not isinstance(packet, AudioPacket):
        raise TypeError("Expected a validated AudioPacket")
    result = predict_for_processing(packet.samples, packet.sample_rate, packet.audio_id,
                                    model_bundle=get_profile_bundle(profile))
    result["recognition_profile"] = profile
    result["checkpoint_sha256"] = PROFILES[profile]["sha256"]
    result["threshold_version"] = get_profile_bundle(profile)[1]["threshold_version"]
    return result


def scan_sound_context(packet: AudioPacket, profile: str = "broad") -> dict:
    """Scan the entire packet with the selected existing checkpoint."""
    if not isinstance(packet, AudioPacket):
        raise TypeError("Expected a validated AudioPacket")
    bundle = get_profile_bundle(profile)
    def predictor(segment, rate):
        result = predict_for_processing(segment, rate, packet.audio_id, model_bundle=bundle)
        result["recognition_profile"] = profile
        result["checkpoint_sha256"] = PROFILES[profile]["sha256"]
        result["threshold_version"] = bundle[1]["threshold_version"]
        return result
    result = scan_full_clip(packet.samples, packet.sample_rate, predictor=predictor)
    result["audio_id"] = packet.audio_id
    result["recognition_profile"] = profile
    result["profile_scope"] = PROFILES[profile]["scope"]
    result["checkpoint_sha256"] = PROFILES[profile]["sha256"]
    result["threshold_version"] = bundle[1]["threshold_version"]
    return result
