"""QuantaSound shared shell and Environmental Intelligence research page."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch

from src.quantasound.contracts import AudioPacket
from src.quantasound.features import log_mel_spectrogram
from src.quantasound.experimental_detector import (load_experimental_detector,
                                                   scan_experimental_sounds)
from src.quantasound.full_clip_scan import compare_user_labels, scan_full_clip
from scripts.evaluate_microphone_audio import read_packet


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
EXPERIMENTAL_CNN = ROOT / "models/experimental/three_sound_cnn.pt"
EXPERIMENTAL_RF = ROOT / "models/experimental/three_sound_rf.joblib"


@st.cache_data
def taxonomy_rows(path: str, modified_ns: int) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@st.cache_data
def trained_class_ids(path: str, modified_ns: int) -> list[str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return list(checkpoint["trained_class_ids"])


@st.cache_resource
def experimental_models(cnn_path: str, cnn_modified_ns: int,
                        rf_path: str, rf_modified_ns: int):
    return load_experimental_detector(Path(cnn_path), Path(rf_path))


st.set_page_config(page_title="QuantaSound", page_icon="🔊", layout="wide")
section = st.sidebar.radio("QuantaSound", ["Environmental Intelligence",
                                          "Personalized ANC Studio", "Quantum Lab"])
st.sidebar.caption("Research prototype · components show their measured capabilities")

if section == "Personalized ANC Studio":
    st.title(section)
    st.info("Rayna's processing module will be connected here when its branch is ready. "
            "The classifier already exports versioned sound context and original audio metadata.")
    st.caption("No processing or cancellation result is presented without Rayna's implementation.")
    st.stop()
if section == "Quantum Lab":
    st.title(section)
    st.info("Trisha's optimizer will be connected here when its branch is ready.")
    st.caption("No QAOA result or quantum advantage is claimed by this page.")
    st.stop()

st.title("Environmental Intelligence")
st.caption("QuantaSound's own CNN, trained from random initialization on ESC-50 audio")

if not CHECKPOINT.is_file():
    st.error("The ESC-50 checkpoint is missing. Reproduce it with the training command in README.md.")
    st.stop()

rows = taxonomy_rows(str(TAXONOMY), TAXONOMY.stat().st_mtime_ns)
trained = set(trained_class_ids(str(CHECKPOINT), CHECKPOINT.stat().st_mtime_ns))
st.info(f"The current checkpoint has {len(trained)} trained sound classes. Its scores are research candidates; "
        "no class has been validated for dependable real-world recognition. "
        "Classification does not separate or cancel sounds.")
with st.expander("Search the 527-class taxonomy"):
    query = st.text_input("Sound name or class ID", placeholder="e.g. rain, dog, /m/03...").strip().lower()
    matches = [row for row in rows if query in row["display_name"].lower()
               or query in row["class_id"].lower()] if query else rows
    st.caption(f"{len(matches)} matching registry classes; {len(trained)} have ESC-50 training evidence.")
    st.dataframe([{"Class": row["display_name"], "Class ID": row["class_id"],
                   "Trained on ESC-50": row["class_id"] in trained,
                   "Recognition status": row["recognition_status"]}
                  for row in matches[:100]], hide_index=True, width="stretch")
    if len(matches) > 100:
        st.caption("Showing the first 100 matches. Narrow the search to see a specific class.")

uploaded = st.file_uploader("Choose a WAV, MP3, MP4 or M4A recording",
                            type=["wav", "mp3", "mp4", "m4a"])
recorded = st.audio_input("Or record a short sample")
audio_file = recorded if recorded is not None else uploaded

if audio_file is None:
    for key in ("audio_packet", "audio_bytes", "prediction_result",
                "experimental_result", "full_scan_result", "audio_digest",
                "user_sound_labels"):
        st.session_state.pop(key, None)
    st.caption("Upload or record audio, then choose Analyze whole audio.")
    st.stop()

audio_bytes = audio_file.getvalue()
digest = hashlib.sha256(audio_bytes).hexdigest()
media_suffix = ".wav" if recorded is not None else Path(audio_file.name).suffix.lower()
if st.session_state.get("audio_digest") != digest:
    try:
        if media_suffix == ".wav":
            packet = AudioPacket.from_wav_bytes(audio_bytes,
                                                "microphone" if recorded is not None else "upload")
        else:
            with tempfile.TemporaryDirectory(prefix="quantasound_upload_") as folder:
                media = Path(folder) / f"uploaded{media_suffix}"
                media.write_bytes(audio_bytes)
                decoded, _ = read_packet(media)
            packet = AudioPacket.from_array(decoded.samples, decoded.sample_rate,
                                            "upload", f"upload:{digest[:16]}", digest)
    except (ValueError, RuntimeError, OSError) as error:
        st.error(f"Could not use this recording: {error}")
        st.stop()
    st.session_state["audio_packet"] = packet
    st.session_state["audio_bytes"] = audio_bytes
    st.session_state["audio_digest"] = digest
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("experimental_result", None)
    st.session_state.pop("full_scan_result", None)
    st.session_state.pop("user_sound_labels", None)

packet = st.session_state["audio_packet"]
media_format = "audio/wav" if media_suffix == ".wav" else (
    "audio/mpeg" if media_suffix == ".mp3" else "audio/mp4")
st.audio(st.session_state["audio_bytes"], format=media_format)
st.caption(f"{packet.duration_s:.2f} s · {packet.sample_rate:,} Hz · {packet.channels} channel(s). "
           "Whole-clip scan: 4-second windows spaced 2 seconds apart.")
if st.button("Analyze whole audio", type="primary"):
    try:
        extra = None
        if EXPERIMENTAL_CNN.is_file() and EXPERIMENTAL_RF.is_file():
            try:
                bundle = experimental_models(
                    str(EXPERIMENTAL_CNN), EXPERIMENTAL_CNN.stat().st_mtime_ns,
                    str(EXPERIMENTAL_RF), EXPERIMENTAL_RF.stat().st_mtime_ns)
                extra = scan_experimental_sounds(packet.samples, packet.sample_rate, bundle)
            except (ValueError, RuntimeError, OSError) as error:
                st.warning(f"Experimental scan unavailable: {error}")
        full = scan_full_clip(packet.samples, packet.sample_rate,
                              experimental_scan=extra)
        st.session_state["full_scan_result"] = full
        st.session_state["prediction_result"] = full["first_window_main_prediction"]
        st.session_state["experimental_result"] = extra
    except (ValueError, RuntimeError, OSError) as error:
        st.error(f"Analysis failed: {error}")
        st.stop()

result = st.session_state.get("prediction_result")
if result is None:
    st.stop()
full = st.session_state["full_scan_result"]

st.subheader("Input audio")
mono = packet.samples.mean(axis=1) if packet.samples.ndim == 2 else packet.samples
step = max(1, len(mono) // 4000)
st.line_chart(mono[::step])
mel = log_mel_spectrogram(packet.samples, packet.sample_rate).squeeze(0).numpy()
fig, axis = plt.subplots(figsize=(10, 3))
axis.imshow(mel, origin="lower", aspect="auto", cmap="magma")
axis.set(xlabel="Time frame", ylabel="Mel band", title="Input log-Mel spectrogram")
st.pyplot(fig)
plt.close(fig)

st.subheader("Sound candidates across the whole recording")
st.caption(f"Checked {full['window_count']} overlapping windows across "
           f"{full['unique_scanned_class_count']} distinct trained sounds: "
           f"{full['main_trained_class_count']} in the original classifier and "
           f"{full['experimental_class_count']} in the experimental detector. "
           "A window count is not a count of separate sound events.")
untrained_common = [name for name in ("Music", "Speech")
                    if name not in {row["sound"] for row in full["sounds"]}]
if untrained_common:
    st.info(f"No trained output for {', '.join(untrained_common)} in these installed models. "
            "Its absence from the results does not mean it is absent from the audio.")
detected_rows = [row for row in full["sounds"] if row["detected"]]
if detected_rows:
    st.dataframe([{"Sound": row["sound"],
                   "Original windows": row["main_windows"],
                   "Experimental windows": row["experimental_windows"],
                   "Original peak score": round(row["main_peak_score"], 3)
                   if row["main_peak_score"] is not None else None,
                   "Experimental peak score": round(row["experimental_peak_score"], 3)
                   if row["experimental_peak_score"] is not None else None}
                  for row in detected_rows], hide_index=True, width="stretch")
else:
    st.info("No trained sound crossed its threshold in the scan. Sounds may still be present or missed.")
st.caption("Original and experimental scores are uncalibrated and cannot be compared to each other. "
           "The experimental detector still misses Train in a supplied overlapping recording.")

with st.expander("Compare with the sounds you actually hear", expanded=True):
    described = st.text_input("List audible sounds, separated by commas",
                              placeholder="e.g. keyboard, music, siren",
                              key="user_sound_labels")
    comparison = compare_user_labels(full, described) if described.strip() else None
    if comparison is not None:
        st.dataframe([{"Your sound": row["user_sound"],
                       "Installed class": row["matched_class"] or "—",
                       "Scan result": row["result"]}
                      for row in comparison["user_descriptions"]],
                     hide_index=True, width="stretch")
        if comparison["other_model_candidates"]:
            st.caption("Other model candidates: " +
                       ", ".join(comparison["other_model_candidates"]) +
                       ". These are not confirmed false positives unless the full audio is reviewed.")

with st.expander("Where sounds were flagged in the recording"):
    st.dataframe([{"From (s)": row["start_s"], "To (s)": row["end_s"],
                   "Original classifier": ", ".join(row["main_detected_sounds"]) or "—",
                   "Experimental detector": ", ".join(row["experimental_detected_sounds"]) or "—"}
                  for row in full["windows"]], hide_index=True, width="stretch")

with st.expander("Scores for every scanned sound"):
    st.dataframe([{"Sound": row["sound"],
                   "Original peak score": row["main_peak_score"],
                   "Experimental peak score": row["experimental_peak_score"]}
                  for row in full["sounds"]], hide_index=True, width="stretch")

with st.expander("First four seconds: original classifier detail"):
    st.caption(f"Model: {result['model_version']} · Taxonomy: {result['taxonomy_version']} · "
               f"Classifier rate: {result['classifier_sample_rate']:,} Hz · "
               f"Inference: {result['inference_ms']:.1f} ms")
    if result["detections"]:
        st.dataframe([{"Sound": item["noise_type"], "Class ID": item["class_id"],
                       "Score": round(item["confidence"], 3),
                       "Threshold": round(item["threshold"], 3)}
                      for item in result["detections"]], hide_index=True, width="stretch")
    else:
        st.caption("No original-classifier sound crossed its threshold in the first window.")

demo_report = {"report_schema_version": "1.0", "mode": "classification_only",
               "audio": packet.metadata(), "prediction": result,
               "whole_clip_recognition": full,
               "user_sound_comparison": comparison,
               "experimental_recognition": st.session_state.get("experimental_result"),
               "processing": {"processed_audio": None, "anc_metrics": None,
                              "unavailable_reason": "Processing module not integrated"}}
st.download_button("Download classification report (JSON)",
                   data=json.dumps(demo_report, indent=2),
                   file_name=f"quantasound_{packet.audio_id.replace(':', '_')}.json",
                   mime="application/json")
