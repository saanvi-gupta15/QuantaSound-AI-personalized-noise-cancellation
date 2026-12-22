"""Streamlit human listening and adjudication interface."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from scipy.io import wavfile

from .features import resample_mono
from .ground_truth import ROOT, INDEX, HISTORY, STATES, append_event, latest_events, rows, status_report
from .inference import load_model, predict_for_processing


def _crop(item):
    path = (ROOT / item["audio_path"]).resolve()
    path.relative_to(ROOT)
    rate, samples = wavfile.read(path)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        samples = samples.astype(np.float32) / max(abs(info.min), info.max)
    else:
        samples = samples.astype(np.float32)
    mono = resample_mono(samples, int(rate), 16000)
    start = round(item["crop_start_s"] * 16000)
    count = round((item["crop_end_s"] - item["crop_start_s"]) * 16000)
    crop = mono[start:start + count]
    if len(crop) < count:
        crop = np.pad(crop, (0, count - len(crop)))
    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, np.clip(crop * 32767, -32768, 32767).astype(np.int16))
    return crop, buffer.getvalue()


def rows_history(review_id):
    return [event for event in rows(HISTORY) if event["review_id"] == review_id]


def render():
    st.title("Independent crop review")
    st.caption("Listen to the exact four-second input. Reviewers work independently; model predictions appear only after adjudication.")
    if not INDEX.exists():
        st.error("Run python -m scripts.ground_truth_workflow init to create the review manifest.")
        return
    items = rows(INDEX)
    history = latest_events()
    report = status_report()
    st.write({"Crops": report["total"], **report["status_counts"], "Disagreements": len(report["disagreements"])})
    reviewer = st.text_input("Your reviewer ID", placeholder="Use a stable team ID")
    mode = st.radio("Task", ["Independent review", "Adjudication", "Completed review"], horizontal=True)
    batch = st.number_input("Batch number (50 crops per batch)", min_value=1,
                            max_value=(len(items) + 49) // 50, value=1)
    batch_items = items[(batch - 1) * 50:batch * 50]
    if mode == "Independent review":
        eligible = [item for item in batch_items if reviewer.strip() and
                    reviewer.strip() not in history.get(item["review_id"], {}) and
                    "__adjudication__" not in history.get(item["review_id"], {}) and
                    len([k for k in history.get(item["review_id"], {}) if k != "__adjudication__"]) < 2]
    elif mode == "Adjudication":
        eligible = [item for item in batch_items if len([k for k in history.get(item["review_id"], {})
                                                         if k != "__adjudication__"]) >= 2 and
                    "__adjudication__" not in history.get(item["review_id"], {})]
    else:
        eligible = [item for item in batch_items if "__adjudication__" in history.get(item["review_id"], {})]
    if not eligible:
        st.info("No available crops in this batch for this reviewer and task.")
        return
    item = st.selectbox("Recording", eligible,
                        format_func=lambda r: f"{r['recording_id']} · {r['source_id']}")
    st.write({"Review ID": item["review_id"], "Dataset": item["dataset"],
              "Source": item["source_id"], "Uploader": item["uploader_ids"],
              "Session": item["session_id"] or "unknown", "Group identity": item["group_identity_status"]})
    try:
        crop, wav_bytes = _crop(item)
        st.audio(wav_bytes, format="audio/wav")
    except (OSError, ValueError) as error:
        st.error(f"Audio unavailable: {error}")
        return
    if mode == "Completed review":
        st.write("Annotation history", [v for v in rows_history(item["review_id"])])
        st.subheader("Experimental model output")
        st.caption("Shown only after adjudication; uncalibrated research scores.")
        model = ROOT / "models/experimental/eleven_class_cnn.pt"
        taxonomy = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
        bundle = load_model(model, taxonomy, "cpu")
        result = predict_for_processing(crop, 16000, item["review_id"], model_bundle=bundle)
        st.json({"model_version": result["model_version"], "detections": result["detections"],
                 "scores_by_class_id": result["probabilities_by_class_id"]})
        return
    if mode == "Adjudication":
        pair = [v for k, v in history[item["review_id"]].items() if k != "__adjudication__"]
        if reviewer.strip() in {v["reviewer_id"] for v in pair}:
            st.error("Adjudicator must be a third person.")
            return
        st.write("Independent decisions")
        st.dataframe([{"Class": name, **{v["reviewer_id"]: v["labels"][cid]["state"] for v in pair}}
                      for name, cid in item["target_class_ids"].items()], hide_index=True)
    else:
        with st.expander("Dataset candidate tags (unverified; open after listening)"):
            st.write(item["dataset_candidate_labels"] or "None")
    with st.form(f"annotation_{item['review_id']}_{mode}"):
        st.caption("Choose a state for every target. Definitely absent requires a confident listen; use uncertainty or not assessable otherwise.")
        choices = {}
        for name in item["target_class_ids"]:
            choices[name] = st.selectbox(name, ["choose", "definitely_present", "definitely_absent",
                                                 "uncertain", "inaudible_or_ambiguous", "not_assessable"], key=f"{item['review_id']}_{mode}_{name}")
        confidence = st.slider("Overall assessment confidence", 0.0, 1.0, 0.5, 0.05)
        intervals_text = st.text_area("Event intervals when practical (JSON: class name → [[start, end], ...])",
                                      value="{}")
        other_sounds = st.text_input("Other audible sounds outside the 11 targets (semicolon separated)")
        notes = st.text_area("Listening notes and uncertainty")
        submitted = st.form_submit_button("Save independent review" if mode == "Independent review" else "Save final adjudication", type="primary")
    if submitted:
        if not reviewer.strip() or any(v == "choose" for v in choices.values()):
            st.error("Enter your reviewer ID and choose every target state.")
            return
        try:
            intervals = json.loads(intervals_text or "{}")
            if not isinstance(intervals, dict) or set(intervals) - set(choices):
                raise ValueError("Intervals must be a JSON object keyed by target class name")
            labels = {cid: {"state": choices[name], "confidence": confidence,
                            "intervals_s": intervals.get(name, [])}
                      for name, cid in item["target_class_ids"].items()}
            append_event({"kind": "independent_review" if mode == "Independent review" else "adjudication",
                          "review_id": item["review_id"], "reviewer_id": reviewer.strip(),
                          "predictions_viewed_before_review": False if mode == "Independent review" else None,
                          "labels": labels, "assessment_confidence": confidence, "notes": notes,
                          "other_audible_sounds": [v.strip() for v in other_sounds.split(";") if v.strip()]})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            st.error(str(error))
            return
        st.success("Saved to append-only annotation history.")
        st.rerun()
