"""Streamlit human listening and adjudication interface."""
from __future__ import annotations

import io
import csv
import json
from pathlib import Path

import numpy as np
import streamlit as st
from scipy.io import wavfile

from .features import resample_mono
from .ground_truth import (CLARIFICATION_QUEUE, ROOT, INDEX, HISTORY, PILOT, STATES,
                           REAL34_HISTORY, REAL34_REVIEW, build_real34_review_manifest,
                           append_clarification, append_event, append_pilot_annotation,
                           clarification_latest, clarification_progress,
                           clarification_report_rows, digest, latest_events,
                           pilot_export_rows, pilot_latest, pilot_progress, rows,
                           status_report, suggest_taxonomy_classes, taxonomy_rows)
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
    # Resampling can overshoot full scale. Keep the analysis crop inside the
    # AudioPacket contract, just as the playback WAV already does.
    crop = np.clip(crop, -1.0, 1.0)
    buffer = io.BytesIO()
    wavfile.write(buffer, 16000, np.clip(crop * 32767, -32768, 32767).astype(np.int16))
    return crop, buffer.getvalue()


def rows_history(review_id):
    return [event for event in rows(HISTORY) if event["review_id"] == review_id]


def render_pilot_clarification(reviewer: str):
    st.subheader("Clarify the 22 unmapped main labels")
    st.caption("Listen to the same exact crop. Taxonomy suggestions come from words in your annotation, "
               "not from a model. No model predictions or scores appear on this page.")
    if not CLARIFICATION_QUEUE.exists():
        st.error("Run python -m scripts.ground_truth_workflow pilot-clarify-init --reviewer SG first.")
        return
    queue = rows(CLARIFICATION_QUEUE)
    if not queue or queue[0]["reviewer_id"] != reviewer:
        st.error("Use the reviewer ID that created this frozen clarification queue.")
        return
    progress = clarification_progress(reviewer)
    st.progress(progress["completed"] / progress["total"],
                text=f"{progress['completed']}/{progress['total']} clarified")
    previous = clarification_latest(reviewer)
    options = (["Next undecided label"] if progress["pending"] else []) + [
        item["clarification_id"] for item in queue]
    generation = st.session_state.get("clarification_selection_generation", 0)
    selection = st.selectbox(
        "Continue or revisit a clarification", options,
        format_func=lambda value: (value if value == "Next undecided label" else
                                   next(f"{item['queue_order']:02d}/22 · {item['recording_id']}"
                                        for item in queue if item["clarification_id"] == value)),
        key=f"clarification_selection_{generation}")
    clarification_id = (progress["next_clarification_id"] if selection == "Next undecided label"
                        else selection)
    item = next(item for item in queue if item["clarification_id"] == clarification_id)
    prior = previous.get(clarification_id)
    st.write(f"Recording {item['queue_order']}/22 · {item['recording_id']}")
    st.write(f"**Your original main label:** {item['original_main_label']}")
    if item["original_secondary_labels"]:
        st.write("**Your original other sounds:** " + ", ".join(item["original_secondary_labels"]))
    try:
        if digest(ROOT / item["audio_path"]) != item["audio_sha256"]:
            raise ValueError("Source audio hash changed since the pilot")
        _, wav_bytes = _crop(item)
        st.audio(wav_bytes, format="audio/wav")
    except (OSError, ValueError) as error:
        st.error(f"Audio unavailable: {error}")
        return
    suggestions = suggest_taxonomy_classes(item["original_main_label"])
    st.write("**Potential taxonomy matches from wording (not selected):**")
    st.write([f"{row['display_name']} · {row['class_id']}" for row in suggestions]
             if suggestions else "No direct word match; search the full taxonomy below.")
    taxonomy = taxonomy_rows()
    by_id = {row["class_id"]: row["display_name"] for row in taxonomy}
    suggested_ids = [row["class_id"] for row in suggestions]
    all_ids = suggested_ids + [row["class_id"] for row in taxonomy
                               if row["class_id"] not in suggested_ids]
    decision_options = ["Choose a decision", "Match an existing taxonomy class",
                        "Propose a different class name", "Leave unresolved",
                        "Exclude from class mapping"]
    prior_choice = ("Match an existing taxonomy class" if prior and prior["decision"] == "matched" else
                    "Propose a different class name" if prior and prior["proposed_label"] else
                    "Exclude from class mapping" if prior and prior["decision"] == "excluded" else
                    "Leave unresolved" if prior else "Choose a decision")
    if prior:
        st.caption(f"Revision {prior['revision']} saved at {prior['created_at_utc']}. "
                   "A new submission preserves that earlier decision.")
    with st.form(f"pilot_clarification_{clarification_id}_{generation}"):
        choice = st.selectbox("Your decision", decision_options,
                              index=decision_options.index(prior_choice))
        class_choices = [None] + all_ids
        selected_class = st.selectbox(
            "Existing taxonomy class (type a name or ID to search)", class_choices,
            index=class_choices.index(prior["class_id"]) if prior and prior["class_id"] else 0,
            format_func=lambda cid: "No class selected" if cid is None else f"{by_id[cid]} · {cid}")
        proposed = st.text_input("Different class name, if the taxonomy has no suitable class",
                                 value=prior["proposed_label"] or "" if prior else "")
        notes = st.text_area("Reason or uncertainty (required only for exclusion)",
                             value=prior["notes"] if prior else "")
        saw_predictions = st.checkbox(
            "I had seen model predictions for this recording before this clarification",
            value=prior["predictions_viewed_before_decision"] if prior else False)
        submitted = st.form_submit_button("Save correction" if prior else "Save and next", type="primary")
    if submitted:
        decision = {"Match an existing taxonomy class": "matched",
                    "Propose a different class name": "unresolved",
                    "Leave unresolved": "unresolved",
                    "Exclude from class mapping": "excluded"}.get(choice)
        if decision is None:
            st.error("Choose a decision before saving.")
            return
        if choice == "Propose a different class name" and not proposed.strip():
            st.error("Enter your proposed class name, or choose Leave unresolved.")
            return
        if choice != "Propose a different class name" and proposed.strip():
            st.error("Clear the different-class field unless you are proposing a new class.")
            return
        try:
            append_clarification(clarification_id, reviewer, decision,
                                 class_id=selected_class if decision == "matched" else None,
                                 proposed_label=proposed, notes=notes,
                                 predictions_viewed_before_decision=saw_predictions)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return
        st.session_state["clarification_selection_generation"] = generation + 1
        st.session_state["clarification_just_saved"] = item["recording_id"]
        st.rerun()
    if st.session_state.get("clarification_just_saved"):
        st.success(f"Saved {st.session_state.pop('clarification_just_saved')} to separate append-only history.")
    if progress["pending"] == 0:
        st.success("All 22 decisions recorded. Generate the mapping report with: "
                   f"python -m scripts.ground_truth_workflow pilot-clarify-report --reviewer {reviewer}")
        report_rows = clarification_report_rows(reviewer)
        st.download_button("Download mapping JSONL", "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in report_rows),
            file_name=f"{reviewer}_clarification_mapping.jsonl", mime="application/jsonl")


def render_pilot():
    st.title("50-recording listening pilot")
    st.caption("Listen first and write your own words. No dataset tags or model predictions are shown here. "
               "These single-review notes are provisional, not verified ground truth.")
    if not PILOT.exists():
        st.error("Run python -m scripts.ground_truth_workflow pilot-init first.")
        return
    items = rows(PILOT)
    reviewer = st.text_input("Reviewer ID", key="pilot_reviewer_id",
                             placeholder="Use the same ID each time to resume").strip()
    if not reviewer:
        st.info("Enter your stable reviewer ID to begin or resume.")
        return
    task = st.radio("Pilot task", ["Listen / annotate 50", "Clarify 22 main labels"], horizontal=True)
    if task == "Clarify 22 main labels":
        render_pilot_clarification(reviewer)
        return
    progress = pilot_progress(reviewer)
    st.progress(progress["completed"] / progress["total"],
                text=f"{progress['completed']}/{progress['total']} completed")
    previous = pilot_latest(reviewer)
    choices = (["Continue to next recording"] if progress["pending"] else []) + [
        item["review_id"] for item in progress["completed_items"]]
    generation = st.session_state.get("pilot_selection_generation", 0)
    selection = st.selectbox(
        "Continue or revisit a completed recording", choices,
        format_func=lambda value: (value if value == "Continue to next recording" else
                                   next(f"{item['pilot_order']:02d}/50 · {item['recording_id']}"
                                        for item in items if item["review_id"] == value)),
        key=f"pilot_selection_{generation}")
    review_id = (progress["next_review_id"] if selection == "Continue to next recording"
                 else selection)
    item = next(item for item in items if item["review_id"] == review_id)
    prior = previous.get(review_id)
    st.write(f"Recording {item['pilot_order']}/50 · {item['recording_id']}")
    st.caption(f"Dataset: {item['dataset']} · Exact crop: "
               f"{item['crop_start_s']:.2f}–{item['crop_end_s']:.2f} s")
    try:
        _, wav_bytes = _crop(item)
        st.audio(wav_bytes, format="audio/wav")
    except (OSError, ValueError) as error:
        st.error(f"Audio unavailable: {error}")
        return
    if prior:
        st.caption(f"Revision {prior['revision']} saved at {prior['created_at_utc']}. "
                   "Submitting again appends a correction; earlier versions remain in history.")
    with st.form(f"pilot_annotation_{review_id}_{generation}"):
        main = st.text_input("Main sound (your words; use Unknown if unsure)",
                             value=prior["main_label"] if prior else "",
                             placeholder="e.g. rain, train, Unknown")
        other = st.text_input("Other audible sounds (optional, comma-separated)",
                              value=", ".join(prior["secondary_labels"]) if prior else "")
        saw_predictions = st.checkbox(
            "I saw model predictions for this recording before this submission",
            value=prior["predictions_viewed_before_review"] if prior else False)
        submitted = st.form_submit_button("Save correction" if prior else "Submit and next",
                                           type="primary")
    if submitted:
        try:
            append_pilot_annotation(review_id, reviewer, main,
                                    [part.strip() for part in other.split(",") if part.strip()],
                                    predictions_viewed_before_review=saw_predictions)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return
        st.session_state["pilot_selection_generation"] = generation + 1
        st.session_state["pilot_just_saved"] = item["recording_id"]
        st.rerun()
    if st.session_state.get("pilot_just_saved"):
        st.success(f"Saved {st.session_state.pop('pilot_just_saved')} to append-only history.")
    exported = pilot_export_rows(reviewer)
    if exported:
        st.subheader("Download your provisional annotations")
        st.download_button("Download JSONL", "".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                  for row in exported),
                           file_name=f"{reviewer}_pilot_50.jsonl", mime="application/jsonl")
        output = io.StringIO()
        fields = [key for key in exported[0] if key not in {"secondary_labels", "final_labels"}]
        fields.append("secondary_labels")
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in exported:
            writer.writerow({**{key: row[key] for key in fields if key != "secondary_labels"},
                             "secondary_labels": ", ".join(row["secondary_labels"])})
        st.download_button("Download CSV", output.getvalue(),
                           file_name=f"{reviewer}_pilot_50.csv", mime="text/csv")


def render_real34():
    """Blind human review of the already-exposed 34-file diagnostic cohort."""
    st.title("34-recording blind listening review")
    st.caption("The queue hides filenames, supplied labels and model predictions. Your listening notes "
               "are independent of the displayed predictions, but these recordings are already exposed "
               "diagnostics and cannot become an untouched final test.")
    try:
        build_real34_review_manifest()
    except (OSError, ValueError) as error:
        st.error(f"Review queue unavailable: {error}")
        return
    reviewer = st.text_input("Stable reviewer ID", key="real34_reviewer_id").strip()
    if not reviewer:
        st.info("Enter your reviewer ID to begin or resume.")
        return
    items = rows(REAL34_REVIEW)
    progress = pilot_progress(reviewer, pilot_path=REAL34_REVIEW, history_path=REAL34_HISTORY)
    st.progress(progress["completed"] / progress["total"],
                text=f"{progress['completed']}/{progress['total']} reviewed")
    previous = pilot_latest(reviewer, REAL34_HISTORY)
    choices = (["Next unreviewed recording"] if progress["pending"] else []) + [
        item["review_id"] for item in progress["completed_items"]]
    generation = st.session_state.get("real34_selection_generation", 0)
    selected = st.selectbox("Continue or correct a previous review", choices,
                            key=f"real34_selection_{generation}")
    review_id = progress["next_review_id"] if selected == "Next unreviewed recording" else selected
    item = next(row for row in items if row["review_id"] == review_id)
    prior = previous.get(review_id)
    st.write(f"Review {item['pilot_order']}/34 · {review_id}")
    try:
        if digest(ROOT / item["audio_path"]) != item["audio_sha256"]:
            raise ValueError("Audio hash changed after queue creation")
        _, audio = _crop(item)
        st.audio(audio, format="audio/wav")
    except (OSError, ValueError) as error:
        st.error(f"Audio unavailable: {error}")
        return
    if prior:
        st.caption(f"Revision {prior['revision']} was saved at {prior['created_at_utc']}. "
                   "A correction appends a new event and preserves the earlier one.")
    old_intervals = prior.get("sound_intervals", []) if prior else []
    lines = "\n".join(f"{entry['label']}, {entry['start_s']}, {entry['end_s']}" for entry in old_intervals)
    with st.form(f"real34_review_{review_id}_{generation}"):
        main = st.text_input("Main sound in your own words (or Unknown)",
                             value=prior["main_label"] if prior else "")
        other = st.text_input("Other audible sounds, comma-separated (optional)",
                              value=", ".join(prior["secondary_labels"]) if prior else "")
        intervals_text = st.text_area(
            "Approximate sound times (optional): one line per sound as label, start seconds, end seconds",
            value=lines, placeholder="siren, 1.2, 6.5\nrain, 0, 9.8")
        saw = st.checkbox("I had seen model predictions for this recording before listening",
                          value=prior["predictions_viewed_before_review"] if prior else False)
        submitted = st.form_submit_button("Save correction" if prior else "Submit and next", type="primary")
    if submitted:
        try:
            intervals = []
            for line in intervals_text.splitlines():
                if not line.strip():
                    continue
                parts = [part.strip() for part in line.split(",")]
                if len(parts) != 3:
                    raise ValueError("Each sound-time line needs label, start seconds, end seconds")
                intervals.append({"label": parts[0], "start_s": float(parts[1]), "end_s": float(parts[2])})
            append_pilot_annotation(review_id, reviewer, main,
                                    [part.strip() for part in other.split(",") if part.strip()],
                                    predictions_viewed_before_review=saw,
                                    pilot_path=REAL34_REVIEW, history_path=REAL34_HISTORY,
                                    sound_intervals=intervals)
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return
        st.session_state["real34_selection_generation"] = generation + 1
        st.session_state["real34_just_saved"] = review_id
        st.rerun()
    if st.session_state.get("real34_just_saved"):
        st.success(f"Saved {st.session_state.pop('real34_just_saved')} in append-only history.")
    if not progress["pending"]:
        exported = pilot_export_rows(reviewer, pilot_path=REAL34_REVIEW, history_path=REAL34_HISTORY)
        st.download_button("Download your review JSONL",
                           "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in exported),
                           file_name=f"{reviewer}_real34_review.jsonl", mime="application/jsonl")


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
