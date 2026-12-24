
"""QuantaSound shared shell and Environmental Intelligence research page."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from scipy.io import wavfile

from src.quantasound.contracts import AudioPacket
from src.quantasound.features import log_mel_spectrogram, resample_mono
from src.quantasound.experimental_detector import (
    load_experimental_detector,
    scan_experimental_sounds,
)
from src.quantasound.full_clip_scan import compare_user_labels, scan_full_clip
from src.quantasound.inference import load_model, predict_for_processing
from src.quantasound.anc_studio import render_anc_studio
from scripts.evaluate_microphone_audio import read_packet


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
EXPERIMENTAL_CNN = ROOT / "models/experimental/three_sound_cnn.pt"
EXPERIMENTAL_RF = ROOT / "models/experimental/three_sound_rf.joblib"
REVIEW_QUEUE = (
    ROOT
    / "data/manifests/proposals/phase1_v1/"
    "phase1_exact_crop_review_queue_v2.csv"
)
CANDIDATE_CHECKPOINT = ROOT / "models/experimental/eleven_class_cnn.pt"
CANDIDATE_RETUNED = (
    ROOT / "models/experimental/eleven_class_cnn_validation_retuned.pt"
)
CANDIDATE_TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"

REVIEW_TARGETS = (
    "Speech",
    "Music",
    "Siren",
    "Train",
    "Computer keyboard",
    "Cat",
    "Screaming",
    "Vehicle horn",
    "Engine",
    "Rain",
    "Vacuum cleaner",
)

REVIEW_LABELS = ("unknown", "present", "absent", "uncertain")


# ---------------------------------------------------------------------
# CACHED MODEL AND TAXONOMY HELPERS
# ---------------------------------------------------------------------

@st.cache_data
def taxonomy_rows(path: str, modified_ns: int) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@st.cache_data
def trained_class_ids(path: str, modified_ns: int) -> list[str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return list(checkpoint["trained_class_ids"])


@st.cache_data
def class_thresholds(path: str, modified_ns: int) -> dict[str, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    with TAXONOMY.open(encoding="utf-8", newline="") as stream:
        taxonomy = list(csv.DictReader(stream))

    return {
        row["class_id"]: float(
            checkpoint["thresholds"][int(row["index"])]
        )
        for row in taxonomy
    }


@st.cache_resource
def experimental_models(
    cnn_path: str,
    cnn_modified_ns: int,
    rf_path: str,
    rf_modified_ns: int,
):
    return load_experimental_detector(Path(cnn_path), Path(rf_path))


@st.cache_resource
def candidate_model(
    checkpoint_path: str,
    checkpoint_modified_ns: int,
    taxonomy_path: str,
    taxonomy_modified_ns: int,
):
    return load_model(Path(checkpoint_path), Path(taxonomy_path), "cpu")


# ---------------------------------------------------------------------
# CROP REVIEW SAVE HELPER
# ---------------------------------------------------------------------

def save_crop_review(
    review_id: str,
    selections: dict[str, str],
    reviewer: str,
    notes: str,
) -> None:
    """
    Update exactly one review record without overwriting other records.

    The CSV is reloaded immediately before writing so the save operation
    uses the latest contents rather than an old page-level copy.
    """

    if not REVIEW_QUEUE.is_file():
        raise FileNotFoundError(
            f"Review queue not found: {REVIEW_QUEUE}"
        )

    if not reviewer.strip():
        raise ValueError("Enter a reviewer name before saving.")

    missing = [
        name
        for name in REVIEW_TARGETS
        if selections.get(name) not in {"present", "absent", "uncertain"}
    ]

    if missing:
        raise ValueError(
            "Every target must be present, absent, or uncertain. "
            "Still incomplete: " + ", ".join(missing)
        )

    with REVIEW_QUEUE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        saved_rows = list(reader)

    if not fieldnames:
        raise ValueError("The review CSV has no column headers.")

    required_columns = {
        "review_id",
        "reviewer",
        "notes",
        *REVIEW_TARGETS,
    }

    missing_columns = required_columns.difference(fieldnames)

    if missing_columns:
        raise ValueError(
            "The review CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    matching_rows = [
        row
        for row in saved_rows
        if row.get("review_id") == review_id
    ]

    if len(matching_rows) != 1:
        raise ValueError(
            f"Expected exactly one matching review record for "
            f"{review_id!r}; found {len(matching_rows)}."
        )

    matching_row = matching_rows[0]

    matching_row.update(selections)
    matching_row["reviewer"] = reviewer.strip()
    matching_row["notes"] = notes

    temporary = REVIEW_QUEUE.with_name(
        REVIEW_QUEUE.name + ".tmp"
    )

    try:
        with temporary.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(saved_rows)
            stream.flush()

        # Replace the original only after the temporary CSV is complete.
        temporary.replace(REVIEW_QUEUE)

    except Exception:
        # Do not leave an incomplete temporary file behind.
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="QuantaSound",
    page_icon="🔊",
    layout="wide",
)

section = st.sidebar.radio(
    "QuantaSound",
    [
        "Environmental Intelligence",
        "Crop Review (optional research)",
        "Personalized ANC Studio",
        "Quantum Lab",
    ],
)

st.sidebar.caption(
    "Research prototype · components show their measured capabilities"
)


# ---------------------------------------------------------------------
# CROP REVIEW
# ---------------------------------------------------------------------

if section == "Crop Review (optional research)":
    st.title(section)

    st.caption(
        "Optional human review for future validation. "
        "The current research candidate runs without this review."
    )

    if not REVIEW_QUEUE.is_file():
        st.error(
            "The exact-crop queue is missing. "
            "Build it with scripts/build_exact_crop_review_queue.py."
        )
        st.stop()

    try:
        with REVIEW_QUEUE.open(
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames or []
            review_rows = list(reader)

    except (OSError, csv.Error) as error:
        st.error(f"Could not read the review queue: {error}")
        st.stop()

    if not review_rows:
        st.error("The exact-crop review queue has no rows.")
        st.stop()

    # A row is complete only when all 11 labels have valid values.
    completed = [
        row
        for row in review_rows
        if all(
            row.get(name, "unknown") in {"present", "absent", "uncertain"}
            for name in REVIEW_TARGETS
        )
    ]

    st.metric(
        "Fully reviewed crops",
        f"{len(completed):,} / {len(review_rows):,}",
    )

    st.info(
        "For each target, choose present when you hear it, absent when "
        "you listened and are confident it is not there, or uncertain "
        "when you cannot decide. These are exact four-second model inputs. "
        "The existing split shown below is for traceability only and will "
        "be rebuilt before training."
    )

    review_filter = st.radio(
        "Show",
        ["Unreviewed", "All crops", "Reviewed"],
        horizontal=True,
        key="crop_review_filter",
    )

    if review_filter == "Unreviewed":
        choices = [
            row for row in review_rows
            if row not in completed
        ]
    elif review_filter == "Reviewed":
        choices = completed
    else:
        choices = review_rows

    if not choices:
        st.success("There are no crops in this view.")
        st.stop()

    # Keep the selected crop valid when switching review filters.
    available_review_ids = {
        row["review_id"] for row in choices
    }

    previous_selection = st.session_state.get(
        "crop_review_selection"
    )

    if previous_selection not in available_review_ids:
        st.session_state["crop_review_selection"] = choices[0]["review_id"]

    current = st.selectbox(
        "Crop",
        choices,
        format_func=lambda row: (
            f"{row['recording_id']} · {row['dataset']} · "
            f"{row['global_source_id']}"
        ),
        index=next(
            (
                i for i, row in enumerate(choices)
                if row["review_id"]
                == st.session_state["crop_review_selection"]
            ),
            0,
        ),
        key="crop_review_selection_widget",
    )

    st.caption(
        f"Current split (traceability only): "
        f"{current['existing_split_for_review_only']} · "
        f"Candidate tags: {current['candidate_positive_classes'] or 'none'}"
    )

    # -------------------------------------------------------------
    # LOAD AND PLAY THE EXACT MODEL INPUT CROP
    # -------------------------------------------------------------

    try:
        source_path = (ROOT / current["audio_path"]).resolve()
        source_path.relative_to(ROOT)

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {source_path}"
            )

        source_rate, source_audio = wavfile.read(source_path)

        if np.issubdtype(source_audio.dtype, np.integer):
            scale = max(
                abs(np.iinfo(source_audio.dtype).min),
                np.iinfo(source_audio.dtype).max,
            )
            source_audio = source_audio.astype(np.float32) / scale
        else:
            source_audio = source_audio.astype(np.float32)

        mono = resample_mono(
            source_audio,
            int(source_rate),
            16000,
        )

        first = round(
            float(current["model_crop_start_s"]) * 16000
        )
        length = round(
            float(current["model_crop_duration_s"]) * 16000
        )

        crop = mono[first:first + length]

        if crop.size < length:
            crop = np.pad(
                crop,
                (0, length - crop.size),
            )

        pcm = np.clip(
            crop * 32767.0,
            -32768,
            32767,
        ).astype(np.int16)

        audio_buffer = io.BytesIO()
        wavfile.write(audio_buffer, 16000, pcm)

        st.audio(
            audio_buffer.getvalue(),
            format="audio/wav",
        )

    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load this exact crop: {error}")
        st.stop()

    # -------------------------------------------------------------
    # REVIEW FORM
    # -------------------------------------------------------------

    # All review inputs are now inside one form.
    # This ensures the reviewer name, labels, and notes are submitted
    # together when the Save labels button is clicked.

    form_key = f"crop_review_form_{current['review_id']}"

    with st.form(form_key):
        reviewer = st.text_input(
            "Reviewer",
            value=current.get("reviewer", ""),
            help="Enter your reviewer name or identifier.",
        )

        st.markdown("**Label the 11 target sounds**")

        selections = {}

        for name in REVIEW_TARGETS:
            saved_value = current.get(name, "unknown")

            if saved_value not in REVIEW_LABELS:
                saved_value = "unknown"

            selections[name] = st.selectbox(
                name,
                REVIEW_LABELS,
                index=REVIEW_LABELS.index(saved_value),
            )

        notes = st.text_area(
            "Notes",
            value=current.get("notes", ""),
            help=(
                "Optional observations about the recording. "
                "Describe what you actually hear."
            ),
        )

        save = st.form_submit_button(
            "Save labels",
            type="primary",
            use_container_width=True,
        )

    # -------------------------------------------------------------
    # SAVE AND CONFIRM
    # -------------------------------------------------------------

    if save:
        try:
            save_crop_review(
                review_id=current["review_id"],
                selections=selections,
                reviewer=reviewer,
                notes=notes,
            )

            st.session_state["crop_review_save_success"] = (
                current["review_id"]
            )

            st.rerun()

        except (OSError, ValueError, csv.Error) as error:
            st.error(f"Could not save review: {error}")

        except Exception as error:
            st.error(
                "Unexpected error while saving the review. "
                f"Details: {type(error).__name__}: {error}"
            )

    # This message appears after the rerun triggered by a successful save.
    saved_review_id = st.session_state.get(
        "crop_review_save_success"
    )

    if saved_review_id:
        st.success(
            f"Successfully saved review: {saved_review_id}"
        )
        del st.session_state["crop_review_save_success"]

    # Reload the saved CSV and display the authoritative count.
    try:
        with REVIEW_QUEUE.open(
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            latest_rows = list(csv.DictReader(stream))

        latest_completed = [
            row
            for row in latest_rows
            if all(
                row.get(name, "unknown")
                in {"present", "absent", "uncertain"}
                for name in REVIEW_TARGETS
            )
        ]

        st.metric(
            "Saved review progress",
            f"{len(latest_completed):,} / {len(latest_rows):,}",
        )

    except (OSError, csv.Error) as error:
        st.warning(
            f"Could not refresh the saved review count: {error}"
        )

    st.stop()


# ---------------------------------------------------------------------
# PERSONALIZED ANC STUDIO
# ---------------------------------------------------------------------

if section == "Personalized ANC Studio":
    render_anc_studio()
    st.stop()


# ---------------------------------------------------------------------
# QUANTUM LAB
# ---------------------------------------------------------------------

if section == "Quantum Lab":
    st.title(section)

    st.info(
        "Trisha's optimizer will be connected here when its branch is ready."
    )

    st.caption(
        "No QAOA result or quantum advantage is claimed by this page."
    )

    st.stop()


# ---------------------------------------------------------------------
# ENVIRONMENTAL INTELLIGENCE
# ---------------------------------------------------------------------

st.title("Environmental Intelligence")

st.caption(
    "QuantaSound's own CNN, trained from random initialization on ESC-50 audio"
)

if not CHECKPOINT.is_file():
    st.error(
        "The ESC-50 checkpoint is missing. "
        "Reproduce it with the training command in README.md."
    )
    st.stop()


rows = taxonomy_rows(
    str(TAXONOMY),
    TAXONOMY.stat().st_mtime_ns,
)

trained = set(
    trained_class_ids(
        str(CHECKPOINT),
        CHECKPOINT.stat().st_mtime_ns,
    )
)

threshold_by_id = class_thresholds(
    str(CHECKPOINT),
    CHECKPOINT.stat().st_mtime_ns,
)

taxonomy_by_name = {
    row["display_name"]: row
    for row in rows
}


def recognition_support(name: str) -> str:
    row = taxonomy_by_name.get(name)

    if row is None:
        return "Experimental output; not registry-validated"

    if row["recognition_validated"] == "true":
        return "Supported"

    if row["class_id"] in trained:
        return "Research candidate; unvalidated"

    return "Unsupported; no trained output"


st.info(
    f"The current checkpoint has {len(trained)} trained sound classes. "
    "Its scores are research candidates; no class has been validated for "
    "dependable real-world recognition. Classification does not separate "
    "or cancel sounds."
)


# ---------------------------------------------------------------------
# TAXONOMY SEARCH
# ---------------------------------------------------------------------

with st.expander("Search the 527-class taxonomy"):
    query = st.text_input(
        "Sound name or class ID",
        placeholder="e.g. rain, dog, /m/03...",
    ).strip().lower()

    matches = [
        row
        for row in rows
        if query in row["display_name"].lower()
        or query in row["class_id"].lower()
    ] if query else rows

    st.caption(
        f"{len(matches)} matching registry classes; "
        f"{len(trained)} have ESC-50 training evidence."
    )

    st.dataframe(
        [
            {
                "Class": row["display_name"],
                "Class ID": row["class_id"],
                "Trained on ESC-50": row["class_id"] in trained,
                "Supported recognition": (
                    row["recognition_validated"] == "true"
                ),
                "Recognition status": row["recognition_status"],
            }
            for row in matches[:100]
        ],
        hide_index=True,
        width="stretch",
    )

    if len(matches) > 100:
        st.caption(
            "Showing the first 100 matches. "
            "Narrow the search to see a specific class."
        )


# ---------------------------------------------------------------------
# AUDIO INPUT
# ---------------------------------------------------------------------

uploaded = st.file_uploader(
    "Choose a WAV, MP3, MP4 or M4A recording",
    type=["wav", "mp3", "mp4", "m4a"],
)

recorded = st.audio_input("Or record a short sample")
audio_file = recorded if recorded is not None else uploaded


if audio_file is None:
    for key in (
        "audio_packet",
        "audio_bytes",
        "prediction_result",
        "experimental_result",
        "full_scan_result",
        "candidate_scan",
        "candidate_scan_checkpoint",
        "audio_digest",
        "user_sound_labels",
    ):
        st.session_state.pop(key, None)

    st.caption(
        "Upload or record audio, then choose Analyze whole audio."
    )
    st.stop()


audio_bytes = audio_file.getvalue()
digest = hashlib.sha256(audio_bytes).hexdigest()

media_suffix = (
    ".wav"
    if recorded is not None
    else Path(audio_file.name).suffix.lower()
)


# ---------------------------------------------------------------------
# AUDIO PACKET CREATION
# ---------------------------------------------------------------------

if st.session_state.get("audio_digest") != digest:
    try:
        if media_suffix == ".wav":
            packet = AudioPacket.from_wav_bytes(
                audio_bytes,
                "microphone" if recorded is not None else "upload",
            )

        else:
            with tempfile.TemporaryDirectory(
                prefix="quantasound_upload_"
            ) as folder:
                media = Path(folder) / f"uploaded{media_suffix}"
                media.write_bytes(audio_bytes)

                decoded, _ = read_packet(media)

            packet = AudioPacket.from_array(
                decoded.samples,
                decoded.sample_rate,
                "upload",
                f"upload:{digest[:16]}",
                digest,
            )

    except (ValueError, RuntimeError, OSError) as error:
        st.error(f"Could not use this recording: {error}")
        st.stop()

    st.session_state["audio_packet"] = packet
    st.session_state["audio_bytes"] = audio_bytes
    st.session_state["audio_digest"] = digest

    st.session_state.pop("prediction_result", None)
    st.session_state.pop("experimental_result", None)
    st.session_state.pop("full_scan_result", None)
    st.session_state.pop("candidate_scan", None)
    st.session_state.pop("candidate_scan_checkpoint", None)
    st.session_state.pop("user_sound_labels", None)


packet = st.session_state["audio_packet"]

media_format = (
    "audio/wav"
    if media_suffix == ".wav"
    else "audio/mpeg"
    if media_suffix == ".mp3"
    else "audio/mp4"
)

st.audio(
    st.session_state["audio_bytes"],
    format=media_format,
)

st.caption(
    f"{packet.duration_s:.2f} s · "
    f"{packet.sample_rate:,} Hz · "
    f"{packet.channels} channel(s). "
    "Whole-clip scan: 4-second windows spaced 2 seconds apart."
)


# ---------------------------------------------------------------------
# WHOLE-AUDIO ANALYSIS
# ---------------------------------------------------------------------

if st.button("Analyze whole audio", type="primary"):
    try:
        extra = None

        if EXPERIMENTAL_CNN.is_file() and EXPERIMENTAL_RF.is_file():
            try:
                bundle = experimental_models(
                    str(EXPERIMENTAL_CNN),
                    EXPERIMENTAL_CNN.stat().st_mtime_ns,
                    str(EXPERIMENTAL_RF),
                    EXPERIMENTAL_RF.stat().st_mtime_ns,
                )

                extra = scan_experimental_sounds(
                    packet.samples,
                    packet.sample_rate,
                    bundle,
                )

            except (ValueError, RuntimeError, OSError) as error:
                st.warning(
                    f"Experimental scan unavailable: {error}"
                )

        full = scan_full_clip(
            packet.samples,
            packet.sample_rate,
            experimental_scan=extra,
        )

        st.session_state["full_scan_result"] = full
        st.session_state["prediction_result"] = (
            full["first_window_main_prediction"]
        )
        st.session_state["experimental_result"] = extra

    except (ValueError, RuntimeError, OSError) as error:
        st.error(f"Analysis failed: {error}")
        st.stop()


result = st.session_state.get("prediction_result")

if result is None:
    st.stop()

full = st.session_state["full_scan_result"]


# ---------------------------------------------------------------------
# INPUT AUDIO VISUALIZATION
# ---------------------------------------------------------------------

st.subheader("Input audio")

mono = (
    packet.samples.mean(axis=1)
    if packet.samples.ndim == 2
    else packet.samples
)

step = max(1, len(mono) // 4000)

st.line_chart(mono[::step])

mel = log_mel_spectrogram(
    packet.samples,
    packet.sample_rate,
).squeeze(0).numpy()

fig, axis = plt.subplots(figsize=(10, 3))

axis.imshow(
    mel,
    origin="lower",
    aspect="auto",
    cmap="magma",
)

axis.set(
    xlabel="Time frame",
    ylabel="Mel band",
    title="Input log-Mel spectrogram",
)

st.pyplot(fig)
plt.close(fig)


# ---------------------------------------------------------------------
# WHOLE-CLIP SOUND RECOGNITION
# ---------------------------------------------------------------------

st.subheader("Sound candidates across the whole recording")

st.caption(
    f"Checked {full['window_count']} overlapping windows across "
    f"{full['unique_scanned_class_count']} distinct trained sounds: "
    f"{full['main_trained_class_count']} in the original classifier and "
    f"{full['experimental_class_count']} in the experimental detector. "
    "A window count is not a count of separate sound events."
)

untrained_common = [
    name
    for name in ("Music", "Speech")
    if name not in {row["sound"] for row in full["sounds"]}
]

if untrained_common:
    st.info(
        f"No trained output for {', '.join(untrained_common)} "
        "in these installed models. Its absence from the results "
        "does not mean it is absent from the audio."
    )

detected_rows = [
    row
    for row in full["sounds"]
    if row["detected"]
]

if detected_rows:
    st.dataframe(
        [
            {
                "Sound": row["sound"],
                "Recognition support": recognition_support(row["sound"]),
                "Original windows": row["main_windows"],
                "Experimental windows": row["experimental_windows"],
                "Original peak score": (
                    round(row["main_peak_score"], 3)
                    if row["main_peak_score"] is not None
                    else None
                ),
                "Experimental peak score": (
                    round(row["experimental_peak_score"], 3)
                    if row["experimental_peak_score"] is not None
                    else None
                ),
            }
            for row in detected_rows
        ],
        hide_index=True,
        width="stretch",
    )

else:
    st.info(
        "No trained sound crossed its threshold in the scan. "
        "Sounds may still be present or missed."
    )

st.warning(
    "Uncertainty: scores are uncalibrated research scores, not "
    "probabilities of correctness. Near-threshold scores can change "
    "the label decision, and the models have not been validated on "
    "independent real mixtures. A missing label may mean unsupported, "
    "faint, or missed."
)

st.caption(
    "Original and experimental scores are uncalibrated and cannot "
    "be compared to each other. The experimental detector still "
    "misses Train in a supplied overlapping recording."
)


# ---------------------------------------------------------------------
# USER SOUND COMPARISON
# ---------------------------------------------------------------------

with st.expander(
    "Compare with the sounds you actually hear",
    expanded=True,
):
    described = st.text_input(
        "List audible sounds, separated by commas",
        placeholder="e.g. keyboard, music, siren",
        key="user_sound_labels",
    )

    comparison = (
        compare_user_labels(full, described)
        if described.strip()
        else None
    )

    if comparison is not None:
        st.dataframe(
            [
                {
                    "Your sound": row["user_sound"],
                    "Installed class": row["matched_class"] or "—",
                    "Scan result": row["result"],
                }
                for row in comparison["user_descriptions"]
            ],
            hide_index=True,
            width="stretch",
        )

        if comparison["other_model_candidates"]:
            st.caption(
                "Other model candidates: "
                + ", ".join(comparison["other_model_candidates"])
                + ". These are not confirmed false positives unless "
                "the full audio is reviewed."
            )


# ---------------------------------------------------------------------
# WINDOW TIMING
# ---------------------------------------------------------------------

with st.expander("Where sounds were flagged in the recording"):
    st.dataframe(
        [
            {
                "From (s)": row["start_s"],
                "To (s)": row["end_s"],
                "Original classifier": (
                    ", ".join(row["main_detected_sounds"]) or "—"
                ),
                "Experimental detector": (
                    ", ".join(row["experimental_detected_sounds"]) or "—"
                ),
            }
            for row in full["windows"]
        ],
        hide_index=True,
        width="stretch",
    )


# ---------------------------------------------------------------------
# ALL SCANNED SOUND SCORES
# ---------------------------------------------------------------------

with st.expander("Scores for every scanned sound"):
    st.dataframe(
        [
            {
                "Sound": row["sound"],
                "Original peak score": row["main_peak_score"],
                "Experimental peak score": row["experimental_peak_score"],
            }
            for row in full["sounds"]
        ],
        hide_index=True,
        width="stretch",
    )


# ---------------------------------------------------------------------
# ORIGINAL CLASSIFIER DETAIL
# ---------------------------------------------------------------------

with st.expander(
    "First four seconds: original classifier detail"
):
    st.caption(
        f"Model: {result['model_version']} · "
        f"Taxonomy: {result['taxonomy_version']} · "
        f"Classifier rate: {result['classifier_sample_rate']:,} Hz · "
        f"Inference: {result['inference_ms']:.1f} ms"
    )

    if result["detections"]:
        st.dataframe(
            [
                {
                    "Sound": item["noise_type"],
                    "Class ID": item["class_id"],
                    "Score": round(item["confidence"], 3),
                    "Threshold": round(item["threshold"], 3),
                    "Recognition support": recognition_support(
                        item["noise_type"]
                    ),
                }
                for item in result["detections"]
            ],
            hide_index=True,
            width="stretch",
        )

    else:
        st.caption(
            "No original-classifier sound crossed its threshold "
            "in the first window."
        )

    id_to_row = {
        row["class_id"]: row
        for row in rows
    }

    near_threshold = []

    for class_id, score in result["probabilities_by_class_id"].items():
        threshold = threshold_by_id[class_id]

        if score < threshold and threshold - score <= 0.08:
            near_threshold.append(
                {
                    "Sound": id_to_row[class_id]["display_name"],
                    "Score": round(score, 3),
                    "Threshold": round(threshold, 3),
                    "Recognition support": recognition_support(
                        id_to_row[class_id]["display_name"]
                    ),
                }
            )

    if near_threshold:
        st.caption(
            "Near-threshold candidates are within 0.08 of their saved "
            "validation threshold. This is a review cue, not a calibrated "
            "uncertainty estimate."
        )

        st.dataframe(
            near_threshold,
            hide_index=True,
            width="stretch",
        )


# ---------------------------------------------------------------------
# ELEVEN-CLASS RESEARCH CANDIDATE
# ---------------------------------------------------------------------

if (
    CANDIDATE_CHECKPOINT.is_file()
    and CANDIDATE_TAXONOMY.is_file()
):
    with st.expander(
        "New 11-sound candidate (research)",
        expanded=True,
    ):
        st.caption(
            "Separately trained from random weights on locally available "
            "ESC-50 and FSD50K audio. All outputs remain unvalidated "
            "research candidates; weak crop labels limit the evidence."
        )

        options = {
            "Original validation thresholds": CANDIDATE_CHECKPOINT
        }

        if CANDIDATE_RETUNED.is_file():
            options = {
                "Expanded validation thresholds (exploratory)": (
                    CANDIDATE_RETUNED
                ),
                **options,
            }

        choice = st.radio(
            "Threshold version",
            list(options),
            horizontal=True,
        )

        selected_checkpoint = options[choice]

        if (
            st.session_state.get("candidate_scan_checkpoint")
            != str(selected_checkpoint)
        ):
            st.session_state.pop("candidate_scan", None)

        if st.button("Analyze with 11-sound candidate"):
            try:
                bundle = candidate_model(
                    str(selected_checkpoint),
                    selected_checkpoint.stat().st_mtime_ns,
                    str(CANDIDATE_TAXONOMY),
                    CANDIDATE_TAXONOMY.stat().st_mtime_ns,
                )

                predictor = lambda audio, rate: predict_for_processing(
                    audio,
                    rate,
                    model_bundle=bundle,
                )

                st.session_state["candidate_scan"] = scan_full_clip(
                    packet.samples,
                    packet.sample_rate,
                    predictor=predictor,
                )

                st.session_state["candidate_scan_checkpoint"] = (
                    str(selected_checkpoint)
                )

            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Candidate scan failed: {error}")

        candidate_scan = st.session_state.get("candidate_scan")

        if candidate_scan is not None:
            first = candidate_scan["first_window_main_prediction"]

            st.caption(
                f"Model: {first['model_version']} · "
                f"First-window inference: {first['inference_ms']:.1f} ms · "
                f"Windows: {candidate_scan['window_count']}"
            )

            flagged = [
                row
                for row in candidate_scan["sounds"]
                if row["main_windows"]
            ]

            if flagged:
                st.dataframe(
                    [
                        {
                            "Sound": row["sound"],
                            "Flagged windows": row["main_windows"],
                            "Peak score": round(row["main_peak_score"], 3),
                            "Recognition support": (
                                "Research candidate; unvalidated"
                            ),
                        }
                        for row in flagged
                    ],
                    hide_index=True,
                    width="stretch",
                )

            else:
                st.info(
                    "No candidate class crossed its validation threshold. "
                    "Sounds may still be present."
                )

            with st.expander("Candidate window timing and scores"):
                st.dataframe(
                    [
                        {
                            "From (s)": row["start_s"],
                            "To (s)": row["end_s"],
                            "Flagged sounds": (
                                ", ".join(row["main_detected_sounds"]) or "—"
                            ),
                        }
                        for row in candidate_scan["windows"]
                    ],
                    hide_index=True,
                    width="stretch",
                )

                st.dataframe(
                    [
                        {
                            "Sound": row["sound"],
                            "Peak score": round(row["main_peak_score"], 3),
                        }
                        for row in candidate_scan["sounds"]
                    ],
                    hide_index=True,
                    width="stretch",
                )


# ---------------------------------------------------------------------
# CLASSIFICATION REPORT
# ---------------------------------------------------------------------

demo_report = {
    "report_schema_version": "1.0",
    "mode": "classification_only",
    "audio": packet.metadata(),
    "prediction": result,
    "whole_clip_recognition": full,
    "user_sound_comparison": comparison,
    "experimental_recognition": st.session_state.get(
        "experimental_result"
    ),
    "eleven_class_candidate": st.session_state.get("candidate_scan"),
    "processing": {
        "processed_audio": None,
        "anc_metrics": None,
        "unavailable_reason": (
            "ANC is available as a separate offline workflow in "
            "the Personalized ANC Studio. No ANC processing was "
            "performed as part of this classification report."
        ),
    },
}

st.download_button(
    "Download classification report (JSON)",
    data=json.dumps(demo_report, indent=2),
    file_name=f"quantasound_{packet.audio_id.replace(':', '_')}.json",
    mime="application/json",
)
