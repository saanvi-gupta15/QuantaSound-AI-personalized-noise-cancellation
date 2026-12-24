
"""Streamlit interface for QuantaSound's offline adaptive ANC research module."""
from __future__ import annotations

import io

import numpy as np
import streamlit as st
from scipy.io import wavfile

from src.quantasound.contracts import AudioPacket
from src.quantasound.processing import process_audio


def _read_uploaded_wav(uploaded_file, source_name: str):
    """Read a WAV upload and convert it to a finite mono float signal."""
    packet = AudioPacket.from_wav_bytes(
        uploaded_file.getvalue(),
        source_name,
    )

    samples = packet.samples.astype(np.float64)

    if samples.ndim == 2:
        samples = samples.mean(axis=1)

    if not np.isfinite(samples).all():
        raise ValueError(f"{source_name} contains invalid audio samples.")

    return packet.sample_rate, samples


def _make_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode floating-point audio as a downloadable WAV file."""
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, audio.astype(np.float32))
    return buffer.getvalue()


def render_anc_studio():
    """Render the Personalized ANC Studio page."""
    st.title("Personalized ANC Studio")
    st.caption("Offline adaptive noise cancellation research prototype.")

    st.info(
        "Upload a mixed recording and a separate noise-reference recording. "
        "The reference must be correlated with the unwanted noise in the mix. "
        "This tool performs offline processing, not real-time hardware ANC."
    )

    mixed_file = st.file_uploader(
        "1. Mixed audio recording",
        type=["wav"],
        key="anc_studio_mixed",
    )

    reference_file = st.file_uploader(
        "2. Correlated unwanted-noise reference",
        type=["wav"],
        key="anc_studio_reference",
    )

    clean_file = st.file_uploader(
        "3. Optional clean target recording (for SNR evaluation)",
        type=["wav"],
        key="anc_studio_clean",
    )

    algorithm = st.selectbox(
        "Adaptive filtering algorithm",
        ["LMS", "NLMS", "RLS"],
        key="anc_studio_algorithm",
    )

    suppression_strength = st.slider(
        "Suppression strength",
        min_value=0.0,
        max_value=1.0,
        value=1.0,
        step=0.05,
        key="anc_studio_strength",
    )

    st.caption(
        "A value of 1.0 applies the full estimated cancellation. "
        "A value of 0.0 bypasses cancellation."
    )

    if st.button(
        "Process audio",
        type="primary",
        key="anc_studio_process",
    ):
        if mixed_file is None or reference_file is None:
            st.error("Please upload both the mixed audio and noise reference.")
        else:
            try:
                mixed_rate, mixed_audio = _read_uploaded_wav(
                    mixed_file,
                    "anc_mixed",
                )

                reference_rate, reference_audio = _read_uploaded_wav(
                    reference_file,
                    "anc_reference",
                )

                if mixed_rate != reference_rate:
                    raise ValueError(
                        "Mixed audio and noise reference must have "
                        "the same sample rate."
                    )

                if len(mixed_audio) != len(reference_audio):
                    raise ValueError(
                        "Mixed audio and noise reference must have "
                        "the same number of samples."
                    )

                clean_audio = None

                if clean_file is not None:
                    clean_rate, clean_audio = _read_uploaded_wav(
                        clean_file,
                        "anc_clean",
                    )

                    if clean_rate != mixed_rate:
                        raise ValueError(
                            "Clean target must have the same sample rate."
                        )

                    if len(clean_audio) != len(mixed_audio):
                        raise ValueError(
                            "Clean target must have the same number of samples."
                        )

                result = process_audio(
                    mixed_audio=mixed_audio,
                    reference_signals=reference_audio,
                    sample_rate=mixed_rate,
                    preferences={
                        "suppression_strength": suppression_strength,
                    },
                    filter_config={
                        "algorithm": algorithm,
                    },
                    clean_reference=clean_audio,
                )

                st.session_state["anc_studio_result"] = {
                    "processed_audio": result["processed_audio"],
                    "original_audio": mixed_audio,
                    "sample_rate": mixed_rate,
                    "algorithm": result["algorithm"],
                    "metrics": result["metrics"],
                    "strength": suppression_strength,
                }

            except (ValueError, RuntimeError, OSError) as error:
                st.session_state.pop("anc_studio_result", None)
                st.error(f"Could not process audio: {error}")

    result = st.session_state.get("anc_studio_result")

    if result is None:
        st.caption("Your processing results will appear here.")
        return

    st.divider()
    st.subheader("Processing results")

    st.success(f"Completed using {result['algorithm']}.")

    original = result["original_audio"]
    processed = result["processed_audio"]
    sample_rate = result["sample_rate"]
    metrics = result["metrics"]

    st.markdown("**Original mixed recording**")
    st.audio(original.astype(np.float32), sample_rate=sample_rate)

    st.markdown("**Processed recording**")
    st.audio(processed.astype(np.float32), sample_rate=sample_rate)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Processing latency",
        f"{metrics['latency_ms']:.2f} ms",
    )

    if metrics["input_snr_db"] is not None:
        col2.metric(
            "Input SNR",
            f"{metrics['input_snr_db']:.2f} dB",
        )

        improvement = (
            metrics["output_snr_db"] - metrics["input_snr_db"]
        )

        col3.metric(
            "Output SNR",
            f"{metrics['output_snr_db']:.2f} dB",
            delta=f"{improvement:+.2f} dB",
        )
    else:
        col2.metric("Input SNR", "Not measured")
        col3.metric("Output SNR", "Not measured")

    st.caption(
        "SNR is only reported when a clean target recording is supplied. "
        "Without it, no SNR improvement is claimed."
    )

    if metrics["residual_noise_energy"] is not None:
        st.metric(
            "Residual error energy",
            f"{metrics['residual_noise_energy']:.8f}",
        )

    wav_data = _make_wav_bytes(processed, sample_rate)

    st.download_button(
        "Download processed WAV",
        data=wav_data,
        file_name=f"quantasound_{result['algorithm'].lower()}_output.wav",
        mime="audio/wav",
        key="anc_studio_download",
    )

    st.warning(
        "Research limitation: performance depends on the supplied reference "
        "signal. These offline results do not establish real-world microphone "
        "or hardware ANC performance."
    )
