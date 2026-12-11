"""QuantaSound Environmental Intelligence: audio upload and team-model inference."""
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy.io import wavfile

from src.quantasound.features import log_mel_spectrogram
from src.quantasound.inference import load_model, predict_audio


ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/"models/esc50_custom_cnn.pt"
TAXONOMY=ROOT/"data/taxonomy/quantasound_taxonomy.csv"

st.set_page_config(page_title="QuantaSound | Environmental Intelligence",page_icon="🔊",layout="wide")
st.title("QuantaSound")
st.caption("Environmental Intelligence · team-trained multi-label sound recognition")
st.info("This page identifies sounds in audio. It does not separate or cancel their waveforms. "
        "Recognition is limited to classes validated for the loaded checkpoint.")

if not CHECKPOINT.exists():
    st.warning("No trained checkpoint is installed yet. Train the custom model from local labeled audio using the instructions in README.md. No placeholder predictions are shown.")
    st.code("python -m src.quantasound.train --manifest data/manifests/esc50_experiment.jsonl",language="powershell")
else:
    uploaded=st.file_uploader("Choose a WAV recording",type=["wav"])
    recorded=st.audio_input("Or record a short sample")
    audio_file=recorded if recorded is not None else uploaded
    if audio_file is not None:
        try:
            source_rate,audio=wavfile.read(BytesIO(audio_file.getvalue()))
            if np.issubdtype(audio.dtype,np.integer):
                scale=max(abs(np.iinfo(audio.dtype).min),np.iinfo(audio.dtype).max)
                audio=audio.astype(np.float32)/scale
            else: audio=audio.astype(np.float32)
            model,checkpoint,taxonomy,device=load_model(CHECKPOINT,TAXONOMY)
            if st.button("Analyze audio",type="primary"):
                result=predict_audio(audio,source_rate,model,checkpoint,taxonomy,device)
                st.audio(audio_file.getvalue(),format="audio/wav")
                mono=audio.mean(axis=1) if audio.ndim==2 else audio
                plot_step=max(1,len(mono)//4000)
                st.subheader("Input waveform")
                st.line_chart(mono[::plot_step])
                st.subheader("Input log-Mel spectrogram")
                mel=log_mel_spectrogram(audio,source_rate).squeeze(0).numpy()
                fig,axis=plt.subplots(figsize=(10,3))
                axis.imshow(mel,origin="lower",aspect="auto",cmap="magma")
                axis.set(xlabel="Time frame",ylabel="Mel band")
                st.pyplot(fig); plt.close(fig)
                st.metric("Inference time",f"{result['inference_ms']:.1f} ms")
                if result["predictions"]:
                    st.subheader("Detected sounds")
                    st.dataframe([{"Sound":p["display_name"],"Score":f"{p['probability']:.3f}",
                                   "Recognition":p["recognition_status"],
                                   "Separation available":p["separation_available"],
                                   "Cancellation available":p["cancellation_available"]}
                                  for p in result["predictions"]],use_container_width=True,hide_index=True)
                else: st.info("No validated class crossed its validation-set threshold. Training alone does not mark a class validated; review the held-out results and update its registry status before making recognition claims.")
                if result["uncertain_candidates"]:
                    st.caption("Unvalidated or near-threshold candidates are shown for review and are not treated as recognized sounds.")
                    st.dataframe([{"Candidate":p["display_name"],"Score":f"{p['probability']:.3f}",
                                   "Status":p["recognition_status"]} for p in result["uncertain_candidates"][:20]],
                                 use_container_width=True,hide_index=True)
                with st.expander("Trained class scores (not calibrated confidence)"):
                    st.dataframe([{"Class":row["display_name"],"Class ID":row["class_id"],
                                   "Score":result["probabilities"][row["class_id"]],
                                   "Status":row["recognition_status"]}
                                  for row in taxonomy if row["class_id"] in checkpoint.get("trained_class_ids",checkpoint["class_ids"])],use_container_width=True,hide_index=True)
        except Exception as error:
            st.error(f"Could not analyze this recording: {error}")

st.caption("A class appears as recognized only after a team-trained checkpoint and held-out validation are available.")
