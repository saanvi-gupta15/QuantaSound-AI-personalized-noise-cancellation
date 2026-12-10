"""QuantaSound Environmental Intelligence: audio upload and team-model inference."""
from pathlib import Path

import numpy as np
import streamlit as st
from scipy.io import wavfile

from src.quantasound.inference import load_model, predict_audio


ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/"artifacts/model/quantasound_cnn.pt"
TAXONOMY=ROOT/"data/taxonomy/quantasound_taxonomy.csv"

st.set_page_config(page_title="QuantaSound | Environmental Intelligence",page_icon="🔊",layout="wide")
st.title("QuantaSound")
st.caption("Environmental Intelligence · team-trained multi-label sound recognition")
st.info("This page identifies sounds in audio. It does not separate or cancel their waveforms. "
        "Recognition is limited to classes validated for the loaded checkpoint.")

if not CHECKPOINT.exists():
    st.warning("No trained checkpoint is installed yet. Train the custom model from local labeled audio using the instructions in README.md. No placeholder predictions are shown.")
    st.code("python -m src.quantasound.train --manifest data/manifests/recordings.jsonl",language="powershell")
else:
    uploaded=st.file_uploader("Choose a WAV recording",type=["wav"])
    if uploaded is not None:
        try:
            source_rate,audio=wavfile.read(uploaded)
            if np.issubdtype(audio.dtype,np.integer):
                scale=max(abs(np.iinfo(audio.dtype).min),np.iinfo(audio.dtype).max)
                audio=audio.astype(np.float32)/scale
            else: audio=audio.astype(np.float32)
            model,checkpoint,taxonomy,device=load_model(CHECKPOINT,TAXONOMY)
            if st.button("Analyze audio",type="primary"):
                result=predict_audio(audio,source_rate,model,checkpoint,taxonomy,device)
                st.audio(uploaded.getvalue(),format="audio/wav")
                st.metric("Inference time",f"{result['inference_ms']:.1f} ms")
                if result["predictions"]:
                    st.subheader("Detected sounds")
                    st.dataframe([{"Sound":p["display_name"],"Confidence":f"{p['probability']:.3f}",
                                   "Recognition":p["recognition_status"],
                                   "Separation available":p["separation_available"],
                                   "Cancellation available":p["cancellation_available"]}
                                  for p in result["predictions"]],use_container_width=True,hide_index=True)
                else: st.info("No validated class crossed its validation-set threshold. Training alone does not mark a class validated; review the held-out results and update its registry status before making recognition claims.")
                with st.expander("All class probabilities"):
                    st.dataframe([{"Class":row["display_name"],"Class ID":row["class_id"],
                                   "Probability":result["probabilities"][row["class_id"]],
                                   "Status":row["recognition_status"]}
                                  for row in taxonomy],use_container_width=True,hide_index=True)
        except Exception as error:
            st.error(f"Could not analyze this recording: {error}")

st.caption("A class appears as recognized only after a team-trained checkpoint and held-out validation are available.")
