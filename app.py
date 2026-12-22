import os

import pandas as pd
import streamlit as st

from src.config import get_device
from src.sentiment import analyze_sentiment, split_conversation
from src.audio import (
    transcribe_audio,
    diarize_audio,
    assign_speakers_to_sentences,
    process_audio_file,
    audio_mime_type,
)
from src.models import asr_model_name, load_diarization_pipeline
from src.ui_helpers import (
    render_sentiment_table,
    render_sentiment_chart,
    render_speaker_summary,
    render_export_buttons,
)


def run_text_analysis(conversation: str) -> dict | None:
    """Analyze a pasted conversation. Returns a render-ready results dict.

    Pasted text carries no timing, so rows are ordered by turn number rather
    than given invented timestamps. Failures (e.g. the model can't be
    downloaded) surface as an error and return ``None``.
    """
    turns = split_conversation(conversation)
    if not turns:
        st.warning("No text to analyze.")
        return None

    try:
        sentiments = analyze_sentiment([t.message for t in turns])
    except Exception as e:
        st.error(f"Text analysis failed: {e}")
        return None

    rows = []
    for i, (turn, sentiment) in enumerate(zip(turns, sentiments), start=1):
        rows.append({
            "Turn": i,
            "Speaker": turn.speaker,
            "Message": turn.message,
            "Sentiment": sentiment.sentiment,
            "Score": sentiment.confidence,
            "Polarity": sentiment.polarity,
        })

    return {"mode": "text", "df": pd.DataFrame(rows)}


def run_audio_analysis(
    uploaded_file, num_speakers: int | None = None, translate: bool = False
) -> dict | None:
    """Transcribe, diarize and analyze an uploaded audio file.

    Heavy work runs inside a single ``st.status`` block; failures surface as an
    error (and return ``None``) rather than producing fabricated results. The
    result dict is returned so the caller can persist and re-render it without
    recomputing. ``num_speakers`` (when known) is passed to diarization, and
    ``translate`` adds an English translation for non-English audio.
    """
    audio_bytes = uploaded_file.getvalue()
    temp_file_path = None

    try:
        with st.status("Analyzing audio…", expanded=True) as status:
            st.write("Preparing audio…")
            temp_file_path = process_audio_file(uploaded_file)

            st.write("Transcribing speech…")
            transcription = transcribe_audio(temp_file_path, translate=translate)

            st.write("Identifying speakers…")
            diarization_pipeline = load_diarization_pipeline()
            speaker_segments = diarize_audio(
                diarization_pipeline, temp_file_path, num_speakers=num_speakers
            )
            n_speakers = len({s.speaker for s in speaker_segments})
            st.write(f"Found {n_speakers} speaker(s) across {len(speaker_segments)} segments.")

            st.write("Aligning transcription with speakers…")
            aligned = assign_speakers_to_sentences(transcription, speaker_segments)

            if not aligned:
                status.update(label="No transcribed segments to analyze.", state="error")
                return None

            st.write("Scoring sentiment…")
            sentiments = analyze_sentiment([s.text for s in aligned])
            status.update(label="Analysis complete", state="complete", expanded=False)
    except Exception as e:
        st.error(f"Audio processing failed: {e}")
        return None
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

    rows = []
    for sentence, sentiment in zip(aligned, sentiments):
        rows.append({
            "Speaker": sentence.speaker,
            "Text": sentence.text,
            "Sentiment": sentiment.sentiment,
            "Score": sentiment.confidence,
            "Polarity": sentiment.polarity,
            "Start Time": sentence.start,
            "End Time": sentence.end,
        })

    df = pd.DataFrame(rows)
    df["Mid Time"] = df[["Start Time", "End Time"]].astype(float).mean(axis=1)

    return {
        "mode": "audio",
        "df": df,
        "language": transcription.language,
        "transcription": transcription.transcription,
        "translation": transcription.translation,
        "audio_bytes": audio_bytes,
        "audio_format": audio_mime_type(uploaded_file.name),
    }


def render_results(data: dict) -> None:
    """Render a results dict produced by run_text_analysis / run_audio_analysis."""
    df = data["df"]

    if data["mode"] == "audio":
        st.audio(data["audio_bytes"], format=data["audio_format"])
        st.write(f"Primary Language: **{data['language']}**")

        st.write("### Original Transcription:")
        st.text_area("Transcript", data["transcription"], height=200)

        if data["translation"]:
            st.write("### English Translation:")
            st.text_area("Translation", data["translation"], height=200)

        st.write("### Final Analysis")
        render_sentiment_table(df)
        render_speaker_summary(df)
        render_sentiment_chart(df, x_col="Mid Time", x_title="Time (s)")
    else:
        st.write("### Conversation with Sentiment Labels")
        render_sentiment_table(df)
        render_speaker_summary(df)
        render_sentiment_chart(df, x_col="Turn", x_title="Turn")

    render_export_buttons(data)


# Streamlit app
st.title("Sentiment Analysis App")
st.caption(f"Running fully locally on **{get_device().upper()}** — no external API.")

input_type = st.radio("Select Input Type", ("Text", "Audio"), index=0)

conversation = None
uploaded_file = None
num_speakers = 0
translate = False

if input_type == "Text":
    st.write("Enter text:")
    conversation = st.text_area("Conversation", height=300, placeholder="Enter text here...")
elif input_type == "Audio":
    st.write("Upload an audio file :")
    uploaded_file = st.file_uploader("Upload Audio", type=["wav", "mp3", "ogg", "m4a", "flac"])
    num_speakers = st.number_input(
        "Number of speakers (0 = detect automatically)",
        min_value=0, max_value=20, value=0, step=1,
        help="If you know how many people speak, setting it improves speaker detection.",
    )
    translate = st.checkbox(
        "Translate non-English speech to English",
        help="Runs Whisper a second time over the whole file, so it roughly doubles transcription time.",
    )
    st.caption(f"Transcription model: Whisper `{asr_model_name()}`")

# Drop stale results when the input source changes (different mode, or a
# different uploaded file) so a previous run's output doesn't render under new
# input. Editing the text box does not clear results — only switching away does.
if input_type == "Audio" and uploaded_file is not None:
    input_signature = ("Audio", uploaded_file.name, uploaded_file.size)
else:
    input_signature = (input_type, None, None)

if st.session_state.get("input_signature") != input_signature:
    st.session_state["input_signature"] = input_signature
    st.session_state.pop("results", None)

# Run analysis on click and stash the result; rendering reads from session state
# so widget interactions don't re-run the (expensive) pipeline.
if st.button("Run Sentiment Analysis"):
    if input_type == "Text" and conversation:
        with st.spinner("Analyzing text…"):
            st.session_state["results"] = run_text_analysis(conversation)
    elif input_type == "Audio" and uploaded_file:
        st.session_state["results"] = run_audio_analysis(
            uploaded_file, num_speakers=int(num_speakers) or None, translate=translate
        )
    else:
        st.warning("Provide some input first.")

if st.session_state.get("results"):
    render_results(st.session_state["results"])
elif "results" in st.session_state:
    st.info("Analysis finished but produced no results — check the messages above.")
