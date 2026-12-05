# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""VAD-based chunking + per-chunk transcription (ASR concern).

Split out of functions.py; logic unchanged. Uses silero-vad (torch) only to
choose transcription boundaries, and nemo_speech_rocm for the transcription
itself, producing word- and segment-level timestamps offset into the
original file.
"""
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch
from pydub import AudioSegment

import nemo_speech_rocm as ns


def chunkyify(
    input_file: str | Path,
    target_length_sec: float = 6.0,
    transcriber: Callable[[str | Path], list[ns.Hypothesis]] | None = None,
    on_chunk: Callable[[int, dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    if target_length_sec <= 0:
        raise ValueError("target_length_sec must be greater than zero")

    transcribe_audio = transcriber or ns.transcribe
    original_audio = AudioSegment.from_file(input_file)
    audio_16k = original_audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
    )
    get_speech_timestamps, _, _, _, _ = utils
    wav_data = torch.tensor(
        audio_16k.get_array_of_samples(),
        dtype=torch.float32,
    ) / 32768.0
    speech_timestamps = get_speech_timestamps(
        wav_data,
        model,
        sampling_rate=16000,
        min_silence_duration_ms=450,
        min_speech_duration_ms=250,
    )

    chunks: list[dict[str, object]] = []
    chunk_audio: list[AudioSegment] = []
    # Use VAD only to choose transcription boundaries. Each chunk starts where
    # the previous one ended so that non-speech audio remains in the stream.
    current_chunk_start = 0
    for index, timestamp in enumerate(speech_timestamps):
        start_ms = int(timestamp["start"] / 16000 * 1000)
        end_ms = int(timestamp["end"] / 16000 * 1000)

        is_long_enough = (end_ms - current_chunk_start) / 1000 >= target_length_sec
        is_last_timestamp = index == len(speech_timestamps) - 1
        if is_long_enough or is_last_timestamp:
            segment_end = len(original_audio) if is_last_timestamp else end_ms
            segment = original_audio[current_chunk_start:segment_end]
            chunks.append(
                {
                    "start_ms": current_chunk_start,
                    "end_ms": segment_end,
                    "audio_segment": segment,
                }
            )
            chunk_audio.append(segment)
            current_chunk_start = segment_end

    with tempfile.TemporaryDirectory(prefix="streamangel-chunks-") as temp_dir:
        for index, (chunk, segment) in enumerate(zip(chunks, chunk_audio)):
            audio_path = Path(temp_dir) / f"chunk_{index}.wav"
            segment.export(audio_path, format="wav")
            transcripts = transcribe_audio(audio_path)
            if not transcripts:
                raise RuntimeError(f"Transcriber returned no result for chunk {index}")
            hypothesis = transcripts[0]
            offset_sec = float(chunk["start_ms"]) / 1000
            chunk["transcript"] = hypothesis.text
            chunk["words"] = [
                {
                    **word,
                    "start": float(word["start"]) + offset_sec,
                    "end": float(word["end"]) + offset_sec,
                }
                for word in hypothesis.timestamp["word"]
            ]
            chunk["segments"] = [
                {
                    **transcript_segment,
                    "start": float(transcript_segment["start"]) + offset_sec,
                    "end": float(transcript_segment["end"]) + offset_sec,
                }
                for transcript_segment in hypothesis.timestamp["segment"]
            ]
            if on_chunk is not None:
                on_chunk(index + 1, chunk)

    return chunks


