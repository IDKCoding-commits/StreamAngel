import json
import pickle
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Mapping, NamedTuple, Protocol

import nemo_speech_rocm as ns
import torch
from detoxify import Detoxify
from pydub import AudioSegment


class WordToMute(NamedTuple):
    word: str
    start: float
    end: float


class SegmentToMute(NamedTuple):
    start: float
    end: float


# Words the recogniser itself distrusts are muted as well. Measured against an
# independent faster-whisper pass over a 76-minute episode, a token below 0.3
# confidence is wrong ~85% of the time (~90% below 0.2), and that band is where
# mangled profanity hides: the f-word came back as "ph" at 0.25 and as "fun" at
# 0.36 while the swear list caught neither. Text matching alone cannot recover
# those, so distrust itself is the signal.
#
# The pad exists because a misheard word's own timings are unreliable: the "ph"
# fragment was stamped 3.43-3.51s while the spoken word occupied ~3.36-3.52s, so
# cutting only the reported span would leave the front of the word audible.
LOW_CONFIDENCE_MUTE = 0.3
LOW_CONFIDENCE_PAD_SEC = 0.15


class ToxicityModel(Protocol):
    def predict(self, text: str) -> Mapping[str, float]: ...


def load_toxicity_model() -> ToxicityModel:
    return Detoxify("original")


def read_json(file_path: str | Path) -> dict[str, object] | None:
    try:
        with Path(file_path).open(encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {file_path}")
    return data


def load_bad_words(file_path: str | Path | None = None) -> dict[str, object]:
    path = Path(file_path) if file_path is not None else Path(__file__).with_name("bad_words.pkl")
    with path.open("rb") as file:
        data = pickle.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dictionary in {path}")
    return data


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


def clean_text(text: str, words_to_remove: list[str]) -> str:
    cleaned = text
    for word in words_to_remove:
        cleaned = re.sub(rf"\b{re.escape(word)}\b", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def audio_cleaner(
    transcribed_file: ns.Hypothesis | Mapping[str, object],
    bad_words: Mapping[str, object],
    thresholds: Mapping[str, object],
    toxicity_model: ToxicityModel,
) -> tuple[list[WordToMute], list[SegmentToMute]]:
    swear_list = bad_words.get("swears", [])
    if not isinstance(swear_list, list) or not all(isinstance(word, str) for word in swear_list):
        raise ValueError("bad_words['swears'] must be a list of strings")
    swear_words = {word.lower().strip(".,!?") for word in swear_list}

    missing_thresholds = {"t", "st", "o", "id", "i", "th"} - thresholds.keys()
    if missing_thresholds:
        raise ValueError(f"Missing toxicity thresholds: {', '.join(sorted(missing_thresholds))}")
    normalized_thresholds: dict[str, float] = {}
    for key in ("t", "st", "o", "id", "i", "th"):
        value = float(thresholds[key])
        if not 0 <= value <= 1:
            raise ValueError(f"Threshold {key!r} must be between 0 and 1")
        normalized_thresholds[key] = value

    if isinstance(transcribed_file, ns.Hypothesis):
        words = [
            {"word": word.word, "start": word.start, "end": word.end}
            for word in transcribed_file.words
        ]
        segments = transcribed_file.segments
    else:
        raw_words = transcribed_file.get("words", [])
        raw_segments = transcribed_file.get("segments", [])
        if not isinstance(raw_words, list) or not isinstance(raw_segments, list):
            raise ValueError("Transcription 'words' and 'segments' must be lists")
        if not all(isinstance(word, Mapping) for word in raw_words):
            raise ValueError("Each transcription word must be an object")
        if not all(isinstance(segment, Mapping) for segment in raw_segments):
            raise ValueError("Each transcription segment must be an object")
        words = raw_words
        segments = raw_segments

    swear_matches: set[str] = set()
    words_to_mute: list[WordToMute] = []
    for word in words:
        text = word.get("word", word.get("text", ""))
        if not isinstance(text, str):
            raise ValueError("Each transcription word must have text")
        normalized = text.lower().strip(".,!?")
        if normalized in swear_words:
            swear_matches.add(normalized)
            words_to_mute.append(
                WordToMute(text, float(word["start"]), float(word["end"]))
            )
            continue
        confidence = word.get("confidence")
        if (
            isinstance(confidence, (int, float))
            and float(confidence) < LOW_CONFIDENCE_MUTE
        ):
            words_to_mute.append(
                WordToMute(
                    text,
                    max(0.0, float(word["start"]) - LOW_CONFIDENCE_PAD_SEC),
                    float(word["end"]) + LOW_CONFIDENCE_PAD_SEC,
                )
            )

    swear_set = swear_matches
    segments_to_mute: list[SegmentToMute] = []
    for segment in segments:
        text = segment.get("segment", segment.get("text", ""))
        if not isinstance(text, str):
            raise ValueError("Each transcription segment must have text")
        cleaned_text = clean_text(text, list(swear_set))
        if not cleaned_text.strip():
            continue

        ratings = toxicity_model.predict(cleaned_text)
        categories = (
            ("toxicity", "t"),
            ("severe_toxicity", "st"),
            ("obscene", "o"),
            ("identity_attack", "id"),
            ("insult", "i"),
            ("threat", "th"),
        )
        if any(
            float(ratings.get(category, 0.0)) > normalized_thresholds[key]
            for category, key in categories
        ):
            segments_to_mute.append(
                SegmentToMute(float(segment["start"]), float(segment["end"]))
            )

    return words_to_mute, segments_to_mute
