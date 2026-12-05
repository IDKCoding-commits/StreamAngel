# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Toxicity cleaning for StreamAngel (bad-words list + Detoxify scoring).

Split out of functions.py (audio/toxicity concern); logic unchanged. Detoxify
is used exactly as before: Detoxify("original"), same six threshold keys.
"""
import json
import pickle
import re
from pathlib import Path
from typing import Mapping, NamedTuple, Protocol

import nemo_speech_rocm as ns
from detoxify import Detoxify


class WordToMute(NamedTuple):
    word: str
    start: float
    end: float


class SegmentToMute(NamedTuple):
    start: float
    end: float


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
