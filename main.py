from pathlib import Path
import queue
import re
import shutil
import string
import subprocess
import threading
from collections.abc import Mapping

from pydub import AudioSegment

from functions import (
    SegmentToMute,
    WordToMute,
    audio_cleaner,
    chunkyify,
    load_bad_words,
    load_toxicity_model,
    read_json,
)

AUDIO_FOLDER = Path(__file__).resolve().parent / "audio"
CONFIG_FILE = Path(__file__).resolve().with_name("config.json")
PLAYBACK_BUFFER_CHUNKS = 6


def format_muted_transcript(
    chunk: dict[str, object],
    words_to_mute: list[WordToMute],
    sentences_to_mute: list[SegmentToMute],
) -> str:
    transcript = str(chunk["transcript"])
    raw_words = chunk.get("words", [])
    if not isinstance(raw_words, list) or not all(
        isinstance(word, Mapping) for word in raw_words
    ):
        raise ValueError("Chunk words must be a list of word objects")

    timed_word_spans: list[tuple[float, float, int, int, str]] = []
    text_cursor = 0
    for word in raw_words:
        raw_word = word.get("word", word.get("text", ""))
        if not isinstance(raw_word, str):
            raise ValueError("Each timed word must have text")
        word_text = raw_word.strip(string.punctuation + "“”‘’")
        match = re.search(
            rf"(?<!\w){re.escape(word_text)}(?!\w)",
            transcript[text_cursor:],
            flags=re.IGNORECASE,
        )
        if match is None:
            continue

        char_start = text_cursor + match.start()
        char_end = text_cursor + match.end()
        timed_word_spans.append(
            (
                float(word["start"]),
                float(word["end"]),
                char_start,
                char_end,
                raw_word,
            )
        )
        text_cursor = char_end

    sentence_spans: list[tuple[int, int, str]] = []
    for sentence in sentences_to_mute:
        affected_words = [
            word_span
            for word_span in timed_word_spans
            if word_span[0] < sentence.end and word_span[1] > sentence.start
        ]
        if affected_words:
            sentence_start = affected_words[0][2]
            while sentence_start > 0 and transcript[sentence_start - 1] in "\"'“‘([{":
                sentence_start -= 1
            sentence_end = affected_words[-1][3]
            while sentence_end < len(transcript) and transcript[sentence_end] in string.punctuation + "”’…":
                sentence_end += 1
            sentence_spans.append(
                (
                    sentence_start,
                    sentence_end,
                    "{MUTED SENTENCE}",
                )
            )

    muted_word_set = {
        (muted_word.start, muted_word.end, muted_word.word)
        for muted_word in words_to_mute
    }
    replacement_spans = list(sentence_spans)
    for start, end, char_start, char_end, word_text in timed_word_spans:
        if (start, end, word_text) in muted_word_set and not any(
            sentence_start <= char_start and char_end <= sentence_end
            for sentence_start, sentence_end, _ in sentence_spans
        ):
            replacement_spans.append((char_start, char_end, "[MUTED WORD]"))

    replacement_spans.sort(key=lambda span: (span[0], span[1]))
    output: list[str] = []
    cursor = 0
    for start, end, marker in replacement_spans:
        if start < cursor:
            continue
        output.extend((transcript[cursor:start], marker))
        cursor = end
    output.append(transcript[cursor:])
    return "".join(output)


def remove_muted_intervals(
    audio: AudioSegment,
    chunk_start_ms: int,
    words_to_mute: list[WordToMute],
    sentences_to_mute: list[SegmentToMute],
) -> AudioSegment:
    chunk_start_sec = chunk_start_ms / 1000
    intervals = sorted(
        (
            max(0, int((mute.start - chunk_start_sec) * 1000)),
            min(len(audio), int((mute.end - chunk_start_sec) * 1000)),
        )
        for mute in [*words_to_mute, *sentences_to_mute]
    )

    cleaned_audio = audio[:0]
    cursor_ms = 0
    for start_ms, end_ms in intervals:
        start_ms = max(cursor_ms, start_ms)
        if end_ms <= start_ms:
            continue
        cleaned_audio += audio[cursor_ms:start_ms]
        cursor_ms = end_ms
    cleaned_audio += audio[cursor_ms:]
    return cleaned_audio


def playback_worker(
    audio_queue: queue.Queue[AudioSegment | None],
    playback_ready: threading.Event,
    playback_errors: list[Exception],
) -> None:
    ffplay = shutil.which("ffplay")
    if ffplay is None:
        playback_errors.append(FileNotFoundError("ffplay was not found on PATH"))
        playback_ready.set()
        return

    playback_ready.wait()
    process = subprocess.Popen(
        [
            ffplay,
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            "44100",
            "-ch_layout",
            "stereo",
            "-i",
            "pipe:0",
        ],
        stdin=subprocess.PIPE,
    )
    if process.stdin is None:
        process.kill()
        playback_errors.append(RuntimeError("Could not open ffplay's audio input"))
        return

    try:
        while True:
            audio = audio_queue.get()
            if audio is None:
                break

            normalized_audio = (
                audio.set_frame_rate(44100)
                .set_channels(2)
                .set_sample_width(2)
            )
            process.stdin.write(normalized_audio.raw_data)
            process.stdin.flush()

        process.stdin.close()
        return_code = process.wait()
        if return_code:
            raise RuntimeError(f"ffplay exited with status {return_code}")
    except Exception as error:
        process.kill()
        process.wait()
        playback_errors.append(error)


def main() -> None:
    config = read_json(CONFIG_FILE)
    if config is None:
        raise FileNotFoundError(f"Configuration file not found: {CONFIG_FILE}")

    required_thresholds = {"t", "st", "o", "id", "i", "th"}
    missing_thresholds = required_thresholds - config.keys()
    if missing_thresholds:
        missing = ", ".join(sorted(missing_thresholds))
        raise ValueError(f"Missing toxicity thresholds in {CONFIG_FILE}: {missing}")

    bad_words = load_bad_words()
    toxicity_model = load_toxicity_model()

    for audio_file in AUDIO_FOLDER.iterdir():
        print(f"\n{audio_file.name}", flush=True)
        word_count = 0
        sentence_count = 0
        audio_queue: queue.Queue[AudioSegment | None] = queue.Queue()
        playback_ready = threading.Event()
        playback_errors: list[Exception] = []
        playback_thread = threading.Thread(
            target=playback_worker,
            args=(audio_queue, playback_ready, playback_errors),
            daemon=True,
        )
        playback_thread.start()

        def print_chunk(index: int, chunk: dict[str, object]) -> None:
            nonlocal word_count, sentence_count
            if playback_errors:
                raise RuntimeError("Audio playback failed") from playback_errors[0]

            start_sec = float(chunk["start_ms"]) / 1000
            end_sec = float(chunk["end_ms"]) / 1000
            words_to_mute, sentences_to_mute = audio_cleaner(
                chunk,
                bad_words,
                config,
                toxicity_model,
            )
            word_count += len(words_to_mute)
            sentence_count += len(sentences_to_mute)
            displayed_transcript = format_muted_transcript(
                chunk,
                words_to_mute,
                sentences_to_mute,
            )

            print(
                f"Chunk {index} [{start_sec:.2f}s - {end_sec:.2f}s]: "
                f"{displayed_transcript}",
                flush=True,
            )
            chunk_audio = chunk.get("audio_segment")
            if not isinstance(chunk_audio, AudioSegment):
                raise ValueError("Transcribed chunk is missing its audio segment")
            cleaned_audio = remove_muted_intervals(
                chunk_audio,
                int(chunk["start_ms"]),
                words_to_mute,
                sentences_to_mute,
            )
            audio_queue.put(cleaned_audio)
            if audio_queue.qsize() >= PLAYBACK_BUFFER_CHUNKS:
                if not playback_ready.is_set():
                    print(
                        f"DEBUG: {PLAYBACK_BUFFER_CHUNKS} cleaned chunks queued; "
                        "starting playback.",
                        flush=True,
                    )
                playback_ready.set()
            print(
                f"DEBUG: would cut {len(words_to_mute)} word(s) and "
                f"{len(sentences_to_mute)} sentence(s) in this chunk "
                f"(file total: {word_count} word(s), {sentence_count} sentence(s)).",
                flush=True,
            )

        try:
            chunkyify(audio_file, target_length_sec=6.0, on_chunk=print_chunk)
        finally:
            if not playback_ready.is_set() and not playback_errors:
                queued_chunks = audio_queue.qsize()
                if queued_chunks:
                    print(
                        "DEBUG: transcription finished with "
                        f"{queued_chunks} cleaned chunk(s); playing remaining queue.",
                        flush=True,
                    )
            playback_ready.set()
            audio_queue.put(None)
            playback_thread.join()

        if playback_errors:
            raise RuntimeError("Audio playback failed") from playback_errors[0]


if __name__ == "__main__":
    main()
