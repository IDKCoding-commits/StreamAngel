# Copyright (c) 2026 Dante Edmiston. All rights reserved.
import argparse
import datetime
import email.utils
import json
import mimetypes
import os
import queue
import re
import select
import signal
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import termios
import tty
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import nemo_speech_rocm as ns
from pydub import AudioSegment

from chunking import chunkyify
from cleaning import (
    SegmentToMute,
    WordToMute,
    audio_cleaner,
    load_bad_words,
    load_toxicity_model,
    read_json,
)

AUDIO_FOLDER = Path(__file__).resolve().parent / "audio"
CONFIG_FILE = Path(__file__).resolve().with_name("config.json")
PLAYBACK_BUFFER_CHUNKS = 6
APPLE_PODCAST_SEARCH_URL = "https://itunes.apple.com/search"
APPLE_PODCAST_LOOKUP_URL = "https://itunes.apple.com/lookup"
PODCAST_RESULT_LIMIT = 5
PODCAST_EPISODE_LIMIT = 100
APPLE_PODCAST_LOOKUP_LIMIT = 200
AUDIO_SUFFIXES = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}
DEFAULT_CONFIG: dict[str, object] = {
    "audio_folder": "audio",
    "asr_engine": "auto",
    "asr_model": "parakeet-tdt",
    "asr_device": "auto",
    "t": 0.5,
    "st": 0.5,
    "o": 0.5,
    "id": 0.5,
    "i": 0.5,
    "th": 0.5,
}
THRESHOLD_LABELS = {
    "t": "toxicity",
    "st": "severe toxicity",
    "o": "obscene",
    "id": "identity attack",
    "i": "insult",
    "th": "threat",
}
ASR_ENGINES = ("auto", "parakeet-cpp", "nemo-speech", "transformers")
ASR_DEVICES = ("auto", "cpu", "cuda", "rocm", "vulkan")


def _prompt_choice(
    label: str,
    current: str,
    choices: tuple[str, ...],
) -> str:
    choices_text = "/".join(choices)
    while True:
        answer = input(f"{label} ({choices_text}) [{current}]: ").strip().lower()
        if not answer:
            return current
        if answer in choices:
            return answer
        print(f"Choose one of: {choices_text}.")


def config_menu(current_config: Mapping[str, object] | None = None) -> None:
    config = {**DEFAULT_CONFIG, **(current_config or {})}
    print("\nStreamAngel configuration")
    audio_folder = input(
        f"Audio folder [{config['audio_folder']}]: "
    ).strip()
    if audio_folder:
        config["audio_folder"] = audio_folder

    config["asr_engine"] = _prompt_choice(
        "ASR engine",
        str(config["asr_engine"]),
        ASR_ENGINES,
    )
    model = input(f"ASR model name or path [{config['asr_model']}]: ").strip()
    if model:
        config["asr_model"] = model
    config["asr_device"] = _prompt_choice(
        "ASR device",
        str(config["asr_device"]),
        ASR_DEVICES,
    )

    if input("Configure toxicity thresholds? (y/N): ").strip().lower() in {
        "y",
        "yes",
    }:
        print(
            "Enter values from 0.0 (strict) to 1.0 (permissive); "
            "Enter keeps the current value."
        )
        for key, label in THRESHOLD_LABELS.items():
            while True:
                answer = input(f"{label} [{config[key]}]: ").strip()
                if not answer:
                    break
                try:
                    value = float(answer)
                except ValueError:
                    print("Enter a number from 0.0 to 1.0.")
                    continue
                if not 0 <= value <= 1:
                    print("Enter a number from 0.0 to 1.0.")
                    continue
                config[key] = value
                break

    write_config(config)
    audio_folder_path = _audio_folder_path(config)
    audio_folder_path.mkdir(parents=True, exist_ok=True)
    print(f"Configuration saved to {CONFIG_FILE}")


def write_config(config: Mapping[str, object]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=CONFIG_FILE.parent,
        prefix=".streamangel-config-",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        json.dump(dict(config), temporary_file, indent=4)
        temporary_file.write("\n")
    temporary_path.replace(CONFIG_FILE)


def _audio_folder_path(config: Mapping[str, object]) -> Path:
    folder_value = config["audio_folder"]
    if not isinstance(folder_value, str) or not folder_value.strip():
        raise ValueError("Configuration 'audio_folder' must be a non-empty path")
    folder = Path(folder_value).expanduser()
    if not folder.is_absolute():
        folder = CONFIG_FILE.parent / folder
    return folder


def _load_config() -> dict[str, object]:
    config = read_json(CONFIG_FILE)
    if config is None:
        print("No configuration found. Set up StreamAngel now.")
        config_menu()
        config = read_json(CONFIG_FILE)
        if config is None:
            raise FileNotFoundError(f"Configuration file was not created: {CONFIG_FILE}")

    merged_config = {**DEFAULT_CONFIG, **config}
    engine = merged_config["asr_engine"]
    if not isinstance(engine, str) or engine not in ASR_ENGINES:
        raise ValueError(f"Invalid ASR engine in {CONFIG_FILE}: {engine!r}")
    for key in ("asr_model", "asr_device"):
        value = merged_config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Configuration '{key}' must be a non-empty string")
    if merged_config["asr_device"] not in ASR_DEVICES:
        raise ValueError(
            f"Invalid ASR device in {CONFIG_FILE}: {merged_config['asr_device']!r}"
        )

    for key in THRESHOLD_LABELS:
        try:
            threshold = float(merged_config[key])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid toxicity threshold {key!r} in {CONFIG_FILE}") from error
        if not 0 <= threshold <= 1:
            raise ValueError(f"Toxicity threshold {key!r} must be between 0 and 1")
        merged_config[key] = threshold
    _audio_folder_path(merged_config)
    return merged_config


def _http_request(url: str, accept: str) -> urllib.request.Request:
    parsed_url = urllib.parse.urlsplit(url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"Expected an HTTP(S) URL, got {url!r}")
    return urllib.request.Request(
        url,
        headers={"Accept": accept, "User-Agent": "StreamAngel/0.2"},
    )


def search_podcasts(search_term: str) -> list[dict[str, object]]:
    if not search_term.strip():
        raise ValueError("Podcast search term cannot be empty")

    query = urllib.parse.urlencode(
        {
            "term": search_term,
            "media": "podcast",
            "entity": "podcast",
            "limit": 5,
        }
    )
    request = _http_request(
        f"{APPLE_PODCAST_SEARCH_URL}?{query}",
        "application/json",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read())

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("Apple Podcasts returned an invalid search response")

    podcasts: list[dict[str, object]] = []
    for result in payload["results"]:
        if not isinstance(result, dict):
            continue
        feed_url = result.get("feedUrl")
        if not isinstance(feed_url, str) or not feed_url:
            continue
        podcasts.append(
            {
                "id": result.get("collectionId"),
                "podcast_name": str(result.get("collectionName", "Untitled podcast")),
                "artist_name": str(result.get("artistName", "Unknown creator")),
                "feed_url": feed_url,
            }
        )
    return podcasts


def get_podcast_episodes(
    feed_url: str,
    limit: int = PODCAST_EPISODE_LIMIT,
) -> list[dict[str, object]]:
    if limit <= 0:
        raise ValueError("Episode limit must be greater than zero")
    request = _http_request(feed_url, "application/rss+xml, application/xml, text/xml")
    with urllib.request.urlopen(request, timeout=30) as response:
        feed_data = response.read()
    try:
        root = ET.fromstring(feed_data)
    except ET.ParseError as error:
        raise ValueError(f"Podcast feed is not valid XML: {feed_url}") from error

    episodes: list[dict[str, object]] = []
    for item in root.iter("item"):
        enclosure = item.find("enclosure")
        audio_url = enclosure.get("url", "") if enclosure is not None else ""
        if not audio_url:
            continue
        episodes.append(
            {
                "track_name": item.findtext("title", default="Untitled episode"),
                "audio_url": audio_url,
                "release_date": item.findtext("pubDate", default=""),
                "audio_type": enclosure.get("type", "") if enclosure is not None else "",
            }
        )
        if len(episodes) >= limit:
            break
    return episodes


def lookup_podcast_episodes(collection_id: object) -> list[dict[str, object]]:
    if not isinstance(collection_id, int) or isinstance(collection_id, bool):
        return []

    query = urllib.parse.urlencode(
        {
            "id": collection_id,
            "entity": "podcastEpisode",
            "limit": APPLE_PODCAST_LOOKUP_LIMIT,
        }
    )
    request = _http_request(
        f"{APPLE_PODCAST_LOOKUP_URL}?{query}",
        "application/json",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read())

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("Apple Podcasts returned an invalid episode lookup response")

    episodes: list[dict[str, object]] = []
    for result in payload["results"]:
        if not isinstance(result, dict):
            continue
        audio_url = result.get("episodeUrl") or result.get("previewUrl")
        if not isinstance(audio_url, str) or not audio_url:
            continue
        episodes.append(
            {
                "track_name": str(result.get("trackName", "Untitled episode")),
                "audio_url": audio_url,
                "release_date": str(result.get("releaseDate", "")),
                "audio_type": result.get("kind", ""),
            }
        )
    return episodes


def _episode_filename(episode: Mapping[str, object], index: int) -> str:
    title = str(episode.get("track_name", "episode"))
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip(" .")
    safe_title = safe_title[:100] or f"episode_{index}"

    audio_url = episode.get("audio_url")
    if not isinstance(audio_url, str):
        raise ValueError(f"Episode {index} is missing its audio URL")
    suffix = Path(urllib.parse.urlsplit(audio_url).path).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        audio_type = str(episode.get("audio_type", "")).split(";", 1)[0]
        suffix = mimetypes.guess_extension(audio_type) or ".mp3"
    return f"{index:02d}-{safe_title}{suffix}"


def download_episodes(
    episodes: list[dict[str, object]],
    destination: Path,
) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for index, episode in enumerate(episodes, start=1):
        audio_url = episode.get("audio_url")
        if not isinstance(audio_url, str) or not audio_url:
            raise ValueError(f"Episode {index} is missing its audio URL")
        request = _http_request(audio_url, "*/*")
        filename = _episode_filename(episode, index)
        target = destination / filename
        duplicate = 2
        while target.exists():
            target = destination / f"{Path(filename).stem}-{duplicate}{Path(filename).suffix}"
            duplicate += 1

        print(f"Downloading ({index}/{len(episodes)}): {target.name}", flush=True)
        with tempfile.TemporaryDirectory(
            dir=destination,
            prefix=".streamangel-download-",
        ) as temporary_directory:
            temporary_path = Path(temporary_directory) / target.name
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary_path.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            temporary_path.replace(target)
        downloaded.append(target)
        print(f"Downloaded to {target}", flush=True)
    return downloaded


def _choose_index(prompt: str, count: int) -> int:
    while True:
        answer = input(prompt).strip()
        try:
            index = int(answer) - 1
        except ValueError:
            print("Enter a number from the list.")
            continue
        if 0 <= index < count:
            return index
        print(f"Choose a number between 1 and {count}.")


def _choose_episode_indices(count: int) -> list[int]:
    while True:
        answer = input(
            "Select episode numbers separated by commas, or 'all': "
        ).strip().lower()
        if answer == "all":
            return list(range(count))
        try:
            indices = [int(value.strip()) - 1 for value in answer.split(",")]
        except ValueError:
            indices = []
        if indices and all(0 <= index < count for index in indices):
            return list(dict.fromkeys(indices))
        print(f"Enter episode numbers between 1 and {count}, or 'all'.")


def search_and_download_podcast(
    search_term: str | None,
    audio_folder: Path = AUDIO_FOLDER,
) -> list[Path]:
    if search_term is None or not search_term.strip():
        search_term = input("Search Apple Podcasts: ").strip()
    podcasts = search_podcasts(search_term)
    if not podcasts:
        raise ValueError(f"No Apple Podcasts results found for {search_term!r}")

    print("\nPodcasts:")
    for index, podcast in enumerate(podcasts, start=1):
        print(
            f"  {index}. {podcast['artist_name']} - {podcast['podcast_name']}"
        )
    podcast_index = _choose_index("Choose a podcast: ", len(podcasts))
    podcast = podcasts[podcast_index]

    feed_url = podcast["feed_url"]
    if not isinstance(feed_url, str):
        raise ValueError("Selected podcast is missing its RSS feed URL")
    episodes = get_podcast_episodes(feed_url)
    if not episodes:
        raise ValueError(f"No downloadable episodes found for {podcast['podcast_name']}")

    print("\nEpisodes:")
    for index, episode in enumerate(episodes, start=1):
        release_date = episode["release_date"]
        date_text = f" ({release_date})" if release_date else ""
        print(f"  {index}. {episode['track_name']}{date_text}")
    selected_episodes = [episodes[index] for index in _choose_episode_indices(len(episodes))]
    return download_episodes(selected_episodes, audio_folder / "podcasts")


def search_and_play_podcast(
    search_term: str | None,
    episode_title: str | None = None,
    audio_folder: Path = AUDIO_FOLDER,
) -> list[Path]:
    if search_term is None or not search_term.strip():
        search_term = input("Search Apple Podcasts: ").strip()

    podcasts = search_podcasts(search_term)
    if not podcasts:
        raise ValueError(f"No Apple Podcasts results found for {search_term!r}")

    print("\nPodcasts:")
    for index, podcast in enumerate(podcasts, start=1):
        print(f"  {index}. {podcast['artist_name']} - {podcast['podcast_name']}")
    podcast = podcasts[_choose_index("Choose a podcast: ", len(podcasts))]

    feed_url = podcast.get("feed_url")
    if not isinstance(feed_url, str):
        raise ValueError("Selected podcast is missing its RSS feed URL")
    episodes = get_podcast_episodes(feed_url)
    if not episodes:
        raise ValueError(f"No downloadable episodes found for {podcast['podcast_name']}")

    def episode_date(episode: Mapping[str, object]) -> datetime.datetime:
        fallback = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
        release_date = episode.get("release_date")
        if not isinstance(release_date, str) or not release_date:
            return fallback
        try:
            parsed_date = email.utils.parsedate_to_datetime(release_date)
        except (TypeError, ValueError):
            return fallback
        if parsed_date is None:
            return fallback
        if parsed_date.tzinfo is None:
            return parsed_date.replace(tzinfo=datetime.timezone.utc)
        return parsed_date

    if episode_title is not None and episode_title.strip():
        requested_title = episode_title.strip().casefold()
        requested_words = re.findall(r"[a-z0-9]+", requested_title)

        def title_matches(episode: Mapping[str, object]) -> bool:
            title = str(episode.get("track_name", "")).casefold()
            title_words = set(re.findall(r"[a-z0-9]+", title))
            return requested_title in title or all(
                word in title_words for word in requested_words
            )

        exact_matches = [
            episode
            for episode in episodes
            if str(episode.get("track_name", "")).casefold() == requested_title
        ]
        matching_episodes = exact_matches or [
            episode for episode in episodes if title_matches(episode)
        ]
        if not matching_episodes:
            matching_episodes = [
                episode for episode in lookup_podcast_episodes(podcast.get("id"))
                if title_matches(episode)
            ]
        if not matching_episodes:
            available_titles = ", ".join(
                str(episode.get("track_name", "Untitled episode"))
                for episode in episodes[:5]
            )
            raise ValueError(
                f"No episode matched {episode_title!r}. "
                f"Recent episodes include: {available_titles}"
            )
        if len(matching_episodes) == 1:
            latest_episode = matching_episodes[0]
        else:
            print("\nMatching episodes:")
            for index, episode in enumerate(matching_episodes, start=1):
                print(f"  {index}. {episode['track_name']}")
            latest_episode = matching_episodes[
                _choose_index("Choose an episode: ", len(matching_episodes))
            ]
    else:
        latest_episode = max(episodes, key=episode_date)
    downloaded = download_episodes([latest_episode], audio_folder / "podcasts")
    print(
        "\nThe episode will be transcribed and cleaned before playback. "
        "Playback controls: Space or P = pause/resume, Q = stop.",
        flush=True,
    )
    return downloaded


def podcast_player_gui() -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox, ttk
    except ImportError as error:
        raise RuntimeError("Tkinter is required for the podcast player") from error

    root = tk.Tk()
    root.title("StreamAngel Podcast Player")
    root.geometry("900x600")

    podcasts: list[dict[str, object]] = []
    episodes: list[dict[str, object]] = []
    selected_episode: dict[str, object] | None = None
    process: subprocess.Popen[bytes] | None = None
    paused = False

    search_frame = ttk.Frame(root, padding=10)
    search_frame.pack(fill="x")
    search_term = tk.StringVar()
    ttk.Entry(search_frame, textvariable=search_term).pack(
        side="left", fill="x", expand=True
    )
    podcast_list = tk.Listbox(root, height=8, exportselection=False)
    podcast_list.pack(fill="x", padx=10)
    episode_list = tk.Listbox(root, exportselection=False)
    episode_list.pack(fill="both", expand=True, padx=10, pady=(10, 0))
    status = tk.StringVar(value="Search Apple Podcasts to begin.")
    ttk.Label(root, textvariable=status).pack(fill="x", padx=10, pady=6)
    controls = ttk.Frame(root, padding=(10, 0, 10, 10))
    controls.pack(fill="x")
    play_button = ttk.Button(controls, text="Play", state="disabled")
    play_button.pack(side="left")
    pause_button = ttk.Button(controls, text="Pause", state="disabled")
    pause_button.pack(side="left", padx=6)

    def show_error(error: Exception) -> None:
        status.set(str(error))
        messagebox.showerror("StreamAngel", str(error), parent=root)

    def run_in_background(
        work: Callable[[], list[dict[str, object]]],
        on_success: Callable[[list[dict[str, object]]], None],
    ) -> None:
        def worker() -> None:
            try:
                result = work()
            except Exception as error:
                root.after(0, lambda error=error: show_error(error))
                return
            root.after(0, lambda result=result: on_success(result))

        threading.Thread(target=worker, daemon=True).start()

    def search() -> None:
        term = search_term.get().strip()
        if not term:
            show_error(ValueError("Enter a podcast search term."))
            return
        status.set("Searching Apple Podcasts...")
        run_in_background(
            lambda: search_podcasts(term),
            display_podcasts,
        )

    def display_podcasts(results: object) -> None:
        nonlocal podcasts
        podcasts = results
        podcast_list.delete(0, tk.END)
        episode_list.delete(0, tk.END)
        play_button.configure(state="disabled")
        pause_button.configure(state="disabled")
        for podcast in podcasts:
            podcast_list.insert(
                tk.END,
                f"{podcast['artist_name']} - {podcast['podcast_name']}",
            )
        status.set(f"Found {len(podcasts)} podcast(s). Select one.")

    def load_episodes(_event: object = None) -> None:
        selection = podcast_list.curselection()
        if not selection:
            return
        feed_url = podcasts[selection[0]].get("feed_url")
        if not isinstance(feed_url, str):
            show_error(ValueError("Selected podcast is missing its RSS feed URL."))
            return
        status.set("Loading episodes...")
        run_in_background(
            lambda: get_podcast_episodes(feed_url),
            display_episodes,
        )

    def display_episodes(results: object) -> None:
        nonlocal episodes
        episodes = results
        episode_list.delete(0, tk.END)
        for episode in episodes:
            release_date = episode.get("release_date", "")
            suffix = f" ({release_date})" if release_date else ""
            episode_list.insert(tk.END, f"{episode['track_name']}{suffix}")
        status.set(f"Found {len(episodes)} episode(s). Select one to play.")

    def choose_episode(_event: object = None) -> None:
        nonlocal selected_episode
        selection = episode_list.curselection()
        selected_episode = episodes[selection[0]] if selection else None
        play_button.configure(state="normal" if selected_episode else "disabled")

    def stop_process() -> None:
        nonlocal process, paused
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        process = None
        paused = False
        pause_button.configure(text="Pause", state="disabled")

    def play() -> None:
        nonlocal process, paused
        if selected_episode is None:
            return
        audio_url = selected_episode.get("audio_url")
        if not isinstance(audio_url, str) or not audio_url:
            show_error(ValueError("Selected episode is missing its audio URL."))
            return
        stop_process()
        ffplay = shutil.which("ffplay")
        if ffplay is None:
            show_error(FileNotFoundError("ffplay was not found on PATH."))
            return
        process = subprocess.Popen(
            [ffplay, "-nodisp", "-autoexit", "-loglevel", "error", audio_url]
        )
        pause_button.configure(state="normal", text="Pause")
        status.set(f"Playing: {selected_episode['track_name']}")

    def pause() -> None:
        nonlocal paused
        if process is None or process.poll() is not None:
            pause_button.configure(state="disabled")
            return
        if paused:
            os.kill(process.pid, signal.SIGCONT)
            paused = False
            pause_button.configure(text="Pause")
            status.set(f"Playing: {selected_episode['track_name']}")
        else:
            os.kill(process.pid, signal.SIGSTOP)
            paused = True
            pause_button.configure(text="Resume")
            status.set("Playback paused.")

    def close() -> None:
        stop_process()
        root.destroy()

    ttk.Button(search_frame, text="Search", command=search).pack(side="left", padx=(6, 0))
    podcast_list.bind("<<ListboxSelect>>", load_episodes)
    episode_list.bind("<<ListboxSelect>>", choose_episode)
    play_button.configure(command=play)
    pause_button.configure(command=pause)
    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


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

    controls_stopped = threading.Event()
    controls_thread: threading.Thread | None = None
    terminal_state: list[object] | None = None

    def listen_for_controls() -> None:
        nonlocal terminal_state
        if not sys.stdin.isatty():
            return
        try:
            terminal_state = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            paused = False
            while not controls_stopped.is_set():
                if not select.select([sys.stdin], [], [], 0.2)[0]:
                    continue
                command = sys.stdin.read(1).lower()
                if command in {" ", "p"}:
                    if paused:
                        os.kill(process.pid, signal.SIGCONT)
                    else:
                        os.kill(process.pid, signal.SIGSTOP)
                    paused = not paused
                elif command == "q":
                    controls_stopped.set()
                    if process.poll() is None:
                        process.terminate()
        except (OSError, termios.error) as error:
            playback_errors.append(
                RuntimeError("Playback controls failed")
            )

    controls_thread = threading.Thread(target=listen_for_controls, daemon=True)
    controls_thread.start()
    try:
        while True:
            if controls_stopped.is_set():
                break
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
        if not controls_stopped.is_set():
            process.kill()
            process.wait()
            playback_errors.append(error)
    finally:
        controls_stopped.set()
        if controls_thread is not None:
            controls_thread.join(timeout=1)
        if terminal_state is not None:
            termios.tcsetattr(
                sys.stdin.fileno(),
                termios.TCSADRAIN,
                terminal_state,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean local audio or play the latest Apple Podcasts episode."
    )
    parser.add_argument(
        "--podcast",
        nargs="?",
        const="",
        metavar="QUERY",
        help="show five podcast matches, choose one, and play its latest episode",
    )
    parser.add_argument(
        "episode",
        nargs="?",
        metavar="EPISODE",
        help="optional episode title or case-insensitive title fragment",
    )
    parser.add_argument(
        "--configure",
        action="store_true",
        help="create or update StreamAngel configuration and exit",
    )
    args = parser.parse_args()

    if args.configure:
        config_menu(read_json(CONFIG_FILE))
        return
    config = _load_config()
    audio_files: list[Path] | None = None
    if args.podcast is not None:
        audio_files = search_and_play_podcast(
            args.podcast,
            args.episode,
            _audio_folder_path(config),
        )

    while audio_files is None:
        print(
            "\nWelcome to StreamAngel CLI!\n"
            "Press 1 to configure\n"
            "Press 2 to start\n"
            "Press 3 to search and play a podcast\n"
            "Press 4 to exit"
        )
        choice = input("\nInput: ").strip()
        if choice == "1":
            config_menu(config)
            config = _load_config()
        elif choice == "2":
            break
        elif choice == "3":
            audio_files = search_and_play_podcast(
                None,
                audio_folder=_audio_folder_path(config),
            )
        elif choice == "4":
            return
        else:
            print("Please enter 1, 2, 3, or 4.")

    audio_folder = _audio_folder_path(config)

    if audio_files is None:
        if not audio_folder.is_dir():
            raise NotADirectoryError(f"Audio folder does not exist: {audio_folder}")
        audio_files = sorted(
            path
            for path in audio_folder.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
        )
    if not audio_files:
        print(f"No audio files found in {audio_folder}")
        return

    bad_words = load_bad_words()
    toxicity_model = load_toxicity_model()
    transcriber = partial(
        ns.transcribe,
        model=str(config["asr_model"]),
        engine=str(config["asr_engine"]),
        device=str(config["asr_device"]),
    )

    for audio_file in audio_files:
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
            chunkyify(
                audio_file,
                target_length_sec=6.0,
                transcriber=transcriber,
                on_chunk=print_chunk,
            )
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
