# StreamAngel

StreamAngel is PodAngel's experimental sister project for real-time podcast discovery and streaming.

- **PodAngelEX:** [IDKCoding-commits/PodAngelEX](https://github.com/IDKCoding-commits/PodAngelEX)

---

## Speech recognition (plug and play, any GPU backend)

StreamAngel transcribes with NVIDIA's **Parakeet TDT 0.6B v3** and presents the
interface NVIDIA documents for it — the same commands and the same output as
[`nemo-speech`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) — but it runs
on whatever acceleration your machine actually has: **ROCm/HIP, CUDA, Vulkan,
Metal, or plain CPU**. No API keys, nothing leaves your machine.

```bash
# Nothing to install for the ASR layer itself: it is Python-stdlib only.
# 1) get an engine (any one of these):
#    parakeet.cpp     https://github.com/mudler/parakeet.cpp   -> parakeet-cli   (ROCm/HIP, CUDA, Vulkan, Metal, CPU)
#    NeMo-Speech.cpp  https://github.com/NVIDIA/NeMo-Speech.cpp -> nemo-speech    (CPU, CUDA, Metal, Vulkan)
# 2) run it:
python3 nemo_speech_rocm.py doctor           # what was detected + your GPU
python3 nemo_speech_rocm.py transcribe audio.wav            # text
python3 nemo_speech_rocm.py transcribe audio.wav -f json    # text + word/segment timestamps
python3 nemo_speech_rocm.py transcribe audio.wav -f srt     # subtitles (also vtt)
python3 nemo_speech_rocm.py transcribe clips/ --output-dir out -r
```

The model (≈940 MB / ≈714 MB depending on engine) downloads once, automatically,
on first use.

```python
import nemo_speech_rocm as ns
out = ns.transcribe(["audio.wav"], timestamps=True)   # engine="auto"
print(out[0].text)
print(out[0].timestamp["word"])                       # [{'word','start','end','confidence'}]
```

See **[docs/ASR.md](docs/ASR.md)** for the full reference: engines, per-engine
GGUF details, the exact JSON contract, GPU-access troubleshooting
(`/dev/kfd`, the `render` group), and accuracy/throughput benchmarks.

### Configuration

On first run, StreamAngel creates `config.json` through an interactive setup.
The CLI then shows a menu: press `1` to configure, `2` to start, `3` to search
and play a podcast, or `4` to exit.
You can also open setup directly:

```bash
python3 main.py --configure
```

The configuration selects the audio folder, ASR engine (`auto`,
`parakeet-cpp`, `nemo-speech`, or `transformers`), model name or path, and
device preference. It also stores the six toxicity thresholds, each from
`0.0` (strict) to `1.0` (permissive). The default audio folder is `audio/`;
podcast downloads are stored in its `podcasts/` subfolder.

### Podcast episodes

Run `main.py` without options to process audio files already in the configured
audio folder. To search the Apple Podcasts catalog, choose one of the five
matching podcasts, and play its latest RSS episode:

```bash
python3 main.py --podcast "search terms"
```

Omit the search terms after `--podcast` to enter them interactively. The same
flow is available as option `3` in the startup menu. The selected episode is
downloaded, transcribed, cleaned, and then played; `ffplay` must be installed
and available on `PATH`. Playback starts automatically; press `Space` or `P`
to pause/resume, `Q` to stop, or `Ctrl+C` to stop.

To request a particular episode, provide its exact title or a title fragment:

```bash
python3 main.py --podcast "XYZ" "Example Episode"
```

Episode matching is case-insensitive. If a fragment matches multiple episodes,
the CLI asks you to choose among those matches. If an older episode is not
present in the RSS feed, StreamAngel also checks Apple's episode catalog.

### Files

| Path | Role |
|---|---|
| `nemo_speech_rocm.py` | ASR CLI + Python API (engine-agnostic) |
| `parakeet_transformers.py` | optional engine: original checkpoint via PyTorch |
| `bin/nemo-speech` | launcher, so the documented `nemo-speech …` command works verbatim |
| `benchmarks/bench_engines.py` | engine head-to-head (wall time, throughput, agreement) |
| `cleaning.py`, `chunking.py` | Detoxify/bad-words toxicity filtering + VAD chunked transcription |
| `main.py`, `gui.py` | CLI (podcast search/playback) + CustomTkinter GUI |
| `config.json` | default audio folder, ASR, and toxicity threshold settings |

### Licensing

StreamAngel is **proprietary** — Copyright (c) 2026 Dante Edmiston, All Rights
Reserved (see [LICENSE](LICENSE)). License choice recorded 2026-12-05: the
codebase declared no prior license (no MIT), so per project-owner direction it
stays proprietary; CC0 was explicitly rejected.
