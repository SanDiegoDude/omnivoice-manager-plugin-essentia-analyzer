# Essentia Enhanced Tags — OmniVoice plug-in

An optional, higher-quality **music tagger** for OmniVoice, powered by
[Essentia](https://essentia.upf.edu/) (Music Technology Group, UPF). It produces
best-in-class **genre / mood / instrument** tags via Essentia's Discogs-EffNet
embeddings + MTG-Jamendo classifier heads, and OmniVoice **merges them over the
built-in analyzer's tags** whenever this add-on is installed.

This is a headless **service** add-on — no modal, no button. It exists only to be
brokered by the host through the `enhance_audio_tags` capability (on sound-library
ingest, or when you click *Analyze*).

## Why it's an add-on, not a built-in

OmniVoice ships a **universal** built-in `audio-analyzer` (librosa + pyloudnorm +
PANNs) that runs everywhere — Windows, Linux x86_64 / aarch64, macOS. Essentia is
better at *music* genre/mood, but it publishes native wheels for **Linux x86_64
and macOS only** (no Windows, no Linux aarch64). So it lives here as an optional
quality boost on the platforms it supports, layered on top of the universal base.

| | Built-in `audio-analyzer` | This add-on (`essentia-analyzer`) |
| --- | --- | --- |
| Provides | `analyze_audio` (BPM/key/loudness/duration + tags) | `enhance_audio_tags` (genre/mood/instruments/vocal) |
| Platforms | everywhere | Linux x86_64 · macOS arm64/x86_64 |
| Role | always-on baseline | optional, merged over the base when installed |

## How it works

When installed and supported on the host, the core runs the base analyzer first,
then brokers `enhance_audio_tags` and **overlays** its richer tag fields onto the
sample's metadata record (DSP — BPM/key/loudness — is left to the base analyzer;
the enhancer's per-tag scores are preserved under `extra.enhanced`). The two run
as separate brokered calls with a core-side merge — OmniVoice's depth-1 rule
forbids sidecar-to-sidecar calls — so analysis still "travels with the sample".

Models (Discogs-EffNet + three MTG-Jamendo heads) download on bootstrap. TensorFlow
is quarantined in this plug-in's own isolated venv and pinned to CPU.

## Install

From the OmniVoice UI (Sound Library → install a plug-in) or headless:

```
POST /api/plugins/install  { "git_url": "https://github.com/SanDiegoDude/omnivoice-manager-plugin-essentia-analyzer", "bootstrap": true }
```

The host clones this repo into `plugins/essentia-analyzer/` and runs the right
bootstrap for the OS. To build the env by hand:

```bash
# Linux x86_64 / macOS
./bootstrap.sh
```

Requires [`uv`](https://astral.sh/uv). The bootstrap prefers `essentia-tensorflow`
(DSP + ML taggers) and falls back to DSP-only `essentia` where TF wheels are
unavailable; learned-tag models download only when TensorFlow is present.

> Not supported on Windows or Linux aarch64 (Essentia ships no wheels there). On
> those hosts the bootstrap exits cleanly and the universal built-in analyzer
> continues to provide tags.

## Config (env)

| Var | Default | Notes |
| --- | --- | --- |
| `ESSENTIA_TOPK` | `5` | tags to keep per head |
| `ESSENTIA_TAG_FLOOR` | `0.05` | min activation to report a tag |
| `ESSENTIA_MODELS_DIR` | `<plugin>/models` | override model dir |
| `ESSENTIA_BUILD_FROM_SOURCE` | `0` | `1` = compile Essentia from source (experimental; needs a C++ toolchain + audio dev libs) |

## Files

| File | Purpose |
| --- | --- |
| `plugin.json` | manifest (`kind: "service"`, `provides: ["enhance_audio_tags"]`, platform allow-list) |
| `sidecar.py` | Discogs-EffNet embeddings + MTG-Jamendo heads → tag fields |
| `bootstrap.sh` | Linux/macOS: isolated venv + model download |
| `bootstrap.ps1` / `bootstrap.bat` | Windows launchers (no-op: unsupported here) |

## Licenses

Plug-in glue code: **MIT** (see `LICENSE`). Essentia itself is **AGPL-3.0** and is
installed into an isolated venv on your machine (not redistributed here); the MTG
models carry their own licenses. Review them for your use case.
