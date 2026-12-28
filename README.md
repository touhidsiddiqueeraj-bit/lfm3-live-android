# Aya — Offline Voice AI Assistant for Android

[![Build & Release Android APK](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/actions/workflows/build-apk.yml/badge.svg)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/actions/workflows/build-apk.yml)
[![Latest Release](https://img.shields.io/github/v/release/touhidsiddiqueeraj-bit/lfm3-live-android)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases/latest)
[![Platform](https://img.shields.io/badge/Android-12%2B%20(arm64--v8a)-38BDF8)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases)

**Aya** is a lightweight, fully offline **voice-to-voice AI assistant** for Android powered by **Liquid AI's LFM3** model family (`LFM3-Audio-2B`, `LFM3-Omni-2B`, and `LFM3-1.7B`).

Think **Gemini Live** — you talk naturally, Aya takes a natural **0.5-second thinking pause** (smooth jitter buffer so her voice flows without holes or screeches!), and talks back with live captions — **100% locally on your phone with zero internet, zero cloud APIs, and zero subscriptions.**

Tuned specifically for the **Redmi Turbo 4 Pro** (**Snapdragon 8s Gen 4 / SM8735**, 12/16 GB LPDDR5X, Android 15 / HyperOS 2.0), and works on other modern `arm64-v8a` Android 12+ phones with ARMv8.6+ SIMD (`dotprod`, `i8mm`, `fp16`, `bf16`).

---

## Download (No Coding Needed)

1. Go to the **[Releases page](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases/latest)**.
2. Download **`Aya-RedmiTurbo4Pro-arm64.apk`** (~7.9 MB — AI model weights download automatically inside the app).
3. Tap the APK on your phone to install *(updating from earlier `LFM3 Live` versions keeps your already-downloaded model intact!)*.

---

## Quick Start (One Tap — No Manual Setup!)

1. **Open Aya** → you'll see a single card: **"Download Aya?"** (`Aya Voice (Fast) • 1.23 GB • Offline voice AI`).
2. **Tap `Download`** → it downloads automatically from Hugging Face into app-private storage (no file manager, no All-Files permission, resumable if Wi-Fi drops!), loads itself into RAM, and asks for mic access once.
3. **Tap the glowing orb and start talking.** That's it!

> **Smooth 0.5 s voice buffer (default):** Aya intentionally queues **500 ms** of audio before speaking (adjustable `250ms` / `500ms` / `750ms` / `1.0s` in Settings) — giving a natural human pause, eliminating holes between interleaved text/audio chunks, and pairing with a soft-limiter + 8 ms micro-fades to prevent clicks and screeches.
>
> **Full 32K context with Q4 KV cache:** Pick the **`32K Q4`** preset (or **`Q4_0`** KV + **`32K`**) and tap **`Apply & Load`** — Aya resizes the context window **in place** without reloading model weights from disk, auto-clamping `n_ubatch` to `128` for compact memory usage.
>
> **Mode switcher:** **Live** (voice+captions, thinking OFF) · **Text** (fast typed chat, thinking OFF) · **Think** (typed `<think>` reasoning trace on `LFM3-Audio-2B` / `LFM3-1.7B`; automatically disabled on non-reasoning `LFM3-Omni-2B`).

### Optional: Other Models (One-Tap in Settings or Manual Download)
Inside **Settings → One-Tap Download**, you can also switch to any of these verified Hugging Face bundles (or place `.gguf` files manually in `/sdcard/Download/` or `/sdcard/Models/`):

| Best For | Hugging Face Repo | Backbone File | Matching `mmproj` File | Total Size |
|---|---|---|---|---|
| **Fastest Voice Chat** *(Default)* | [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | `LFM3-Audio-2B-Q4_0.gguf` | `mmproj-LFM3-Audio-2B-Q4_0.gguf` | ~1.23 GB |
| **Balanced / Crispest Voice** | [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | `LFM3-Audio-2B-Q4_K_M.gguf` | `mmproj-LFM3-Audio-2B-Q8_0.gguf` | ~1.40 GB |
| **Voice + Vision (Non-Thinking)** | [`LiquidAI/LFM3-Omni-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF) | `LFM3-Omni-2B-Q4_0.gguf` | `mmproj-LFM3-Omni-2B-Q4_0.gguf` | ~1.32 GB |
| **Text-Only + Deep Reasoning** | [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | `LFM3-1.7B-QAD-Q4_0.gguf` | *(none needed)* | ~1.05 GB |

> **Why `Q4_0`?** It matches ARM KleidiAI's fastest integer dot-product/i8mm repacked kernels on Snapdragon CPUs and uses ~1.23 GB of storage + RAM. Pick `Q4_K_M` + `mmproj-Q8_0` if you want slightly higher voice fidelity (12/16 GB on Redmi Turbo 4 Pro handles it effortlessly).

---

## Why This Harness Is So Fast & Light

| Feature | Detail |
|---|---|
| **Tiny UI RAM Footprint** | `classes.dex` is just **73.5 KB**. **Zero Jetpack Compose, zero AndroidX, zero third-party UI libraries.** Uses pure Android Views + GPU `RenderEffect` blur + zero-allocation 120 Hz canvas shaders. |
| **Zero-Overhead Native Engine** | `liblfm3_voice.so` (**6.6 MB** stripped) links `llama.cpp`, `mtmd`, and `LiquidCodec` directly in-process via JNI. **No local HTTP server, no WebSocket, no JSON, no base64.** |
| **ARMv9 / KleidiAI Acceleration** | Compiled with `-O3 -march=armv8.6-a+dotprod+i8mm+fp16+bf16` and **ARM KleidiAI v1.32.0** micro-kernels + runtime weight repacking (`use_extra_bufts`). |
| **16 KB Page Alignment** | Built with `-Wl,-z,max-page-size=16384` and verified with `zipalign -P 16` for full Android 15 / HyperOS 2.0 compatibility. |
| **Streaming Prefill While You Talk** | Captures native **16 kHz mono PCM** (with hardware AEC + Noise Suppression) and feeds 320 ms causal chunks directly into `mtmd_audio_stream` while you are still speaking, cutting Time-To-First-Audio (TTFA). |
| **1:1 LiquidCodec Playback** | Plays **24 kHz mono F32 PCM** directly through low-latency `AudioTrack` (`PERFORMANCE_MODE_LOW_LATENCY`) — zero resampling or format conversion. |
| **Reliable Interleaved Speech** | Always uses `MIXED` (`<|mixed_start|>`) interleaved text+audio for voice replies, avoiding the garbled audio-only bug (`llama.cpp` #31436) while giving free live captions. |
| **Quantized KV Cache (`Q4_0` / `Q8_0` / `F16`)** | Full **Flash Attention** + selectable `Q4_0` (Q4M min-RAM), `Q8_0`, or `F16` KV cache across `2K`–`32K` context with multi-turn KV reuse (zero re-prefill between turns!). |
| **Smart Energy + ZCR VAD** | Built-in lightweight Voice Activity Detection with ~200 ms pre-roll ring buffer (so first syllables don't get clipped) and zero extra ML RAM overhead. |
| **Battery-Friendly Threadpools** | Separate pinned decode and prefill GGML threadpools that automatically **pause between turns**. |

---

## Architecture

```mermaid
flowchart LR
    Mic["16 kHz Mic (AEC + NS)"] --> VAD["Adaptive Energy/ZCR VAD + 200 ms Pre-roll"]
    VAD --> Stream["mtmd_audio_stream (320 ms causal chunks)"]
    Stream --> Engine["liblfm3_voice.so (llama.cpp + KleidiAI + Flash Attn)"]
    Engine -->|"Interleaved Text"| UI["Glassmorphic Caption Card (73 KB DEX)"]
    Engine -->|"24 kHz F32 LiquidCodec"| Ring["Static Ring Buffer -> Low-Latency AudioTrack"]
    UI -.->|"Barge-in / Mode / KV / Threads"| Engine
```

---

## Redmi Turbo 4 Pro Tuning Presets

The **Redmi Turbo 4 Pro** runs the **Snapdragon 8s Gen 4 (SM8735)** with an all-big-core layout:
`1× Cortex-X4 @ 3.21 GHz` + `3× A720 @ 3.01 GHz` + `2× A720 @ 2.80 GHz` + `2× A720 @ 2.01 GHz`.

At launch, `LFM3 Live` reads `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` to dynamically sort and pin threads to the fastest available cores (no hardcoded core IDs):

| Preset | Decode Threads | Prefill Threads | KV Cache | Context | Batch / uBatch | Poll | Best For |
|---|---:|---:|---|---:|---:|---:|---|
| **Turbo Voice** *(default)* | 4 (X4 + 3× A720@3G) | 6 | `Q8_0` | `8K` | 512 / 256 | 50 | Everyday live voice, best latency & clarity |
| **Max Speed** | 6 | 8 | `Q4_0` | `4K` | 512 / 512 | 80 | Peak tokens/sec & minimum RAM |
| **Cool** | 3 | 4 | `Q4_0` | `4K` | 256 / 128 | 15 | Long sessions with minimal heat/battery |

### Live Telemetry Readout
The top pill tracks real-time performance during every turn:
- **`tok/s`** — live decode throughput
- **`ms`** — Time To First Audio (TTFA)
- **`MB`** — process resident RAM (`RSS` from `/proc/self/statm`)
- **`used / max`** — KV context window usage

---

## Requirements

- **OS:** Android 12+ (API 31–35; tuned for Android 15 / HyperOS 2.0)
- **CPU:** `arm64-v8a` with ARMv8.6+ (`dotprod`, `i8mm`, `fp16`, `bf16`)
- **RAM:** 6 GB+ recommended (4 GB works with `Q4_0` weights + `Q4_0` KV + `2K`–`4K` context; 12/16 GB on Redmi Turbo 4 Pro is ideal)
- **Storage:** ~1.5 GB free for quantized LFM3 weights

---

## CI/CD Pipeline (GitHub Actions)

Every push or pull request to `main` automatically runs [`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml) on `ubuntu-latest`:

1. Sets up **JDK 21**, **Gradle 8.8**, **ccache**, **Android SDK 35**, **NDK `27.3.13750724`**, and **CMake `3.31.6`**.
2. Fetches `ggml-org/llama.cpp` at the pinned verified commit (`358311e5fea241d3d7ab045218a7d758f88ca475` — overridable via manual dispatch).
3. Compiles `liblfm3_voice.so` (with ARM KleidiAI) and packages the R8-minified, resource-shrunk release APK.
4. Verifies:
   - **APK Signature Scheme v2** (`apksigner verify`)
   - **16 KB page alignment** (`zipalign -c -P 16` + `llvm-readelf -l`)
   - Clean ELF dynamic dependencies (`llvm-readelf -d`)
   - All **17 exported JNI symbols** (`llvm-nm -D`)
5. Generates `SHA256SUMS.txt` and uploads the APK + checksum as a build artifact.
6. Automatically publishes a **GitHub Release** whenever a `v*` tag is pushed (or when triggered manually with `publish_release: true`).

### How to Trigger a Build or Release Manually
1. Go to the **Actions** tab → **Build & Release Android APK** → **Run workflow**.
2. Optionally set:
   - `llama_cpp_ref` to test a newer `llama.cpp` commit/tag.
   - `publish_release: true` + `release_tag: v1.0.1` to publish a new downloadable release.

---

## Build Locally

### Prerequisites
- JDK 21, Gradle 8.8
- Android SDK (`platforms;android-35`, `build-tools;35.0.0`)
- Android NDK `27.3.13750724` & CMake `3.31.6`

### Commands
```bash
git clone https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android.git
cd lfm3-live-android

# Fetch pinned llama.cpp source
mkdir -p third_party/llama.cpp
git -C third_party/llama.cpp init
git -C third_party/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
git -C third_party/llama.cpp fetch --depth 1 origin 358311e5fea241d3d7ab045218a7d758f88ca475
git -C third_party/llama.cpp checkout --detach FETCH_HEAD

# Build release APK
gradle assembleRelease --no-daemon

# Install on connected phone
adb install -r app/build/outputs/apk/release/app-release.apk
```

---

## Project Layout

```text
├── .github/workflows/build-apk.yml   # CI/CD build, verify & auto-release pipeline
├── app/
│   ├── build.gradle.kts              # Zero-dependency arm64-v8a build config
│   └── src/main/
│       ├── cpp/
│       │   ├── CMakeLists.txt        # Static llama.cpp + mtmd + KleidiAI build
│       │   ├── cpu_topology.h        # Dynamic SM8735 core frequency sort & pinning
│       │   ├── lfm3_engine.h/.cpp    # In-process streaming engine, KV & EnergyVad
│       │   └── jni_bridge.cpp        # Crash-proof UTF-8 byte[] JNI bridge
│       ├── java/com/lfm3/live/
│       │   ├── MainActivity.kt       # Single-Activity UI, live loop & settings sheet
│       │   ├── AudioPipeline.kt      # 16 kHz in / 24 kHz F32 out low-latency audio
│       │   ├── NativeEngine.kt       # JNI bindings
│       │   ├── EngineConfig.kt       # Presets, Q4/Q8/F16 KV, modes & languages
│       │   ├── ModelDiscovery.kt     # Auto-scan & backbone/mmproj pairing
│       │   ├── LiveOrbView.kt        # Audio-reactive glass orb (0 alloc/frame)
│       │   └── GlassBackgroundView.kt# Ambient aurora backdrop
│       └── res/                      # Vector icons, frosted glass shapes & layout
├── build.gradle.kts
├── settings.gradle.kts
└── gradle.properties
```

---

## Troubleshooting

- **App shows *"No .gguf models found"*:**
  Make sure both the `.gguf` backbone and `mmproj-*.gguf` are in `/sdcard/Download/` or `/sdcard/Models/`, and tap **Grant All-Files Access** inside the model sheet — or use **Import GGUF**.
- **Voice output isn't active (shows *"TEXT READY"*):**
  You loaded a backbone without its matching `mmproj-*.gguf` (or you loaded text-only `LFM3-1.7B`). Put the matching `mmproj` file in the same folder and tap **Scan Storage** → reselect the model → **Apply & Load**.
- **Speech cuts off early or picks up background noise:**
  Open Settings → switch **VAD Silence Hangover** from `550ms` to `750ms` or `1.1s`, or switch to **Push-to-Talk**.
- **Context limit reached:**
  Tap **Reset KV** inside Settings to clear the KV cache instantly while keeping the model loaded in RAM.
- **Sharing logs for bug reports:**
  ```bash
  adb logcat -s LFM3Voice llama.cpp
  ```

---

## Licenses & Acknowledgements

- Built on **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (MIT License) and **[ARM KleidiAI](https://github.com/ARM-software/kleidiai)** (Apache-2.0).
- Designed for **Liquid AI's [LFM3](https://www.liquid.ai/blog/lfm3)** models (governed by the **LFM Open License v1.0** — model weights are **not** bundled in this repository or APK).
