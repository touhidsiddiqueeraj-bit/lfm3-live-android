# Aya — Offline Voice & Vision AI Assistant for Android

[![Build & Release Android APK](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/actions/workflows/build-apk.yml/badge.svg)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/actions/workflows/build-apk.yml)
[![Latest Release](https://img.shields.io/github/v/release/touhidsiddiqueeraj-bit/lfm3-live-android)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases/latest)
[![Platform](https://img.shields.io/badge/Android-12%2B%20(arm64--v8a)-38BDF8)](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases)

**Aya** is an ultra-lean, fully offline **voice-to-voice & vision AI assistant** for Android powered by **Liquid AI's LFM3** model family (`LFM3-Audio-2B`, `LFM3-Omni-2B`, and `LFM3-1.7B`).

Think **Gemini Live** — you talk naturally over your phone's **loudspeaker** (or Bluetooth/wired headset), show live camera frames or photos to **Aya Omni**, start fresh anytime with **New Chat**, and get smooth spoken replies with a natural **0.5-second thinking buffer** — **100% locally on your phone with zero cloud APIs and zero subscriptions.**

Works across modern **`arm64-v8a` Android 12+ phones** (`ARMv8.2-a` with `dotprod` + `fp16` baseline, plus **runtime-dispatched ARM KleidiAI `i8mm` / `sve_i8mm` kernels** on newer chips).

---

## Download (No Coding Needed)

1. Go to the **[Releases page](https://github.com/touhidsiddiqueeraj-bit/lfm3-live-android/releases/latest)**.
2. Download **`Aya-arm64.apk`** (~17 MB — includes Vulkan GPU shaders; AI model weights download automatically inside the app).
3. Tap the APK on your phone to install *(updating from earlier `v1.0–v1.4` builds keeps your already-downloaded model intact!)*.

---

## Quick Start (One Tap — No Manual Setup!)

1. **Open Aya** → you'll see a single card: **"Download Aya?"** (`Aya Voice (Fast) • 1.23 GB • Offline voice AI`).
2. **Tap `Download`** → downloads automatically from Hugging Face into app-private storage (resumable if Wi-Fi drops, no file manager needed), loads into RAM, and asks for microphone access once.
3. **Tap the glowing orb and start talking.** That's it!

### Key Features
- **Vulkan GPU acceleration (with automatic Adreno tuning & CPU fallback):** Offloads the LFM3 backbone and K/V cache to your phone's GPU (**Adreno, Mali, Xclipse, or Tensor**) via Android's universal `libvulkan.so` API, keeping `mtmd`/`LiquidCodec` safely on CPU. On Qualcomm **Adreno** GPUs, Aya automatically defaults to **`F16` KV + `Flash Attn: OFF`** (verified clean at **~20.7 tok/s** on Adreno 825 — working around Qualcomm proprietary Vulkan Flash Attention `NaN`s). Switch between **`GPU (Vulkan)`** and **`CPU (KleidiAI)`** anytime in **Settings → Compute Backend**.
- **Loudspeaker-first voice chat:** Plays out of the **main speaker** by default (`USAGE_MEDIA` + `MODE_NORMAL` + `VOICE_RECOGNITION` mic input), automatically honoring Bluetooth / wired headsets when connected. Switch to **Earpiece** anytime in **Settings → Audio Output**.
- **One-tap New Chat (`+` button):** Located in the top floating glass bar — clears the KV context, captions, and any attached image instantly while keeping the model warm in RAM.
- **Camera & Photo Vision (`LFM3-Omni-2B`):** Tap the **Camera** icon in the bottom dock to open a floating live preview (front/back flip, **Show Frame** snap, or **Gallery** photo picker). If the live camera is open when you speak or send a message, Aya automatically attaches the current frame!
- **Smooth 0.5 s voice buffer (default):** Queues **500 ms** of audio before speaking (adjustable `250ms` / `500ms` / `750ms` / `1.0s` in Settings) with automatic mid-turn rebuffering, soft-limiter / `NaN` protection, and 8 ms micro-fades to eliminate holes and screeches.
- **Full 32K context with Q4 KV cache:** Select the **`32K Q4`** preset (uses **CPU + KleidiAI** automatically on Adreno since `Q4_0` KV requires Flash Attention) and tap **`Apply & Load`** — Aya resizes the context window **in place** without reloading weights from disk.
- **Mode switcher:** **Live** (voice + captions, thinking OFF) · **Text** (fast typed chat, thinking OFF) · **Think** (typed `<think>` reasoning trace on `LFM3-Audio-2B` / `LFM3-1.7B`; automatically disabled on non-reasoning `LFM3-Omni-2B`).

### Optional: Other Models (One-Tap in Settings or Manual Download)
Inside **Settings → One-Tap Download**, you can switch between any of these verified Hugging Face bundles (or place `.gguf` files manually in `/sdcard/Download/` or `/sdcard/Models/`):

| Best For | Hugging Face Repo | Backbone File | Matching `mmproj` File | Total Size |
|---|---|---|---|---|
| **Fastest Voice Chat** *(Default)* | [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | `LFM3-Audio-2B-Q4_0.gguf` | `mmproj-LFM3-Audio-2B-Q4_0.gguf` | ~1.23 GB |
| **Balanced / Crispest Voice** | [`LiquidAI/LFM3-Audio-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) | `LFM3-Audio-2B-Q4_K_M.gguf` | `mmproj-LFM3-Audio-2B-Q8_0.gguf` | ~1.40 GB |
| **Voice + Camera Vision (Non-Thinking)** | [`LiquidAI/LFM3-Omni-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF) | `LFM3-Omni-2B-Q4_0.gguf` | `mmproj-LFM3-Omni-2B-Q4_0.gguf` | ~1.32 GB |
| **Text-Only + Deep Reasoning** | [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | `LFM3-1.7B-QAD-Q4_0.gguf` | *(none needed)* | ~1.05 GB |

> **Why `Q4_0`?** It unlocks ARM KleidiAI's fastest integer dot-product / `i8mm` repacked kernels on CPU and runs natively on Vulkan GPUs while keeping storage + RAM around ~1.23 GB. Pick `Q4_K_M` + `mmproj-Q8_0` if your device has plenty of RAM and you want slightly higher voice fidelity.

---

## Why This Harness Is Fast & Light

| Optimization | Detail |
|---|---|
| **Tiny UI RAM Footprint** | **Zero Jetpack Compose, zero AndroidX, zero CameraX, zero third-party UI libraries.** Uses pure Android Views, GPU `RenderEffect` blur, zero-allocation 120 Hz canvas shaders, and direct `Camera2`. |
| **Zero-Overhead Native Engine** | `liblfm3_voice.so` links `llama.cpp`, `ggml-vulkan`, `mtmd`, and `LiquidCodec` directly in-process via JNI. **No local HTTP server, no WebSocket, no JSON, no base64.** |
| **Vulkan GPU + KleidiAI Fallback** | Universal Android `libvulkan.so` offload (`Q4_0` / `Q8_0` / `F16` Flash Attention, LFM3 `SSM_CONV` + `ROPE` + `RMS_NORM`) with embedded runtime shader compiler (`shaderc`). CPU fallback uses `-O3 -march=armv8.2-a+dotprod+fp16` + **ARM KleidiAI v1.32.0** runtime-dispatched `i8mm` / `sve_i8mm` kernels. |
| **Elevated Thread Priority & Polling** | Lowers inference & worker thread nice priority to `-10` (avoiding `SCHED_FIFO` `EPERM` on unrooted Android) and uses active `poll_level=100` during turns (zero futex wakeup overhead) while **pausing threadpools when idle**. |
| **Fast Codec & Greedy Sampling** | Aligns `mtmd` / `LiquidCodec` thread count to the fastest decode cluster (avoiding slow-core stragglers), skips the 128K-vocab repeat penalty scan in greedy/voice mode, and throttles `/proc/self/statm` telemetry reads. |
| **16 KB Page Alignment** | Built with `-Wl,-z,max-page-size=16384` and verified with `zipalign -P 16` for Android 15+ compatibility. |
| **Streaming Prefill While You Talk** | Captures native **16 kHz mono PCM** (with hardware AEC + Noise Suppression) and feeds 320 ms causal chunks directly into `mtmd_audio_stream` while you speak, cutting Time-To-First-Audio (TTFA). |
| **1:1 LiquidCodec Playback** | Plays **24 kHz mono F32 PCM** directly through low-latency `AudioTrack` (`PERFORMANCE_MODE_LOW_LATENCY`) — zero resampling or format conversion. |
| **Reliable Interleaved Speech** | Uses `MIXED` (`<|mixed_start|>`) interleaved text+audio for voice replies, avoiding `llama.cpp` #31436 while providing free live captions. |
| **Quantized KV Cache (`Q4_0` / `Q8_0` / `F16`)** | Full **Flash Attention** + selectable `Q4_0`, `Q8_0`, or `F16` KV cache across `2K`–`32K` context with multi-turn KV reuse. |

---

## Architecture

```mermaid
flowchart LR
    Mic["16 kHz Mic (AEC + NS)"] --> VAD["Adaptive Energy/ZCR VAD + 200 ms Pre-roll"]
    Cam["Camera2 / Gallery (512px RGB24)"] --> Engine
    VAD --> Stream["mtmd_audio_stream (320 ms causal chunks)"]
    Stream --> Engine["liblfm3_voice.so (Vulkan GPU / CPU KleidiAI)"]
    Engine -->|"Interleaved Text"| UI["Glassmorphic UI (Pure Framework Views)"]
    Engine -->|"24 kHz F32 LiquidCodec"| Ring["500 ms Ring Buffer -> Speaker AudioTrack"]
    UI -.->|"GPU/CPU Toggle / New Chat / KV"| Engine
```

---

## Universal Performance Presets

At launch, Aya detects both your **Vulkan GPU** and CPU core frequencies (`/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`) automatically:

| Preset | Backend | Decode Threads | Prefill Threads | KV Cache | Context | Batch / uBatch | Poll | Best For |
|---|---|---:|---:|---|---:|---:|---:|---|
| **Balanced** *(default)* | **GPU (Vulkan)** | 4 (fastest cluster) | 6 | `Q8_0` | `8K` | 512 / 256 | 100 | Everyday live voice, best latency & clarity |
| **Max Speed** | **GPU (Vulkan)** | 6 | 8 | `Q4_0` | `4K` | 512 / 256 | 100 | Peak throughput & minimum RAM |
| **32K Q4** | **GPU (Vulkan)** | 4 | 6 | `Q4_0` | `32K` | 512 / 128 | 100 | Long multi-turn conversations on mobile RAM |
| **Cool** | **CPU (KleidiAI)** | 3 | 4 | `Q4_0` | `4K` | 256 / 128 | 25 | Extended sessions with lower heat & battery |

> **Qualcomm Adreno note:** When an Adreno Vulkan GPU is detected, **Balanced** and **Max Speed** automatically select **`F16` KV + `Flash Attn: OFF`** on GPU (clean **~20.7 tok/s** on Adreno 825), while **32K Q4** routes to **CPU (KleidiAI)**.

### Live Telemetry Readout
The top pill tracks real-time performance during every turn:
- **`tok/s`** — live decode throughput
- **`ms`** — Time To First Audio (TTFA)
- **`MB`** — process resident RAM (`RSS` from `/proc/self/statm`)
- **`used / max`** — KV context window usage

---

## Requirements

- **OS:** Android 12+ (API 31–35)
- **CPU:** `arm64-v8a` with `ARMv8.2-a` (`dotprod`, `fp16`). Devices with `i8mm` / `sve` automatically accelerate via runtime-dispatched KleidiAI kernels.
- **RAM:** 6 GB+ recommended (4 GB works with `Q4_0` weights + `Q4_0` KV + `2K`–`4K` context; 8–16 GB comfortably runs `32K` context or `LFM3-Omni-2B`).
- **Storage:** ~1.5 GB free for quantized LFM3 weights.

---

## CI/CD Pipeline (GitHub Actions)

Every push or pull request to `main` automatically runs [`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml) on `ubuntu-latest`:

1. Sets up **JDK 21**, **Gradle 8.8**, **ccache**, **Android SDK 35**, **NDK `27.3.13750724`**, and **CMake `3.31.6`**.
2. Fetches `ggml-org/llama.cpp` at the pinned verified commit (`358311e5fea241d3d7ab045218a7d758f88ca475` — overridable via manual dispatch).
3. Compiles `liblfm3_voice.so` (with ARM KleidiAI) and packages the R8-minified, resource-shrunk release APK (`Aya-arm64.apk`).
4. Verifies:
   - **APK Signature Scheme v2** (`apksigner verify`)
   - **16 KB page alignment** (`zipalign -c -P 16` + `llvm-readelf -l`)
   - Clean ELF dynamic dependencies (`llvm-readelf -d`)
   - Exported JNI symbols (`llvm-nm -D`)
5. Generates `SHA256SUMS.txt` and uploads the APK + checksum as a build artifact.
6. Automatically publishes a **GitHub Release** whenever a `v*` tag is pushed (or when triggered manually with `publish_release: true`).

---

## Build Locally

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
│       │   ├── cpu_topology.h        # Dynamic CPU frequency sort, pinning & nice priority
│       │   ├── lfm3_engine.h/.cpp    # In-process streaming voice, vision & KV engine
│       │   └── jni_bridge.cpp        # UTF-8 byte[] & RGB24 JNI bridge
│       ├── java/com/lfm3/live/
│       │   ├── MainActivity.kt       # Single-Activity UI, live loop, New Chat & settings
│       │   ├── AudioPipeline.kt      # Speaker/Earpiece 16 kHz in / 24 kHz F32 out pipeline
│       │   ├── CameraHelper.kt       # Pure Camera2 live preview & EXIF-aware photo decoder
│       │   ├── ModelDownloader.kt    # Resumable one-tap Hugging Face downloader
│       │   ├── NativeEngine.kt       # JNI bindings
│       │   ├── EngineConfig.kt       # Presets, Q4/Q8/F16 KV, audio routing & modes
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

- **Camera button says *"Vision requires Aya Omni"*:**
  The default fast voice model (`LFM3-Audio-2B`) is audio + text only. Open **Settings → One-Tap Download → Aya Omni (Voice + Vision)** to download and load the vision-capable model.
- **Audio plays from the wrong output:**
  Check **Settings → Audio Output** (`Speaker` is default; Bluetooth/wired headsets automatically override speaker output). If you prefer holding the phone to your ear, switch to **Earpiece**.
- **Want to start a fresh conversation:**
  Tap the **`+` (New Chat)** button in the top bar — clears KV cache, captions, and any attached image instantly without reloading the model.
- **Speech cuts off early or picks up background noise:**
  Open Settings → switch **VAD Silence Hangover** to `750ms` or `1.1s`, or switch to **Push-to-Talk**.
- **App shows *"No .gguf models found"* (for manual files):**
  Place both `.gguf` backbone and `mmproj-*.gguf` in `/sdcard/Download/` or `/sdcard/Models/`, grant **All-Files Access** inside the model sheet — or use **Import GGUF**.
- **Sharing logs for bug reports:**
  ```bash
  adb logcat -s LFM3Voice llama.cpp
  ```

---

## Licenses & Acknowledgements

- Built on **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (MIT License) and **[ARM KleidiAI](https://github.com/ARM-software/kleidiai)** (Apache-2.0).
- Designed for **Liquid AI's [LFM3](https://www.liquid.ai/blog/lfm3)** models (governed by the **LFM Open License v1.0** — model weights are **not** bundled in this repository or APK).
