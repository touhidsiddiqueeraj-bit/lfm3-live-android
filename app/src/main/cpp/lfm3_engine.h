#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace lfm3 {

enum class OutputMode : int {
    MIXED = 0, // Interleaved text + 24 kHz LiquidCodec speech (recommended for live voice!)
    TEXT  = 1, // Text-only (supports thinking mode on LFM3-Audio / LFM3-1.7B)
    AUDIO = 2, // Audio-only (note: engine maps LFM3 interleaved internally if needed)
};

enum class KvCacheType : int {
    Q4_0 = 0,
    Q8_0 = 1,
    F16  = 2,
};

struct LoadConfig {
    std::string model_path;
    std::string mmproj_path;
    int32_t     n_ctx           = 8192;
    int32_t     n_batch         = 512;
    int32_t     n_ubatch        = 256;
    int32_t     n_threads       = 4; // decode threads (pinned to fastest big/prime cores)
    int32_t     n_threads_batch = 6; // prefill threads
    KvCacheType kv_type         = KvCacheType::Q8_0;
    bool        flash_attn      = true;
    bool        use_mmap        = true;
    bool        pin_cores       = true;
    uint32_t    poll_level      = 100; // active spin-wait (pools pause when idle for 0% drain)
    bool        use_gpu         = true; // offload backbone layers to Vulkan GPU when available
    int32_t     n_gpu_layers    = 99;   // 99 = all layers on GPU
    bool        offload_kqv     = true; // offload KV cache & Flash Attn ops to GPU when use_gpu is true
};

struct ModelCapabilities {
    bool        loaded            = false;
    bool        has_audio_in      = false;
    bool        has_audio_out     = false;
    bool        has_vision        = false;
    bool        supports_thinking = false;
    bool        is_omni           = false;
    bool        using_gpu         = false;
    bool        gpu_available     = false;
    int32_t     audio_in_rate     = 16000;
    int32_t     audio_out_rate    = 24000;
    int32_t     n_ctx_train       = 32768;
    int32_t     n_ctx             = 0;
    std::string model_desc;
    std::string cpu_info;
    std::string simd_info;
    std::string gpu_name;
};

struct TurnParams {
    std::string system_prompt;
    std::string voice;        // "female" or "male"
    std::string language;     // e.g. "American English", "British English", etc.
    OutputMode  out_mode      = OutputMode::MIXED;
    bool        enable_think  = false;
    int32_t     max_tokens    = 512;
    float       text_temp     = 0.0f;  // LFM3-Omni recommends greedy (0.0); low temp best for voice
    float       text_top_p    = 0.9f;
    int32_t     text_top_k    = 40;
    float       audio_temp    = -1.0f; // < 0 uses GGUF recommended default
    float       repeat_penalty = 1.0f; // Skip 128K-vocab penalty pass in greedy/voice mode
};

struct TurnStats {
    float   prefill_tok_s = 0.0f;
    float   decode_tok_s  = 0.0f;
    float   ttfa_ms       = 0.0f;
    float   rss_mb        = 0.0f;
    int32_t n_past        = 0;
    int32_t n_ctx         = 0;
    int32_t n_decoded     = 0;
};

struct EngineCallbacks {
    std::function<void(const std::string & text, bool is_thinking)> on_text;
    std::function<void(const float * pcm, int32_t n_samples, int32_t sample_rate)> on_audio;
    std::function<void(const TurnStats & stats)> on_stats;
    std::function<void(bool cancelled, const std::string & error)> on_done;
};

// Lightweight adaptive energy + zero-crossing Voice Activity Detector (zero ML RAM overhead)
class EnergyVad {
public:
    void configure(float sensitivity_0_to_1, int hangover_ms);
    void reset();
    // Returns: 0 = silence, 1 = speech ongoing, 2 = speech started, 3 = speech ended (commit turn)
    int process(const float * pcm, int32_t n_samples, int sample_rate, float * out_rms);

private:
    float   noise_floor_   = 0.008f;
    float   threshold_mul_ = 3.2f;
    float   min_rms_       = 0.015f;
    int32_t hangover_ms_   = 750;
    bool    in_speech_     = false;
    float   speech_ms_     = 0.0f;
    float   silence_ms_    = 0.0f;
};

class Lfm3Engine {
public:
    Lfm3Engine();
    ~Lfm3Engine();

    Lfm3Engine(const Lfm3Engine &) = delete;
    Lfm3Engine & operator=(const Lfm3Engine &) = delete;

    bool load(const LoadConfig & cfg, std::string & err, const std::function<void(float)> & progress_cb = nullptr);
    void unload();
    bool is_loaded() const;

    ModelCapabilities get_capabilities() const;
    TurnStats get_live_stats() const;
    static std::string detect_gpu_name();
    // 0=Default, 1=No Fusion/Opt, 2=No Coopmat/FA-Flip, 3=No IntDot/Fusion (never forces DISABLE_F16)
    static void set_vulkan_compat_mode(int mode);
    static std::string get_debug_log();
    static void clear_debug_log();
    std::string probe_nan_op(const LoadConfig & cfg);

    void reset_conversation();
    void request_cancel();

    // Pending camera / photo frame for vision-capable models (e.g. LFM3-Omni-2B)
    bool set_pending_image_rgb(const uint8_t * rgb24, int32_t width, int32_t height, std::string & err);
    void clear_pending_image();
    bool has_pending_image() const;

    // Streaming real-time voice turn:
    // 1. begin_voice_turn() opens the user turn + causal audio stream
    // 2. push_voice_pcm() incrementally encodes & prefills while user speaks
    // 3. commit_voice_turn() flushes stream and generates interleaved text + 24 kHz audio
    bool begin_voice_turn(const TurnParams & params, std::string & err);
    bool push_voice_pcm(const float * pcm, int32_t n_samples, int32_t sample_rate, std::string & err);
    void abort_voice_input();
    void commit_voice_turn(const TurnParams & params, const EngineCallbacks & cb);

    // Direct text turn (chat, fast non-thinking text, deep thinking text, or TTS/mixed reply)
    void run_text_turn(const std::string & user_text, const TurnParams & params, const EngineCallbacks & cb);

private:
    struct Impl;
    Impl * impl_;
};

} // namespace lfm3
