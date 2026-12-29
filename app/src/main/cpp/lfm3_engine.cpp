#include "lfm3_engine.h"
#include "cpu_topology.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>

#define LOG_TAG "LFM3Voice"
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN,  LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace lfm3 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Validate complete UTF-8 prefix so we never split a multi-byte sequence across streaming callbacks.
size_t utf8_valid_prefix_len(const std::string & s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t c = (uint8_t) s[i];
        size_t len = 0;
        if ((c & 0x80) == 0x00)      len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else { i++; continue; }
        if (i + len > n) break; // incomplete trailing codepoint
        i += len;
    }
    return i;
}

std::string to_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return s;
}

std::mutex  g_err_mutex;
std::string g_last_llama_err;

std::mutex              g_dbg_mutex;
std::deque<std::string> g_dbg_lines;
constexpr size_t        kMaxDbgLines = 450;
const Clock::time_point g_dbg_epoch  = Clock::now();
std::atomic<int>        g_vulkan_compat_mode{0};
std::atomic<bool>       g_backend_inited{false};

std::string dbg_timestamp() {
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - g_dbg_epoch).count();
    const int64_t ms_int = (int64_t) std::max(0.0, total_ms);
    const int64_t min = (ms_int / 60000) % 100;
    const int64_t sec = (ms_int / 1000) % 60;
    const int64_t ms  = ms_int % 1000;
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld.%03lld", (long long) min, (long long) sec, (long long) ms);
    return buf;
}

void dbg_append(const char * tag, const std::string & msg) {
    if (msg.empty()) return;
    std::string clean = msg;
    while (!clean.empty() && (clean.back() == '\n' || clean.back() == '\r')) clean.pop_back();
    if (clean.empty()) return;
    // Split multi-line strings so ring buffer trimming stays neat
    size_t start = 0;
    const std::string ts = dbg_timestamp();
    std::lock_guard<std::mutex> lk(g_dbg_mutex);
    while (start <= clean.size()) {
        size_t nl = clean.find('\n', start);
        std::string part = (nl == std::string::npos) ? clean.substr(start) : clean.substr(start, nl - start);
        if (!part.empty() && part.back() == '\r') part.pop_back();
        if (!part.empty()) {
            if (part.size() > 360) part.resize(360);
            g_dbg_lines.push_back("[" + ts + "] [" + tag + "] " + part);
            while (g_dbg_lines.size() > kMaxDbgLines) {
                g_dbg_lines.pop_front();
            }
        }
        if (nl == std::string::npos) break;
        start = nl + 1;
    }
}

void dbg_logf(int prio, const char * fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    __android_log_write(prio, LOG_TAG, buf);
    const char * tag = (prio >= ANDROID_LOG_ERROR) ? "ERR" : (prio == ANDROID_LOG_WARN ? "WRN" : "ENG");
    dbg_append(tag, buf);
}

std::string escape_bytes(const std::string & s, size_t max_len = 64) {
    std::string out;
    out.reserve(std::min(s.size(), max_len) * 2);
    size_t lim = std::min(s.size(), max_len);
    for (size_t i = 0; i < lim; i++) {
        unsigned char c = (unsigned char) s[i];
        if (c == '\n')      out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '\\') out += "\\\\";
        else if (c == '"')  out += "\\\"";
        else if (c >= 0x20 && c < 0x7F) out += (char) c;
        else {
            char hx[8];
            std::snprintf(hx, sizeof(hx), "\\x%02x", c);
            out += hx;
        }
    }
    if (s.size() > max_len) out += "...";
    return out;
}

bool info_line_interesting(const std::string & raw) {
    std::string l = to_lower(raw);
    static const char * kKeys[] = {
        "vulkan", "adreno", "offload", "layer", "flash", "kv", "alloc",
        "buffer", "pipeline", "error", "fail", "fallback", "lfm", "audio",
        "codec", "gen_audio", "coopmat", "subgroup", "f16", "device",
        "mtmd", "graph", "shader", "oom", "nan", "inf"
    };
    for (const char * k : kKeys) {
        if (l.find(k) != std::string::npos) return true;
    }
    return false;
}

void clear_last_llama_err() {
    std::lock_guard<std::mutex> lk(g_err_mutex);
    g_last_llama_err.clear();
}

std::string get_last_llama_err() {
    std::lock_guard<std::mutex> lk(g_err_mutex);
    return g_last_llama_err;
}

void ggml_android_log(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
    int prio = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_ERROR) {
        prio = ANDROID_LOG_ERROR;
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) {
            std::lock_guard<std::mutex> lk(g_err_mutex);
            g_last_llama_err = s;
        }
        dbg_append("LLAMA-ERR", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        prio = ANDROID_LOG_WARN;
        dbg_append("LLAMA-WRN", text);
    } else if (level == GGML_LOG_LEVEL_INFO) {
        prio = ANDROID_LOG_INFO;
        std::string s(text);
        if (info_line_interesting(s)) {
            dbg_append("LLAMA", s);
        }
    } else {
        return; // silence spammy DEBUG logs for speed
    }
    __android_log_write(prio, "llama.cpp", text);
}

void apply_vulkan_env(int mode) {
    // Always unset F16 disable (forces broken/crashing paths on Adreno 825)
    static const char * kAllVars[] = {
        "GGML_VK_DISABLE_F16",
        "GGML_VK_DISABLE_FUSION",
        "GGML_VK_DISABLE_GRAPH_OPTIMIZE",
        "GGML_VK_DISABLE_COOPMAT",
        "GGML_VK_DISABLE_COOPMAT2",
        "GGML_VK_DISABLE_FA_FLIP",
        "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"
    };
    for (const char * v : kAllVars) {
        unsetenv(v);
    }
    switch (mode) {
        case 1: // No Fusion / Graph Opt
            setenv("GGML_VK_DISABLE_FUSION", "1", 1);
            setenv("GGML_VK_DISABLE_GRAPH_OPTIMIZE", "1", 1);
            break;
        case 2: // No Coopmat / FA Flip
            setenv("GGML_VK_DISABLE_COOPMAT", "1", 1);
            setenv("GGML_VK_DISABLE_COOPMAT2", "1", 1);
            setenv("GGML_VK_DISABLE_FA_FLIP", "1", 1);
            break;
        case 3: // No IntDot / Fusion
            setenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "1", 1);
            setenv("GGML_VK_DISABLE_FUSION", "1", 1);
            break;
        default:
            break;
    }
}

// Streaming splitter for <think>...</think> blocks
class ThinkStreamParser {
public:
    void reset(bool start_in_thinking) {
        in_think_ = start_in_thinking;
        buf_.clear();
    }

    void push(const std::string & chunk, const std::function<void(const std::string &, bool)> & emit) {
        if (!emit) return;
        buf_ += chunk;
        const std::string open_tag  = "<think>";
        const std::string close_tag = "</think>";

        while (!buf_.empty()) {
            const std::string & tag = in_think_ ? close_tag : open_tag;
            size_t pos = buf_.find(tag);
            if (pos != std::string::npos) {
                if (pos > 0) emit(buf_.substr(0, pos), in_think_);
                buf_.erase(0, pos + tag.size());
                in_think_ = !in_think_;
                // Trim leading newlines immediately after </think>
                if (!in_think_) {
                    while (!buf_.empty() && (buf_[0] == '\n' || buf_[0] == '\r')) {
                        buf_.erase(0, 1);
                    }
                }
                continue;
            }
            // Keep trailing bytes that could be a partial tag prefix
            size_t hold = 0;
            for (size_t k = std::min(tag.size() - 1, buf_.size()); k > 0; k--) {
                if (tag.compare(0, k, buf_, buf_.size() - k, k) == 0) {
                    hold = k;
                    break;
                }
            }
            size_t safe_len = buf_.size() - hold;
            if (safe_len == 0) break;
            // Also keep incomplete UTF-8 sequences buffered
            std::string prefix = buf_.substr(0, safe_len);
            size_t valid_len = utf8_valid_prefix_len(prefix);
            if (valid_len == 0) break;
            emit(buf_.substr(0, valid_len), in_think_);
            buf_.erase(0, valid_len);
            break;
        }
    }

    void flush(const std::function<void(const std::string &, bool)> & emit) {
        if (!emit || buf_.empty()) return;
        size_t valid_len = utf8_valid_prefix_len(buf_);
        if (valid_len > 0) {
            emit(buf_.substr(0, valid_len), in_think_);
        }
        buf_.clear();
    }

private:
    bool in_think_ = false;
    std::string buf_;
};

std::string build_system_prompt(const TurnParams & p, const ModelCapabilities & caps, bool use_voice_out) {
    std::string out;
    if (use_voice_out && caps.has_audio_out) {
        // LFM3-Audio / Omni interleaved real-time speech-to-speech prompt
        out = "Respond with interleaved text and audio.";
        if (!p.language.empty() || !p.voice.empty()) {
            out += " Speak";
            if (!p.language.empty()) out += " in " + p.language;
            std::string v = to_lower(p.voice);
            if (v == "female" || v == "male") out += " using a " + v + " voice";
            out += ".";
        }
        if (!p.system_prompt.empty()) {
            out += "\n" + p.system_prompt;
        }
    } else {
        out = p.system_prompt.empty() ? "You are Aya, a warm, natural, and concise voice assistant." : p.system_prompt;
    }
    return out;
}

std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & text, bool parse_special = true) {
    if (text.empty()) return {};
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                           toks.data(), (int32_t) toks.size(), false, parse_special);
    if (n < 0) {
        toks.resize((size_t) (-n) + 8);
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                           toks.data(), (int32_t) toks.size(), false, parse_special);
    }
    if (n <= 0) return {};
    toks.resize((size_t) n);
    return toks;
}

std::string token_to_piece(const llama_vocab * vocab, llama_token tok) {
    if (llama_vocab_is_control(vocab, tok)) return {};
    char buf[128];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::string big((size_t) (-n), '\0');
        n = llama_token_to_piece(vocab, tok, big.data(), (int32_t) big.size(), 0, false);
        if (n <= 0) return {};
        big.resize((size_t) n);
        return big;
    }
    return n > 0 ? std::string(buf, (size_t) n) : std::string();
}

llama_sampler * create_sampler(const llama_vocab * vocab, const TurnParams & p, const std::vector<llama_logit_bias> & biases) {
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    if (!biases.empty()) {
        llama_sampler_chain_add(smpl, llama_sampler_init_logit_bias(
            n_vocab, (int32_t) biases.size(), biases.data()));
    }
    if (p.repeat_penalty > 1.01f && p.text_temp > 0.001f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            n_vocab, 32, p.repeat_penalty, 0.0f, 0.0f));
    }
    if (p.text_temp <= 0.001f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (p.text_top_k > 0) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(p.text_top_k));
        }
        if (p.text_top_p > 0.0f && p.text_top_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(p.text_top_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(p.text_temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t) std::random_device{}()));
    }
    return smpl;
}

ggml_type map_kv_type(KvCacheType t) {
    switch (t) {
        case KvCacheType::Q4_0: return GGML_TYPE_Q4_0;
        case KvCacheType::Q8_0: return GGML_TYPE_Q8_0;
        case KvCacheType::F16:  return GGML_TYPE_F16;
    }
    return GGML_TYPE_Q8_0;
}

struct LoadProgressState {
    std::function<void(float)> cb;
    float base = 0.0f;
    float span = 1.0f;
};

bool llama_progress_trampoline(float progress, void * user_data) {
    auto * st = static_cast<LoadProgressState *>(user_data);
    if (st && st->cb) {
        st->cb(st->base + progress * st->span);
    }
    return true;
}

bool abort_trampoline(void * user_data) {
    auto * flag = static_cast<std::atomic<bool> *>(user_data);
    return flag && flag->load(std::memory_order_relaxed);
}

} // namespace

// ---------------------------------------------------------------------------
// Adaptive Energy + Zero-Crossing VAD
// ---------------------------------------------------------------------------

void EnergyVad::configure(float sensitivity_0_to_1, int hangover_ms) {
    float s = std::max(0.0f, std::min(1.0f, sensitivity_0_to_1));
    // Higher sensitivity -> lower threshold multiplier and lower floor
    threshold_mul_ = 4.5f - s * 2.3f; // 4.5 .. 2.2
    min_rms_       = 0.025f - s * 0.017f; // 0.025 .. 0.008
    hangover_ms_   = std::max(300, std::min(2000, hangover_ms));
}

void EnergyVad::reset() {
    in_speech_  = false;
    speech_ms_  = 0.0f;
    silence_ms_ = 0.0f;
}

int EnergyVad::process(const float * pcm, int32_t n_samples, int sample_rate, float * out_rms) {
    if (!pcm || n_samples <= 0 || sample_rate <= 0) {
        if (out_rms) *out_rms = 0.0f;
        return 0;
    }
    double sum_sq = 0.0;
    int zero_crossings = 0;
    float prev = pcm[0];
    for (int32_t i = 0; i < n_samples; i++) {
        float v = pcm[i];
        sum_sq += (double) v * (double) v;
        if ((prev >= 0.0f && v < 0.0f) || (prev < 0.0f && v >= 0.0f)) {
            zero_crossings++;
        }
        prev = v;
    }
    float rms = (float) std::sqrt(sum_sq / (double) n_samples);
    if (out_rms) *out_rms = rms;

    float frame_ms = (1000.0f * (float) n_samples) / (float) sample_rate;
    float zcr = (float) zero_crossings / (float) n_samples;
    // Reject pure ultra-high-frequency hiss/clicks while keeping fricatives
    bool plausible_voice = (zcr < 0.45f);
    float threshold = std::max(min_rms_, noise_floor_ * threshold_mul_);
    bool active = plausible_voice && (rms >= threshold);

    if (!in_speech_) {
        // Track ambient noise floor slowly when quiet
        if (rms < threshold) {
            noise_floor_ = noise_floor_ * 0.96f + rms * 0.04f;
            noise_floor_ = std::max(0.002f, std::min(0.04f, noise_floor_));
        }
        if (active) {
            speech_ms_ += frame_ms;
            if (speech_ms_ >= 90.0f) { // require ~90ms sustained voice to prevent pops
                in_speech_  = true;
                silence_ms_ = 0.0f;
                return 2; // speech started
            }
        } else {
            speech_ms_ = std::max(0.0f, speech_ms_ - frame_ms * 0.5f);
        }
        return 0;
    }

    if (active) {
        silence_ms_ = 0.0f;
        return 1;
    }
    silence_ms_ += frame_ms;
    if (silence_ms_ >= (float) hangover_ms_) {
        in_speech_  = false;
        speech_ms_  = 0.0f;
        silence_ms_ = 0.0f;
        return 3; // speech ended -> commit turn!
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Lfm3Engine::Impl
// ---------------------------------------------------------------------------

struct Lfm3Engine::Impl {
    std::mutex mutex;
    std::atomic<bool> cancel_requested{false};
    std::atomic<bool> loaded{false};

    CpuTopology topo;
    LoadConfig cfg;
    ModelCapabilities caps;

    llama_model   * model = nullptr;
    llama_context * lctx  = nullptr;
    const llama_vocab * vocab = nullptr;
    mtmd_context  * mctx  = nullptr;

    ggml_threadpool_t pool_decode = nullptr;
    ggml_threadpool_t pool_batch  = nullptr;

    mtmd_helper::gen_audio   gen;
    mtmd::audio_stream_ptr   stream;
    mtmd_helper::resampler_ptr resampler;
    int32_t last_in_rate = 0;

    int32_t n_past = 0;
    int32_t n_turns = 0;
    bool    turn_open = false;
    bool    need_assistant_footer = false;
    bool    active_system_voice_mode = false;
    std::string active_system_prompt;

    std::vector<float> h_state;
    TurnStats stats;

    // Pending camera / photo frame for vision-capable models (protected by mutex)
    std::vector<uint8_t> pending_img_rgb;
    int32_t pending_img_w = 0;
    int32_t pending_img_h = 0;
    std::atomic<bool> has_pending_img{false};

    void resume_pools() {
        if (pool_decode) ggml_threadpool_resume(pool_decode);
        if (pool_batch && pool_batch != pool_decode) ggml_threadpool_resume(pool_batch);
    }

    void pause_pools() {
        if (pool_decode) ggml_threadpool_pause(pool_decode);
        if (pool_batch && pool_batch != pool_decode) ggml_threadpool_pause(pool_batch);
    }

    bool decode_tokens(const llama_token * toks, int32_t n, bool logits_last, std::string & err) {
        if (!toks || n <= 0) return true;
        if (n_past + n >= cfg.n_ctx) {
            err = "Context limit reached (" + std::to_string(cfg.n_ctx) + " tokens). Tap Reset KV.";
            return false;
        }
        const int32_t max_b = llama_n_batch(lctx);
        llama_batch_ext * batch = llama_batch_ext_init(lctx);
        if (!batch) {
            err = "Failed to allocate llama_batch_ext";
            return false;
        }
        for (int32_t off = 0; off < n; off += max_b) {
            int32_t cur = std::min(max_b, n - off);
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < cur; i++) {
                int32_t idx = llama_batch_ext_add_token(batch, 0, toks[off + i]);
                if (idx < 0) {
                    llama_batch_ext_free(batch);
                    err = "Batch token add failed";
                    return false;
                }
                llama_pos pos = n_past + off + i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                if (logits_last && (off + i == n - 1)) {
                    llama_batch_ext_set_output_logits(batch, idx, true);
                }
            }
            int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                llama_batch_ext_free(batch);
                err = cancel_requested.load() ? "Cancelled" : "Decode failed (rc=" + std::to_string(rc) + ")";
                return false;
            }
        }
        llama_batch_ext_free(batch);
        n_past += n;
        return true;
    }

    bool decode_embd_rows(const float * rows, int32_t n_rows, std::string & err) {
        if (!rows || n_rows <= 0) return true;
        if (n_past + n_rows >= cfg.n_ctx) {
            err = "Context limit reached while streaming audio. Tap Reset KV.";
            return false;
        }
        const int32_t n_embd = llama_model_n_embd_inp(model);
        const int32_t max_b = llama_n_batch(lctx);
        llama_batch_ext * batch = llama_batch_ext_init(lctx);
        if (!batch) {
            err = "Failed to allocate llama_batch_ext";
            return false;
        }
        for (int32_t off = 0; off < n_rows; off += max_b) {
            int32_t cur = std::min(max_b, n_rows - off);
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < cur; i++) {
                llama_embd e = { rows + (size_t) (off + i) * (size_t) n_embd, 1, (size_t) n_embd };
                int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
                if (idx < 0) {
                    llama_batch_ext_free(batch);
                    err = "Batch embd add failed";
                    return false;
                }
                llama_pos pos_arr[GGML_MROPE_SECTIONS];
                llama_pos pos = n_past + off + i;
                std::fill(pos_arr, pos_arr + GGML_MROPE_SECTIONS, pos);
                llama_batch_ext_set_pos(batch, idx, pos_arr);
            }
            int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                llama_batch_ext_free(batch);
                err = cancel_requested.load() ? "Cancelled" : "Audio embedding decode failed";
                return false;
            }
        }
        llama_batch_ext_free(batch);
        n_past += n_rows;
        return true;
    }

    bool drain_audio_stream(std::string & err) {
        if (!stream) return true;
        while (true) {
            int32_t n = mtmd_audio_stream_step(stream.get(), LLAMA_TOKEN_NULL);
            if (n == -2) {
                err = "Audio encoder stream error";
                return false;
            }
            if (n <= 0) return true;
            if (mtmd_audio_stream_is_seq_start(stream.get())) {
                llama_memory_seq_rm(llama_get_memory(lctx), 0, -1, -1);
                n_past = 0;
            }
            if (!decode_embd_rows(mtmd_audio_stream_get_output_embd(stream.get()), n, err)) {
                return false;
            }
        }
    }

    bool ensure_system_and_user_open(const TurnParams & params, bool voice_out, std::string & err) {
        if (turn_open) return true;

        std::string sys = build_system_prompt(params, caps, voice_out);
        if (n_turns > 0 && sys != active_system_prompt) {
            // System prompt or modality instruction changed: cleanly reset KV to keep template coherent
            llama_memory_clear(llama_get_memory(lctx), true);
            n_past = 0;
            n_turns = 0;
            need_assistant_footer = false;
        }

        std::string prefix;
        if (n_turns == 0) {
            active_system_prompt = sys;
            active_system_voice_mode = voice_out;
            prefix = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n";
        } else {
            if (need_assistant_footer) {
                prefix += "<|im_end|>\n";
                need_assistant_footer = false;
            }
            prefix += "<|im_start|>user\n";
        }

        auto toks = tokenize_str(vocab, prefix, true);
        if (!decode_tokens(toks.data(), (int32_t) toks.size(), false, err)) {
            return false;
        }
        turn_open = true;
        return true;
    }

    void clear_pending_img_locked() {
        pending_img_rgb.clear();
        pending_img_w = 0;
        pending_img_h = 0;
        has_pending_img.store(false, std::memory_order_relaxed);
    }

    bool eval_pending_image(std::string & err) {
        if (!has_pending_img.load(std::memory_order_relaxed) || pending_img_rgb.empty() ||
            pending_img_w <= 0 || pending_img_h <= 0) {
            return true;
        }
        if (!mctx || !caps.has_vision) {
            clear_pending_img_locked();
            err = "Loaded model does not support vision. Select Aya Omni (Voice + Vision) in Settings.";
            return false;
        }
        // Leave modest headroom for prompt + image tokens + reply
        if (n_past + 256 >= cfg.n_ctx) {
            clear_pending_img_locked();
            err = "Context nearly full. Tap New Chat to show a new image.";
            return false;
        }

        const auto t0 = Clock::now();
        mtmd_bitmap * bmp = mtmd_bitmap_init(
            (uint32_t) pending_img_w,
            (uint32_t) pending_img_h,
            pending_img_rgb.data());
        if (!bmp) {
            clear_pending_img_locked();
            err = "Failed to initialize vision bitmap.";
            return false;
        }
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        if (!chunks) {
            mtmd_bitmap_free(bmp);
            clear_pending_img_locked();
            err = "Failed to initialize vision chunks.";
            return false;
        }

        const char * marker = mtmd_default_marker();
        std::string text_with_marker = std::string(marker) + "\n";
        mtmd_input_text inp{};
        inp.text = text_with_marker.c_str();
        inp.text_len = text_with_marker.size();
        inp.add_special = false;
        inp.parse_special = true;

        const mtmd_bitmap * bmp_ptr = bmp;
        int32_t tok_rc = mtmd_tokenize(mctx, chunks, &inp, &bmp_ptr, 1);
        mtmd_bitmap_free(bmp);
        if (tok_rc != 0) {
            mtmd_input_chunks_free(chunks);
            clear_pending_img_locked();
            err = "Failed to tokenize camera image (rc=" + std::to_string(tok_rc) + ").";
            return false;
        }

        const llama_pos img_pos = mtmd_helper_get_n_pos(chunks);
        if (n_past + img_pos + 32 >= cfg.n_ctx) {
            mtmd_input_chunks_free(chunks);
            clear_pending_img_locked();
            err = "Not enough free context for image (" + std::to_string(img_pos) + " tokens). Tap New Chat.";
            return false;
        }

        llama_pos new_n_past = n_past;
        int32_t eval_rc = mtmd_helper_eval_chunks(
            mctx, lctx, chunks, n_past, 0, llama_n_batch(lctx), false, &new_n_past);
        mtmd_input_chunks_free(chunks);
        clear_pending_img_locked();

        if (eval_rc != 0) {
            err = cancel_requested.load() ? "Cancelled" : "Failed to encode camera image (rc=" + std::to_string(eval_rc) + ").";
            return false;
        }
        ALOGI("Encoded camera frame %lld tokens in %.1f ms (n_past %d -> %d)",
              (long long) img_pos, ms_since(t0), n_past, new_n_past);
        n_past = new_n_past;
        return true;
    }

    void reset_internal() {
        stream.reset();
        gen.reset();
        resampler.reset();
        last_in_rate = 0;
        clear_pending_img_locked();
        if (lctx) {
            llama_memory_clear(llama_get_memory(lctx), true);
        }
        n_past = 0;
        n_turns = 0;
        turn_open = false;
        need_assistant_footer = false;
        active_system_prompt.clear();
        stats = {};
        stats.n_ctx = cfg.n_ctx;
        stats.rss_mb = (float) CpuTopology::get_rss_mb();
    }

    void generate_response(const TurnParams & params, bool use_voice_out, const EngineCallbacks & cb) {
        const auto turn_start = Clock::now();
        bool want_thinking = params.enable_think && caps.supports_thinking && !use_voice_out;
        bool use_gen_audio = use_voice_out && gen.valid();
        // Also use gen.valid() for text-only replies when an LFM3-Audio/Omni model is loaded,
        // so suppress_audio_out/suppress_mixed logit biases are applied automatically!
        bool use_pipeline_text = !use_voice_out && gen.valid();

        // Build assistant opening header
        std::string assistant_open = "<|im_start|>assistant\n";
        if (!use_voice_out && caps.supports_thinking) {
            assistant_open += want_thinking ? "<think>" : "<think></think>";
        }

        std::string err;
        std::vector<llama_logit_bias> biases;
        int32_t prefill_tokens = 0;
        const auto prefill_start = Clock::now();

        const char * mode_str = use_gen_audio ? "voice_mixed" : (use_pipeline_text ? "pipe_text" : "plain_text");
        const int32_t n_embd = llama_model_n_embd(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        // Helper to inspect float vectors (only called once per turn on start/step-0)
        auto check_vec_health = [](const float * v, int32_t n, int32_t & n_nan, int32_t & n_inf, int32_t & n_zero, float & vmin, float & vmax) {
            n_nan = n_inf = n_zero = 0;
            vmin = 1e30f;
            vmax = -1e30f;
            if (!v || n <= 0) return;
            for (int32_t i = 0; i < n; i++) {
                float x = v[i];
                if (std::isnan(x)) { n_nan++; continue; }
                if (std::isinf(x)) { n_inf++; continue; }
                if (x == 0.0f) n_zero++;
                if (x < vmin) vmin = x;
                if (x > vmax) vmax = x;
            }
        };

        auto token_piece_raw = [&](llama_token tok) -> std::string {
            if (tok < 0 || tok >= n_vocab) return "<oob>";
            char buf[64];
            int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
            if (n > 0) return escape_bytes(std::string(buf, (size_t) n), 24);
            return "";
        };

        auto abort_turn = [&](const std::string & msg) {
            dbg_logf(ANDROID_LOG_ERROR, "TURN ABORT: %s", msg.c_str());
            if (use_gen_audio || use_pipeline_text) {
                n_past = llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 1;
            }
            need_assistant_footer = true;
            turn_open = false;
            n_turns++;
            if (cb.on_done) cb.on_done(false, msg);
        };

        dbg_logf(ANDROID_LOG_INFO,
                 "TURN START mode=%s n_past=%d/%d gpu=%d kv_gpu=%d kv=%d fa=%d safe=%d open=\"%s\"",
                 mode_str, n_past, cfg.n_ctx, caps.using_gpu ? 1 : 0,
                 (caps.using_gpu && cfg.offload_kqv) ? 1 : 0,
                 (int) cfg.kv_type, cfg.flash_attn ? 1 : 0,
                 g_vulkan_compat_mode.load(),
                 escape_bytes(assistant_open, 48).c_str());

        if (use_gen_audio || use_pipeline_text) {
            llama_set_embeddings(lctx, true);
            mtmd_helper::gen_audio::inp inp;
            inp.set_prompt(assistant_open);
            inp.data.seq_id   = 0;
            inp.data.n_past   = n_past;
            inp.data.seed     = (uint32_t) std::random_device{}();
            inp.data.stream   = true;
            inp.data.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
            // Always use MIXED (interleaved text + audio) for voice output to avoid llama.cpp #31436
            inp.data.out_mode = use_gen_audio ? MTMD_HELPER_GEN_AUDIO_OUT_MIXED : MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
            inp.data.temp     = params.audio_temp; // < 0 uses model GGUF default!

            if (gen.set_input(inp.get()) != 0) {
                abort_turn("Failed to initialize LFM3 audio generation pipeline");
                return;
            }
            biases = gen.logit_bias();
            int32_t rem = 1;
            while (rem > 0 && !cancel_requested.load()) {
                rem = gen.step_prompt(llama_n_batch(lctx));
            }
            if (rem < 0) {
                if (cancel_requested.load()) {
                    if (cb.on_done) cb.on_done(true, "");
                } else {
                    std::string last = get_last_llama_err();
                    abort_turn("Prompt decode failed" + (last.empty() ? "" : " (" + last + ")"));
                }
                return;
            }
            if (cancel_requested.load()) {
                n_past = llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 1;
                need_assistant_footer = true;
                turn_open = false;
                n_turns++;
                if (cb.on_done) cb.on_done(true, "");
                return;
            }
            prefill_tokens = (int32_t) tokenize_str(vocab, assistant_open, true).size() + (use_gen_audio ? 1 : 0);
            const float * h = llama_get_embeddings_ith(lctx, -1);
            if (h) {
                h_state.assign(h, h + n_embd);
                int32_t hn = 0, hi = 0, hz = 0; float hmin = 0, hmax = 0;
                check_vec_health(h_state.data(), n_embd, hn, hi, hz, hmin, hmax);
                dbg_logf(hn > 0 || hi > 0 ? ANDROID_LOG_ERROR : ANDROID_LOG_INFO,
                         "h_state n=%d nan=%d inf=%d zero=%d min=%.4f max=%.4f biases=%zu next_txt=%d",
                         n_embd, hn, hi, hz, hmin, hmax, biases.size(), gen.next_is_text() ? 1 : 0);
                if (hn > 0 || hi > 0) {
                    abort_turn(caps.using_gpu
                        ? "GPU produced NaN/Inf embeddings. Check Debug Log, or try KV on GPU OFF / Vulkan Safe Mode / CPU."
                        : "Engine produced NaN/Inf embeddings. Check Debug Log.");
                    return;
                }
            } else {
                h_state.assign((size_t) n_embd, 0.0f);
                dbg_logf(ANDROID_LOG_WARN, "h_state NULL from llama_get_embeddings_ith(-1), filled zeros; biases=%zu next_txt=%d",
                         biases.size(), gen.next_is_text() ? 1 : 0);
            }
        } else {
            llama_set_embeddings(lctx, false);
            auto toks = tokenize_str(vocab, assistant_open, true);
            prefill_tokens = (int32_t) toks.size();
            if (!decode_tokens(toks.data(), (int32_t) toks.size(), true, err)) {
                if (cb.on_done) cb.on_done(cancel_requested.load(), err);
                return;
            }
        }

        double prefill_ms = std::max(0.1, ms_since(prefill_start));
        stats.prefill_tok_s = (float) ((prefill_tokens * 1000.0) / prefill_ms);

        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> smpl(
            create_sampler(vocab, params, biases), &llama_sampler_free);

        ThinkStreamParser think_parser;
        think_parser.reset(want_thinking);

        const auto gen_start = Clock::now();
        bool got_first_audio = false;
        bool checked_first_logits = false;
        int32_t n_decoded = 0;
        int32_t n_ctrl_skipped = 0;
        int32_t n_empty_piece = 0;
        int32_t n_ws_only = 0;
        int32_t n_vis_chars = 0;
        int32_t audio_chunks = 0;
        int64_t audio_samples_total = 0;
        int32_t audio_nonfinite = 0;
        int32_t trace_count = 0;
        std::string tok_trace;

        int32_t max_steps = params.max_tokens > 0 ? params.max_tokens : 512;
        if (use_gen_audio) {
            // Audio frames take 12 slots per 6 text tokens, so expand step budget automatically
            max_steps = std::max(max_steps, 1200);
        }

        auto inspect_first_logits = [&]() -> bool {
            if (checked_first_logits) return true;
            checked_first_logits = true;
            const float * logits = llama_get_logits_ith(lctx, -1);
            if (!logits) {
                dbg_logf(ANDROID_LOG_WARN, "step0 logits pointer is NULL (n_vocab=%d)", n_vocab);
                return true;
            }
            int32_t ln = 0, li = 0, lz = 0;
            float lmin = 0.0f, lmax = 0.0f;
            check_vec_health(logits, n_vocab, ln, li, lz, lmin, lmax);
            int32_t top_id[3] = {-1, -1, -1};
            float   top_v[3]  = {-1e30f, -1e30f, -1e30f};
            for (int32_t i = 0; i < n_vocab; i++) {
                float x = logits[i];
                if (!std::isfinite(x)) continue;
                if (x > top_v[0]) {
                    top_v[2] = top_v[1]; top_id[2] = top_id[1];
                    top_v[1] = top_v[0]; top_id[1] = top_id[0];
                    top_v[0] = x;        top_id[0] = i;
                } else if (x > top_v[1]) {
                    top_v[2] = top_v[1]; top_id[2] = top_id[1];
                    top_v[1] = x;        top_id[1] = i;
                } else if (x > top_v[2]) {
                    top_v[2] = x;        top_id[2] = i;
                }
            }
            dbg_logf((ln > 0 || li > 0 || lmin == lmax) ? ANDROID_LOG_ERROR : ANDROID_LOG_INFO,
                     "logits0 n=%d nan=%d inf=%d zero=%d min=%.3f max=%.3f top=[%d:%.2f\"%s\", %d:%.2f\"%s\", %d:%.2f\"%s\"]",
                     n_vocab, ln, li, lz, lmin, lmax,
                     top_id[0], top_v[0], token_piece_raw(top_id[0]).c_str(),
                     top_id[1], top_v[1], token_piece_raw(top_id[1]).c_str(),
                     top_id[2], top_v[2], token_piece_raw(top_id[2]).c_str());
            if (ln > 0 || li > 0 || (ln + li == 0 && lmin == lmax)) {
                err = caps.using_gpu
                    ? "Vulkan produced NaN/corrupt logits on this GPU. Check Debug Log or try KV on GPU OFF / Safe Mode / CPU."
                    : "Model produced NaN/corrupt logits. Check Debug Log.";
                return false;
            }
            return true;
        };

        auto trace_tok = [&](int32_t step, llama_token tok, bool nxt_txt, const std::string & piece, bool is_ctrl, bool is_eog) {
            if (trace_count >= 24) return;
            char item[96];
            std::snprintf(item, sizeof(item), "#%d:%d(%s%s%s\"%s\") ",
                          step, (int) tok,
                          is_ctrl ? "C" : "",
                          is_eog ? "E" : "",
                          nxt_txt ? "" : "A",
                          escape_bytes(piece, 12).c_str());
            tok_trace += item;
            trace_count++;
            if (trace_count == 12 || trace_count == 24) {
                dbg_logf(ANDROID_LOG_INFO, "toks: %s", tok_trace.c_str());
                tok_trace.clear();
            }
        };

        bool cancelled = false;
        bool stop = false;

        llama_token sampled = LLAMA_TOKEN_NULL;
        if (!(use_gen_audio || use_pipeline_text) || gen.next_is_text()) {
            if (!inspect_first_logits()) {
                abort_turn(err);
                return;
            }
            sampled = llama_sampler_sample(smpl.get(), lctx, -1);
            llama_sampler_accept(smpl.get(), sampled);
        }

        while (n_decoded < max_steps) {
            if (cancel_requested.load(std::memory_order_relaxed)) {
                cancelled = true;
                break;
            }

            if (use_gen_audio || use_pipeline_text) {
                const float * h_next = nullptr;
                int sg_rc = gen.step_gen(sampled, h_state.data(), &h_next, &stop);
                if (sg_rc != 0) {
                    if (cancel_requested.load()) {
                        cancelled = true;
                        break;
                    }
                    std::string last = get_last_llama_err();
                    err = "Audio/text step failed (rc=" + std::to_string(sg_rc) + ")" + (last.empty() ? "" : ": " + last);
                    break;
                }
                if (sampled != LLAMA_TOKEN_NULL) {
                    bool is_ctrl = llama_vocab_is_control(vocab, sampled);
                    bool is_eog  = llama_vocab_is_eog(vocab, sampled);
                    std::string p = token_to_piece(vocab, sampled);
                    trace_tok(n_decoded, sampled, gen.next_is_text(), p.empty() ? token_piece_raw(sampled) : p, is_ctrl, is_eog);
                    if (is_ctrl) n_ctrl_skipped++;
                    else if (p.empty()) n_empty_piece++;
                    else {
                        bool any_vis = false;
                        for (unsigned char c : p) {
                            if (c > 0x20) { any_vis = true; break; }
                        }
                        if (any_vis) n_vis_chars += (int32_t) p.size();
                        else n_ws_only++;
                    }
                    if (!stop && !p.empty()) {
                        think_parser.push(p, cb.on_text);
                    }
                } else if (trace_count < 24) {
                    trace_tok(n_decoded, -1, gen.next_is_text(), "NULL", false, false);
                }
                if (h_next) {
                    h_state.assign(h_next, h_next + n_embd);
                }
            } else {
                bool is_ctrl = llama_vocab_is_control(vocab, sampled);
                bool is_eog  = llama_vocab_is_eog(vocab, sampled);
                if (is_eog) {
                    trace_tok(n_decoded, sampled, true, token_piece_raw(sampled), is_ctrl, true);
                    stop = true;
                    break;
                }
                std::string p = token_to_piece(vocab, sampled);
                trace_tok(n_decoded, sampled, true, p.empty() ? token_piece_raw(sampled) : p, is_ctrl, false);
                if (is_ctrl) n_ctrl_skipped++;
                else if (p.empty()) n_empty_piece++;
                else {
                    bool any_vis = false;
                    for (unsigned char c : p) {
                        if (c > 0x20) { any_vis = true; break; }
                    }
                    if (any_vis) n_vis_chars += (int32_t) p.size();
                    else n_ws_only++;
                }
                if (!p.empty()) {
                    think_parser.push(p, cb.on_text);
                }
                if (!decode_tokens(&sampled, 1, true, err)) {
                    if (cancel_requested.load()) cancelled = true;
                    break;
                }
            }

            n_decoded++;

            bool ctx_full = (use_gen_audio || use_pipeline_text)
                ? (llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 2 >= cfg.n_ctx)
                : (n_past + 1 >= cfg.n_ctx);

            bool done = stop || cancelled || ctx_full || (n_decoded >= max_steps);
            if (use_gen_audio || use_pipeline_text) {
                if (done) {
                    gen.flush();
                }
                int32_t out_rate = caps.audio_out_rate;
                const char * data = nullptr;
                size_t data_len = 0;
                int64_t n_samples = 0;
                if (gen.get_output(&out_rate, &data, &data_len, &n_samples) == 0 && data_len > 0 && n_samples > 0) {
                    const float * pcm = reinterpret_cast<const float *>(data);
                    for (int64_t i = 0; i < n_samples; i++) {
                        if (!std::isfinite(pcm[i])) {
                            audio_nonfinite++;
                            break;
                        }
                    }
                    audio_chunks++;
                    audio_samples_total += n_samples;
                    if (!got_first_audio) {
                        got_first_audio = true;
                        stats.ttfa_ms = (float) ms_since(turn_start);
                    }
                    if (cb.on_audio && !cancel_requested.load()) {
                        cb.on_audio(pcm, (int32_t) n_samples, out_rate);
                    }
                }
            }

            if (done) break;

            // Sample next token if the pipeline expects a text token
            if (use_gen_audio || use_pipeline_text) {
                if (gen.next_is_text()) {
                    if (!checked_first_logits && !inspect_first_logits()) {
                        break;
                    }
                    sampled = llama_sampler_sample(smpl.get(), lctx, -1);
                    llama_sampler_accept(smpl.get(), sampled);
                } else {
                    sampled = LLAMA_TOKEN_NULL;
                }
            } else {
                sampled = llama_sampler_sample(smpl.get(), lctx, -1);
                llama_sampler_accept(smpl.get(), sampled);
            }

            // Emit live stats every 12 steps (cuts /proc/self/statm + JNI overhead in half)
            if (cb.on_stats && (n_decoded % 12 == 0)) {
                double elapsed_ms = std::max(1.0, ms_since(gen_start));
                stats.decode_tok_s = (float) ((n_decoded * 1000.0) / elapsed_ms);
                stats.n_decoded = n_decoded;
                stats.n_past = (use_gen_audio || use_pipeline_text)
                    ? llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 1
                    : n_past;
                stats.n_ctx = cfg.n_ctx;
                stats.rss_mb = (float) CpuTopology::get_rss_mb();
                cb.on_stats(stats);
            }
        }

        if (!tok_trace.empty()) {
            dbg_logf(ANDROID_LOG_INFO, "toks: %s", tok_trace.c_str());
        }

        think_parser.flush(cb.on_text);

        if (use_gen_audio || use_pipeline_text) {
            n_past = llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 1;
        }
        need_assistant_footer = true;
        turn_open = false;
        n_turns++;

        double total_gen_ms = std::max(1.0, ms_since(gen_start));
        stats.decode_tok_s = (float) ((n_decoded * 1000.0) / total_gen_ms);
        stats.n_decoded = n_decoded;
        stats.n_past = n_past;
        stats.n_ctx = cfg.n_ctx;
        stats.rss_mb = (float) CpuTopology::get_rss_mb();

        dbg_logf(err.empty() ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR,
                 "TURN END steps=%d/%d stop=%d cancel=%d %.1ftok/s pre=%.1f ttfa=%.0fms vis_bytes=%d ws=%d ctrl=%d empty=%d audio=%dch/%llds(nf=%d) err=\"%s\"",
                 n_decoded, max_steps, stop ? 1 : 0, cancelled ? 1 : 0,
                 stats.decode_tok_s, stats.prefill_tok_s, stats.ttfa_ms,
                 n_vis_chars, n_ws_only, n_ctrl_skipped, n_empty_piece,
                 audio_chunks, (long long) audio_samples_total, audio_nonfinite,
                 err.c_str());

        if (cb.on_stats) cb.on_stats(stats);
        if (cb.on_done)  cb.on_done(cancelled, err);
    }
};

// ---------------------------------------------------------------------------
// Public Lfm3Engine methods
// ---------------------------------------------------------------------------

namespace {

std::once_flag g_backend_init_once;

void ensure_backend_init() {
    std::call_once(g_backend_init_once, []() {
        const int mode = g_vulkan_compat_mode.load();
        apply_vulkan_env(mode);
        llama_log_set(ggml_android_log, nullptr);
        mtmd_helper_log_set(ggml_android_log, nullptr);
        dbg_logf(ANDROID_LOG_INFO, "llama_backend_init (vulkan_compat_mode=%d)", mode);
        try {
            llama_backend_init();
            g_backend_inited.store(true);
        } catch (const std::exception & e) {
            dbg_logf(ANDROID_LOG_ERROR, "llama_backend_init exception: %s", e.what());
        } catch (...) {
            dbg_logf(ANDROID_LOG_ERROR, "llama_backend_init unknown exception");
        }
    });
}

} // namespace

Lfm3Engine::Lfm3Engine() : impl_(new Impl()) {
    impl_->topo = CpuTopology::detect();
    // Do NOT call llama_backend_init() here: static global init runs on the Android UI thread
    // during System.loadLibrary(), where Vulkan driver initialization can stall or black-screen launch.
}

Lfm3Engine::~Lfm3Engine() {
    unload();
    delete impl_;
}

bool Lfm3Engine::load(const LoadConfig & cfg, std::string & err, const std::function<void(float)> & progress_cb) {
    ensure_backend_init();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    clear_last_llama_err();

    if (cfg.model_path.empty()) {
        err = "Model path is empty";
        return false;
    }

    const std::string gpu_name = detect_gpu_name();
    const bool gpu_available = !gpu_name.empty();

    LoadConfig effective = cfg;
    // Quantized K/V caches (Q4_0 / Q8_0) strictly require Flash Attention in llama.cpp.
    if (effective.kv_type != KvCacheType::F16) {
        effective.flash_attn = true;
    }
    // Clamp ubatch at >=16K context so Flash Attention scratch memory stays compact on mobile RAM.
    if (effective.n_ctx >= 16384 && effective.n_ubatch > 128) {
        effective.n_ubatch = 128;
    }
    effective.n_ctx = std::max(512, effective.n_ctx);
    effective.n_batch = std::max(64, std::min(effective.n_batch, effective.n_ctx));
    effective.n_ubatch = std::max(64, std::min(effective.n_ubatch, effective.n_batch));

    bool want_gpu = effective.use_gpu && effective.n_gpu_layers > 0 && gpu_available;
    std::string gpu_note;
    if (effective.use_gpu && effective.n_gpu_layers > 0 && !gpu_available) {
        gpu_note = "No Vulkan GPU detected; running on CPU (KleidiAI).";
    }
    if (!want_gpu) {
        effective.use_gpu = false;
        effective.n_gpu_layers = 0;
    }

    const bool reuse_weights =
        impl_->model != nullptr &&
        impl_->cfg.model_path == effective.model_path &&
        impl_->cfg.mmproj_path == effective.mmproj_path &&
        impl_->cfg.use_mmap == effective.use_mmap &&
        impl_->cfg.use_gpu == effective.use_gpu &&
        impl_->cfg.n_gpu_layers == effective.n_gpu_layers;

    if (!reuse_weights) {
        unload();
    } else {
        // Fast path: keep model + mmproj in RAM/VRAM and only rebuild context + threadpools + gen pipeline!
        impl_->loaded.store(false);
        impl_->cancel_requested.store(true);
        impl_->stream.reset();
        impl_->gen.ctx.reset();
        impl_->resampler.reset();
        if (impl_->lctx) {
            llama_detach_threadpool(impl_->lctx);
            llama_free(impl_->lctx);
            impl_->lctx = nullptr;
        }
        if (impl_->pool_decode) {
            ggml_threadpool_free(impl_->pool_decode);
            impl_->pool_decode = nullptr;
        }
        if (impl_->pool_batch) {
            ggml_threadpool_free(impl_->pool_batch);
            impl_->pool_batch = nullptr;
        }
    }

    impl_->cfg = effective;
    impl_->cancel_requested.store(false);

    dbg_logf(ANDROID_LOG_INFO,
             "Loading Aya/LFM3 (reuse=%d gpu=%d/%d kv_gpu=%d compat=%d [%s]): %s (mmproj: %s) ctx=%d batch=%d/%d kv=%d fa=%d t=%d/%d cpu=[%s]",
             reuse_weights ? 1 : 0, want_gpu ? 1 : 0, effective.n_gpu_layers,
             (want_gpu && effective.offload_kqv) ? 1 : 0,
             g_vulkan_compat_mode.load(),
             gpu_available ? gpu_name.c_str() : "none",
             effective.model_path.c_str(), effective.mmproj_path.c_str(),
             effective.n_ctx, effective.n_batch, effective.n_ubatch,
             (int) effective.kv_type, effective.flash_attn ? 1 : 0,
             effective.n_threads, effective.n_threads_batch,
             impl_->topo.summary.c_str());

    auto load_backbone = [&](bool try_gpu) -> bool {
        try {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers    = try_gpu ? effective.n_gpu_layers : 0;
            mparams.load_mode       = effective.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
            // Avoid CPU KleidiAI extra buffer types hijacking/interfering with Vulkan GPU tensors.
            mparams.use_extra_bufts = !try_gpu;
            mparams.check_tensors   = false;

            LoadProgressState prog_model{ progress_cb, 0.0f, effective.mmproj_path.empty() ? 0.90f : 0.65f };
            mparams.progress_callback = llama_progress_trampoline;
            mparams.progress_callback_user_data = &prog_model;

            impl_->model = llama_model_load_from_file(effective.model_path.c_str(), mparams);
            return impl_->model != nullptr;
        } catch (const std::exception & e) {
            dbg_logf(ANDROID_LOG_ERROR, "load_backbone exception (gpu=%d): %s", try_gpu ? 1 : 0, e.what());
            std::lock_guard<std::mutex> lk(g_err_mutex);
            g_last_llama_err = e.what();
            impl_->model = nullptr;
            return false;
        } catch (...) {
            dbg_logf(ANDROID_LOG_ERROR, "load_backbone unknown exception (gpu=%d)", try_gpu ? 1 : 0);
            std::lock_guard<std::mutex> lk(g_err_mutex);
            g_last_llama_err = "Unknown native exception while loading model";
            impl_->model = nullptr;
            return false;
        }
    };

    // 1. Load backbone model (Vulkan GPU offload with automatic CPU + KleidiAI fallback)
    if (!reuse_weights) {
        if (!load_backbone(want_gpu)) {
            std::string detail = get_last_llama_err();
            if (want_gpu) {
                dbg_logf(ANDROID_LOG_WARN, "GPU load failed (%s); falling back to CPU + KleidiAI", detail.c_str());
                clear_last_llama_err();
                want_gpu = false;
                effective.use_gpu = false;
                effective.n_gpu_layers = 0;
                effective.offload_kqv = false;
                impl_->cfg = effective;
                gpu_note = "Vulkan GPU load failed; fell back to CPU." + (detail.empty() ? "" : " (" + detail + ")");
                if (!load_backbone(false)) {
                    std::string cpu_detail = get_last_llama_err();
                    err = "Failed to load model GGUF." + (cpu_detail.empty() ? "" : " " + cpu_detail);
                    return false;
                }
            } else {
                err = "Failed to load model GGUF." + (detail.empty() ? "" : " " + detail);
                return false;
            }
        }
        impl_->vocab = llama_model_get_vocab(impl_->model);
    } else if (progress_cb) {
        progress_cb(0.55f);
    }

    // Clamp context to model's trained maximum only if model reports a valid smaller limit
    const int32_t n_ctx_train = llama_model_n_ctx_train(impl_->model);
    std::string ctx_note;
    if (n_ctx_train >= 512 && effective.n_ctx > n_ctx_train) {
        ctx_note = "Context clamped to model max (" + std::to_string(n_ctx_train) + " tokens).";
        effective.n_ctx = n_ctx_train;
        impl_->cfg.n_ctx = effective.n_ctx;
    }

    // 2. Create inference context with quantized KV cache + Flash Attention
    auto make_cparams = [&](int32_t ubatch_override, bool use_gpu_kv) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = (uint32_t) effective.n_ctx;
        cparams.n_batch         = (uint32_t) effective.n_batch;
        cparams.n_ubatch        = (uint32_t) std::max(64, std::min(ubatch_override, effective.n_batch));
        cparams.n_seq_max       = 1;
        cparams.n_threads       = std::max(1, effective.n_threads);
        cparams.n_threads_batch = std::max(1, effective.n_threads_batch);
        cparams.flash_attn_type = effective.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.type_k          = map_kv_type(effective.kv_type);
        cparams.type_v          = map_kv_type(effective.kv_type);
        cparams.embeddings      = true;
        cparams.offload_kqv     = use_gpu_kv;
        cparams.kv_unified      = true;
        cparams.no_perf         = true;
        cparams.abort_callback  = abort_trampoline;
        cparams.abort_callback_data = &impl_->cancel_requested;
        return cparams;
    };

    auto try_init_ctx = [&](bool use_gpu_kv, llama_context_params & out_cparams) -> bool {
        auto safe_init = [&](const llama_context_params & p) -> llama_context * {
            try {
                return llama_init_from_model(impl_->model, p);
            } catch (const std::exception & e) {
                dbg_logf(ANDROID_LOG_ERROR, "llama_init_from_model exception (gpu_kv=%d): %s", use_gpu_kv ? 1 : 0, e.what());
                std::lock_guard<std::mutex> lk(g_err_mutex);
                g_last_llama_err = e.what();
                return nullptr;
            } catch (...) {
                dbg_logf(ANDROID_LOG_ERROR, "llama_init_from_model unknown exception (gpu_kv=%d)", use_gpu_kv ? 1 : 0);
                std::lock_guard<std::mutex> lk(g_err_mutex);
                g_last_llama_err = "Unknown native exception while creating context";
                return nullptr;
            }
        };
        out_cparams = make_cparams(effective.n_ubatch, use_gpu_kv);
        impl_->lctx = safe_init(out_cparams);
        if (!impl_->lctx && effective.n_ubatch > 128) {
            dbg_logf(ANDROID_LOG_WARN, "llama_init_from_model failed at ubatch=%d (gpu_kv=%d), retrying ubatch=128", effective.n_ubatch, use_gpu_kv ? 1 : 0);
            clear_last_llama_err();
            effective.n_ubatch = 128;
            impl_->cfg.n_ubatch = 128;
            out_cparams = make_cparams(128, use_gpu_kv);
            impl_->lctx = safe_init(out_cparams);
        }
        if (!impl_->lctx && effective.n_ubatch > 64) {
            dbg_logf(ANDROID_LOG_WARN, "llama_init_from_model failed at ubatch=128 (gpu_kv=%d), retrying ubatch=64", use_gpu_kv ? 1 : 0);
            clear_last_llama_err();
            effective.n_ubatch = 64;
            impl_->cfg.n_ubatch = 64;
            out_cparams = make_cparams(64, use_gpu_kv);
            impl_->lctx = safe_init(out_cparams);
        }
        return impl_->lctx != nullptr;
    };

    llama_context_params cparams{};
    bool try_gpu_kv = want_gpu && effective.offload_kqv;
    if (!try_init_ctx(try_gpu_kv, cparams) && try_gpu_kv) {
        std::string kv_err = get_last_llama_err();
        dbg_logf(ANDROID_LOG_WARN, "GPU KV init failed (%s); retrying with CPU KV (offload_kqv=false)", kv_err.c_str());
        clear_last_llama_err();
        effective.offload_kqv = false;
        impl_->cfg.offload_kqv = false;
        try_gpu_kv = false;
        gpu_note = "GPU KV init failed; using CPU KV cache.";
        try_init_ctx(false, cparams);
    }
    if (!impl_->lctx && want_gpu) {
        std::string gpu_err = get_last_llama_err();
        dbg_logf(ANDROID_LOG_WARN, "Vulkan context init failed (%s); retrying full CPU fallback", gpu_err.c_str());
        clear_last_llama_err();
        // Reload weights cleanly on CPU to avoid leaving GPU buffers active
        if (impl_->model) {
            llama_model_free(impl_->model);
            impl_->model = nullptr;
            impl_->vocab = nullptr;
        }
        want_gpu = false;
        effective.use_gpu = false;
        effective.n_gpu_layers = 0;
        effective.offload_kqv = false;
        impl_->cfg = effective;
        gpu_note = "Vulkan init failed; fell back to CPU." + (gpu_err.empty() ? "" : " (" + gpu_err + ")");
        if (load_backbone(false)) {
            impl_->vocab = llama_model_get_vocab(impl_->model);
            try_init_ctx(false, cparams);
        }
    }
    if (!impl_->lctx) {
        std::string detail = get_last_llama_err();
        err = "Failed to allocate " + std::to_string(effective.n_ctx) + " context with " +
              std::string(effective.kv_type == KvCacheType::Q4_0 ? "Q4_0" :
                          effective.kv_type == KvCacheType::Q8_0 ? "Q8_0" : "F16") + " KV." +
              (detail.empty() ? " Try Q4_0 KV cache or smaller context." : " (" + detail + ")");
        dbg_logf(ANDROID_LOG_ERROR, "Context alloc failed: %s", err.c_str());
        if (!reuse_weights && impl_->model) {
            llama_model_free(impl_->model);
            impl_->model = nullptr;
            impl_->vocab = nullptr;
        }
        return false;
    }

    // 3. Attach pinned big-core threadpools tuned dynamically to the device's fastest CPU cluster
    CpuTopology::elevate_current_thread(-10);
    auto p_dec = impl_->topo.make_pool_params(effective.n_threads, effective.poll_level, effective.pin_cores);
    auto p_bat = impl_->topo.make_pool_params(effective.n_threads_batch, effective.poll_level, effective.pin_cores);
    impl_->pool_decode = ggml_threadpool_new(&p_dec);
    impl_->pool_batch  = ggml_threadpool_new(&p_bat);
    if (impl_->pool_decode && impl_->pool_batch) {
        llama_attach_threadpool(impl_->lctx, impl_->pool_decode, impl_->pool_batch);
    }

    // 4. Load multimodal projector + LiquidCodec decoder (mmproj-*.gguf)
    // Keep mtmd/LiquidCodec on CPU to avoid Vulkan driver glitches & dispatch latency on tiny codec steps.
    if (!effective.mmproj_path.empty()) {
        if (!reuse_weights || !impl_->mctx) {
            mtmd_context_params mtp = mtmd_context_params_default();
            mtp.use_gpu          = false;
            mtp.n_threads        = std::max(1, effective.n_threads);
            mtp.print_timings    = false;
            mtp.warmup           = false;
            mtp.flash_attn_type  = cparams.flash_attn_type;
            LoadProgressState prog_mm{ progress_cb, 0.65f, 0.30f };
            mtp.progress_callback = llama_progress_trampoline;
            mtp.progress_callback_user_data = &prog_mm;

            impl_->mctx = mtmd_init_from_file(effective.mmproj_path.c_str(), impl_->model, mtp);
        }
        if (!impl_->mctx) {
            dbg_logf(ANDROID_LOG_WARN, "mmproj failed to load; continuing in text-only mode");
            err = "Warning: mmproj failed to load (" + effective.mmproj_path + "). Check matching quant/model.";
        } else {
            auto ginfo = mtmd_gen_audio_get_info(impl_->mctx);
            if (ginfo.type != MTMD_GEN_AUDIO_TYPE_NONE) {
                impl_->gen.init(impl_->lctx, impl_->mctx);
                dbg_logf(ANDROID_LOG_INFO, "mtmd gen_audio init type=%d rate=%d valid=%d",
                         (int) ginfo.type, ginfo.sample_rate, impl_->gen.valid() ? 1 : 0);
            }
        }
    }
    if (err.empty()) {
        if (!gpu_note.empty()) err = gpu_note;
        else if (!ctx_note.empty()) err = ctx_note;
    }

    // 5. Inspect capabilities & sync actual padded n_ctx
    ModelCapabilities caps;
    caps.loaded = true;
    caps.using_gpu = want_gpu;
    caps.gpu_available = gpu_available;
    caps.gpu_name = gpu_name;
    caps.n_ctx = (int32_t) llama_n_ctx(impl_->lctx);
    impl_->cfg.n_ctx = caps.n_ctx;
    caps.n_ctx_train = n_ctx_train;

    char desc_buf[256] = {};
    llama_model_desc(impl_->model, desc_buf, sizeof(desc_buf));
    caps.model_desc = desc_buf;
    caps.cpu_info   = impl_->topo.summary;
    caps.simd_info  = CpuTopology::cpu_features_summary();

    std::string lower_path = to_lower(effective.model_path);
    caps.is_omni = (lower_path.find("omni") != std::string::npos);

    const char * tmpl = llama_model_chat_template(impl_->model, nullptr);
    std::string tmpl_str = tmpl ? tmpl : "";
    bool has_think_tmpl = (tmpl_str.find("enable_thinking") != std::string::npos ||
                           tmpl_str.find("<think>") != std::string::npos);
    caps.supports_thinking = has_think_tmpl && !caps.is_omni;

    if (impl_->mctx) {
        caps.has_audio_in  = mtmd_support_audio(impl_->mctx);
        caps.has_vision    = mtmd_support_vision(impl_->mctx);
        caps.audio_in_rate = std::max(8000, mtmd_get_audio_sample_rate(impl_->mctx));
        auto ginfo = mtmd_gen_audio_get_info(impl_->mctx);
        caps.has_audio_out = (ginfo.type != MTMD_GEN_AUDIO_TYPE_NONE) && impl_->gen.valid();
        if (caps.has_audio_out) {
            caps.audio_out_rate = ginfo.sample_rate > 0 ? ginfo.sample_rate : 24000;
        }
    }
    impl_->caps = caps;
    impl_->reset_internal();
    impl_->loaded.store(true);

    if (progress_cb) progress_cb(1.0f);
    dbg_logf(ANDROID_LOG_INFO,
             "Loaded OK: desc=%s gpu=%d(%s) kv_gpu=%d compat=%d ctx=%d/%d ubatch=%d kv=%d fa=%d audio_in=%d(%dHz) audio_out=%d(%dHz) vis=%d think=%d omni=%d rss=%.1fMB simd=[%s]",
             caps.model_desc.c_str(), caps.using_gpu ? 1 : 0,
             caps.gpu_name.empty() ? "none" : caps.gpu_name.c_str(),
             (caps.using_gpu && effective.offload_kqv) ? 1 : 0,
             g_vulkan_compat_mode.load(),
             caps.n_ctx, caps.n_ctx_train, effective.n_ubatch, (int) effective.kv_type,
             effective.flash_attn ? 1 : 0,
             caps.has_audio_in, caps.audio_in_rate,
             caps.has_audio_out, caps.audio_out_rate,
             caps.has_vision, caps.supports_thinking,
             caps.is_omni, CpuTopology::get_rss_mb(), caps.simd_info.c_str());
    return true;
}

std::string Lfm3Engine::detect_gpu_name() {
    ensure_backend_init();
    try {
        const size_t count = ggml_backend_dev_count();
        for (size_t i = 0; i < count; i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) continue;
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                const char * desc = ggml_backend_dev_description(dev);
                if (desc && desc[0] != '\0') return std::string(desc);
                const char * name = ggml_backend_dev_name(dev);
                if (name && name[0] != '\0') return std::string(name);
                return "Vulkan GPU";
            }
        }
    } catch (const std::exception & e) {
        dbg_logf(ANDROID_LOG_WARN, "detect_gpu_name exception: %s", e.what());
    } catch (...) {
        dbg_logf(ANDROID_LOG_WARN, "detect_gpu_name unknown exception");
    }
    return "";
}

void Lfm3Engine::set_vulkan_compat_mode(int mode) {
    const int clamped = std::max(0, std::min(3, mode));
    g_vulkan_compat_mode.store(clamped);
    if (!g_backend_inited.load()) {
        apply_vulkan_env(clamped);
        dbg_logf(ANDROID_LOG_INFO, "Vulkan compat mode set before init: %d", clamped);
    } else {
        dbg_logf(ANDROID_LOG_WARN, "Vulkan compat mode=%d requested after init (restart app to apply)", clamped);
    }
}

namespace {

struct NanProbeState {
    int32_t nodes_checked = 0;
    bool    found = false;
    std::string report;
    std::vector<uint8_t> scratch;
};

std::string fmt_tensor_brief(const ggml_tensor * t) {
    if (!t) return "null";
    const char * bname = t->buffer ? ggml_backend_buffer_name(t->buffer) : "none";
    const char * name = (t->name[0] != '\0') ? t->name : "(unnamed)";
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s [op=%s type=%s buf=%s ne=%lldx%lldx%lldx%lld]",
                  name, ggml_op_name(t->op), ggml_type_name(t->type), bname,
                  (long long) t->ne[0], (long long) t->ne[1],
                  (long long) t->ne[2], (long long) t->ne[3]);
    return buf;
}

bool nan_probe_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<NanProbeState *>(user_data);
    if (!st || !t) return false;
    if (st->found) return false;
    if (ask) {
        if (t->op == GGML_OP_NONE) return false;
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) return false;
        return true;
    }
    if (!t->data || !t->buffer) return true;
    const size_t nbytes = ggml_nbytes(t);
    const int64_t ne = ggml_nelements(t);
    if (ne <= 0 || nbytes == 0 || nbytes > (16u * 1024u * 1024u)) return true;

    if (st->scratch.size() < nbytes) st->scratch.resize(nbytes);
    ggml_backend_tensor_get(t, st->scratch.data(), 0, nbytes);

    int64_t n_nan = 0, n_inf = 0;
    if (t->type == GGML_TYPE_F32) {
        const float * f = reinterpret_cast<const float *>(st->scratch.data());
        const int64_t count = std::min(ne, (int64_t) (nbytes / sizeof(float)));
        for (int64_t i = 0; i < count; i++) {
            if (std::isnan(f[i])) n_nan++;
            else if (std::isinf(f[i])) n_inf++;
        }
    } else if (t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * h = reinterpret_cast<const ggml_fp16_t *>(st->scratch.data());
        const int64_t count = std::min(ne, (int64_t) (nbytes / sizeof(ggml_fp16_t)));
        for (int64_t i = 0; i < count; i++) {
            float v = ggml_fp16_to_fp32(h[i]);
            if (std::isnan(v)) n_nan++;
            else if (std::isinf(v)) n_inf++;
        }
    }
    st->nodes_checked++;
    if (n_nan > 0 || n_inf > 0) {
        st->found = true;
        std::ostringstream oss;
        oss << "FIRST NAN/INF at node #" << st->nodes_checked << ":\n  " << fmt_tensor_brief(t)
            << "\n  nan=" << n_nan << " inf=" << n_inf << " of " << ne;
        for (int i = 0; i < 3; i++) {
            if (t->src[i]) {
                oss << "\n  src" << i << ": " << fmt_tensor_brief(t->src[i]);
            }
        }
        st->report = oss.str();
        return false; // stop graph immediately
    }
    return true;
}

} // namespace

std::string Lfm3Engine::probe_nan_op(const LoadConfig & cfg) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->model || !impl_->vocab) {
        return "Model is not loaded yet. Load the model first, then tap Find NaN Op.";
    }
    const bool want_gpu = cfg.use_gpu && cfg.n_gpu_layers > 0 && impl_->caps.gpu_available;
    const bool use_gpu_kv = want_gpu && cfg.offload_kqv;
    const bool use_fa = (cfg.kv_type != KvCacheType::F16) ? true : cfg.flash_attn;

    dbg_logf(ANDROID_LOG_INFO,
             "NAN PROBE START gpu=%d kv_gpu=%d kv=%d fa=%d compat=%d",
             want_gpu ? 1 : 0, use_gpu_kv ? 1 : 0, (int) cfg.kv_type,
             use_fa ? 1 : 0, g_vulkan_compat_mode.load());

    NanProbeState st;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 512;
    cp.n_batch           = 64;
    cp.n_ubatch          = 64;
    cp.n_seq_max         = 1;
    cp.n_threads         = std::max(1, cfg.n_threads);
    cp.n_threads_batch   = std::max(1, cfg.n_threads_batch);
    cp.flash_attn_type   = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k            = map_kv_type(cfg.kv_type);
    cp.type_v            = map_kv_type(cfg.kv_type);
    cp.embeddings        = true;
    cp.offload_kqv       = use_gpu_kv;
    cp.kv_unified        = true;
    cp.no_perf           = true;
    cp.cb_eval           = nan_probe_cb;
    cp.cb_eval_user_data = &st;

    llama_context * pctx = nullptr;
    try {
        pctx = llama_init_from_model(impl_->model, cp);
    } catch (const std::exception & e) {
        std::string msg = std::string("NaN probe context init threw: ") + e.what();
        dbg_logf(ANDROID_LOG_ERROR, "%s", msg.c_str());
        return msg;
    } catch (...) {
        dbg_logf(ANDROID_LOG_ERROR, "NaN probe context init threw unknown exception");
        return "NaN probe context init failed (unknown exception).";
    }
    if (!pctx) {
        std::string msg = "NaN probe failed to allocate 512-ctx side context: " + get_last_llama_err();
        dbg_logf(ANDROID_LOG_ERROR, "%s", msg.c_str());
        return msg;
    }

    auto toks = tokenize_str(impl_->vocab, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", true);
    llama_batch_ext * batch = llama_batch_ext_init(pctx);
    int32_t rc = -1;
    if (batch && !toks.empty()) {
        for (size_t i = 0; i < toks.size(); i++) {
            int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            llama_pos pos = (llama_pos) i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (i + 1 == toks.size()) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        rc = llama_process(pctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }
    if (batch) llama_batch_ext_free(batch);

    std::string out;
    if (st.found) {
        out = st.report;
        dbg_logf(ANDROID_LOG_ERROR, "%s", out.c_str());
    } else if (rc != 0) {
        std::ostringstream oss;
        oss << "NaN probe decode ended with rc=" << rc << " after checking "
            << st.nodes_checked << " nodes. last_err=" << get_last_llama_err();
        out = oss.str();
        dbg_logf(ANDROID_LOG_WARN, "%s", out.c_str());
    } else {
        std::ostringstream oss;
        oss << "NO NaN found across " << st.nodes_checked
            << " nodes when run individually with cb_eval (gpu=" << (want_gpu ? 1 : 0)
            << " kv_gpu=" << (use_gpu_kv ? 1 : 0) << " kv=" << (int) cfg.kv_type
            << " fa=" << (use_fa ? 1 : 0) << ")."
            << "\nThis strongly indicates a Vulkan op FUSION or GRAPH_OPTIMIZE bug (try Compat: No Fusion)!";
        out = oss.str();
        dbg_logf(ANDROID_LOG_INFO, "%s", out.c_str());
    }
    llama_free(pctx);
    return out;
}

std::string Lfm3Engine::get_debug_log() {
    std::lock_guard<std::mutex> lk(g_dbg_mutex);
    if (g_dbg_lines.empty()) {
        return "(debug log is empty)";
    }
    std::string out;
    out.reserve(g_dbg_lines.size() * 96);
    for (const auto & line : g_dbg_lines) {
        out += line;
        out.push_back('\n');
    }
    return out;
}

void Lfm3Engine::clear_debug_log() {
    std::lock_guard<std::mutex> lk(g_dbg_mutex);
    g_dbg_lines.clear();
}

void Lfm3Engine::unload() {
    impl_->loaded.store(false);
    impl_->cancel_requested.store(true);
    impl_->stream.reset();
    impl_->gen.ctx.reset();
    impl_->resampler.reset();
    impl_->clear_pending_img_locked();
    if (impl_->mctx) {
        mtmd_free(impl_->mctx);
        impl_->mctx = nullptr;
    }
    if (impl_->lctx) {
        llama_detach_threadpool(impl_->lctx);
        llama_free(impl_->lctx);
        impl_->lctx = nullptr;
    }
    if (impl_->pool_decode) {
        ggml_threadpool_free(impl_->pool_decode);
        impl_->pool_decode = nullptr;
    }
    if (impl_->pool_batch) {
        ggml_threadpool_free(impl_->pool_batch);
        impl_->pool_batch = nullptr;
    }
    if (impl_->model) {
        llama_model_free(impl_->model);
        impl_->model = nullptr;
    }
    impl_->vocab = nullptr;
    impl_->caps = {};
    impl_->n_past = 0;
    impl_->n_turns = 0;
    impl_->turn_open = false;
    impl_->need_assistant_footer = false;
    impl_->cancel_requested.store(false);
}

bool Lfm3Engine::is_loaded() const {
    return impl_->loaded.load();
}

ModelCapabilities Lfm3Engine::get_capabilities() const {
    return impl_->caps;
}

TurnStats Lfm3Engine::get_live_stats() const {
    TurnStats s = impl_->stats;
    s.rss_mb = (float) CpuTopology::get_rss_mb();
    return s;
}

void Lfm3Engine::reset_conversation() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->reset_internal();
}

void Lfm3Engine::request_cancel() {
    impl_->cancel_requested.store(true, std::memory_order_relaxed);
}

bool Lfm3Engine::set_pending_image_rgb(const uint8_t * rgb24, int32_t width, int32_t height, std::string & err) {
    if (!rgb24 || width <= 0 || height <= 0) {
        err = "Invalid image dimensions.";
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->loaded.load()) {
        err = "Load Aya Omni (Voice + Vision) first.";
        return false;
    }
    if (!impl_->caps.has_vision) {
        err = "Loaded model does not support vision. Select Aya Omni (Voice + Vision) in Settings.";
        return false;
    }
    const size_t n_bytes = (size_t) width * (size_t) height * 3u;
    impl_->pending_img_rgb.assign(rgb24, rgb24 + n_bytes);
    impl_->pending_img_w = width;
    impl_->pending_img_h = height;
    impl_->has_pending_img.store(true, std::memory_order_relaxed);
    ALOGI("Queued pending camera frame: %dx%d (%zu bytes)", width, height, n_bytes);
    return true;
}

void Lfm3Engine::clear_pending_image() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->clear_pending_img_locked();
}

bool Lfm3Engine::has_pending_image() const {
    return impl_->has_pending_img.load(std::memory_order_relaxed);
}

bool Lfm3Engine::begin_voice_turn(const TurnParams & params, std::string & err) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->loaded.load() || !impl_->mctx || !impl_->caps.has_audio_in) {
        err = "Load an LFM3-Audio-2B or LFM3-Omni-2B model with matching mmproj for voice chat.";
        return false;
    }
    CpuTopology::elevate_current_thread(-10);
    impl_->cancel_requested.store(false);
    impl_->resume_pools();

    bool voice_out = (params.out_mode != OutputMode::TEXT) && impl_->caps.has_audio_out;
    if (!impl_->ensure_system_and_user_open(params, voice_out, err)) {
        impl_->pause_pools();
        return false;
    }
    // Attach queued camera/photo frame at the start of the user turn before streaming speech
    if (!impl_->eval_pending_image(err)) {
        impl_->pause_pools();
        return false;
    }
    if (!impl_->stream) {
        auto sp = mtmd_audio_stream_params_default();
        sp.step_ms = 320; // 320ms streaming chunks prefill while user speaks!
        impl_->stream.reset(mtmd_audio_stream_init(impl_->mctx, sp));
        if (!impl_->stream) {
            err = "Failed to initialize mtmd_audio_stream";
            impl_->pause_pools();
            return false;
        }
    }
    return true;
}

bool Lfm3Engine::push_voice_pcm(const float * pcm, int32_t n_samples, int32_t sample_rate, std::string & err) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->loaded.load() || !impl_->stream || !pcm || n_samples <= 0) {
        return true;
    }

    const float * feed_ptr = pcm;
    size_t feed_len = (size_t) n_samples;
    if (sample_rate != impl_->caps.audio_in_rate) {
        if (!impl_->resampler || impl_->last_in_rate != sample_rate) {
            impl_->resampler.reset(mtmd_helper_resampler_init(sample_rate, impl_->caps.audio_in_rate));
            impl_->last_in_rate = sample_rate;
        }
        if (impl_->resampler) {
            const float * resamp = nullptr;
            int64_t n_out = mtmd_helper_resampler_process(impl_->resampler.get(), pcm, (size_t) n_samples, &resamp);
            if (n_out <= 0 || !resamp) return true;
            feed_ptr = resamp;
            feed_len = (size_t) n_out;
        }
    }

    mtmd_audio_stream_push(impl_->stream.get(), feed_ptr, feed_len);
    return impl_->drain_audio_stream(err);
}

void Lfm3Engine::abort_voice_input() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stream.reset();
    impl_->pause_pools();
}

void Lfm3Engine::commit_voice_turn(const TurnParams & params, const EngineCallbacks & cb) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->loaded.load()) {
        if (cb.on_done) cb.on_done(false, "Model not loaded");
        return;
    }
    CpuTopology::elevate_current_thread(-10);
    impl_->cancel_requested.store(false);
    impl_->resume_pools();

    std::string err;
    if (impl_->stream) {
        mtmd_audio_stream_flush(impl_->stream.get(), true);
        if (!impl_->drain_audio_stream(err)) {
            impl_->stream.reset();
            impl_->pause_pools();
            if (cb.on_done) cb.on_done(false, err);
            return;
        }
        impl_->stream.reset();
    }

    // If user snapped a frame mid-utterance, encode it before closing the user turn
    if (!impl_->eval_pending_image(err)) {
        impl_->pause_pools();
        if (cb.on_done) cb.on_done(false, err);
        return;
    }

    auto user_end = tokenize_str(impl_->vocab, "<|im_end|>\n", true);
    if (!impl_->decode_tokens(user_end.data(), (int32_t) user_end.size(), false, err)) {
        impl_->pause_pools();
        if (cb.on_done) cb.on_done(false, err);
        return;
    }

    bool use_voice_out = (params.out_mode != OutputMode::TEXT) && impl_->caps.has_audio_out;
    impl_->generate_response(params, use_voice_out, cb);
    impl_->pause_pools();
}

void Lfm3Engine::run_text_turn(const std::string & user_text, const TurnParams & params, const EngineCallbacks & cb) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->loaded.load()) {
        if (cb.on_done) cb.on_done(false, "Model not loaded");
        return;
    }
    CpuTopology::elevate_current_thread(-10);
    impl_->cancel_requested.store(false);
    impl_->resume_pools();

    std::string err;
    bool use_voice_out = (params.out_mode != OutputMode::TEXT) && impl_->caps.has_audio_out;
    if (!impl_->ensure_system_and_user_open(params, use_voice_out, err)) {
        impl_->pause_pools();
        if (cb.on_done) cb.on_done(false, err);
        return;
    }

    if (!impl_->eval_pending_image(err)) {
        impl_->pause_pools();
        if (cb.on_done) cb.on_done(false, err);
        return;
    }

    std::string user_body = user_text + "<|im_end|>\n";
    auto toks = tokenize_str(impl_->vocab, user_body, true);
    if (!impl_->decode_tokens(toks.data(), (int32_t) toks.size(), false, err)) {
        impl_->pause_pools();
        if (cb.on_done) cb.on_done(false, err);
        return;
    }

    impl_->generate_response(params, use_voice_out, cb);
    impl_->pause_pools();
}

} // namespace lfm3
