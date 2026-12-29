#include "lfm3_engine.h"
#include "cpu_topology.h"

#include <jni.h>
#include <string>
#include <vector>

namespace {

lfm3::Lfm3Engine g_engine;
lfm3::EnergyVad  g_vad;

struct JniCallbackCtx {
    JNIEnv  * env;
    jobject   listener;
    jmethodID on_text;
    jmethodID on_audio;
    jmethodID on_stats;
    jmethodID on_done;
};

jbyteArray to_jbytes(JNIEnv * env, const std::string & s) {
    jbyteArray arr = env->NewByteArray((jsize) s.size());
    if (arr && !s.empty()) {
        env->SetByteArrayRegion(arr, 0, (jsize) s.size(), reinterpret_cast<const jbyte *>(s.data()));
    }
    return arr;
}

std::string from_jstring(JNIEnv * env, jstring s) {
    if (!s) return {};
    const char * chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

lfm3::EngineCallbacks make_callbacks(JniCallbackCtx & ctx) {
    lfm3::EngineCallbacks cb;
    cb.on_text = [&ctx](const std::string & text, bool is_thinking) {
        if (!ctx.listener || !ctx.on_text || text.empty()) return;
        jbyteArray bytes = to_jbytes(ctx.env, text);
        ctx.env->CallVoidMethod(ctx.listener, ctx.on_text, bytes, is_thinking ? JNI_TRUE : JNI_FALSE);
        ctx.env->DeleteLocalRef(bytes);
    };
    cb.on_audio = [&ctx](const float * pcm, int32_t n_samples, int32_t sample_rate) {
        if (!ctx.listener || !ctx.on_audio || !pcm || n_samples <= 0) return;
        jfloatArray arr = ctx.env->NewFloatArray(n_samples);
        if (arr) {
            ctx.env->SetFloatArrayRegion(arr, 0, n_samples, pcm);
            ctx.env->CallVoidMethod(ctx.listener, ctx.on_audio, arr, sample_rate);
            ctx.env->DeleteLocalRef(arr);
        }
    };
    cb.on_stats = [&ctx](const lfm3::TurnStats & s) {
        if (!ctx.listener || !ctx.on_stats) return;
        ctx.env->CallVoidMethod(ctx.listener, ctx.on_stats,
            s.prefill_tok_s, s.decode_tok_s, s.ttfa_ms, s.rss_mb, s.n_past, s.n_ctx, s.n_decoded);
    };
    cb.on_done = [&ctx](bool cancelled, const std::string & err) {
        if (!ctx.listener || !ctx.on_done) return;
        jbyteArray err_bytes = to_jbytes(ctx.env, err);
        ctx.env->CallVoidMethod(ctx.listener, ctx.on_done, cancelled ? JNI_TRUE : JNI_FALSE, err_bytes);
        ctx.env->DeleteLocalRef(err_bytes);
    };
    return cb;
}

JniCallbackCtx resolve_listener(JNIEnv * env, jobject listener) {
    JniCallbackCtx ctx{};
    ctx.env = env;
    ctx.listener = listener;
    if (!listener) return ctx;
    jclass cls = env->GetObjectClass(listener);
    ctx.on_text  = env->GetMethodID(cls, "onText",  "([BZ)V");
    ctx.on_audio = env->GetMethodID(cls, "onAudio", "([FI)V");
    ctx.on_stats = env->GetMethodID(cls, "onStats", "(FFFFIII)V");
    ctx.on_done  = env->GetMethodID(cls, "onDone",  "(Z[B)V");
    env->DeleteLocalRef(cls);
    return ctx;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_lfm3_live_NativeEngine_nativeDetectHardware(JNIEnv * env, jobject /*thiz*/) {
    auto topo = lfm3::CpuTopology::detect();
    std::string simd = lfm3::CpuTopology::cpu_features_summary();
    std::string gpu = lfm3::Lfm3Engine::detect_gpu_name();
    std::string out = topo.summary + " • " + simd;
    if (!gpu.empty()) {
        out += " • GPU: " + gpu;
    } else {
        out += " • GPU: none";
    }
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_lfm3_live_NativeEngine_nativeDetectGpu(JNIEnv * env, jobject /*thiz*/) {
    std::string gpu = lfm3::Lfm3Engine::detect_gpu_name();
    return env->NewStringUTF(gpu.c_str());
}

JNIEXPORT jfloat JNICALL
Java_com_lfm3_live_NativeEngine_nativeGetRssMb(JNIEnv * /*env*/, jobject /*thiz*/) {
    return (jfloat) lfm3::CpuTopology::get_rss_mb();
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeSetVulkanCompatMode(JNIEnv * /*env*/, jobject /*thiz*/, jint mode) {
    lfm3::Lfm3Engine::set_vulkan_compat_mode((int) mode);
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeProbeNanOp(
        JNIEnv * env, jobject /*thiz*/,
        jint n_threads, jint n_threads_batch,
        jint kv_type, jboolean flash_attn,
        jboolean use_gpu, jint n_gpu_layers,
        jboolean offload_kqv) {
    lfm3::LoadConfig cfg;
    cfg.n_threads       = n_threads;
    cfg.n_threads_batch = n_threads_batch;
    cfg.kv_type         = static_cast<lfm3::KvCacheType>(kv_type);
    cfg.flash_attn      = flash_attn == JNI_TRUE;
    cfg.use_gpu         = use_gpu == JNI_TRUE;
    cfg.n_gpu_layers    = n_gpu_layers;
    cfg.offload_kqv     = offload_kqv == JNI_TRUE;
    std::string report = g_engine.probe_nan_op(cfg);
    return to_jbytes(env, report);
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeGetDebugLog(JNIEnv * env, jobject /*thiz*/) {
    std::string log = lfm3::Lfm3Engine::get_debug_log();
    return to_jbytes(env, log);
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeClearDebugLog(JNIEnv * /*env*/, jobject /*thiz*/) {
    lfm3::Lfm3Engine::clear_debug_log();
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeLoad(
        JNIEnv * env, jobject /*thiz*/,
        jstring model_path, jstring mmproj_path,
        jint n_ctx, jint n_batch, jint n_ubatch,
        jint n_threads, jint n_threads_batch,
        jint kv_type, jboolean flash_attn,
        jboolean use_mmap, jboolean pin_cores,
        jint poll_level, jboolean use_gpu, jint n_gpu_layers,
        jboolean offload_kqv,
        jobject progress_listener) {

    lfm3::LoadConfig cfg;
    cfg.model_path      = from_jstring(env, model_path);
    cfg.mmproj_path     = from_jstring(env, mmproj_path);
    cfg.n_ctx           = n_ctx;
    cfg.n_batch         = n_batch;
    cfg.n_ubatch        = n_ubatch;
    cfg.n_threads       = n_threads;
    cfg.n_threads_batch = n_threads_batch;
    cfg.kv_type         = static_cast<lfm3::KvCacheType>(kv_type);
    cfg.flash_attn      = flash_attn == JNI_TRUE;
    cfg.use_mmap        = use_mmap == JNI_TRUE;
    cfg.pin_cores       = pin_cores == JNI_TRUE;
    cfg.poll_level      = (uint32_t) (poll_level > 0 ? poll_level : 0);
    cfg.use_gpu         = use_gpu == JNI_TRUE;
    cfg.n_gpu_layers    = n_gpu_layers;
    cfg.offload_kqv     = offload_kqv == JNI_TRUE;

    jmethodID prog_mid = nullptr;
    jclass prog_cls = nullptr;
    if (progress_listener) {
        prog_cls = env->GetObjectClass(progress_listener);
        prog_mid = env->GetMethodID(prog_cls, "onProgress", "(F)V");
    }

    std::string err;
    bool ok = g_engine.load(cfg, err, [&](float p) {
        if (progress_listener && prog_mid) {
            env->CallVoidMethod(progress_listener, prog_mid, p);
        }
    });

    if (prog_cls) env->DeleteLocalRef(prog_cls);

    if (!ok) {
        return to_jbytes(env, "ERR:" + err);
    }
    if (!err.empty()) {
        return to_jbytes(env, "WARN:" + err);
    }
    return to_jbytes(env, "OK");
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeUnload(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_engine.unload();
}

JNIEXPORT jboolean JNICALL
Java_com_lfm3_live_NativeEngine_nativeIsLoaded(JNIEnv * /*env*/, jobject /*thiz*/) {
    return g_engine.is_loaded() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jintArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeGetCapsFlags(JNIEnv * env, jobject /*thiz*/) {
    auto c = g_engine.get_capabilities();
    jint vals[11] = {
        c.loaded ? 1 : 0,
        c.has_audio_in ? 1 : 0,
        c.has_audio_out ? 1 : 0,
        c.has_vision ? 1 : 0,
        c.supports_thinking ? 1 : 0,
        c.is_omni ? 1 : 0,
        c.audio_in_rate,
        c.audio_out_rate,
        c.n_ctx,
        c.using_gpu ? 1 : 0,
        c.gpu_available ? 1 : 0,
    };
    jintArray out = env->NewIntArray(11);
    env->SetIntArrayRegion(out, 0, 11, vals);
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_lfm3_live_NativeEngine_nativeGetModelDesc(JNIEnv * env, jobject /*thiz*/) {
    auto c = g_engine.get_capabilities();
    return env->NewStringUTF(c.model_desc.c_str());
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeResetConversation(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_engine.reset_conversation();
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeCancel(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_engine.request_cancel();
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeSetPendingImage(
        JNIEnv * env, jobject /*thiz*/,
        jbyteArray rgb24, jint width, jint height) {
    if (!rgb24 || width <= 0 || height <= 0) {
        return to_jbytes(env, "Invalid image frame");
    }
    const jsize expected = (jsize) ((int64_t) width * (int64_t) height * 3);
    const jsize len = env->GetArrayLength(rgb24);
    if (len < expected) {
        return to_jbytes(env, "Truncated RGB image buffer");
    }
    std::vector<uint8_t> buf((size_t) expected);
    env->GetByteArrayRegion(rgb24, 0, expected, reinterpret_cast<jbyte *>(buf.data()));
    std::string err;
    if (!g_engine.set_pending_image_rgb(buf.data(), width, height, err)) {
        return to_jbytes(env, err);
    }
    return nullptr;
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeClearPendingImage(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_engine.clear_pending_image();
}

JNIEXPORT jboolean JNICALL
Java_com_lfm3_live_NativeEngine_nativeHasPendingImage(JNIEnv * /*env*/, jobject /*thiz*/) {
    return g_engine.has_pending_image() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativeBeginVoiceTurn(
        JNIEnv * env, jobject /*thiz*/,
        jstring system_prompt, jstring voice, jstring language, jint out_mode) {
    lfm3::TurnParams tp;
    tp.system_prompt = from_jstring(env, system_prompt);
    tp.voice         = from_jstring(env, voice);
    tp.language      = from_jstring(env, language);
    tp.out_mode      = static_cast<lfm3::OutputMode>(out_mode);
    std::string err;
    if (!g_engine.begin_voice_turn(tp, err)) {
        return to_jbytes(env, err);
    }
    return nullptr;
}

JNIEXPORT jbyteArray JNICALL
Java_com_lfm3_live_NativeEngine_nativePushVoicePcm(
        JNIEnv * env, jobject /*thiz*/,
        jfloatArray pcm, jint n_samples, jint sample_rate) {
    if (!pcm || n_samples <= 0) return nullptr;
    std::vector<float> buf((size_t) n_samples);
    env->GetFloatArrayRegion(pcm, 0, n_samples, buf.data());
    std::string err;
    if (!g_engine.push_voice_pcm(buf.data(), n_samples, sample_rate, err)) {
        return to_jbytes(env, err);
    }
    return nullptr;
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeAbortVoiceInput(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_engine.abort_voice_input();
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeCommitVoiceTurn(
        JNIEnv * env, jobject /*thiz*/,
        jstring system_prompt, jstring voice, jstring language,
        jint out_mode, jboolean enable_think, jint max_tokens,
        jfloat text_temp, jfloat audio_temp, jobject listener) {
    lfm3::TurnParams tp;
    tp.system_prompt = from_jstring(env, system_prompt);
    tp.voice         = from_jstring(env, voice);
    tp.language      = from_jstring(env, language);
    tp.out_mode      = static_cast<lfm3::OutputMode>(out_mode);
    tp.enable_think  = enable_think == JNI_TRUE;
    tp.max_tokens    = max_tokens;
    tp.text_temp     = text_temp;
    tp.audio_temp    = audio_temp;

    auto jctx = resolve_listener(env, listener);
    g_engine.commit_voice_turn(tp, make_callbacks(jctx));
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeRunTextTurn(
        JNIEnv * env, jobject /*thiz*/,
        jstring user_text, jstring system_prompt, jstring voice, jstring language,
        jint out_mode, jboolean enable_think, jint max_tokens,
        jfloat text_temp, jfloat audio_temp, jobject listener) {
    lfm3::TurnParams tp;
    tp.system_prompt = from_jstring(env, system_prompt);
    tp.voice         = from_jstring(env, voice);
    tp.language      = from_jstring(env, language);
    tp.out_mode      = static_cast<lfm3::OutputMode>(out_mode);
    tp.enable_think  = enable_think == JNI_TRUE;
    tp.max_tokens    = max_tokens;
    tp.text_temp     = text_temp;
    tp.audio_temp    = audio_temp;

    auto jctx = resolve_listener(env, listener);
    g_engine.run_text_turn(from_jstring(env, user_text), tp, make_callbacks(jctx));
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeVadConfigure(
        JNIEnv * /*env*/, jobject /*thiz*/, jfloat sensitivity, jint hangover_ms) {
    g_vad.configure(sensitivity, hangover_ms);
}

JNIEXPORT void JNICALL
Java_com_lfm3_live_NativeEngine_nativeVadReset(JNIEnv * /*env*/, jobject /*thiz*/) {
    g_vad.reset();
}

JNIEXPORT jint JNICALL
Java_com_lfm3_live_NativeEngine_nativeVadProcess(
        JNIEnv * env, jobject /*thiz*/, jfloatArray pcm, jint n_samples, jint sample_rate, jfloatArray out_rms) {
    if (!pcm || n_samples <= 0) return 0;
    std::vector<float> buf((size_t) n_samples);
    env->GetFloatArrayRegion(pcm, 0, n_samples, buf.data());
    float rms = 0.0f;
    int state = g_vad.process(buf.data(), n_samples, sample_rate, &rms);
    if (out_rms) {
        env->SetFloatArrayRegion(out_rms, 0, 1, &rms);
    }
    return state;
}

} // extern "C"
