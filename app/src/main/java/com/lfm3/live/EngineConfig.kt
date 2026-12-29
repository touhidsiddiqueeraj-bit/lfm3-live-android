package com.lfm3.live

import android.content.Context
import android.content.SharedPreferences

enum class AppMode(val id: Int, val label: String) {
    LIVE_VOICE(0, "Live"),   // Real-time interleaved voice+text, thinking ALWAYS OFF
    FAST_TEXT(1, "Text"),    // Direct text reply, thinking OFF
    DEEP_THINK(2, "Think")   // Text reasoning reply, <think> ON (LFM3-Audio / LFM3-1.7B)
}

enum class KvQuant(val id: Int, val label: String, val hint: String) {
    Q4_0(0, "Q4_0", "32K / Low RAM"),
    Q8_0(1, "Q8_0", "Balanced"),
    F16(2, "F16", "Exact")
}

enum class HardwarePreset(
    val id: String,
    val label: String,
    val nThreads: Int,
    val nThreadsBatch: Int,
    val nBatch: Int,
    val nUbatch: Int,
    val kvQuant: KvQuant,
    val nCtx: Int,
    val pollLevel: Int,
    val useGpu: Boolean = true,
    val nGpuLayers: Int = 99
) {
    // Universal presets dynamically pinned to each phone's fastest CPU cores & Vulkan GPU
    BALANCED("turbo", "Balanced", 4, 6, 512, 256, KvQuant.Q8_0, 8192, 100, true, 99),
    MAX_SPEED("max", "Max Speed", 6, 8, 512, 256, KvQuant.Q4_0, 4096, 100, true, 99),
    FULL_CTX_LOW_RAM("ctx32k", "32K Q4", 4, 6, 512, 128, KvQuant.Q4_0, 32768, 100, true, 99),
    COOL_BATTERY("cool", "Cool", 3, 4, 256, 128, KvQuant.Q4_0, 4096, 25, false, 0)
}

data class EngineConfig(
    var modelPath: String = "",
    var mmprojPath: String = "",
    var nCtx: Int = 8192,
    var nBatch: Int = 512,
    var nUbatch: Int = 256,
    var nThreads: Int = 4,
    var nThreadsBatch: Int = 6,
    var kvQuant: KvQuant = KvQuant.Q8_0,
    var flashAttn: Boolean = true,
    var useMmap: Boolean = true,
    var pinCores: Boolean = true,
    var pollLevel: Int = 100,
    var useGpu: Boolean = true,
    var nGpuLayers: Int = 99,
    var offloadKqv: Boolean = true,
    var vkCompatMode: Int = 0, // 0=Default, 1=NoFusion, 2=NoCoopmat/FAFlip, 3=NoIntDot
    var appMode: AppMode = AppMode.LIVE_VOICE,
    var useSpeaker: Boolean = true, // true = loudspeaker (Gemini Live style), false = earpiece
    var handsFreeVad: Boolean = true,
    var vadSensitivity: Float = 0.55f,
    var vadHangoverMs: Int = 750,
    var replyBufferMs: Int = 500, // natural 0.5s prebuffer prevents holes & screeches!
    var voice: String = "female",
    var language: String = "American English",
    var systemPrompt: String = DEFAULT_SYSTEM_PROMPT,
    var maxTokens: Int = 512,
    var textTemp: Float = 0.0f,
    var audioTemp: Float = -1.0f, // -1 uses GGUF recommended default
    var presetId: String = HardwarePreset.BALANCED.id
) {
    fun applyPreset(p: HardwarePreset) {
        presetId = p.id
        nThreads = p.nThreads
        nThreadsBatch = p.nThreadsBatch
        nBatch = p.nBatch
        nUbatch = p.nUbatch
        kvQuant = p.kvQuant
        nCtx = p.nCtx
        pollLevel = p.pollLevel
        useGpu = p.useGpu
        nGpuLayers = p.nGpuLayers
        flashAttn = true
        pinCores = true
    }

    fun save(ctx: Context) {
        prefs(ctx).edit().apply {
            putString("modelPath", modelPath)
            putString("mmprojPath", mmprojPath)
            putInt("nCtx", nCtx)
            putInt("nBatch", nBatch)
            putInt("nUbatch", nUbatch)
            putInt("nThreads", nThreads)
            putInt("nThreadsBatch", nThreadsBatch)
            putInt("kvQuant", kvQuant.id)
            putBoolean("flashAttn", flashAttn)
            putBoolean("useMmap", useMmap)
            putBoolean("pinCores", pinCores)
            putInt("pollLevel", pollLevel)
            putBoolean("useGpu", useGpu)
            putInt("nGpuLayers", nGpuLayers)
            putBoolean("offloadKqv", offloadKqv)
            putInt("vkCompatMode", vkCompatMode)
            putInt("appMode", appMode.id)
            putBoolean("useSpeaker", useSpeaker)
            putBoolean("handsFreeVad", handsFreeVad)
            putFloat("vadSensitivity", vadSensitivity)
            putInt("vadHangoverMs", vadHangoverMs)
            putInt("replyBufferMs", replyBufferMs)
            putString("voice", voice)
            putString("language", language)
            putString("systemPrompt", systemPrompt)
            putInt("maxTokens", maxTokens)
            putFloat("textTemp", textTemp)
            putFloat("audioTemp", audioTemp)
            putString("presetId", presetId)
            apply()
        }
    }

    companion object {
        const val DEFAULT_SYSTEM_PROMPT = "You are Aya, a warm, natural, and concise voice assistant."
        private const val OLD_DEFAULT_PROMPT = "Keep spoken answers natural, concise, and direct."

        val SPEECH_LANGUAGES = arrayOf(
            "American English", "British English", "Arabic", "Chinese",
            "Danish", "Dutch", "Finnish", "French", "German", "Greek",
            "Hebrew", "Italian", "Japanese", "Korean", "Polish",
            "Portuguese", "Spanish", "Swedish", "Turkish"
        )

        val CONTEXT_SIZES = intArrayOf(2048, 4096, 8192, 16384, 32768)
        val REPLY_BUFFERS_MS = intArrayOf(250, 500, 750, 1000)
        val VK_COMPAT_LABELS = arrayOf("Default", "No Fusion", "No Coopmat", "No IntDot")

        private fun prefs(ctx: Context): SharedPreferences =
            ctx.getSharedPreferences("lfm3_live_cfg", Context.MODE_PRIVATE)

        fun markGpuLoadPending(ctx: Context, pending: Boolean) {
            // Synchronous commit() so the sentinel persists even if a native Vulkan driver crashes or ANRs.
            prefs(ctx).edit().putBoolean("gpuLoadPending", pending).commit()
        }

        fun isGpuLoadPending(ctx: Context): Boolean =
            prefs(ctx).getBoolean("gpuLoadPending", false)

        fun commitVkCompatMode(ctx: Context, mode: Int) {
            prefs(ctx).edit().putInt("vkCompatMode", mode.coerceIn(0, 3)).commit()
        }

        fun markVkInitPending(ctx: Context, pending: Boolean) {
            prefs(ctx).edit().putBoolean("vkInitPending", pending).commit()
        }

        fun isVkInitPending(ctx: Context): Boolean =
            prefs(ctx).getBoolean("vkInitPending", false)

        fun load(ctx: Context): EngineConfig {
            val sp = prefs(ctx)
            // Clear legacy v1.4.2 vulkanSafeMode flag that set GGML_VK_DISABLE_F16 and crashed Adreno 825.
            if (sp.contains("vulkanSafeMode")) {
                sp.edit().remove("vulkanSafeMode").commit()
            }
            val kvId = sp.getInt("kvQuant", KvQuant.Q8_0.id)
            val kv = KvQuant.values().firstOrNull { it.id == kvId } ?: KvQuant.Q8_0
            val savedFa = sp.getBoolean("flashAttn", true)
            val effectiveFa = if (kv != KvQuant.F16) true else savedFa
            val modeId = sp.getInt("appMode", AppMode.LIVE_VOICE.id)
            val savedPrompt = sp.getString("systemPrompt", DEFAULT_SYSTEM_PROMPT) ?: DEFAULT_SYSTEM_PROMPT
            val upgradedPrompt = if (savedPrompt == OLD_DEFAULT_PROMPT) DEFAULT_SYSTEM_PROMPT else savedPrompt
            return EngineConfig(
                modelPath = sp.getString("modelPath", "") ?: "",
                mmprojPath = sp.getString("mmprojPath", "") ?: "",
                nCtx = sp.getInt("nCtx", 8192),
                nBatch = sp.getInt("nBatch", 512),
                nUbatch = sp.getInt("nUbatch", 256),
                nThreads = sp.getInt("nThreads", 4),
                nThreadsBatch = sp.getInt("nThreadsBatch", 6),
                kvQuant = kv,
                flashAttn = effectiveFa,
                useMmap = sp.getBoolean("useMmap", true),
                pinCores = sp.getBoolean("pinCores", true),
                pollLevel = sp.getInt("pollLevel", 100),
                useGpu = sp.getBoolean("useGpu", true),
                nGpuLayers = sp.getInt("nGpuLayers", 99),
                offloadKqv = sp.getBoolean("offloadKqv", true),
                vkCompatMode = sp.getInt("vkCompatMode", 0).coerceIn(0, 3),
                appMode = AppMode.values().firstOrNull { it.id == modeId } ?: AppMode.LIVE_VOICE,
                useSpeaker = sp.getBoolean("useSpeaker", true),
                handsFreeVad = sp.getBoolean("handsFreeVad", true),
                vadSensitivity = sp.getFloat("vadSensitivity", 0.55f),
                vadHangoverMs = sp.getInt("vadHangoverMs", 750),
                replyBufferMs = sp.getInt("replyBufferMs", 500),
                voice = sp.getString("voice", "female") ?: "female",
                language = sp.getString("language", "American English") ?: "American English",
                systemPrompt = upgradedPrompt,
                maxTokens = sp.getInt("maxTokens", 512),
                textTemp = sp.getFloat("textTemp", 0.0f),
                audioTemp = sp.getFloat("audioTemp", -1.0f),
                presetId = sp.getString("presetId", HardwarePreset.BALANCED.id)
                    ?: HardwarePreset.BALANCED.id
            )
        }
    }
}
