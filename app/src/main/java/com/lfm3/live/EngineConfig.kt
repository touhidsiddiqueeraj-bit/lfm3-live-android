package com.lfm3.live

import android.content.Context
import android.content.SharedPreferences

enum class AppMode(val id: Int, val label: String) {
    LIVE_VOICE(0, "Live"),   // Real-time interleaved voice+text, thinking ALWAYS OFF
    FAST_TEXT(1, "Text"),    // Direct text reply, thinking OFF
    DEEP_THINK(2, "Think")   // Text reasoning reply, <think> ON (LFM3-Audio / LFM3-1.7B)
}

enum class KvQuant(val id: Int, val label: String, val hint: String) {
    Q4_0(0, "Q4_0", "Q4M min RAM"),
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
    val pollLevel: Int
) {
    // Tuned for Redmi Turbo 4 Pro (SM8735: 1x X4@3.21 + 3x A720@3.01 + 2x A720@2.80 + 2x A720@2.01)
    TURBO_VOICE("turbo", "Turbo Voice", 4, 6, 512, 256, KvQuant.Q8_0, 8192, 50),
    MAX_SPEED("max", "Max Speed", 6, 8, 512, 512, KvQuant.Q4_0, 4096, 80),
    COOL_BATTERY("cool", "Cool", 3, 4, 256, 128, KvQuant.Q4_0, 4096, 15)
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
    var pollLevel: Int = 50,
    var appMode: AppMode = AppMode.LIVE_VOICE,
    var handsFreeVad: Boolean = true,
    var vadSensitivity: Float = 0.55f,
    var vadHangoverMs: Int = 750,
    var voice: String = "female",
    var language: String = "American English",
    var systemPrompt: String = "Keep spoken answers natural, concise, and direct.",
    var maxTokens: Int = 512,
    var textTemp: Float = 0.0f,
    var audioTemp: Float = -1.0f, // -1 uses GGUF recommended default
    var presetId: String = HardwarePreset.TURBO_VOICE.id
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
            putInt("appMode", appMode.id)
            putBoolean("handsFreeVad", handsFreeVad)
            putFloat("vadSensitivity", vadSensitivity)
            putInt("vadHangoverMs", vadHangoverMs)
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
        val SPEECH_LANGUAGES = arrayOf(
            "American English", "British English", "Arabic", "Chinese",
            "Danish", "Dutch", "Finnish", "French", "German", "Greek",
            "Hebrew", "Italian", "Japanese", "Korean", "Polish",
            "Portuguese", "Spanish", "Swedish", "Turkish"
        )

        val CONTEXT_SIZES = intArrayOf(2048, 4096, 8192, 16384, 32768)

        private fun prefs(ctx: Context): SharedPreferences =
            ctx.getSharedPreferences("lfm3_live_cfg", Context.MODE_PRIVATE)

        fun load(ctx: Context): EngineConfig {
            val sp = prefs(ctx)
            val kvId = sp.getInt("kvQuant", KvQuant.Q8_0.id)
            val modeId = sp.getInt("appMode", AppMode.LIVE_VOICE.id)
            return EngineConfig(
                modelPath = sp.getString("modelPath", "") ?: "",
                mmprojPath = sp.getString("mmprojPath", "") ?: "",
                nCtx = sp.getInt("nCtx", 8192),
                nBatch = sp.getInt("nBatch", 512),
                nUbatch = sp.getInt("nUbatch", 256),
                nThreads = sp.getInt("nThreads", 4),
                nThreadsBatch = sp.getInt("nThreadsBatch", 6),
                kvQuant = KvQuant.values().firstOrNull { it.id == kvId } ?: KvQuant.Q8_0,
                flashAttn = sp.getBoolean("flashAttn", true),
                useMmap = sp.getBoolean("useMmap", true),
                pinCores = sp.getBoolean("pinCores", true),
                pollLevel = sp.getInt("pollLevel", 50),
                appMode = AppMode.values().firstOrNull { it.id == modeId } ?: AppMode.LIVE_VOICE,
                handsFreeVad = sp.getBoolean("handsFreeVad", true),
                vadSensitivity = sp.getFloat("vadSensitivity", 0.55f),
                vadHangoverMs = sp.getInt("vadHangoverMs", 750),
                voice = sp.getString("voice", "female") ?: "female",
                language = sp.getString("language", "American English") ?: "American English",
                systemPrompt = sp.getString("systemPrompt", "Keep spoken answers natural, concise, and direct.")
                    ?: "Keep spoken answers natural, concise, and direct.",
                maxTokens = sp.getInt("maxTokens", 512),
                textTemp = sp.getFloat("textTemp", 0.0f),
                audioTemp = sp.getFloat("audioTemp", -1.0f),
                presetId = sp.getString("presetId", HardwarePreset.TURBO_VOICE.id)
                    ?: HardwarePreset.TURBO_VOICE.id
            )
        }
    }
}
