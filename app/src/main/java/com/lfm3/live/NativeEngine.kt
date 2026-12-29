package com.lfm3.live

data class ModelCaps(
    val loaded: Boolean = false,
    val hasAudioIn: Boolean = false,
    val hasAudioOut: Boolean = false,
    val hasVision: Boolean = false,
    val supportsThinking: Boolean = false,
    val isOmni: Boolean = false,
    val audioInRate: Int = 16000,
    val audioOutRate: Int = 24000,
    val nCtx: Int = 0,
    val usingGpu: Boolean = false,
    val gpuAvailable: Boolean = false
)

class NativeEngine {

    interface StreamListener {
        fun onText(utf8Bytes: ByteArray, isThinking: Boolean)
        fun onAudio(pcm: FloatArray, sampleRate: Int)
        fun onStats(
            prefillTokS: Float,
            decodeTokS: Float,
            ttfaMs: Float,
            rssMb: Float,
            nPast: Int,
            nCtx: Int,
            nDecoded: Int
        )
        fun onDone(cancelled: Boolean, errorUtf8: ByteArray)
    }

    interface ProgressListener {
        fun onProgress(progress: Float)
    }

    fun detectHardware(): String = nativeDetectHardware()
    fun detectGpu(): String = nativeDetectGpu()
    fun getRssMb(): Float = nativeGetRssMb()
    fun setVulkanCompatMode(mode: Int) = nativeSetVulkanCompatMode(mode)
    fun probeNanOp(cfg: EngineConfig): String = String(
        nativeProbeNanOp(
            cfg.nThreads, cfg.nThreadsBatch, cfg.kvQuant.id, cfg.flashAttn,
            cfg.useGpu, cfg.nGpuLayers, cfg.offloadKqv
        ),
        Charsets.UTF_8
    )
    fun getDebugLog(): String = String(nativeGetDebugLog(), Charsets.UTF_8)
    fun clearDebugLog() = nativeClearDebugLog()

    fun load(cfg: EngineConfig, progress: ProgressListener?): String {
        val raw = nativeLoad(
            cfg.modelPath,
            cfg.mmprojPath,
            cfg.nCtx,
            cfg.nBatch,
            cfg.nUbatch,
            cfg.nThreads,
            cfg.nThreadsBatch,
            cfg.kvQuant.id,
            cfg.flashAttn,
            cfg.useMmap,
            cfg.pinCores,
            cfg.pollLevel,
            cfg.useGpu,
            cfg.nGpuLayers,
            cfg.offloadKqv,
            progress
        )
        return String(raw, Charsets.UTF_8)
    }

    fun unload() = nativeUnload()
    fun isLoaded(): Boolean = nativeIsLoaded()

    fun getCaps(): ModelCaps {
        val f = nativeGetCapsFlags()
        if (f.size < 9) return ModelCaps()
        return ModelCaps(
            loaded = f[0] == 1,
            hasAudioIn = f[1] == 1,
            hasAudioOut = f[2] == 1,
            hasVision = f[3] == 1,
            supportsThinking = f[4] == 1,
            isOmni = f[5] == 1,
            audioInRate = f[6],
            audioOutRate = f[7],
            nCtx = f[8],
            usingGpu = if (f.size >= 10) f[9] == 1 else false,
            gpuAvailable = if (f.size >= 11) f[10] == 1 else false
        )
    }

    fun getModelDesc(): String = nativeGetModelDesc()
    fun resetConversation() = nativeResetConversation()
    fun cancel() = nativeCancel()

    fun setPendingImage(rgb24: ByteArray, width: Int, height: Int): String? {
        val raw = nativeSetPendingImage(rgb24, width, height)
        return raw?.let { String(it, Charsets.UTF_8) }
    }

    fun clearPendingImage() = nativeClearPendingImage()
    fun hasPendingImage(): Boolean = nativeHasPendingImage()

    fun beginVoiceTurn(cfg: EngineConfig): String? {
        val raw = nativeBeginVoiceTurn(cfg.systemPrompt, cfg.voice, cfg.language, OUT_MIXED)
        return raw?.let { String(it, Charsets.UTF_8) }
    }

    fun pushVoicePcm(pcm: FloatArray, nSamples: Int, sampleRate: Int): String? {
        val raw = nativePushVoicePcm(pcm, nSamples, sampleRate)
        return raw?.let { String(it, Charsets.UTF_8) }
    }

    fun abortVoiceInput() = nativeAbortVoiceInput()

    fun commitVoiceTurn(cfg: EngineConfig, listener: StreamListener) {
        val mode = if (cfg.appMode == AppMode.LIVE_VOICE) OUT_MIXED else OUT_TEXT
        val think = cfg.appMode == AppMode.DEEP_THINK
        nativeCommitVoiceTurn(
            cfg.systemPrompt, cfg.voice, cfg.language,
            mode, think, cfg.maxTokens, cfg.textTemp, cfg.audioTemp, listener
        )
    }

    fun runTextTurn(userText: String, cfg: EngineConfig, listener: StreamListener) {
        val mode = if (cfg.appMode == AppMode.LIVE_VOICE) OUT_MIXED else OUT_TEXT
        val think = cfg.appMode == AppMode.DEEP_THINK
        nativeRunTextTurn(
            userText, cfg.systemPrompt, cfg.voice, cfg.language,
            mode, think, cfg.maxTokens, cfg.textTemp, cfg.audioTemp, listener
        )
    }

    fun vadConfigure(sensitivity: Float, hangoverMs: Int) = nativeVadConfigure(sensitivity, hangoverMs)
    fun vadReset() = nativeVadReset()
    fun vadProcess(pcm: FloatArray, nSamples: Int, sampleRate: Int, outRms: FloatArray): Int =
        nativeVadProcess(pcm, nSamples, sampleRate, outRms)

    private external fun nativeDetectHardware(): String
    private external fun nativeDetectGpu(): String
    private external fun nativeGetRssMb(): Float
    private external fun nativeSetVulkanCompatMode(mode: Int)
    private external fun nativeProbeNanOp(
        nThreads: Int, nThreadsBatch: Int,
        kvType: Int, flashAttn: Boolean,
        useGpu: Boolean, nGpuLayers: Int,
        offloadKqv: Boolean
    ): ByteArray
    private external fun nativeGetDebugLog(): ByteArray
    private external fun nativeClearDebugLog()
    private external fun nativeLoad(
        modelPath: String, mmprojPath: String,
        nCtx: Int, nBatch: Int, nUbatch: Int,
        nThreads: Int, nThreadsBatch: Int,
        kvType: Int, flashAttn: Boolean,
        useMmap: Boolean, pinCores: Boolean,
        pollLevel: Int, useGpu: Boolean, nGpuLayers: Int,
        offloadKqv: Boolean,
        progressListener: ProgressListener?
    ): ByteArray
    private external fun nativeUnload()
    private external fun nativeIsLoaded(): Boolean
    private external fun nativeGetCapsFlags(): IntArray
    private external fun nativeGetModelDesc(): String
    private external fun nativeResetConversation()
    private external fun nativeCancel()
    private external fun nativeSetPendingImage(rgb24: ByteArray, width: Int, height: Int): ByteArray?
    private external fun nativeClearPendingImage()
    private external fun nativeHasPendingImage(): Boolean
    private external fun nativeBeginVoiceTurn(
        systemPrompt: String, voice: String, language: String, outMode: Int
    ): ByteArray?
    private external fun nativePushVoicePcm(pcm: FloatArray, nSamples: Int, sampleRate: Int): ByteArray?
    private external fun nativeAbortVoiceInput()
    private external fun nativeCommitVoiceTurn(
        systemPrompt: String, voice: String, language: String,
        outMode: Int, enableThink: Boolean, maxTokens: Int,
        textTemp: Float, audioTemp: Float, listener: StreamListener
    )
    private external fun nativeRunTextTurn(
        userText: String, systemPrompt: String, voice: String, language: String,
        outMode: Int, enableThink: Boolean, maxTokens: Int,
        textTemp: Float, audioTemp: Float, listener: StreamListener
    )
    private external fun nativeVadConfigure(sensitivity: Float, hangoverMs: Int)
    private external fun nativeVadReset()
    private external fun nativeVadProcess(pcm: FloatArray, nSamples: Int, sampleRate: Int, outRms: FloatArray): Int

    companion object {
        const val OUT_MIXED = 0
        const val OUT_TEXT = 1
        const val OUT_AUDIO = 2

        const val VAD_SILENCE = 0
        const val VAD_ONGOING = 1
        const val VAD_START = 2
        const val VAD_END = 3

        init {
            System.loadLibrary("lfm3_voice")
        }
    }
}
