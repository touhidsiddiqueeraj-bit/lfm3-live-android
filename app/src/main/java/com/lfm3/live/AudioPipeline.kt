package com.lfm3.live

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Process
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Smooth, anti-screech full-duplex audio pipeline for Aya:
 * - Capture:  16 kHz mono PCM16 -> float32 (native LFM3 causal audio encoder rate)
 *             with hardware AcousticEchoCanceler + NoiseSuppressor.
 * - Playback: 24 kHz mono F32 PCM (native LiquidCodec rate — ZERO resampling!)
 *             routed to the main loudspeaker by default (USAGE_MEDIA + MODE_NORMAL),
 *             automatically honoring Bluetooth / wired headsets when connected.
 *             Optional Earpiece mode switches to USAGE_VOICE_COMMUNICATION.
 */
class AudioPipeline {

    companion object {
        const val CAPTURE_RATE = 16000
        const val CAPTURE_FRAME_SAMPLES = 640 // 40 ms low-latency frames
        const val DEFAULT_PLAYBACK_RATE = 24000
        private const val FADE_SAMPLES = 192 // ~8 ms @ 24 kHz eliminates clicks/pops
        private const val ECHO_TAIL_MS = 220L
    }

    // Ring buffer holds 30 seconds of 24 kHz mono float32 PCM (~2.88 MB static, zero GC!)
    private val ringCap = DEFAULT_PLAYBACK_RATE * 30
    private val ringBuf = FloatArray(ringCap)
    private var readPos = 0
    private var writePos = 0
    private var buffered = 0
    private val ringLock = Object()

    private var prebufferMs = 500
    private var prebufferSamples = (DEFAULT_PLAYBACK_RATE * prebufferMs) / 1000
    private var rebufferSamples = (DEFAULT_PLAYBACK_RATE * 250) / 1000

    private var waitingPrebuffer = true
    private var needFadeIn = true
    private var replyFinished = false
    private var notifiedStarted = false

    @Volatile private var useSpeaker = true
    @Volatile private var audioManager: AudioManager? = null

    private val recording = AtomicBoolean(false)
    private val playing = AtomicBoolean(false)
    private val playbackActive = AtomicBoolean(false)
    @Volatile private var lastAudioWriteMs = 0L

    private var recordThread: Thread? = null
    private var playThread: Thread? = null
    private var audioTrack: AudioTrack? = null
    private var playbackRate = DEFAULT_PLAYBACK_RATE
    private var trackSpeakerMode = true

    @Volatile var onCaptureFrame: ((FloatArray, Int) -> Unit)? = null
    @Volatile var onPlaybackStarted: (() -> Unit)? = null
    @Volatile var onOutputRms: ((Float) -> Unit)? = null
    @Volatile var onPlaybackDrained: (() -> Unit)? = null

    fun setSpeakerMode(context: Context, speaker: Boolean) {
        audioManager = context.applicationContext.getSystemService(AudioManager::class.java)
        val changed = (useSpeaker != speaker)
        useSpeaker = speaker
        applyAudioManagerMode()
        if (changed && playing.get()) {
            val rate = playbackRate
            stopPlayback()
            ensurePlayback(rate)
        }
    }

    @Suppress("DEPRECATION")
    private fun applyAudioManagerMode() {
        val am = audioManager ?: return
        runCatching {
            if (useSpeaker) {
                am.mode = AudioManager.MODE_NORMAL
                am.isSpeakerphoneOn = false
            } else {
                am.mode = AudioManager.MODE_IN_COMMUNICATION
                am.isSpeakerphoneOn = false
            }
        }
    }

    fun setPrebufferMs(ms: Int) {
        val clamped = ms.coerceIn(0, 1500)
        synchronized(ringLock) {
            prebufferMs = clamped
            prebufferSamples = (playbackRate * clamped) / 1000
            rebufferSamples = (playbackRate * clamped.coerceAtMost(300)) / 1000
            ringLock.notifyAll()
        }
    }

    fun beginReply() {
        synchronized(ringLock) {
            waitingPrebuffer = prebufferSamples > 0
            needFadeIn = true
            replyFinished = false
            notifiedStarted = false
            ringLock.notifyAll()
        }
    }

    fun finishReply() {
        synchronized(ringLock) {
            replyFinished = true
            ringLock.notifyAll()
        }
    }

    /** Soft-limit float32 PCM and scrub NaN/Inf so quantized codec spikes never screech. */
    private fun sanitizeSample(v: Float): Float {
        if (!v.isFinite()) return 0f
        val av = abs(v)
        if (av <= 0.85f) return v
        val sign = if (v >= 0f) 1f else -1f
        val excess = av - 0.85f
        val compressed = 0.85f + (excess / (1f + excess * 6f)) * 0.12f
        return sign * compressed.coerceAtMost(0.97f)
    }

    fun ensurePlayback(sampleRate: Int = DEFAULT_PLAYBACK_RATE) {
        if (playing.get() && playbackRate == sampleRate && trackSpeakerMode == useSpeaker && audioTrack != null) return
        stopPlayback()
        playbackRate = sampleRate
        trackSpeakerMode = useSpeaker
        applyAudioManagerMode()
        synchronized(ringLock) {
            prebufferSamples = (playbackRate * prebufferMs) / 1000
            rebufferSamples = (playbackRate * prebufferMs.coerceAtMost(300)) / 1000
        }

        val minBytes = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT
        ).coerceAtLeast(8192)
        // Generous ~250 ms hardware buffer prevents OS scheduler underruns across Android devices
        val hwBytes = maxOf(minBytes * 4, sampleRate)

        val usage = if (useSpeaker) AudioAttributes.USAGE_MEDIA else AudioAttributes.USAGE_VOICE_COMMUNICATION
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(usage)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(hwBytes)
            .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        audioTrack = track
        track.play()
        playing.set(true)

        playThread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val chunk = FloatArray(960) // 40 ms @ 24 kHz
            var wasSpeaking = false
            var lastSample = 0f

            while (playing.get()) {
                var count = 0
                var applyFadeIn = false
                var applyFadeOut = false
                var fireStarted = false
                var fireDrained = false

                synchronized(ringLock) {
                    while (playing.get()) {
                        val threshold = if (!notifiedStarted) prebufferSamples else rebufferSamples
                        val ready = if (buffered == 0) {
                            false
                        } else if (waitingPrebuffer) {
                            buffered >= threshold || replyFinished
                        } else {
                            true
                        }

                        if (ready) {
                            if (waitingPrebuffer) {
                                waitingPrebuffer = false
                                applyFadeIn = true
                            } else if (needFadeIn) {
                                applyFadeIn = true
                            }
                            needFadeIn = false
                            if (!notifiedStarted) {
                                notifiedStarted = true
                                fireStarted = true
                            }
                            break
                        }

                        if (buffered == 0 && wasSpeaking) {
                            if (replyFinished) {
                                // Cleanly finished playing entire reply
                                wasSpeaking = false
                                notifiedStarted = false
                                waitingPrebuffer = prebufferSamples > 0
                                playbackActive.set(false)
                                fireDrained = true
                            } else {
                                // Mid-sentence underrun: pause briefly and rebuffer cleanly instead of stuttering!
                                waitingPrebuffer = prebufferSamples > 0
                                needFadeIn = true
                            }
                        }

                        if (fireDrained) break
                        try { ringLock.wait(20) } catch (_: InterruptedException) {}
                    }

                    if (playing.get() && !fireDrained && buffered > 0) {
                        count = min(chunk.size, buffered)
                        var i = 0
                        while (i < count) {
                            chunk[i] = ringBuf[readPos]
                            readPos = (readPos + 1) % ringCap
                            i++
                        }
                        buffered -= count
                        // If buffer just emptied mid-sentence, fade out tail cleanly to avoid pop!
                        if (buffered == 0 && !replyFinished) {
                            applyFadeOut = true
                            waitingPrebuffer = prebufferSamples > 0
                            needFadeIn = true
                        }
                    }
                }

                if (fireDrained) {
                    lastAudioWriteMs = System.currentTimeMillis()
                    onOutputRms?.invoke(0f)
                    onPlaybackDrained?.invoke()
                    continue
                }
                if (!playing.get()) break

                if (fireStarted) {
                    onPlaybackStarted?.invoke()
                }

                if (count > 0) {
                    if (applyFadeIn) {
                        val f = min(FADE_SAMPLES, count)
                        for (i in 0 until f) {
                            chunk[i] *= i.toFloat() / f.toFloat()
                        }
                    }
                    if (applyFadeOut) {
                        val f = min(FADE_SAMPLES, count)
                        val start = count - f
                        for (i in 0 until f) {
                            chunk[start + i] *= 1f - (i.toFloat() / f.toFloat())
                        }
                    }
                    lastSample = chunk[count - 1]
                    wasSpeaking = true
                    playbackActive.set(true)
                    lastAudioWriteMs = System.currentTimeMillis()

                    var sumSq = 0.0
                    for (i in 0 until count) {
                        val v = chunk[i]
                        sumSq += (v * v).toDouble()
                    }
                    onOutputRms?.invoke(sqrt(sumSq / count).toFloat())
                    try {
                        track.write(chunk, 0, count, AudioTrack.WRITE_BLOCKING)
                    } catch (_: Throwable) {}
                } else if (wasSpeaking && abs(lastSample) > 0.001f) {
                    lastSample = 0f
                }
            }
        }, "aya-audio-out").apply { start() }
    }

    fun enqueueAudio(pcm: FloatArray, sampleRate: Int) {
        if (pcm.isEmpty()) return
        ensurePlayback(sampleRate)
        synchronized(ringLock) {
            val space = ringCap - buffered
            val n = min(pcm.size, space)
            for (i in 0 until n) {
                ringBuf[writePos] = sanitizeSample(pcm[i])
                writePos = (writePos + 1) % ringCap
            }
            buffered += n
            playbackActive.set(true)
            ringLock.notifyAll()
        }
    }

    fun isPlaybackActive(): Boolean {
        synchronized(ringLock) {
            return buffered > 0 || playbackActive.get()
        }
    }

    /** True while speaker is outputting OR within a brief echo tail so speaker audio doesn't self-interrupt. */
    fun isEchoGuardActive(): Boolean {
        if (isPlaybackActive()) return true
        return (System.currentTimeMillis() - lastAudioWriteMs) < ECHO_TAIL_MS
    }

    fun flushPlayback() {
        synchronized(ringLock) {
            readPos = 0
            writePos = 0
            buffered = 0
            waitingPrebuffer = prebufferSamples > 0
            needFadeIn = true
            replyFinished = false
            notifiedStarted = false
            playbackActive.set(false)
            ringLock.notifyAll()
        }
        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.play()
        } catch (_: Throwable) {}
        lastAudioWriteMs = System.currentTimeMillis()
        onOutputRms?.invoke(0f)
    }

    fun stopPlayback() {
        playing.set(false)
        synchronized(ringLock) {
            readPos = 0
            writePos = 0
            buffered = 0
            waitingPrebuffer = prebufferSamples > 0
            needFadeIn = true
            replyFinished = false
            notifiedStarted = false
            playbackActive.set(false)
            ringLock.notifyAll()
        }
        try { playThread?.join(250) } catch (_: Throwable) {}
        playThread = null
        try {
            audioTrack?.stop()
            audioTrack?.release()
        } catch (_: Throwable) {}
        audioTrack = null
    }

    @SuppressLint("MissingPermission")
    fun startCapture(): Boolean {
        if (recording.get()) return true
        val minBytes = AudioRecord.getMinBufferSize(
            CAPTURE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(CAPTURE_FRAME_SAMPLES * 4)

        val audioSource = if (useSpeaker) {
            MediaRecorder.AudioSource.VOICE_RECOGNITION
        } else {
            MediaRecorder.AudioSource.VOICE_COMMUNICATION
        }
        val rec = try {
            AudioRecord(
                audioSource,
                CAPTURE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                minBytes * 2
            )
        } catch (_: Throwable) {
            return false
        }
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }

        val sessionId = rec.audioSessionId
        val aec = if (AcousticEchoCanceler.isAvailable()) {
            runCatching { AcousticEchoCanceler.create(sessionId)?.apply { enabled = true } }.getOrNull()
        } else null
        val ns = if (NoiseSuppressor.isAvailable()) {
            runCatching { NoiseSuppressor.create(sessionId)?.apply { enabled = true } }.getOrNull()
        } else null

        recording.set(true)
        recordThread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val s16 = ShortArray(CAPTURE_FRAME_SAMPLES)
            val f32 = FloatArray(CAPTURE_FRAME_SAMPLES)
            try {
                rec.startRecording()
                while (recording.get()) {
                    val read = rec.read(s16, 0, s16.size, AudioRecord.READ_BLOCKING)
                    if (read > 0) {
                        for (i in 0 until read) {
                            f32[i] = s16[i] / 32768.0f
                        }
                        onCaptureFrame?.invoke(f32, read)
                    }
                }
            } catch (_: Throwable) {
            } finally {
                runCatching { rec.stop() }
                runCatching { aec?.release() }
                runCatching { ns?.release() }
                runCatching { rec.release() }
            }
        }, "aya-audio-in").apply { start() }
        return true
    }

    fun stopCapture() {
        recording.set(false)
        try { recordThread?.join(250) } catch (_: Throwable) {}
        recordThread = null
    }

    @Suppress("DEPRECATION")
    fun release() {
        stopCapture()
        stopPlayback()
        runCatching {
            audioManager?.let {
                it.mode = AudioManager.MODE_NORMAL
                it.isSpeakerphoneOn = false
            }
        }
    }
}
