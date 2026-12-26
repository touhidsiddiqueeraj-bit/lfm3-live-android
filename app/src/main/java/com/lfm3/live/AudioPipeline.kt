package com.lfm3.live

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Process
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Ultra-low-latency full-duplex audio pipeline tuned for LFM3-Audio/Omni:
 * - Capture:  16 kHz mono PCM16 -> float32 (native LFM3 causal audio encoder rate!)
 *             with hardware AcousticEchoCanceler + NoiseSuppressor via VOICE_COMMUNICATION.
 * - Playback: 24 kHz mono F32 PCM (native LiquidCodec rate — ZERO resampling or format copy!)
 *             driven by a circular FloatArray ring buffer + real-time playback thread.
 */
class AudioPipeline {

    companion object {
        const val CAPTURE_RATE = 16000
        const val CAPTURE_FRAME_SAMPLES = 640 // 40ms low-latency frames
        const val DEFAULT_PLAYBACK_RATE = 24000
    }

    // Ring buffer holds ~20 seconds of 24 kHz mono float32 PCM (~1.9 MB static, zero GC!)
    private val ringCap = DEFAULT_PLAYBACK_RATE * 20
    private val ringBuf = FloatArray(ringCap)
    private var readPos = 0
    private var writePos = 0
    private var buffered = 0
    private val ringLock = Object()

    private val recording = AtomicBoolean(false)
    private val playing = AtomicBoolean(false)
    private val playbackActive = AtomicBoolean(false)

    private var recordThread: Thread? = null
    private var playThread: Thread? = null
    private var audioTrack: AudioTrack? = null
    private var playbackRate = DEFAULT_PLAYBACK_RATE

    @Volatile var onCaptureFrame: ((FloatArray, Int) -> Unit)? = null
    @Volatile var onOutputRms: ((Float) -> Unit)? = null
    @Volatile var onPlaybackDrained: (() -> Unit)? = null

    fun ensurePlayback(sampleRate: Int = DEFAULT_PLAYBACK_RATE) {
        if (playing.get() && playbackRate == sampleRate && audioTrack != null) return
        stopPlayback()
        playbackRate = sampleRate

        val minBytes = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_FLOAT
        ).coerceAtLeast(4096)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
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
            .setBufferSizeInBytes(minBytes * 2)
            .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        audioTrack = track
        track.play()
        playing.set(true)

        playThread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val chunk = FloatArray(960) // 40ms @ 24 kHz
            var wasSpeaking = false
            while (playing.get()) {
                var count = 0
                synchronized(ringLock) {
                    while (buffered == 0 && playing.get()) {
                        if (wasSpeaking && playbackActive.get()) {
                            wasSpeaking = false
                            playbackActive.set(false)
                            onOutputRms?.invoke(0f)
                            onPlaybackDrained?.invoke()
                        }
                        try { ringLock.wait(25) } catch (_: InterruptedException) {}
                    }
                    if (playing.get()) {
                        count = min(chunk.size, buffered)
                        var i = 0
                        while (i < count) {
                            chunk[i] = ringBuf[readPos]
                            readPos = (readPos + 1) % ringCap
                            i++
                        }
                        buffered -= count
                    }
                }
                if (!playing.get()) break
                if (count > 0) {
                    wasSpeaking = true
                    playbackActive.set(true)
                    var sumSq = 0.0
                    for (i in 0 until count) {
                        val v = chunk[i]
                        sumSq += (v * v).toDouble()
                    }
                    onOutputRms?.invoke(sqrt(sumSq / count).toFloat())
                    try {
                        track.write(chunk, 0, count, AudioTrack.WRITE_BLOCKING)
                    } catch (_: Throwable) {}
                }
            }
        }, "lfm3-audio-out").apply { start() }
    }

    fun enqueueAudio(pcm: FloatArray, sampleRate: Int) {
        if (pcm.isEmpty()) return
        ensurePlayback(sampleRate)
        synchronized(ringLock) {
            val space = ringCap - buffered
            val n = min(pcm.size, space)
            for (i in 0 until n) {
                ringBuf[writePos] = pcm[i]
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

    fun flushPlayback() {
        synchronized(ringLock) {
            readPos = 0
            writePos = 0
            buffered = 0
            playbackActive.set(false)
            ringLock.notifyAll()
        }
        try {
            audioTrack?.pause()
            audioTrack?.flush()
            audioTrack?.play()
        } catch (_: Throwable) {}
        onOutputRms?.invoke(0f)
    }

    fun stopPlayback() {
        playing.set(false)
        synchronized(ringLock) {
            readPos = 0
            writePos = 0
            buffered = 0
            playbackActive.set(false)
            ringLock.notifyAll()
        }
        try { playThread?.join(200) } catch (_: Throwable) {}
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

        val rec = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION,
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
        }, "lfm3-audio-in").apply { start() }
        return true
    }

    fun stopCapture() {
        recording.set(false)
        try { recordThread?.join(250) } catch (_: Throwable) {}
        recordThread = null
    }

    fun release() {
        stopCapture()
        stopPlayback()
    }
}
