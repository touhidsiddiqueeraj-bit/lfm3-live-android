package com.lfm3.live

import android.content.Context
import android.os.StatFs
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

data class DownloadFile(
    val url: String,
    val fileName: String,
    val expectedBytes: Long
)

data class ModelBundle(
    val id: String,
    val title: String,
    val subtitle: String,
    val backbone: DownloadFile,
    val mmproj: DownloadFile?
) {
    val totalBytes: Long
        get() = backbone.expectedBytes + (mmproj?.expectedBytes ?: 0L)

    val sizeLabel: String
        get() = String.format("%.2f GB", totalBytes / 1_000_000_000.0)
}

/**
 * Zero-dependency resumable Hugging Face downloader.
 * - Uses HttpURLConnection with manual cross-host 301/302/303/307/308 redirect handling
 *   (required for Hugging Face -> Xet/CDN signed URLs).
 * - Writes to .part files with HTTP Range resume so drops pick up seamlessly.
 * - Stores inside app-private externalFilesDir/models (zero storage permission dialogs!).
 */
object ModelDownloader {

    val FAST_VOICE = ModelBundle(
        id = "audio_q4_0",
        title = "Aya Voice (Fast)",
        subtitle = "Fast offline voice + captions (Q4_0)",
        backbone = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/LFM3-Audio-2B-Q4_0.gguf",
            fileName = "LFM3-Audio-2B-Q4_0.gguf",
            expectedBytes = 1049613856L
        ),
        mmproj = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/mmproj-LFM3-Audio-2B-Q4_0.gguf",
            fileName = "mmproj-LFM3-Audio-2B-Q4_0.gguf",
            expectedBytes = 179553536L
        )
    )

    val CRISP_VOICE = ModelBundle(
        id = "audio_q4_k_m",
        title = "Aya Voice (Crisp)",
        subtitle = "Clearest speech, fewer artifacts (Q4_K_M + Q8_0 codec)",
        backbone = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/LFM3-Audio-2B-Q4_K_M.gguf",
            fileName = "LFM3-Audio-2B-Q4_K_M.gguf",
            expectedBytes = 1099626016L
        ),
        mmproj = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/mmproj-LFM3-Audio-2B-Q8_0.gguf",
            fileName = "mmproj-LFM3-Audio-2B-Q8_0.gguf",
            expectedBytes = 303811840L
        )
    )

    val OMNI_VOICE = ModelBundle(
        id = "omni_q4_0",
        title = "Aya Omni (Voice + Vision)",
        subtitle = "Multimodal Q4_0 (non-thinking)",
        backbone = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_0.gguf",
            fileName = "LFM3-Omni-2B-Q4_0.gguf",
            expectedBytes = 1049617920L
        ),
        mmproj = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-Q4_0.gguf",
            fileName = "mmproj-LFM3-Omni-2B-Q4_0.gguf",
            expectedBytes = 270576544L
        )
    )

    val TEXT_THINK = ModelBundle(
        id = "text_qad_q4_0",
        title = "Aya Text (Deep Think)",
        subtitle = "Fast text + reasoning (1.7B QAD-Q4_0)",
        backbone = DownloadFile(
            url = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
            fileName = "LFM3-1.7B-QAD-Q4_0.gguf",
            expectedBytes = 1049615680L
        ),
        mmproj = null
    )

    val ALL_BUNDLES = listOf(FAST_VOICE, CRISP_VOICE, OMNI_VOICE, TEXT_THINK)

    interface Listener {
        fun onProgress(downloadedBytes: Long, totalBytes: Long, speedBytesPerSec: Long, fileLabel: String)
        fun onSuccess(backbonePath: String, mmprojPath: String)
        fun onError(message: String, cancelled: Boolean)
    }

    fun modelsDir(ctx: Context): File {
        val dir = ctx.getExternalFilesDir("models") ?: File(ctx.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun isInstalled(ctx: Context, bundle: ModelBundle): Boolean {
        val dir = modelsDir(ctx)
        val bb = File(dir, bundle.backbone.fileName)
        if (!bb.exists() || bb.length() < bundle.backbone.expectedBytes) return false
        val mm = bundle.mmproj ?: return true
        val mmFile = File(dir, mm.fileName)
        return mmFile.exists() && mmFile.length() >= mm.expectedBytes
    }

    fun download(
        ctx: Context,
        bundle: ModelBundle,
        cancelFlag: AtomicBoolean,
        listener: Listener
    ) {
        val dir = modelsDir(ctx)
        val files = buildList {
            add(bundle.backbone to "Model")
            bundle.mmproj?.let { add(it to "Voice pack") }
        }

        // Check available free disk space before starting
        val neededRemaining = files.sumOf { (spec, _) ->
            val finalFile = File(dir, spec.fileName)
            val partFile = File(dir, "${spec.fileName}.part")
            val have = when {
                finalFile.exists() && finalFile.length() >= spec.expectedBytes -> spec.expectedBytes
                partFile.exists() -> partFile.length().coerceAtMost(spec.expectedBytes)
                else -> 0L
            }
            (spec.expectedBytes - have).coerceAtLeast(0L)
        }
        val freeBytes = runCatching { StatFs(dir.absolutePath).availableBytes }.getOrDefault(Long.MAX_VALUE)
        if (neededRemaining > 0L && freeBytes < neededRemaining + 64L * 1024L * 1024L) {
            val needMb = neededRemaining / (1024 * 1024)
            val freeMb = freeBytes / (1024 * 1024)
            listener.onError("Not enough storage (need ${needMb} MB, free ${freeMb} MB)", false)
            return
        }

        val totalExpected = bundle.totalBytes
        var completedBefore = 0L
        val speedStartMs = System.currentTimeMillis()
        var sessionBytes = 0L

        for ((spec, label) in files) {
            if (cancelFlag.get()) {
                listener.onError("Download cancelled", true)
                return
            }

            val finalFile = File(dir, spec.fileName)
            if (finalFile.exists() && finalFile.length() >= spec.expectedBytes) {
                completedBefore += spec.expectedBytes
                listener.onProgress(completedBefore, totalExpected, 0L, label)
                continue
            }

            val partFile = File(dir, "${spec.fileName}.part")
            var existing = if (partFile.exists()) partFile.length() else 0L
            if (existing > spec.expectedBytes) {
                partFile.delete()
                existing = 0L
            }

            try {
                val conn = openWithRedirects(spec.url, existing)
                val code = conn.responseCode
                val appendMode: Boolean
                val expectedTotalForFile: Long

                when (code) {
                    HttpURLConnection.HTTP_PARTIAL -> {
                        appendMode = true
                        val rem = conn.contentLengthLong
                        expectedTotalForFile = if (rem > 0) existing + rem else spec.expectedBytes
                    }
                    HttpURLConnection.HTTP_OK -> {
                        appendMode = false
                        existing = 0L
                        val len = conn.contentLengthLong
                        expectedTotalForFile = if (len > 0) len else spec.expectedBytes
                    }
                    416 -> {
                        // Range not satisfiable: file already complete
                        conn.disconnect()
                        if (partFile.exists() && partFile.length() >= spec.expectedBytes) {
                            partFile.renameTo(finalFile)
                            completedBefore += spec.expectedBytes
                            continue
                        }
                        partFile.delete()
                        throw IllegalStateException("Resume offset mismatch; please tap Download again")
                    }
                    else -> {
                        conn.disconnect()
                        throw IllegalStateException("HTTP $code from Hugging Face")
                    }
                }

                var written = existing
                var lastReportMs = 0L
                val buf = ByteArray(256 * 1024)

                conn.inputStream.use { input ->
                    FileOutputStream(partFile, appendMode).use { out ->
                        while (true) {
                            if (cancelFlag.get()) {
                                conn.disconnect()
                                listener.onError("Download cancelled", true)
                                return
                            }
                            val n = input.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                            written += n
                            sessionBytes += n

                            val now = System.currentTimeMillis()
                            if (now - lastReportMs >= 120L) {
                                lastReportMs = now
                                val elapsedSec = ((now - speedStartMs) / 1000.0).coerceAtLeast(0.25)
                                val speed = (sessionBytes / elapsedSec).toLong()
                                listener.onProgress(completedBefore + written, totalExpected, speed, label)
                            }
                        }
                        out.flush()
                    }
                }
                conn.disconnect()

                if (written < expectedTotalForFile) {
                    throw IllegalStateException("Incomplete download (${written / 1_000_000} / ${expectedTotalForFile / 1_000_000} MB). Tap Download to resume.")
                }

                if (finalFile.exists()) finalFile.delete()
                if (!partFile.renameTo(finalFile)) {
                    throw IllegalStateException("Could not finalize ${spec.fileName}")
                }
                completedBefore += spec.expectedBytes
                val elapsedSec = ((System.currentTimeMillis() - speedStartMs) / 1000.0).coerceAtLeast(0.25)
                listener.onProgress(completedBefore, totalExpected, (sessionBytes / elapsedSec).toLong(), label)
            } catch (e: Exception) {
                val cancelled = cancelFlag.get()
                listener.onError(
                    if (cancelled) "Download cancelled" else (e.message ?: "Network error — tap Download to resume"),
                    cancelled
                )
                return
            }
        }

        val bbPath = File(dir, bundle.backbone.fileName).absolutePath
        val mmPath = bundle.mmproj?.let { File(dir, it.fileName).absolutePath } ?: ""
        listener.onSuccess(bbPath, mmPath)
    }

    private fun openWithRedirects(startUrl: String, rangeStart: Long): HttpURLConnection {
        var currentUrl = startUrl
        var hops = 0
        while (hops < 8) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 45_000
                setRequestProperty("User-Agent", "LFM3Live-Android/1.1")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IllegalStateException("Redirect missing Location header")
                }
                currentUrl = URL(URL(currentUrl), loc).toString()
                hops++
                continue
            }
            return conn
        }
        throw IllegalStateException("Too many redirects from Hugging Face")
    }
}
