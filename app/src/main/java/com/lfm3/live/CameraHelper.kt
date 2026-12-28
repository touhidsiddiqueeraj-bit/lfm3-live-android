package com.lfm3.live

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ExifInterface
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import android.view.Surface
import android.view.TextureView
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

data class RgbImage(
    val rgb24: ByteArray,
    val width: Int,
    val height: Int
)

/**
 * Ultra-lean pure-framework Camera2 helper (zero CameraX / AndroidX bloat).
 * Captures frames via TextureView.getBitmap() so hardware sensor rotation and
 * front-camera mirroring always match what the user sees on screen.
 */
class CameraHelper(private val context: Context) {

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewSurface: Surface? = null
    private var activeTextureView: TextureView? = null
    private var useFront = false
    private var isOpen = false

    @Volatile var onError: ((String) -> Unit)? = null

    fun isFrontFacing(): Boolean = useFront
    fun isRunning(): Boolean = isOpen

    fun start(textureView: TextureView) {
        activeTextureView = textureView
        if (textureView.isAvailable) {
            openCamera(textureView)
        } else {
            textureView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                    if (activeTextureView === textureView) openCamera(textureView)
                }
                override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
                override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                    stop()
                    return true
                }
                override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
            }
        }
    }

    fun flipCamera() {
        useFront = !useFront
        val tv = activeTextureView ?: return
        closeCameraOnly()
        if (tv.isAvailable) {
            openCamera(tv)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openCamera(textureView: TextureView) {
        closeCameraOnly()
        ensureThread()

        val manager = context.getSystemService(CameraManager::class.java) ?: run {
            onError?.invoke("Camera service unavailable")
            return
        }

        val desiredFacing = if (useFront) CameraCharacteristics.LENS_FACING_FRONT else CameraCharacteristics.LENS_FACING_BACK
        val cameraId = try {
            manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == desiredFacing
            } ?: manager.cameraIdList.firstOrNull()
        } catch (t: Throwable) {
            onError?.invoke("Camera error: ${t.message}")
            return
        } ?: run {
            onError?.invoke("No camera found")
            return
        }

        val previewSize = choosePreviewSize(manager, cameraId, textureView.width, textureView.height)
        try {
            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    isOpen = true
                    createPreviewSession(camera, textureView, previewSize)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    if (cameraDevice === camera) {
                        cameraDevice = null
                        isOpen = false
                    }
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    if (cameraDevice === camera) {
                        cameraDevice = null
                        isOpen = false
                    }
                    onError?.invoke("Camera failed (code $error)")
                }
            }, cameraHandler)
        } catch (t: Throwable) {
            onError?.invoke("Could not open camera: ${t.message}")
        }
    }

    private fun choosePreviewSize(manager: CameraManager, cameraId: String, viewW: Int, viewH: Int): Size {
        val fallback = Size(640, 480)
        val map = runCatching {
            manager.getCameraCharacteristics(cameraId).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        }.getOrNull() ?: return fallback
        val choices = map.getOutputSizes(SurfaceTexture::class.java) ?: return fallback
        if (choices.isEmpty()) return fallback
        val targetRatio = if (viewW > 0 && viewH > 0) viewH.toFloat() / viewW.toFloat() else 4f / 3f
        // Pick a crisp yet low-memory preview size around 720p max
        return choices
            .filter { it.width <= 1280 && it.height <= 960 }
            .minByOrNull { s ->
                val ratioDiff = abs((s.width.toFloat() / s.height.toFloat()) - targetRatio)
                val areaDiff = abs(s.width * s.height - 640 * 480) / 500_000f
                ratioDiff * 2f + areaDiff
            } ?: choices.minByOrNull { it.width * it.height } ?: fallback
    }

    private fun createPreviewSession(camera: CameraDevice, textureView: TextureView, size: Size) {
        val st = textureView.surfaceTexture ?: return
        st.setDefaultBufferSize(size.width, size.height)
        val surface = Surface(st)
        previewSurface = surface

        val builder = runCatching {
            camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(surface)
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            }
        }.getOrNull() ?: return

        try {
            @Suppress("DEPRECATION")
            camera.createCaptureSession(listOf(surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (cameraDevice !== camera) return
                    captureSession = session
                    runCatching {
                        session.setRepeatingRequest(builder.build(), null, cameraHandler)
                    }
                }
                override fun onConfigureFailed(session: CameraCaptureSession) {
                    onError?.invoke("Camera preview configuration failed")
                }
            }, cameraHandler)
        } catch (t: Throwable) {
            onError?.invoke("Preview failed: ${t.message}")
        }
    }

    /** Grab the live oriented frame from TextureView and pack it into RGB24 (maxSide ~512px). */
    fun captureRgb24(maxSide: Int = 512): RgbImage? {
        val tv = activeTextureView ?: return null
        if (!tv.isAvailable) return null
        val raw = runCatching { tv.bitmap }.getOrNull() ?: return null
        return try {
            bitmapToRgb24(raw, maxSide)
        } finally {
            raw.recycle()
        }
    }

    private fun closeCameraOnly() {
        isOpen = false
        runCatching { captureSession?.stopRepeating() }
        runCatching { captureSession?.close() }
        captureSession = null
        runCatching { cameraDevice?.close() }
        cameraDevice = null
        runCatching { previewSurface?.release() }
        previewSurface = null
    }

    fun stop() {
        closeCameraOnly()
        activeTextureView = null
        cameraThread?.quitSafely()
        cameraThread = null
        cameraHandler = null
    }

    private fun ensureThread() {
        if (cameraThread == null || !cameraThread!!.isAlive) {
            cameraThread = HandlerThread("aya-camera").apply { start() }
            cameraHandler = Handler(cameraThread!!.looper)
        }
    }

    companion object {
        fun bitmapToRgb24(src: Bitmap, maxSide: Int = 512): RgbImage {
            val w = src.width
            val h = src.height
            val longest = max(w, h)
            val scaled = if (longest > maxSide) {
                val scale = maxSide.toFloat() / longest.toFloat()
                val nw = (w * scale).roundToInt().coerceAtLeast(16)
                val nh = (h * scale).roundToInt().coerceAtLeast(16)
                Bitmap.createScaledBitmap(src, nw, nh, true)
            } else {
                src
            }

            val sw = scaled.width
            val sh = scaled.height
            val pixels = IntArray(sw * sh)
            scaled.getPixels(pixels, 0, sw, 0, 0, sw, sh)
            if (scaled !== src) scaled.recycle()

            val rgb = ByteArray(sw * sh * 3)
            var out = 0
            for (c in pixels) {
                rgb[out++] = ((c shr 16) and 0xFF).toByte()
                rgb[out++] = ((c shr 8) and 0xFF).toByte()
                rgb[out++] = (c and 0xFF).toByte()
            }
            return RgbImage(rgb, sw, sh)
        }

        fun decodeUriToRgb24(context: Context, uri: Uri, maxSide: Int = 512): RgbImage? {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, bounds)
            }
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

            var sample = 1
            while (max(bounds.outWidth / sample, bounds.outHeight / sample) > maxSide * 2) {
                sample *= 2
            }
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val decoded = context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it, null, opts)
            } ?: return null

            val rotation = runCatching {
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    when (ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )) {
                        ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                        ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                        ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                        else -> 0f
                    }
                } ?: 0f
            }.getOrDefault(0f)

            val oriented = if (rotation != 0f) {
                val m = Matrix().apply { postRotate(rotation) }
                Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, m, true).also {
                    if (it !== decoded) decoded.recycle()
                }
            } else {
                decoded
            }

            return try {
                bitmapToRgb24(oriented, maxSide)
            } finally {
                oriented.recycle()
            }
        }
    }
}
