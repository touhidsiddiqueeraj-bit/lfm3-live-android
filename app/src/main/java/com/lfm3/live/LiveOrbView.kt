package com.lfm3.live

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.SweepGradient
import android.util.AttributeSet
import android.view.View
import kotlin.math.min
import kotlin.math.sin

/**
 * Gemini-Live-inspired frosted glass orb with real-time audio reactivity.
 * Zero object allocations inside onDraw() for buttery 120Hz on Redmi Turbo 4 Pro.
 */
class LiveOrbView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val corePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
        color = 0x55FFFFFF
    }
    private val specPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x42FFFFFF
    }
    private val arcRect = RectF()

    private var state = GlassBackgroundView.VisualState.IDLE
    private var phase = 0f
    private var targetLevel = 0f
    private var smoothLevel = 0f
    private var baseRadius = 100f
    private var cx = 0f
    private var cy = 0f

    fun setState(s: GlassBackgroundView.VisualState) {
        if (state == s) return
        state = s
        rebuildShaders()
        invalidate()
    }

    fun setAudioLevel(rms: Float) {
        targetLevel = (rms * 5.8f).coerceIn(0f, 1.0f)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        cx = w * 0.5f
        cy = h * 0.5f
        baseRadius = min(w, h) * 0.29f
        rebuildShaders()
    }

    private fun rebuildShaders() {
        val (cInner, cMid, cOuter, ringA, ringB) = when (state) {
            GlassBackgroundView.VisualState.IDLE -> Quint(
                0x8838BDF8.toInt(), 0x441E3A5F, 0x0005070D, 0x557DD3FC, 0x22818CF8
            )
            GlassBackgroundView.VisualState.LISTENING -> Quint(
                0xCC2DD4BF.toInt(), 0x660EA5E9, 0x0005070D, 0xFF5EEAD4.toInt(), 0xFF38BDF8.toInt()
            )
            GlassBackgroundView.VisualState.THINKING -> Quint(
                0xCCA78BFA.toInt(), 0x666366F1, 0x0005070D, 0xFFC4B5FD.toInt(), 0xFF60A5FA.toInt()
            )
            GlassBackgroundView.VisualState.SPEAKING -> Quint(
                0xEE7DD3FC.toInt(), 0x886366F1.toInt(), 0x0005070D, 0xFF38BDF8.toInt(), 0xFFA78BFA.toInt()
            )
        }

        haloPaint.shader = RadialGradient(
            0f, 0f, baseRadius * 2.1f,
            intArrayOf(cMid, cOuter),
            floatArrayOf(0f, 1f),
            Shader.TileMode.CLAMP
        )
        corePaint.shader = RadialGradient(
            -baseRadius * 0.22f, -baseRadius * 0.24f, baseRadius * 1.25f,
            intArrayOf(0xCCFFFFFF.toInt(), cInner, cMid),
            floatArrayOf(0f, 0.42f, 1f),
            Shader.TileMode.CLAMP
        )
        ringPaint.shader = SweepGradient(
            0f, 0f,
            intArrayOf(ringA, ringB, 0x10FFFFFF, ringA),
            floatArrayOf(0f, 0.38f, 0.72f, 1f)
        )
    }

    override fun onDraw(canvas: Canvas) {
        smoothLevel += (targetLevel - smoothLevel) * 0.22f
        val speed = when (state) {
            GlassBackgroundView.VisualState.IDLE -> 0.018f
            GlassBackgroundView.VisualState.LISTENING -> 0.045f
            GlassBackgroundView.VisualState.THINKING -> 0.085f
            GlassBackgroundView.VisualState.SPEAKING -> 0.055f
        }
        phase += speed

        val breath = sin(phase) * (if (state == GlassBackgroundView.VisualState.IDLE) 0.025f else 0.045f)
        val scale = 1.0f + breath + smoothLevel * 0.28f
        val r = baseRadius * scale

        canvas.save()
        canvas.translate(cx, cy)

        // Outer ambient glass halo
        val haloScale = 1.0f + smoothLevel * 0.45f
        canvas.save()
        canvas.scale(haloScale, haloScale)
        canvas.drawCircle(0f, 0f, baseRadius * 2.0f, haloPaint)
        canvas.restore()

        // Harmonic outer thin ring
        val ringR = r * 1.20f
        ringPaint.strokeWidth = 3.5f + smoothLevel * 5.0f
        arcRect.set(-ringR, -ringR, ringR, ringR)
        canvas.save()
        canvas.rotate((phase * 52f) % 360f)
        canvas.drawOval(arcRect, ringPaint)
        canvas.restore()

        // Main frosted glass sphere
        canvas.drawCircle(0f, 0f, r, corePaint)

        // Subtle glass rim reflection
        canvas.drawCircle(0f, 0f, r - 1.5f, rimPaint)

        // Top-left specular highlight droplet
        canvas.save()
        canvas.rotate(-28f)
        canvas.drawOval(-r * 0.48f, -r * 0.62f, r * 0.14f, -r * 0.34f, specPaint)
        canvas.restore()

        canvas.restore()

        postInvalidateOnAnimation()
    }

    private data class Quint(val a: Int, val b: Int, val c: Int, val d: Int, val e: Int)
}
