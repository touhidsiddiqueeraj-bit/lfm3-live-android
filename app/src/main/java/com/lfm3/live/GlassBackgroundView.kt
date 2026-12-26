package com.lfm3.live

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import kotlin.math.cos
import kotlin.math.sin

/**
 * Minimal ambient aurora backdrop behind frosted glass UI.
 * Uses two pre-allocated RadialGradient paints translated via Canvas — ZERO per-frame allocations!
 */
class GlassBackgroundView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    enum class VisualState { IDLE, LISTENING, THINKING, SPEAKING }

    private val p1 = Paint(Paint.ANTI_ALIAS_FLAG)
    private val p2 = Paint(Paint.ANTI_ALIAS_FLAG)
    private var w = 1f
    private var h = 1f
    private var phase = 0f
    private var state = VisualState.IDLE
    private var currentEnergy = 0f
    private var targetEnergy = 0f

    private var colorA = 0xFF0E2A47.toInt()
    private var colorB = 0xFF14112E.toInt()

    fun setVisualState(newState: VisualState) {
        if (state == newState) return
        state = newState
        when (newState) {
            VisualState.IDLE -> {
                colorA = 0xFF0E2A47.toInt()
                colorB = 0xFF13112B.toInt()
            }
            VisualState.LISTENING -> {
                colorA = 0xFF064E63.toInt()
                colorB = 0xFF0F3B4C.toInt()
            }
            VisualState.THINKING -> {
                colorA = 0xFF321A63.toInt()
                colorB = 0xFF15284D.toInt()
            }
            VisualState.SPEAKING -> {
                colorA = 0xFF0B4A7C.toInt()
                colorB = 0xFF2B1E6B.toInt()
            }
        }
        rebuildShaders()
        invalidate()
    }

    fun setEnergy(rms: Float) {
        targetEnergy = (rms * 5.0f).coerceIn(0f, 1f)
    }

    override fun onSizeChanged(width: Int, height: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(width, height, oldw, oldh)
        w = width.toFloat().coerceAtLeast(1f)
        h = height.toFloat().coerceAtLeast(1f)
        rebuildShaders()
    }

    private fun rebuildShaders() {
        val r1 = w * 0.85f
        val r2 = w * 0.78f
        p1.shader = RadialGradient(0f, 0f, r1, colorA, 0x0005070D, Shader.TileMode.CLAMP)
        p2.shader = RadialGradient(0f, 0f, r2, colorB, 0x0005070D, Shader.TileMode.CLAMP)
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(0xFF05070D.toInt())
        currentEnergy += (targetEnergy - currentEnergy) * 0.14f
        phase += if (state == VisualState.IDLE) 0.004f else 0.012f

        val scale = 1.0f + currentEnergy * 0.22f
        val x1 = w * 0.30f + sin(phase) * w * 0.08f
        val y1 = h * 0.30f + cos(phase * 0.8f) * h * 0.05f
        canvas.save()
        canvas.translate(x1, y1)
        canvas.scale(scale, scale)
        canvas.drawCircle(0f, 0f, w * 0.85f, p1)
        canvas.restore()

        val x2 = w * 0.74f + cos(phase * 0.7f) * w * 0.08f
        val y2 = h * 0.56f + sin(phase * 0.9f) * h * 0.06f
        canvas.save()
        canvas.translate(x2, y2)
        canvas.scale(scale, scale)
        canvas.drawCircle(0f, 0f, w * 0.78f, p2)
        canvas.restore()

        if (state != VisualState.IDLE || currentEnergy > 0.01f) {
            postInvalidateOnAnimation()
        }
    }
}
