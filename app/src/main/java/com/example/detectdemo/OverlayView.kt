package com.example.detectdemo

import android.content.Context
import android.graphics.*
import android.view.View

class OverlayView(ctx: Context) : View(ctx) {
    data class Det(val x1: Float, val y1: Float, val x2: Float, val y2: Float,
                   val label: String, val conf: Float)   // coords normalized 0..1

    @Volatile private var dets: List<Det> = emptyList()
    private var imgW = 3
    private var imgH = 4
    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f; color = Color.GREEN }
    private val txt = Paint().apply { color = Color.WHITE; textSize = 40f }
    private val bg = Paint().apply { color = Color.argb(170, 0, 0, 0) }

    fun update(d: List<Det>, w: Int, h: Int) { dets = d; imgW = w; imgH = h; postInvalidate() }

    override fun onDraw(c: Canvas) {
        // PreviewView uses FIT_CENTER, so compute where the image actually sits in the view
        val s = minOf(width / imgW.toFloat(), height / imgH.toFloat())
        val dw = imgW * s
        val dh = imgH * s
        val ox = (width - dw) / 2f
        val oy = (height - dh) / 2f
        for (d in dets) {
            val l = ox + d.x1 * dw; val t = oy + d.y1 * dh
            val r = ox + d.x2 * dw; val b = oy + d.y2 * dh
            c.drawRect(l, t, r, b, box)
            val label = "${d.label} ${(d.conf * 100).toInt()}%"
            val tw = txt.measureText(label)
            c.drawRect(l, t - 48f, l + tw + 16f, t, bg)
            c.drawText(label, l + 8f, t - 10f, txt)
        }
    }
}