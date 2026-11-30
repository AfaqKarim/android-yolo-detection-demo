package com.example.detectdemo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val S = 320
    private val CONF = 0.35f
    private val THREADS = 2          // try 2 as well on the A16

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var info: TextView
    private lateinit var interpreter: Interpreter
    private lateinit var labels: List<String>

    private val executor = Executors.newSingleThreadExecutor()
    private val inputBuf = ByteBuffer.allocateDirect(3 * S * S * 4).order(ByteOrder.nativeOrder())
    private val output = Array(1) { Array(300) { FloatArray(6) } }
    private val pixels = IntArray(S * S)
    private val dst = Bitmap.createBitmap(S, S, Bitmap.Config.ARGB_8888)
    private val canvas = android.graphics.Canvas(dst)
    private val paint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
    private val floats = FloatArray(3 * S * S)
    private val mtx = Matrix()
    private var lastFrameTime = 0L

    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        overlay = OverlayView(this)
        info = TextView(this).apply {
            setTextColor(Color.YELLOW); textSize = 16f
            setBackgroundColor(Color.argb(150, 0, 0, 0)); setPadding(24, 120, 24, 16)
        }
        val root = FrameLayout(this)
        val mp = ViewGroup.LayoutParams.MATCH_PARENT
        root.addView(previewView, FrameLayout.LayoutParams(mp, mp))
        root.addView(overlay, FrameLayout.LayoutParams(mp, mp))
        root.addView(info, FrameLayout.LayoutParams(mp, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP))
        setContentView(root)

        labels = assets.open("labels.txt").bufferedReader().readLines()
        val bytes = assets.open("yolo26n.tflite").readBytes()
        val bb = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        bb.put(bytes); bb.rewind()
        interpreter = Interpreter(bb, Interpreter.Options().setNumThreads(THREADS))

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
            startCamera() else permission.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val rs = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY).build()
            val preview = Preview.Builder().setResolutionSelector(rs).build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(rs)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(executor) { analyze(it) }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(proxy: ImageProxy) {
        try {
            val t0 = SystemClock.elapsedRealtime()
            val bmp = proxy.toBitmap()
            val rot = proxy.imageInfo.rotationDegrees
            val w = bmp.width.toFloat()
            val h = bmp.height.toFloat()
            val uw = if (rot % 180 == 0) w else h      // upright width/height
            val uh = if (rot % 180 == 0) h else w

            // rotate + stretch to SxS in one pass
            mtx.reset()
            mtx.postTranslate(-w / 2f, -h / 2f)
            mtx.postRotate(rot.toFloat())
            mtx.postScale(S / uw, S / uh)
            mtx.postTranslate(S / 2f, S / 2f)
            canvas.drawBitmap(bmp, mtx, paint)

            // RGBA pixels -> CHW floats in 0..1
            dst.getPixels(pixels, 0, S, 0, 0, S, S)
            val n = S * S
            for (i in 0 until n) {
                val p = pixels[i]
                floats[i] = ((p shr 16) and 0xFF) / 255f
                floats[n + i] = ((p shr 8) and 0xFF) / 255f
                floats[2 * n + i] = (p and 0xFF) / 255f
            }
            inputBuf.rewind()
            inputBuf.asFloatBuffer().put(floats)

            val t1 = SystemClock.elapsedRealtime()
            interpreter.run(inputBuf, output)
            val t2 = SystemClock.elapsedRealtime()

            val dets = ArrayList<OverlayView.Det>()
            for (r in output[0]) {
                if (r[4] < CONF) continue
                val cls = r[5].toInt().coerceIn(0, labels.size - 1)
                dets.add(OverlayView.Det(
                    (r[0] / S).coerceIn(0f, 1f), (r[1] / S).coerceIn(0f, 1f),
                    (r[2] / S).coerceIn(0f, 1f), (r[3] / S).coerceIn(0f, 1f),
                    labels[cls], r[4]))
            }
            overlay.update(dets, uw.toInt(), uh.toInt())

            val now = SystemClock.elapsedRealtime()
            val fps = if (lastFrameTime > 0) 1000f / (now - lastFrameTime) else 0f
            lastFrameTime = now
            runOnUiThread {
                info.text = "FPS %.1f | prep %d ms | infer %d ms | %d objects"
                    .format(fps, t1 - t0, t2 - t1, dets.size)
            }
        } finally {
            proxy.close()
        }
    }
}