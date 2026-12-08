package com.lutpiero.rakaah

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * Processes CameraX's latest frame on its single analysis executor. Synchronous VIDEO mode
 * keeps the landmarks, dimensions and monotonic capture timestamp from the same frame.
 * Uncertain or missing landmarks never become synthetic prayer movements.
 */
class MovementAnalyzer(
    context: Context,
    private val onPoseChanged: (PhysicalPose) -> Unit,
    private val onFrameResult: (PhysicalPose, List<NormalizedLandmark>, Int, Int) -> Unit,
    private val onLandmarksDetected: ((PhysicalPose, List<NormalizedLandmark>, List<Landmark>) -> Unit)? = null,
    private val onError: () -> Unit = {}
) : ImageAnalysis.Analyzer {
    private val poseDataStore = PoseDataStore(context.applicationContext)
    private val detectorLock = Any()
    private val stabilizer = PoseStabilizer()
    private val frontPoseClassifier = FrontPoseClassifier()
    private var lastFrameTimestampMs = -1L
    @Volatile private var closed = false
    @Volatile private var personalizedPoseMatcher: PersonalizedPoseMatcher? = null

    // Propagate initialization failures so the activity cannot report a broken detector as ready.
    private val detector = PoseLandmarker.createFromOptions(
        context.applicationContext,
        PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath(MODEL_ASSET_NAME).build())
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            // Frontal bows can be rejected before landmarks reach the classifier.
            // Admit weaker person proposals, then validate actual joints/calibration
            // and temporal evidence separately; a proposal alone never advances a count.
            .setMinPoseDetectionConfidence(0.35f)
            .setMinPosePresenceConfidence(0.35f)
            .setMinTrackingConfidence(0.35f)
            .build()
    )

    override fun analyze(imageProxy: ImageProxy) {
        var frameBitmap: Bitmap? = null
        try {
            synchronized(detectorLock) {
                if (closed) return
                val timestampMs = imageProxy.imageInfo.timestamp / 1_000_000L
                if (timestampMs <= lastFrameTimestampMs) return
                lastFrameTimestampMs = timestampMs

                val bitmap = imageProxyToBitmap(imageProxy)
                    ?: error("Unsupported camera frame format: ${imageProxy.format}")
                frameBitmap = bitmap
                val rotation = imageProxy.imageInfo.rotationDegrees
                val upright = if (rotation == 0) bitmap else {
                    val transform = Matrix().apply { postRotate(rotation.toFloat()) }
                    Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, transform, true)
                        .also {
                            if (it !== bitmap) bitmap.recycle()
                            frameBitmap = it
                        }
                }

                val mpImage = BitmapImageBuilder(upright).build()
                try {
                    val result = detector.detectForVideo(mpImage, timestampMs)
                    val normalized = result.landmarks().firstOrNull().orEmpty()
                    val world = result.worldLandmarks().firstOrNull().orEmpty()
                    val geometryPose = frontPoseClassifier.classify(world, normalized, timestampMs)
                    val detected = getPersonalizedPoseMatcher().resolve(geometryPose, normalized)

                    onLandmarksDetected?.invoke(detected, normalized, world)
                    onFrameResult(detected, normalized, upright.width, upright.height)
                    stabilizer.update(detected, timestampMs)?.let(onPoseChanged)
                } finally {
                    mpImage.close()
                }
            }
        } catch (exception: Exception) {
            Log.e(TAG, "Frame analysis failed", exception)
            synchronized(detectorLock) { stabilizer.reset() }
            if (!closed) {
                onFrameResult(PhysicalPose.UNKNOWN, emptyList(), 0, 0)
                onError()
            }
        } finally {
            frameBitmap?.let { if (!it.isRecycled) it.recycle() }
            imageProxy.close()
        }
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        if (image.format == PixelFormat.RGBA_8888 && image.planes.isNotEmpty()) {
            val plane = image.planes[0]
            val buffer = plane.buffer.duplicate()
            val rowBytes = image.width * 4
            require(plane.pixelStride == 4 && plane.rowStride >= rowBytes)
            val packed = if (plane.rowStride == rowBytes) buffer else {
                val row = ByteArray(rowBytes)
                ByteBuffer.allocateDirect(rowBytes * image.height).also { target ->
                    val start = buffer.position()
                    repeat(image.height) { y ->
                        buffer.position(start + y * plane.rowStride)
                        buffer.get(row)
                        target.put(row)
                    }
                    target.rewind()
                }
            }
            val bitmap = Bitmap.createBitmap(image.width, image.height, Bitmap.Config.ARGB_8888)
            try {
                bitmap.copyPixelsFromBuffer(packed)
                return bitmap
            } catch (exception: Exception) {
                bitmap.recycle()
                throw exception
            }
        }

        // Compatibility fallback for callers supplying CameraX's default YUV format.
        if (image.format != ImageFormat.YUV_420_888 || image.planes.size < 3) return null
        val width = image.width
        val height = image.height
        require(width % 2 == 0 && height % 2 == 0)
        val nv21 = ByteArray(width * height * 3 / 2)
        var offset = 0
        for ((planeIndex, plane) in image.planes.withIndex()) {
            val buffer = plane.buffer.duplicate()
            val start = buffer.position()
            val planeWidth = if (planeIndex == 0) width else width / 2
            val planeHeight = if (planeIndex == 0) height else height / 2
            for (row in 0 until planeHeight) {
                for (column in 0 until planeWidth) {
                    val value = buffer.get(start + row * plane.rowStride + column * plane.pixelStride)
                    if (planeIndex == 0) {
                        nv21[offset++] = value
                    } else {
                        val chromaOffset = width * height + (row * planeWidth + column) * 2
                        nv21[chromaOffset + if (planeIndex == 1) 1 else 0] = value
                    }
                }
            }
        }
        val bytes = ByteArrayOutputStream().use { output ->
            check(YuvImage(nv21, ImageFormat.NV21, width, height, null)
                .compressToJpeg(Rect(0, 0, width, height), 95, output))
            output.toByteArray()
        }
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    fun resetTracking(clearStandingReference: Boolean = false) = synchronized(detectorLock) {
        stabilizer.reset()
        if (clearStandingReference) frontPoseClassifier.reset()
    }

    fun close() = synchronized(detectorLock) {
        if (!closed) {
            closed = true
            stabilizer.reset()
            detector.close()
        }
    }

    fun refreshPersonalizedSamples() {
        personalizedPoseMatcher = null
    }

    private fun getPersonalizedPoseMatcher(): PersonalizedPoseMatcher =
        personalizedPoseMatcher ?: PersonalizedPoseMatcher(poseDataStore.loadAllSamples()).also {
            personalizedPoseMatcher = it
        }

    companion object {
        private const val MODEL_ASSET_NAME = "pose_landmarker_lite.task"
        private const val TAG = "MovementAnalyzer"
    }
}
