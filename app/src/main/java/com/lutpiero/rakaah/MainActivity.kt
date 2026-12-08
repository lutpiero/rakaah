package com.lutpiero.rakaah

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.view.Surface
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private val tracker = RakaahTracker()
    private var movementAnalyzer: MovementAnalyzer? = null
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var movementText: TextView
    private lateinit var detectedPoseText: TextView
    private lateinit var calibrationStatusText: TextView
    private lateinit var rakaahText: TextView
    private lateinit var completedText: TextView
    private lateinit var poseGuideText: TextView
    private lateinit var cameraStatusText: TextView
    private lateinit var overlayView: OverlayView
    private var lastDetectedPose = PhysicalPose.UNKNOWN
    private var lastHasLandmarks = false
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var cameraStarting = false
    private var cameraGeneration = 0
    @Volatile private var trackingGeneration = 0

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) startCamera()
        } else showCameraStatus(R.string.camera_permission_denied)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        // The camera must keep running through long periods of standing and sitting.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        cameraExecutor = Executors.newSingleThreadExecutor()
        movementText = findViewById(R.id.movementName)
        detectedPoseText = findViewById(R.id.detectedPose)
        calibrationStatusText = findViewById(R.id.calibrationStatus)
        rakaahText = findViewById(R.id.rakaahCount)
        completedText = findViewById(R.id.completedRakaahs)
        poseGuideText = findViewById(R.id.poseGuide)
        cameraStatusText = findViewById(R.id.cameraStatus)
        overlayView = findViewById(R.id.poseOverlay)

        savedInstanceState?.getString(STATE_PHASE)?.let { phase ->
            tracker.restore(RakaahTracker.Snapshot(
                phase = phase,
                completedRakaahs = savedInstanceState.getInt(STATE_COMPLETED),
                initialized = savedInstanceState.getBoolean(STATE_INITIALIZED)
            ))
        }
        renderState(tracker.currentState())

        findViewById<Button>(R.id.nextMovementButton).setOnClickListener {
            resetDetectionEvidence()
            renderState(tracker.nextState())
            renderPoseGuide(PhysicalPose.UNKNOWN)
        }
        findViewById<Button>(R.id.resetButton).setOnClickListener {
            resetDetectionEvidence(clearStandingReference = true)
            renderState(tracker.reset())
            renderPoseGuide(PhysicalPose.UNKNOWN)
        }
        findViewById<Button>(R.id.recordPosesButton).setOnClickListener {
            stopCamera()
            startActivity(Intent(this, PoseRecordingActivity::class.java))
        }
        findViewById<TextView>(R.id.phoneSetupTips).setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle(R.string.phone_setup_tips)
                .setMessage(R.string.phone_placement_guide)
                .setPositiveButton(android.R.string.ok, null)
                .show()
        }
    }

    private fun resetDetectionEvidence(clearStandingReference: Boolean = false) {
        movementAnalyzer?.resetTracking(clearStandingReference)
        trackingGeneration++
        lastDetectedPose = PhysicalPose.UNKNOWN
        lastHasLandmarks = false
        detectedPoseText.setText(R.string.camera_pose_waiting)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        val snapshot = tracker.snapshot()
        outState.putString(STATE_PHASE, snapshot.phase)
        outState.putInt(STATE_COMPLETED, snapshot.completedRakaahs)
        outState.putBoolean(STATE_INITIALIZED, snapshot.initialized)
        super.onSaveInstanceState(outState)
    }

    override fun onResume() {
        super.onResume()
        val calibratedClasses = PoseDataStore(this).loadAllSamples().map { it.physicalPose }.toSet().size
        calibrationStatusText.text = if (calibratedClasses >= 4) {
            getString(R.string.calibration_ready)
        } else getString(R.string.calibration_progress_format, calibratedClasses)
        requestCameraIfNeeded()
    }

    override fun onPause() {
        stopCamera()
        super.onPause()
    }

    private fun requestCameraIfNeeded() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) startCamera() else cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        if (cameraStarting || movementAnalyzer != null) return
        cameraStarting = true
        val generation = ++cameraGeneration
        showCameraStatus(R.string.camera_starting)
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (!isCurrentCamera(generation)) return@addListener
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                val previewView = findViewById<PreviewView>(R.id.cameraPreview)
                previewView.scaleType = PreviewView.ScaleType.FIT_CENTER
                val rotation = previewView.display?.rotation ?: Surface.ROTATION_0
                val preview = Preview.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setTargetRotation(rotation)
                    .build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                val analyzer = MovementAnalyzer(
                    context = this,
                    onPoseChanged = { pose ->
                        val trackingId = trackingGeneration
                        runOnUiThread {
                            if (isCurrentCamera(generation) && trackingId == trackingGeneration) {
                                renderState(tracker.observePose(pose))
                                renderPoseGuide(lastDetectedPose)
                            }
                        }
                    },
                    onFrameResult = { pose, landmarks, imageWidth, imageHeight ->
                        val trackingId = trackingGeneration
                        runOnUiThread {
                            if (isCurrentCamera(generation) && trackingId == trackingGeneration) {
                                lastDetectedPose = pose
                                lastHasLandmarks = landmarks.isNotEmpty()
                                detectedPoseText.text = getString(R.string.camera_pose_format, poseLabel(pose))
                                overlayView.updatePose(
                                    landmarks, PoseLandmarker.POSE_LANDMARKS, true,
                                    imageWidth, imageHeight
                                )
                                if (imageWidth > 0) showCameraStatus(R.string.camera_active)
                                renderPoseGuide(pose)
                            }
                        }
                    },
                    onError = {
                        runOnUiThread {
                            if (isCurrentCamera(generation)) showCameraStatus(R.string.camera_error)
                        }
                    }
                )
                movementAnalyzer = analyzer
                val analysis = ImageAnalysis.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setTargetRotation(rotation)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build().also { it.setAnalyzer(cameraExecutor, analyzer) }
                imageAnalysis = analysis
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
                showCameraStatus(R.string.camera_active)
                renderPoseGuide(PhysicalPose.UNKNOWN)
            } catch (exception: Exception) {
                Log.e(TAG, "Failed to start camera", exception)
                stopCamera()
                showCameraStatus(R.string.camera_error)
            } finally {
                cameraStarting = false
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun isCurrentCamera(generation: Int): Boolean =
        generation == cameraGeneration && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)

    private fun renderState(state: PrayerState) {
        movementText.text = if (state.sujudNumber > 0) {
            getString(R.string.movement_sujud_format, state.sujudNumber)
        } else state.movementName
        rakaahText.text = getString(R.string.rakaah_count_format, state.rakaahCount)
        completedText.text = getString(R.string.completed_rakaahs_format, state.completedRakaahs)
    }

    private fun renderPoseGuide(detectedPose: PhysicalPose) {
        val state = tracker.currentState()
        val expected = tracker.expectedPhysicalPoses()
        val current = movementToPhysicalPose(state.movement)
        val text: String
        val color: Int
        when {
            detectedPose == PhysicalPose.UNKNOWN -> {
                text = getString(if (lastHasLandmarks) {
                    R.string.pose_guide_calibrate
                } else R.string.pose_guide_no_person)
                color = R.color.pose_guide_unknown
            }
            !state.isInitialized -> {
                text = getString(R.string.pose_guide_start_standing)
                color = R.color.pose_guide_unknown
            }
            detectedPose == current -> {
                text = getString(R.string.pose_guide_current_format, poseLabel(detectedPose))
                color = R.color.pose_guide_correct
            }
            detectedPose in expected -> {
                text = getString(R.string.pose_guide_hold_format, poseLabel(detectedPose))
                color = R.color.pose_guide_correct
            }
            else -> {
                text = getString(
                    R.string.pose_guide_wrong_format,
                    poseLabel(detectedPose),
                    expected.joinToString(getString(R.string.pose_guide_or)) { poseLabel(it) }
                )
                color = R.color.pose_guide_unknown
            }
        }
        poseGuideText.text = text
        poseGuideText.setTextColor(ContextCompat.getColor(this, color))
    }

    private fun poseLabel(pose: PhysicalPose): String = when (pose) {
        PhysicalPose.STANDING -> getString(R.string.pose_label_standing)
        PhysicalPose.BOWING -> getString(R.string.pose_label_bowing)
        PhysicalPose.PROSTRATING -> getString(R.string.pose_label_prostrating)
        PhysicalPose.SITTING -> getString(R.string.pose_label_sitting)
        PhysicalPose.UNKNOWN -> getString(R.string.pose_label_unknown)
    }

    private fun showCameraStatus(stringRes: Int) {
        cameraStatusText.setText(stringRes)
    }

    private fun stopCamera() {
        cameraGeneration++
        cameraStarting = false
        imageAnalysis?.clearAnalyzer()
        imageAnalysis = null
        cameraProvider?.unbindAll()
        movementAnalyzer?.close()
        movementAnalyzer = null
        lastDetectedPose = PhysicalPose.UNKNOWN
        lastHasLandmarks = false
    }

    override fun onDestroy() {
        stopCamera()
        cameraExecutor.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "MainActivity"
        private const val STATE_PHASE = "prayer_phase"
        private const val STATE_COMPLETED = "completed_rakaahs"
        private const val STATE_INITIALIZED = "prayer_initialized"
    }
}
