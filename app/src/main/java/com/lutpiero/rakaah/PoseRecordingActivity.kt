package com.lutpiero.rakaah

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.CountDownTimer
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import android.view.WindowManager
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.AspectRatio
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import java.util.ArrayDeque
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.ceil
import kotlin.math.sqrt

class PoseRecordingActivity : AppCompatActivity() {
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var instructionText: TextView
    private lateinit var statusText: TextView
    private lateinit var countdownText: TextView
    private lateinit var overlayView: OverlayView
    private lateinit var poseDataStore: PoseDataStore
    private lateinit var recyclerView: RecyclerView
    private lateinit var adapter: PoseRecordingAdapter
    private var movementAnalyzer: MovementAnalyzer? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var cameraGeneration = 0

    private var recordingPose: PoseDataStore.PrayerPose? = null
    private val recordingFrames = ArrayDeque<RecordingFrame>()
    private var countdownTimer: CountDownTimer? = null
    private var hasCameraPermission = false

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        if (granted) startCamera() else statusText.setText(R.string.camera_permission_denied)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_pose_recording)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        poseDataStore = PoseDataStore(this)
        cameraExecutor = Executors.newSingleThreadExecutor()

        findViewById<MaterialButton>(R.id.closePoseRecordingButton).setOnClickListener { finish() }
        instructionText = findViewById(R.id.poseRecordingInstruction)
        statusText = findViewById(R.id.poseRecordingStatus)
        countdownText = findViewById(R.id.poseRecordingCountdown)
        overlayView = findViewById(R.id.poseRecordingOverlay)

        recyclerView = findViewById(R.id.poseRecordingRecycler)
        recyclerView.layoutManager = LinearLayoutManager(this)
        adapter = PoseRecordingAdapter(
            poses = CALIBRATION_POSES,
            dataStore = poseDataStore,
            onRecordClick = ::startRecordingForPose,
            onResetClick = ::resetPose
        )
        recyclerView.adapter = adapter

        recordingPose = savedInstanceState?.getString(STATE_RECORDING_POSE_ID)
            ?.let(PoseDataStore.PrayerPose::fromId)
        if (recordingPose != null) {
            statusText.text = getString(
                R.string.pose_recording_resume_status_format,
                getString(recordingPose!!.labelResId)
            )
        }
    }

    override fun onResume() {
        super.onResume()
        requestCameraIfNeeded()
    }

    override fun onPause() {
        super.onPause()
        stopRecording(clearSelection = false)
        stopCamera()
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_RECORDING_POSE_ID, recordingPose?.id)
    }

    private fun requestCameraIfNeeded() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            hasCameraPermission = true
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        if (movementAnalyzer != null) return
        val generation = ++cameraGeneration
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (generation != cameraGeneration || !lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                return@addListener
            }
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                val previewView = findViewById<PreviewView>(R.id.poseRecordingPreview)
                previewView.scaleType = PreviewView.ScaleType.FIT_CENTER
                val rotation = previewView.display?.rotation ?: Surface.ROTATION_0
                val preview = Preview.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setTargetRotation(rotation)
                    .build().also {
                        it.setSurfaceProvider(previewView.surfaceProvider)
                    }
                val analyzer = MovementAnalyzer(
                    context = this,
                    // Recording flow reads live frame classifications directly via onLandmarksDetected.
                    onPoseChanged = { /* no-op */ },
                    onFrameResult = { _, landmarks, imageWidth, imageHeight ->
                        runOnUiThread {
                            if (generation != cameraGeneration) return@runOnUiThread
                            overlayView.updatePose(
                                landmarks = landmarks,
                                connections = PoseLandmarker.POSE_LANDMARKS,
                                isMirrored = true,
                                imageWidth = imageWidth,
                                imageHeight = imageHeight
                            )
                        }
                    },
                    onLandmarksDetected = { _, normalizedLandmarks, worldLandmarks ->
                        runOnUiThread {
                            if (generation != cameraGeneration) return@runOnUiThread
                            maybePersistRecording(normalizedLandmarks, worldLandmarks)
                        }
                    },
                    onError = {
                        runOnUiThread {
                            if (generation != cameraGeneration) return@runOnUiThread
                            statusText.setText(R.string.camera_error)
                            stopRecording(clearSelection = true)
                        }
                    }
                )
                movementAnalyzer = analyzer

                val imageAnalysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setTargetRotation(rotation)
                    .build()
                    .also { it.setAnalyzer(cameraExecutor, analyzer) }

                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, imageAnalysis)
                statusText.setText(R.string.pose_recording_camera_ready)
            } catch (exception: Exception) {
                Log.e(TAG, "Failed to start pose recording camera", exception)
                stopCamera()
                statusText.setText(R.string.camera_error)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        cameraGeneration++
        cameraProvider?.unbindAll()
        movementAnalyzer?.close()
        movementAnalyzer = null
    }

    private fun startRecordingForPose(pose: PoseDataStore.PrayerPose) {
        if (!hasCameraPermission) {
            statusText.setText(R.string.camera_permission_denied)
            return
        }
        if (movementAnalyzer == null) {
            statusText.setText(R.string.camera_error)
            return
        }
        stopRecording(clearSelection = true)
        recordingPose = pose
        recordingFrames.clear()
        setListInteractionEnabled(false)
        countdownText.text = RECORDING_DURATION_SECONDS.toString()
        countdownText.visibility = android.view.View.VISIBLE
        instructionText.setText(R.string.pose_recording_instruction)
        statusText.text = getString(R.string.pose_recording_waiting_format, getString(pose.labelResId))
        countdownTimer = object : CountDownTimer(REQUIRED_STABLE_DURATION_MS, ONE_SECOND_MS) {
            override fun onTick(millisUntilFinished: Long) {
                val remainingSeconds = ceil(millisUntilFinished / ONE_SECOND_MS.toDouble())
                    .toInt()
                    .coerceIn(1, RECORDING_DURATION_SECONDS)
                countdownText.text = remainingSeconds.toString()
            }

            override fun onFinish() {
                countdownText.text = "0"
                finalizeRecording()
            }
        }.start()
    }

    private fun resetPose(pose: PoseDataStore.PrayerPose) {
        // Older versions exposed several labels for the same physical posture.
        // Clear them together so resetting the four-pose UI cannot leave a hidden template active.
        val deleted = PoseDataStore.PrayerPose.entries
            .filter { it.physicalPose == pose.physicalPose }
            .map { poseDataStore.deletePoseSample(it) }
            .all { it }
        // A failed batch can still delete some files. Never keep those templates cached.
        movementAnalyzer?.refreshPersonalizedSamples()
        adapter.refreshCustomState()
        if (deleted) {
            if (recordingPose == pose) {
                stopRecording(clearSelection = true)
            }
            statusText.text = getString(R.string.pose_recording_reset_done_format, getString(pose.labelResId))
        } else {
            statusText.text = getString(R.string.pose_recording_reset_failed_format, getString(pose.labelResId))
        }
    }

    private fun maybePersistRecording(
        normalizedLandmarks: List<NormalizedLandmark>,
        worldLandmarks: List<Landmark>
    ) {
        val target = recordingPose ?: return
        if (countdownTimer == null) return

        val now = SystemClock.elapsedRealtime()
        recordingFrames.addLast(
            RecordingFrame(
                timestampMs = now,
                normalizedLandmarks = normalizedLandmarks,
                worldLandmarks = worldLandmarks
            )
        )
        trimFrameBuffer(now)

        // The selected label is the user's calibration input. Requiring the heuristic
        // to agree here would make it impossible to correct that heuristic's mistakes.
        if (!PersonalizedPoseMatcher.hasUsableLandmarks(target.physicalPose, normalizedLandmarks)) {
            statusText.setText(
                if (normalizedLandmarks.isEmpty()) {
                    R.string.pose_recording_move_into_frame
                } else {
                    R.string.pose_recording_missing_upper_body
                }
            )
            return
        }
        statusText.text = getString(R.string.pose_recording_hold_pose_steady)
    }

    private fun finalizeRecording() {
        val target = recordingPose ?: return stopRecording(clearSelection = true)
        val now = SystemClock.elapsedRealtime()
        trimFrameBuffer(now)
        val stableWindowStart = now - STABILITY_WINDOW_MS
        val stableWindow = recordingFrames.filter { it.timestampMs >= stableWindowStart }
        // Calibrate the user's explicit label, including when the automatic classifier
        // is wrong. Only positive, stable upper-body observations are eligible.
        val targetFrames = stableWindow.filter {
            PersonalizedPoseMatcher.hasUsableLandmarks(target.physicalPose, it.normalizedLandmarks)
        }
        val hasAnyLandmarks = stableWindow.any { it.normalizedLandmarks.isNotEmpty() }
        val hasPoseConsistency = stableWindow.isNotEmpty() &&
            targetFrames.size.toFloat() / stableWindow.size >= MIN_POSE_MATCH_RATIO
        val hasLowMotion = hasLowMotionStreak(targetFrames)
        val isRecent = targetFrames.lastOrNull()?.let { now - it.timestampMs <= MAX_VALID_FRAME_GAP_MS } == true
        val failureMessageRes = when {
            !hasAnyLandmarks -> R.string.pose_recording_move_into_frame
            targetFrames.isEmpty() -> R.string.pose_recording_missing_upper_body
            !hasPoseConsistency || !hasLowMotion || !isRecent -> R.string.pose_recording_hold_pose_steady
            else -> null
        }

        if (failureMessageRes != null) {
            statusText.setText(failureMessageRes)
            stopRecording(clearSelection = true)
            return
        }

        if (targetFrames.isEmpty()) {
            statusText.setText(R.string.pose_recording_hold_pose_steady)
            stopRecording(clearSelection = true)
            return
        }

        val representativeFrame = selectRepresentativeFrame(targetFrames)
        val saveResult = poseDataStore.savePoseSample(
            target,
            representativeFrame.normalizedLandmarks,
            representativeFrame.worldLandmarks
        )
        if (saveResult.isSuccess) {
            statusText.text = getString(R.string.pose_recording_saved_format, getString(target.labelResId))
            adapter.refreshCustomState()
            movementAnalyzer?.refreshPersonalizedSamples()
        } else {
            statusText.text = getString(R.string.pose_recording_save_failed_format, getString(target.labelResId))
        }
        stopRecording(clearSelection = true)
    }

    private fun trimFrameBuffer(now: Long) {
        while (recordingFrames.isNotEmpty() && now - recordingFrames.first().timestampMs > FRAME_BUFFER_WINDOW_MS) {
            recordingFrames.removeFirst()
        }
    }

    private fun hasLowMotionStreak(frames: List<RecordingFrame>): Boolean {
        if (frames.size < MIN_STABLE_FRAME_COUNT) return false
        if (frames.last().timestampMs - frames.first().timestampMs < MIN_STABLE_DURATION_MS) return false
        for (index in 1 until frames.size) {
            val previous = frames[index - 1]
            val current = frames[index]
            val delta = averageLandmarkDelta(previous.normalizedLandmarks, current.normalizedLandmarks)
            if (current.timestampMs - previous.timestampMs !in 1L..MAX_VALID_FRAME_GAP_MS ||
                delta > MAX_AVERAGE_LANDMARK_DELTA ||
                !PersonalizedPoseMatcher.hasStableCalibrationAnchors(
                    frames.first().normalizedLandmarks, current.normalizedLandmarks
                )
            ) return false
        }
        return true
    }

    private fun averageLandmarkDelta(
        previous: List<NormalizedLandmark>,
        current: List<NormalizedLandmark>
    ): Float {
        var sum = 0f
        var used = 0
        for (index in PersonalizedPoseMatcher.CALIBRATION_LANDMARK_INDICES) {
            val prev = previous.getOrNull(index) ?: continue
            val now = current.getOrNull(index) ?: continue
            if (!isPresent(prev) || !isPresent(now)) continue
            val dx = now.x() - prev.x()
            val dy = now.y() - prev.y()
            sum += sqrt(dx * dx + dy * dy)
            used += 1
        }
        return if (used == 0) INVALID_DELTA else sum / used.toFloat()
    }

    private fun selectRepresentativeFrame(frames: List<RecordingFrame>): RecordingFrame {
        require(frames.isNotEmpty()) { "No frames available for representative selection" }
        val indices = PersonalizedPoseMatcher.CALIBRATION_LANDMARK_INDICES
        val averages = Array<FloatArray?>(indices.maxOrNull()!! + 1) { null }
        for (landmarkIndex in indices) {
            var sumX = 0f
            var sumY = 0f
            var count = 0
            frames.forEach { frame ->
                val landmark = frame.normalizedLandmarks.getOrNull(landmarkIndex)
                if (landmark != null && isPresent(landmark)) {
                    sumX += landmark.x()
                    sumY += landmark.y()
                    count += 1
                }
            }
            if (count > 0) {
                averages[landmarkIndex] = floatArrayOf(sumX / count, sumY / count)
            }
        }

        return frames.minByOrNull { frame ->
            var total = 0f
            var used = 0
            for (landmarkIndex in indices) {
                val average = averages[landmarkIndex] ?: continue
                val landmark = frame.normalizedLandmarks.getOrNull(landmarkIndex) ?: continue
                if (!isPresent(landmark)) continue
                val dx = landmark.x() - average[0]
                val dy = landmark.y() - average[1]
                total += (dx * dx) + (dy * dy)
                used += 1
            }
            if (used == 0) INVALID_DELTA else total / used
        } ?: frames.last()
    }

    private fun isPresent(landmark: NormalizedLandmark?): Boolean {
        return landmark != null && PersonalizedPoseMatcher.isUsableLandmark(landmark)
    }

    private fun stopRecording(clearSelection: Boolean) {
        countdownTimer?.cancel()
        countdownTimer = null
        countdownText.visibility = android.view.View.GONE
        recordingFrames.clear()
        setListInteractionEnabled(true)
        if (clearSelection) {
            recordingPose = null
        }
    }

    private fun setListInteractionEnabled(enabled: Boolean) {
        recyclerView.isEnabled = enabled
        adapter.setInteractionEnabled(enabled)
    }

    private class PoseRecordingAdapter(
        private val poses: List<PoseDataStore.PrayerPose>,
        private val dataStore: PoseDataStore,
        private val onRecordClick: (PoseDataStore.PrayerPose) -> Unit,
        private val onResetClick: (PoseDataStore.PrayerPose) -> Unit
    ) : RecyclerView.Adapter<PoseRecordingViewHolder>() {
        private val customStates = poses.associateWith { hasCalibration(it) }.toMutableMap()
        private var interactionsEnabled = true

        private fun hasCalibration(pose: PoseDataStore.PrayerPose): Boolean =
            dataStore.loadAllSamples().any { it.physicalPose == pose.physicalPose }

        override fun onCreateViewHolder(parent: android.view.ViewGroup, viewType: Int): PoseRecordingViewHolder {
            val view = android.view.LayoutInflater.from(parent.context)
                .inflate(R.layout.pose_recording_item, parent, false)
            return PoseRecordingViewHolder(view)
        }

        override fun getItemCount(): Int = poses.size

        override fun onBindViewHolder(holder: PoseRecordingViewHolder, position: Int) {
            val pose = poses[position]
            holder.bind(
                pose = pose,
                hasCustomData = customStates[pose] == true,
                interactionsEnabled = interactionsEnabled,
                onRecordClick = onRecordClick,
                onResetClick = onResetClick
            )
        }

        fun refreshCustomState() {
            poses.forEachIndexed { index, pose ->
                val oldState = customStates[pose] == true
                val newState = hasCalibration(pose)
                if (oldState != newState) {
                    customStates[pose] = newState
                    notifyItemChanged(index)
                }
            }
        }

        fun setInteractionEnabled(enabled: Boolean) {
            if (interactionsEnabled == enabled) return
            interactionsEnabled = enabled
            notifyItemRangeChanged(0, itemCount)
        }
    }

    private class PoseRecordingViewHolder(view: android.view.View) : RecyclerView.ViewHolder(view) {
        private val label = view.findViewById<TextView>(R.id.poseRecordingItemLabel)
        private val status = view.findViewById<TextView>(R.id.poseRecordingItemStatus)
        private val recordButton = view.findViewById<MaterialButton>(R.id.poseRecordingItemRecordButton)
        private val resetButton = view.findViewById<MaterialButton>(R.id.poseRecordingItemResetButton)
        private val stateIndicator = view.findViewById<android.view.View>(R.id.poseRecordingItemIndicator)

        fun bind(
            pose: PoseDataStore.PrayerPose,
            hasCustomData: Boolean,
            interactionsEnabled: Boolean,
            onRecordClick: (PoseDataStore.PrayerPose) -> Unit,
            onResetClick: (PoseDataStore.PrayerPose) -> Unit
        ) {
            val context = itemView.context
            label.text = context.getString(pose.labelResId)
            status.text = context.getString(
                if (hasCustomData) R.string.pose_recording_item_custom else R.string.pose_recording_item_default
            )
            stateIndicator.setBackgroundColor(
                ContextCompat.getColor(
                    context,
                    if (hasCustomData) R.color.pose_recording_custom else R.color.pose_recording_default
                )
            )
            recordButton.isEnabled = interactionsEnabled
            recordButton.setOnClickListener { onRecordClick(pose) }
            resetButton.isEnabled = interactionsEnabled && hasCustomData
            resetButton.setOnClickListener { onResetClick(pose) }
        }
    }

    private data class RecordingFrame(
        val timestampMs: Long,
        val normalizedLandmarks: List<NormalizedLandmark>,
        val worldLandmarks: List<Landmark>
    )

    companion object {
        private val CALIBRATION_POSES = listOf(
            PoseDataStore.PrayerPose.QIYAM_START,
            PoseDataStore.PrayerPose.RUKU,
            PoseDataStore.PrayerPose.JALSA,
            PoseDataStore.PrayerPose.SUJUD_FIRST
        )
        private const val RECORDING_DURATION_SECONDS = 8
        private const val ONE_SECOND_MS = 1_000L
        private const val REQUIRED_STABLE_DURATION_MS = RECORDING_DURATION_SECONDS * ONE_SECOND_MS
        private const val STABILITY_WINDOW_MS = 2_000L
        private const val FRAME_BUFFER_WINDOW_MS = 5_000L
        // Normalized coordinate-space delta threshold (~3% per axis) tolerated as "still".
        private const val MAX_AVERAGE_LANDMARK_DELTA = 0.03f
        private const val INVALID_DELTA = Float.MAX_VALUE
        // Require enough usable observations in the recent window; no heuristic-label agreement.
        private const val MIN_POSE_MATCH_RATIO = 0.7f
        private const val MIN_STABLE_FRAME_COUNT = 3
        private const val MIN_STABLE_DURATION_MS = 800L
        private const val MAX_VALID_FRAME_GAP_MS = 750L
        private const val STATE_RECORDING_POSE_ID = "state_recording_pose_id"
        private const val TAG = "PoseRecordingActivity"
    }
}
