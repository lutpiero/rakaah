package com.lutpiero.rakaah

import android.content.Context
import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.charset.StandardCharsets
import kotlin.math.sqrt

class PoseDataStore(context: Context) {

    enum class PrayerPose(
        val id: String,
        val labelResId: Int,
        val physicalPose: PhysicalPose
    ) {
        QIYAM_START("qiyam_start", R.string.prayer_pose_qiyam_start, PhysicalPose.STANDING),
        TAKBIR("takbir", R.string.prayer_pose_takbir, PhysicalPose.STANDING),
        QIYAM_AFTER_TAKBIR("qiyam_after_takbir", R.string.prayer_pose_qiyam_after_takbir, PhysicalPose.STANDING),
        RUKU("ruku", R.string.prayer_pose_ruku, PhysicalPose.BOWING),
        ITIDAL("itidal", R.string.prayer_pose_itidal, PhysicalPose.STANDING),
        SUJUD_FIRST("sujud_first", R.string.prayer_pose_sujud_first, PhysicalPose.PROSTRATING),
        JALSA("jalsa", R.string.prayer_pose_jalsa, PhysicalPose.SITTING),
        SUJUD_SECOND("sujud_second", R.string.prayer_pose_sujud_second, PhysicalPose.PROSTRATING),
        TASHAHHUD("tashahhud", R.string.prayer_pose_tashahhud, PhysicalPose.SITTING),
        SALAM("salam", R.string.prayer_pose_salam, PhysicalPose.SITTING);

        companion object {
            fun fromId(id: String): PrayerPose? = entries.firstOrNull { it.id == id }
        }
    }

    data class LandmarkSample(
        val x: Float,
        val y: Float,
        val z: Float,
        val visibility: Float? = null,
        val presence: Float? = null
    )

    data class StoredPoseSample(
        val poseId: String,
        val physicalPose: PhysicalPose,
        val capturedAtMs: Long,
        val normalizedLandmarks: List<LandmarkSample>,
        val worldLandmarks: List<LandmarkSample>,
        val profileVersion: Int = CURRENT_PROFILE_VERSION,
        val coordinateSpace: String = IMAGE_NORMALIZED_COORDINATES
    )

    private val poseDir = File(context.filesDir, "$PERSONALIZED_POSE_DIR/$LOCAL_PROFILE_ID").apply {
        if (!exists()) mkdirs()
    }

    fun savePoseSample(
        pose: PrayerPose,
        normalizedLandmarks: List<NormalizedLandmark>,
        worldLandmarks: List<Landmark>
    ): Result<Unit> = runCatching {
        val normalizedSamples = normalizedLandmarks.map {
            LandmarkSample(
                x = it.x(),
                y = it.y(),
                z = it.z(),
                visibility = it.visibility().orElse(null),
                presence = it.presence().orElse(null)
            )
        }
        require(PersonalizedPoseMatcher.hasUsableSample(pose.physicalPose, normalizedSamples)) {
            "Not enough visible body landmarks to record this pose"
        }
        val worldSamples = worldLandmarks.map {
            LandmarkSample(
                x = it.x(),
                y = it.y(),
                z = it.z(),
                visibility = it.visibility().orElse(null),
                presence = it.presence().orElse(null)
            )
        }

        val json = JSONObject()
            .put("profileVersion", CURRENT_PROFILE_VERSION)
            .put("coordinateSpace", IMAGE_NORMALIZED_COORDINATES)
            .put("poseId", pose.id)
            .put("physicalPose", pose.physicalPose.name)
            .put("capturedAtMs", System.currentTimeMillis())
            .put("normalizedLandmarks", normalizedSamples.toJsonArray())
            .put("worldLandmarks", worldSamples.toJsonArray())

        val bytes = json.toString().toByteArray(StandardCharsets.UTF_8)
        require(bytes.size <= MAX_FILE_SIZE_BYTES) {
            "Pose sample is too large (${bytes.size} bytes, max allowed: $MAX_FILE_SIZE_BYTES bytes)"
        }

        val target = poseFile(pose)
        val temp = File(target.parentFile, "${target.name}.tmp")
        temp.writeBytes(bytes)
        if (!temp.renameTo(target)) {
            temp.delete()
            error("Failed to persist pose sample")
        }
    }

    fun deletePoseSample(pose: PrayerPose): Boolean {
        val file = poseFile(pose)
        return !file.exists() || file.delete()
    }

    fun hasCustomPose(pose: PrayerPose): Boolean {
        return loadPoseSample(pose) != null
    }

    fun loadAllSamples(): List<StoredPoseSample> {
        return PrayerPose.entries.mapNotNull { loadPoseSample(it) }
    }

    private fun loadPoseSample(pose: PrayerPose): StoredPoseSample? {
        val file = poseFile(pose)
        if (!file.exists() || file.length() <= 0L || file.length() > MAX_FILE_SIZE_BYTES) {
            return null
        }
        return runCatching {
            val json = JSONObject(file.readText())
            val physicalPose = PhysicalPose.valueOf(json.optString("physicalPose", pose.physicalPose.name))
            require(physicalPose == pose.physicalPose)
            require(json.optString("poseId", pose.id) == pose.id)
            StoredPoseSample(
                poseId = json.optString("poseId", pose.id),
                physicalPose = physicalPose,
                capturedAtMs = json.optLong("capturedAtMs", 0L),
                normalizedLandmarks = parseLandmarks(json.optJSONArray("normalizedLandmarks")),
                worldLandmarks = parseLandmarks(json.optJSONArray("worldLandmarks")),
                // Earlier samples already stored absolute normalized image coordinates.
                profileVersion = json.optInt("profileVersion", 1),
                coordinateSpace = json.optString("coordinateSpace", IMAGE_NORMALIZED_COORDINATES)
            ).takeIf {
                it.profileVersion in 1..CURRENT_PROFILE_VERSION &&
                    it.coordinateSpace == IMAGE_NORMALIZED_COORDINATES &&
                    PersonalizedPoseMatcher.hasUsableSample(it.physicalPose, it.normalizedLandmarks)
            }
        }.getOrNull()
    }

    private fun parseLandmarks(array: JSONArray?): List<LandmarkSample> {
        if (array == null) return emptyList()
        val result = ArrayList<LandmarkSample>(array.length())
        for (i in 0 until array.length()) {
            // Never skip an invalid entry: doing so shifts every subsequent landmark's index.
            val item = array.optJSONObject(i) ?: return emptyList()
            val x = item.optDouble("x", Double.NaN).toFloat()
            val y = item.optDouble("y", Double.NaN).toFloat()
            val z = item.optDouble("z", Double.NaN).toFloat()
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return emptyList()
            result += LandmarkSample(
                x = x,
                y = y,
                z = z,
                visibility = item.optFloatOrNull("visibility"),
                presence = item.optFloatOrNull("presence")
            )
        }
        return result
    }

    private fun JSONObject.optFloatOrNull(key: String): Float? {
        return optDouble(key, Double.NaN).takeIf { !it.isNaN() }?.toFloat()
    }

    private fun List<LandmarkSample>.toJsonArray(): JSONArray {
        return JSONArray().also { array ->
            forEach { landmark ->
                array.put(
                    JSONObject()
                        .put("x", landmark.x)
                        .put("y", landmark.y)
                        .put("z", landmark.z)
                        .apply {
                            landmark.visibility?.let { put("visibility", it) }
                            landmark.presence?.let { put("presence", it) }
                        }
                )
            }
        }
    }

    private fun poseFile(pose: PrayerPose): File = File(poseDir, "pose_${pose.id}.json")

    companion object {
        private const val PERSONALIZED_POSE_DIR = "personalized_poses"
        private const val LOCAL_PROFILE_ID = "default_local_profile"
        internal const val MAX_FILE_SIZE_BYTES = 256 * 1024L
        internal const val CURRENT_PROFILE_VERSION = 2
        internal const val IMAGE_NORMALIZED_COORDINATES = "image_normalized"
    }
}

/**
 * Matches explicit user calibration for the current stationary phone placement.
 *
 * Absolute image coordinates deliberately preserve head height and apparent shoulder
 * width: centering and scaling a frontal bow and sujud can make them look identical.
 * Re-record the four physical postures after moving the phone or changing its angle.
 */
class PersonalizedPoseMatcher(samples: List<PoseDataStore.StoredPoseSample>) {
    private val validSamples = selectActiveSamples(samples)

    /** Returns only a close, unambiguous calibrated match. */
    fun classify(normalizedLandmarks: List<NormalizedLandmark>): PhysicalPose? {
        val evaluation = evaluate(normalizedLandmarks)
        return evaluation.best?.key?.takeUnless { evaluation.ambiguous }
    }

    /**
     * A calibrated label can correct a heuristic even when that heuristic is not UNKNOWN.
     * To override another known class, that class must have comparable calibration too;
     * otherwise a single example cannot establish that the two postures are distinct.
     * Nearby conflicting calibration is explicit uncertainty, not permission to fall
     * back to the heuristic that the user was trying to correct.
     */
    fun resolve(geometryPose: PhysicalPose, normalizedLandmarks: List<NormalizedLandmark>): PhysicalPose {
        if (normalizedLandmarks.isEmpty()) return PhysicalPose.UNKNOWN
        val evaluation = evaluate(normalizedLandmarks)
        val best = evaluation.best ?: return geometryPose
        if (evaluation.ambiguous) return PhysicalPose.UNKNOWN
        return if (geometryPose == PhysicalPose.UNKNOWN || geometryPose == best.key ||
            geometryPose in evaluation.distanceByPose
        ) best.key else geometryPose
    }

    private fun evaluate(normalizedLandmarks: List<NormalizedLandmark>): Evaluation {
        if (normalizedLandmarks.isEmpty() || validSamples.isEmpty()) return Evaluation()
        val live = normalizedLandmarks.map(::toSample)
        val distanceByPose = mutableMapOf<PhysicalPose, Float>()
        validSamples.forEach { sample ->
            val common = CALIBRATION_LANDMARK_INDICES.filter { index ->
                isReliable(sample.normalizedLandmarks.getOrNull(index)) && isReliable(live.getOrNull(index))
            }
            if (!hasRequiredEvidence(sample.physicalPose, common.toSet()) ||
                !hasUsableGeometry(sample.normalizedLandmarks, common) || !hasUsableGeometry(live, common)
            ) return@forEach

            val headCount = common.count { it in HEAD_INDICES }
            val hipCount = common.count { it in HIP_INDICES }
            var sumSquaredDistance = 0f
            var totalWeight = 0f
            var maximumSquaredDistance = 0f
            for (index in common) {
                val stored = sample.normalizedLandmarks[index]
                val current = live[index]
                val deltaX = stored.x - current.x
                val deltaY = stored.y - current.y
                val squaredDistance = deltaX * deltaX + deltaY * deltaY
                // Balance head, shoulders and hips as anatomical groups. Extra facial
                // points must not drown out the observed torso during prostration.
                val groupSize = when (index) {
                    in HEAD_INDICES -> headCount
                    in HIP_INDICES -> hipCount
                    else -> 2
                }
                val weight = minOf(confidence(stored), confidence(current)) / groupSize
                sumSquaredDistance += weight * squaredDistance
                totalWeight += weight
                maximumSquaredDistance = maxOf(maximumSquaredDistance, squaredDistance)
            }
            // A weakly weighted outlier cannot be hidden by the other matching points.
            val distance = maxOf(
                sqrt(sumSquaredDistance / totalWeight),
                sqrt(maximumSquaredDistance) / 2f
            )
            if (distance.isFinite()) {
                distanceByPose[sample.physicalPose] = minOf(
                    distanceByPose[sample.physicalPose] ?: Float.MAX_VALUE,
                    distance
                )
            }
        }

        // Multiple Qiyam/I'tidal samples are the same physical class, not rivals.
        val ranked = distanceByPose.entries.sortedBy { it.value }
        val best = ranked.firstOrNull()?.takeIf { it.value <= MATCH_THRESHOLD }
            ?: return Evaluation(distanceByPose = distanceByPose)
        val runnerUp = ranked.getOrNull(1)
        val ambiguous = runnerUp != null &&
            runnerUp.value <= MATCH_THRESHOLD + MIN_CLASS_MARGIN &&
            runnerUp.value - best.value < MIN_CLASS_MARGIN
        return Evaluation(best, ambiguous, distanceByPose)
    }

    private data class Evaluation(
        val best: Map.Entry<PhysicalPose, Float>? = null,
        val ambiguous: Boolean = false,
        val distanceByPose: Map<PhysicalPose, Float> = emptyMap()
    )

    companion object {
        private const val NOSE = 0
        private const val LEFT_EAR = 7
        private const val RIGHT_EAR = 8
        private const val LEFT_SHOULDER = 11
        private const val RIGHT_SHOULDER = 12
        private const val LEFT_HIP = 23
        private const val RIGHT_HIP = 24
        private val HEAD_INDICES = setOf(NOSE, LEFT_EAR, RIGHT_EAR)
        private val HIP_INDICES = setOf(LEFT_HIP, RIGHT_HIP)
        internal val CALIBRATION_LANDMARK_INDICES = listOf(
            NOSE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP
        )
        internal const val MIN_CALIBRATION_PRESENCE = 0.5f
        internal const val MIN_CALIBRATION_VISIBILITY = 0.2f
        private const val MIN_SHOULDER_SPAN = 0.035f
        private const val MIN_HIP_SPAN = 0.025f
        private const val MIN_TORSO_SPAN = 0.025f
        // Thresholds are fractions of the fixed camera image, not normalized body size.
        private const val MATCH_THRESHOLD = 0.045f
        private const val MIN_CLASS_MARGIN = 0.015f
        private const val MAX_CALIBRATION_ANCHOR_DISPLACEMENT = 0.04f

        private fun selectActiveSamples(samples: List<PoseDataStore.StoredPoseSample>): List<PoseDataStore.StoredPoseSample> {
            val usable = samples.filter {
                it.profileVersion in 1..PoseDataStore.CURRENT_PROFILE_VERSION &&
                    it.coordinateSpace == PoseDataStore.IMAGE_NORMALIZED_COORDINATES &&
                    hasUsableSample(it.physicalPose, it.normalizedLandmarks)
            }
            return usable.groupBy { it.physicalPose }.values.flatMap { samePose ->
                val latestFixedCameraSample = samePose.filter { it.profileVersion >= 2 }
                    .maxByOrNull { it.capturedAtMs }
                // One new recording replaces every older label for that physical pose.
                // Legacy Qiyam/Takbir/I'tidal or Sujud 2 files must not remain active
                // after the four-pose setup has calibrated a different phone placement.
                if (latestFixedCameraSample != null) listOf(latestFixedCameraSample) else samePose
            }
        }

        internal fun hasUsableLandmarks(pose: PhysicalPose, landmarks: List<NormalizedLandmark>): Boolean =
            hasUsableSample(pose, landmarks.map(::toSample))

        internal fun hasUsableSample(pose: PhysicalPose, landmarks: List<PoseDataStore.LandmarkSample>): Boolean {
            val visible = CALIBRATION_LANDMARK_INDICES.filter { isReliable(landmarks.getOrNull(it)) }
            return hasRequiredEvidence(pose, visible.toSet()) && hasUsableGeometry(landmarks, visible)
        }

        /** Shared with recording so a sample that can match is not rejected by stricter leg rules. */
        internal fun isUsableLandmark(landmark: NormalizedLandmark): Boolean = isReliable(toSample(landmark))

        /**
         * Check every frame against a fixed recording anchor, not just its predecessor.
         * Adjacent frames can each move a little while the person drifts across the view.
         * Both frames must share positive body evidence; two stationary shoulders alone
         * cannot establish that an intermittently visible head or torso stayed still.
         */
        internal fun hasStableCalibrationAnchors(
            reference: List<NormalizedLandmark>,
            current: List<NormalizedLandmark>
        ): Boolean {
            val referenceSamples = reference.map(::toSample)
            val currentSamples = current.map(::toSample)
            val common = CALIBRATION_LANDMARK_INDICES.filter {
                isReliable(referenceSamples.getOrNull(it)) && isReliable(currentSamples.getOrNull(it))
            }
            if (!hasRequiredBodyEvidence(common.toSet()) ||
                !hasUsableGeometry(referenceSamples, common) || !hasUsableGeometry(currentSamples, common)
            ) return false
            return common.all {
                distance(referenceSamples[it], currentSamples[it]) <= MAX_CALIBRATION_ANCHOR_DISPLACEMENT + 0.000001f
            }
        }

        private fun hasRequiredEvidence(pose: PhysicalPose, indices: Set<Int>): Boolean =
            pose != PhysicalPose.UNKNOWN && hasRequiredBodyEvidence(indices)

        private fun hasRequiredBodyEvidence(indices: Set<Int>): Boolean =
            LEFT_SHOULDER in indices && RIGHT_SHOULDER in indices &&
                (HEAD_INDICES.any { it in indices } || HIP_INDICES.all { it in indices })

        private fun hasUsableGeometry(landmarks: List<PoseDataStore.LandmarkSample>, indices: List<Int>): Boolean {
            val left = landmarks.getOrNull(LEFT_SHOULDER) ?: return false
            val right = landmarks.getOrNull(RIGHT_SHOULDER) ?: return false
            if (!isReliable(left) || !isReliable(right)) return false
            if (distance(left, right) < MIN_SHOULDER_SPAN) return false
            if (HEAD_INDICES.any { it in indices }) return true

            // Sujud can hide every facial point. Two visible shoulders AND two visible
            // hips remain positive torso evidence; shoulders alone are insufficient.
            val leftHip = landmarks.getOrNull(LEFT_HIP) ?: return false
            val rightHip = landmarks.getOrNull(RIGHT_HIP) ?: return false
            if (!isReliable(leftHip) || !isReliable(rightHip)) return false
            if (distance(leftHip, rightHip) < MIN_HIP_SPAN) return false
            // Use observed side lengths so a foreshortened torso is allowed when its
            // shoulder/hip centers overlap, but collapsed duplicate points are rejected.
            return (distance(left, leftHip) + distance(right, rightHip)) / 2f >= MIN_TORSO_SPAN
        }

        private fun distance(a: PoseDataStore.LandmarkSample, b: PoseDataStore.LandmarkSample): Float {
            val dx = a.x - b.x
            val dy = a.y - b.y
            return sqrt(dx * dx + dy * dy)
        }

        private fun toSample(landmark: NormalizedLandmark) = PoseDataStore.LandmarkSample(
            landmark.x(), landmark.y(), landmark.z(),
            landmark.visibility().orElse(null), landmark.presence().orElse(null)
        )

        private fun confidence(landmark: PoseDataStore.LandmarkSample): Float =
            minOf(landmark.presence ?: 0f, landmark.visibility ?: 0f)

        private fun isReliable(landmark: PoseDataStore.LandmarkSample?): Boolean = landmark != null &&
            landmark.x.isFinite() && landmark.y.isFinite() && landmark.z.isFinite() &&
            landmark.x in 0f..1f && landmark.y in 0f..1f &&
            (landmark.presence ?: 0f) in MIN_CALIBRATION_PRESENCE..1f &&
            (landmark.visibility ?: 0f) in MIN_CALIBRATION_VISIBILITY..1f
    }
}
