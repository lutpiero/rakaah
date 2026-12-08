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
        val worldLandmarks: List<LandmarkSample>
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
                worldLandmarks = parseLandmarks(json.optJSONArray("worldLandmarks"))
            ).takeIf { PersonalizedPoseMatcher.hasUsableSample(it.physicalPose, it.normalizedLandmarks) }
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
    }
}

class PersonalizedPoseMatcher(samples: List<PoseDataStore.StoredPoseSample>) {
    private val validSamples = samples.filter { hasUsableSample(it.physicalPose, it.normalizedLandmarks) }

    fun classify(normalizedLandmarks: List<NormalizedLandmark>): PhysicalPose? {
        if (normalizedLandmarks.isEmpty() || validSamples.isEmpty()) return null
        val live = normalizedLandmarks.map(::toSample)
        val distanceByPose = mutableMapOf<PhysicalPose, Float>()
        validSamples.forEach { sample ->
            val common = BODY_INDICES.filter { index ->
                isReliable(sample.normalizedLandmarks.getOrNull(index)) && isReliable(live.getOrNull(index))
            }
            if (!hasRequiredEvidence(sample.physicalPose, common.toSet())) return@forEach
            val storedFrame = referenceFrame(sample.normalizedLandmarks, common) ?: return@forEach
            val liveFrame = referenceFrame(live, common) ?: return@forEach
            var sumSquaredDistance = 0f
            var totalWeight = 0f
            for (index in common) {
                val stored = sample.normalizedLandmarks[index]
                val current = live[index]
                val deltaX = (stored.x - storedFrame.x) / storedFrame.scale -
                    (current.x - liveFrame.x) / liveFrame.scale
                val deltaY = (stored.y - storedFrame.y) / storedFrame.scale -
                    (current.y - liveFrame.y) / liveFrame.scale
                val weight = minOf(confidence(stored), confidence(current))
                sumSquaredDistance += weight * (deltaX * deltaX + deltaY * deltaY)
                totalWeight += weight
            }
            val distance = sqrt(sumSquaredDistance / totalWeight)
            if (distance.isFinite()) {
                distanceByPose[sample.physicalPose] = minOf(
                    distanceByPose[sample.physicalPose] ?: Float.MAX_VALUE,
                    distance
                )
            }
        }

        // Compare physical classes, not individual samples: Qiyam and I'tidal are both standing.
        val ranked = distanceByPose.entries.sortedBy { it.value }
        val best = ranked.firstOrNull() ?: return null
        if (best.value > MATCH_THRESHOLD) return null
        val runnerUp = ranked.getOrNull(1)
        if (runnerUp != null && runnerUp.value - best.value < MIN_CLASS_MARGIN) return null
        return best.key
    }

    companion object {
        private const val NOSE = 0
        private const val LEFT_SHOULDER = 11
        private const val RIGHT_SHOULDER = 12
        private const val LEFT_HIP = 23
        private const val RIGHT_HIP = 24
        private const val LEFT_KNEE = 25
        private const val RIGHT_KNEE = 26
        private const val LEFT_ANKLE = 27
        private const val RIGHT_ANKLE = 28
        private val BODY_INDICES = listOf(
            NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
            LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE
        )
        private const val MIN_BODY_LANDMARKS = 5
        private const val MIN_BODY_SCALE = 0.025f
        // Distances are measured in body-relative units, not fractions of the camera image.
        private const val MATCH_THRESHOLD = 0.18f
        private const val MIN_CLASS_MARGIN = 0.06f

        internal fun hasUsableLandmarks(pose: PhysicalPose, landmarks: List<NormalizedLandmark>): Boolean =
            hasUsableSample(pose, landmarks.map(::toSample))

        internal fun hasUsableSample(pose: PhysicalPose, landmarks: List<PoseDataStore.LandmarkSample>): Boolean {
            val visible = BODY_INDICES.filter { isReliable(landmarks.getOrNull(it)) }
            return hasRequiredEvidence(pose, visible.toSet()) && referenceFrame(landmarks, visible) != null
        }

        private fun hasRequiredEvidence(pose: PhysicalPose, indices: Set<Int>): Boolean {
            if (indices.size < MIN_BODY_LANDMARKS) return false
            if (LEFT_SHOULDER !in indices && RIGHT_SHOULDER !in indices) return false
            if (LEFT_HIP !in indices && RIGHT_HIP !in indices) return false
            return when (pose) {
                // A torso alone cannot distinguish sitting from standing. Require an observed leg.
                PhysicalPose.STANDING, PhysicalPose.SITTING ->
                    setOf(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE).all { it in indices } ||
                        setOf(RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE).all { it in indices }
                // Head/torso alone can look identical in a frontal bow and prostration.
                // At least one visible thigh must distinguish the two; feet may be occluded.
                PhysicalPose.BOWING, PhysicalPose.PROSTRATING -> NOSE in indices &&
                    (setOf(LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE).all { it in indices } ||
                        setOf(RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE).all { it in indices })
                PhysicalPose.UNKNOWN -> false
            }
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
            (landmark.presence ?: 0f) in PoseClassifier.MIN_PRESENCE..1f &&
            (landmark.visibility ?: 0f) in PoseClassifier.MIN_VISIBILITY..1f

        private fun referenceFrame(
            landmarks: List<PoseDataStore.LandmarkSample>,
            indices: List<Int>
        ): ReferenceFrame? {
            val hips = indices.filter { it == LEFT_HIP || it == RIGHT_HIP }.map { landmarks[it] }
            val shoulders = indices.filter { it == LEFT_SHOULDER || it == RIGHT_SHOULDER }.map { landmarks[it] }
            if (hips.isEmpty() || shoulders.isEmpty()) return null
            val hipX = hips.map { it.x }.average().toFloat()
            val hipY = hips.map { it.y }.average().toFloat()
            val shoulderX = shoulders.map { it.x }.average().toFloat()
            val shoulderY = shoulders.map { it.y }.average().toFloat()
            val torsoLength = distance(hipX, hipY, shoulderX, shoulderY)
            val shoulderWidth = if (shoulders.size == 2) {
                distance(shoulders[0].x, shoulders[0].y, shoulders[1].x, shoulders[1].y)
            } else 0f
            val scale = maxOf(torsoLength, shoulderWidth)
            return if (scale >= MIN_BODY_SCALE) ReferenceFrame(hipX, hipY, scale) else null
        }

        private fun distance(x1: Float, y1: Float, x2: Float, y2: Float): Float {
            val dx = x1 - x2
            val dy = y1 - y2
            return sqrt(dx * dx + dy * dy)
        }

        private data class ReferenceFrame(val x: Float, val y: Float, val scale: Float)
    }
}
