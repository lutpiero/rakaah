package com.lutpiero.rakaah

import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Adds a fixed-camera, torso-only path after observing a stable standing reference.
 *
 * Frontal ruku and sujud can hide both knees. Their visible shoulders and hips still
 * provide positive geometry: a bow lowers the shoulders while the pelvis stays near
 * its standing image position; sujud lowers the pelvis and torso together. The torso
 * direction is compared with this session's standing direction, not an assumed world
 * Y/gravity axis. A lowered upright torso can likewise identify sitting without feet.
 *
 * This cannot recover a person or pelvis outside the image. Perspective can also make
 * the height bands overlap; those frames stay UNKNOWN and may need personal calibration.
 * Keep the camera fixed. Lateral/scale jumps invalidate the reference, but camera motion
 * cannot always be distinguished from body motion using landmarks alone.
 */
class FrontPoseClassifier {
    private var reference: Torso? = null
    private val standingSamples = ArrayList<TimedTorso>()
    private var lastTimestampMs: Long? = null

    fun classify(
        worldLandmarks: List<Landmark>,
        normalizedLandmarks: List<NormalizedLandmark>,
        timestampMs: Long
    ): PhysicalPose {
        val geometry = PoseClassifier.classify(worldLandmarks, normalizedLandmarks)
        val previousTimestamp = lastTimestampMs
        if (timestampMs < 0 || (previousTimestamp != null && timestampMs <= previousTimestamp)) {
            standingSamples.clear()
            return PhysicalPose.UNKNOWN
        }
        lastTimestampMs = timestampMs
        if (previousTimestamp != null && timestampMs - previousTimestamp > MAX_FRAME_GAP_MS) {
            standingSamples.clear()
        }

        val torso = extractTorso(worldLandmarks, normalizedLandmarks)
        if (geometry == PhysicalPose.STANDING && torso != null) {
            learnStanding(torso, timestampMs)
        } else {
            standingSamples.clear()
        }

        // Preserve complete-leg evidence. Personalized calibration is resolved separately.
        if (geometry != PhysicalPose.UNKNOWN) return geometry
        val baseline = reference ?: return PhysicalPose.UNKNOWN
        torso ?: return PhysicalPose.UNKNOWN
        if (hasPositionJump(baseline, torso)) {
            reference = null
            return PhysicalPose.UNKNOWN
        }

        val torsoRatio = torso.length / baseline.length
        if (torsoRatio !in 0.5f..2f) return PhysicalPose.UNKNOWN
        val imageScale = baseline.imageHeight
        val pelvisDrop = (torso.hipY - baseline.hipY) / imageScale
        val shoulderDrop = (torso.shoulderY - baseline.shoulderY) / imageScale
        val alignment = torso.up.dot(baseline.up)
        val hipsNearStanding = pelvisDrop in -0.35f..0.35f
        val hipsLowered = pelvisDrop in 0.65f..3.5f
        val headDrop = if (torso.headY != null && baseline.headY != null) {
            (torso.headY - baseline.headY) / imageScale
        } else null
        // An observed head moving upward contradicts a supposed lowered torso. A hidden
        // face is not a contradiction: in sujud the face often points toward the floor.
        val headAgreesWithLowering = headDrop == null || headDrop >= -0.1f
        val handsAgreeWithSujud = torso.wristY == null ||
            torso.wristY >= baseline.hipY - imageScale * 0.15f

        val candidate = when {
            hipsNearStanding && abs(shoulderDrop) <= 0.3f && alignment >= 0.85f ->
                PhysicalPose.STANDING

            hipsNearStanding && shoulderDrop >= 0.35f && alignment in -0.25f..0.65f &&
                headAgreesWithLowering -> PhysicalPose.BOWING

            hipsLowered && shoulderDrop >= 0.8f && alignment <= 0.45f &&
                headAgreesWithLowering && handsAgreeWithSujud -> PhysicalPose.PROSTRATING

            hipsLowered && shoulderDrop >= 0.45f && alignment >= 0.8f ->
                PhysicalPose.SITTING

            else -> PhysicalPose.UNKNOWN
        }
        // Missing legs are allowed; visible legs that contradict a candidate are not.
        // In particular, retain the full classifier's straight-vs-folded conflict veto.
        val knees = reliableKneeAngles(worldLandmarks, normalizedLandmarks)
        return when (candidate) {
            PhysicalPose.STANDING, PhysicalPose.BOWING ->
                if (knees.any { it <= 120f }) PhysicalPose.UNKNOWN else candidate
            PhysicalPose.PROSTRATING, PhysicalPose.SITTING ->
                if (knees.any { it >= 145f }) PhysicalPose.UNKNOWN else candidate
            PhysicalPose.UNKNOWN -> PhysicalPose.UNKNOWN
        }
    }

    fun reset() {
        reference = null
        standingSamples.clear()
        lastTimestampMs = null
    }

    private fun learnStanding(torso: Torso, timestampMs: Long) {
        if (torso.imageHeight < MIN_STANDING_IMAGE_HEIGHT) {
            standingSamples.clear()
            return
        }
        val first = standingSamples.firstOrNull()
        if (first != null && !sameStandingPosition(first.torso, torso)) standingSamples.clear()
        standingSamples += TimedTorso(timestampMs, torso)
        val start = standingSamples.first().timestampMs
        if (standingSamples.size < MIN_STANDING_SAMPLES || timestampMs - start < STANDING_HOLD_MS) return

        val samples = standingSamples.map { it.torso }
        val averagedUp = samples.map { it.up }.reduce { total, value -> total + value }.unit()
        if (averagedUp != null) {
            reference = Torso(
                up = averagedUp,
                length = samples.map { it.length }.average().toFloat(),
                shoulderY = samples.map { it.shoulderY }.average().toFloat(),
                hipY = samples.map { it.hipY }.average().toFloat(),
                centerX = samples.map { it.centerX }.average().toFloat(),
                shoulderWidth = samples.map { it.shoulderWidth }.average().toFloat(),
                headY = samples.mapNotNull { it.headY }.averageOrNull(),
                wristY = samples.mapNotNull { it.wristY }.averageOrNull()
            )
        }
        standingSamples.clear()
    }

    private fun sameStandingPosition(first: Torso, current: Torso): Boolean {
        val tolerance = max(0.015f, first.imageHeight * 0.2f)
        return abs(first.shoulderY - current.shoulderY) <= tolerance &&
            abs(first.hipY - current.hipY) <= tolerance &&
            abs(first.centerX - current.centerX) <= tolerance &&
            current.shoulderWidth / first.shoulderWidth in 0.8f..1.25f &&
            first.up.dot(current.up) >= 0.95f
    }

    private fun hasPositionJump(baseline: Torso, current: Torso): Boolean =
        abs(current.centerX - baseline.centerX) > max(0.15f, baseline.shoulderWidth * 0.85f) ||
            current.shoulderWidth / baseline.shoulderWidth !in 0.45f..2.5f

    private fun extractTorso(
        world: List<Landmark>,
        normalized: List<NormalizedLandmark>
    ): Torso? {
        fun imagePoint(index: Int): NormalizedLandmark? = normalized.getOrNull(index)
            ?.takeIf(PoseClassifier::isReliableLandmark)
        // Two observed shoulders anchor scale and horizontal movement. At least one
        // same-side hip is needed; no inferred knee, absent pelvis, or head-only shortcut.
        val leftShoulder = imagePoint(11) ?: return null
        val rightShoulder = imagePoint(12) ?: return null
        val sides = listOf(11 to 23, 12 to 24).mapNotNull { (shoulderIndex, hipIndex) ->
            val shoulder = reliableWorldPoint(world, normalized, shoulderIndex) ?: return@mapNotNull null
            val hip = reliableWorldPoint(world, normalized, hipIndex) ?: return@mapNotNull null
            val vector = shoulder - hip
            val length = vector.length()
            if (!length.isFinite() || length < 0.05f) return@mapNotNull null
            Triple(vector, length, imagePoint(hipIndex)!!)
        }
        if (sides.isEmpty()) return null
        val direction = sides.map { it.first }.reduce { sum, value -> sum + value }.unit() ?: return null
        val shoulderWidth = sqrt(
            (leftShoulder.x() - rightShoulder.x()).let { it * it } +
                (leftShoulder.y() - rightShoulder.y()).let { it * it }
        )
        if (shoulderWidth < 0.015f) return null
        val shoulderX = (leftShoulder.x() + rightShoulder.x()) / 2f
        val hipX = sides.map { it.third.x() }.average().toFloat()
        return Torso(
            up = direction,
            length = sides.map { it.second }.average().toFloat(),
            shoulderY = (leftShoulder.y() + rightShoulder.y()) / 2f,
            hipY = sides.map { it.third.y() }.average().toFloat(),
            centerX = (shoulderX + hipX) / 2f,
            shoulderWidth = shoulderWidth,
            headY = listOf(0, 7, 8).mapNotNull { imagePoint(it)?.y() }.averageOrNull(),
            wristY = listOf(15, 16).mapNotNull { imagePoint(it)?.y() }.averageOrNull()
        )
    }

    private fun List<Float>.averageOrNull(): Float? = if (isEmpty()) null else average().toFloat()

    private fun reliableWorldPoint(
        world: List<Landmark>,
        normalized: List<NormalizedLandmark>,
        index: Int
    ): Vec3? {
        val imagePoint = normalized.getOrNull(index) ?: return null
        if (!PoseClassifier.isReliableLandmark(imagePoint)) return null
        val point = world.getOrNull(index) ?: return null
        if (!point.x().isFinite() || !point.y().isFinite() || !point.z().isFinite()) return null
        if (point.presence().isPresent && point.presence().get() !in 0.5f..1f) return null
        if (point.visibility().isPresent && point.visibility().get() !in 0.5f..1f) return null
        return Vec3(point.x(), point.y(), point.z())
    }

    private fun reliableKneeAngles(
        world: List<Landmark>,
        normalized: List<NormalizedLandmark>
    ): List<Float> = listOf(Triple(23, 25, 27), Triple(24, 26, 28)).mapNotNull { (hip, knee, ankle) ->
        val a = reliableWorldPoint(world, normalized, hip) ?: return@mapNotNull null
        val b = reliableWorldPoint(world, normalized, knee) ?: return@mapNotNull null
        val c = reliableWorldPoint(world, normalized, ankle) ?: return@mapNotNull null
        val thigh = a - b
        val shin = c - b
        if (thigh.length() < 0.02f || shin.length() < 0.02f) return@mapNotNull null
        val denominator = thigh.length() * shin.length()
        if (!denominator.isFinite()) return@mapNotNull null
        Math.toDegrees(acos((thigh.dot(shin) / denominator).coerceIn(-1f, 1f)).toDouble()).toFloat()
    }

    private data class TimedTorso(val timestampMs: Long, val torso: Torso)
    private data class Torso(
        val up: Vec3,
        val length: Float,
        val shoulderY: Float,
        val hipY: Float,
        val centerX: Float,
        val shoulderWidth: Float,
        val headY: Float?,
        val wristY: Float?
    ) {
        val imageHeight: Float get() = hipY - shoulderY
    }
    private data class Vec3(val x: Float, val y: Float, val z: Float) {
        operator fun plus(other: Vec3) = Vec3(x + other.x, y + other.y, z + other.z)
        operator fun minus(other: Vec3) = Vec3(x - other.x, y - other.y, z - other.z)
        fun dot(other: Vec3): Float = x * other.x + y * other.y + z * other.z
        fun length(): Float = sqrt(dot(this))
        fun unit(): Vec3? = length().takeIf { it.isFinite() && it > 0.0001f }
            ?.let { Vec3(x / it, y / it, z / it) }
    }

    companion object {
        private const val STANDING_HOLD_MS = 600L
        private const val MIN_STANDING_SAMPLES = 3
        private const val MAX_FRAME_GAP_MS = 750L
        private const val MIN_STANDING_IMAGE_HEIGHT = 0.04f
    }
}
