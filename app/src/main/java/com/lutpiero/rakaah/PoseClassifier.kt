package com.lutpiero.rakaah

import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Classifies the geometry of a visible person, independently of the prayer sequence.
 *
 * A phone in front of the person foreshortens the torso during ruku. Image-space head
 * height alone therefore cannot distinguish ruku from sujud. Use MediaPipe's metric
 * 3D joint angles and body-relative directions instead of fixed positions in the image.
 * Either reliable side can supply the evidence; an occluded opposite ankle is harmless.
 * Missing or contradictory evidence is UNKNOWN, never an inferred prostration.
 *
 * The phone should be upright, with the whole prayer area visible. These heuristic
 * boundaries still need real-device validation; model coordinates are estimates.
 */
object PoseClassifier {
    internal const val MIN_PRESENCE = 0.5f
    internal const val MIN_VISIBILITY = 0.5f
    internal const val REQUIRED_LANDMARK_COUNT = 29

    private const val NOSE = 0
    private const val MIN_SEGMENT_METERS = 0.02f
    private val SIDES = listOf(
        BodySide(shoulder = 11, hip = 23, knee = 25, ankle = 27),
        BodySide(shoulder = 12, hip = 24, knee = 26, ankle = 28)
    )

    fun classify(
        worldLandmarks: List<Landmark>,
        normalizedLandmarks: List<NormalizedLandmark>
    ): PhysicalPose {
        fun point(index: Int): Vec3? {
            val normalized = normalizedLandmarks.getOrNull(index) ?: return null
            if (!isReliableLandmark(normalized)) return null
            val world = worldLandmarks.getOrNull(index) ?: return null
            if (!world.x().isFinite() || !world.y().isFinite() || !world.z().isFinite()) return null
            // Some MediaPipe versions omit duplicated confidence scores on world points.
            // The normalized point must still provide both scores above the thresholds.
            if (world.presence().isPresent &&
                !isConfidenceAtLeast(world.presence().get(), MIN_PRESENCE)) return null
            if (world.visibility().isPresent &&
                !isConfidenceAtLeast(world.visibility().get(), MIN_VISIBILITY)) return null
            return Vec3(world.x(), world.y(), world.z())
        }

        val nose = point(NOSE)
        val sideResults = SIDES.mapNotNull { side ->
            val shoulder = point(side.shoulder) ?: return@mapNotNull null
            val hip = point(side.hip) ?: return@mapNotNull null
            val knee = point(side.knee) ?: return@mapNotNull null
            val torso = shoulder - hip
            val thigh = knee - hip
            val torsoLength = torso.magnitude()
            val thighLength = thigh.magnitude()
            if (!validSegment(torsoLength) || !validSegment(thighLength) ||
                torsoLength / thighLength !in 0.35f..2.75f) return@mapNotNull null

            val hipAngle = angleBetween(torso, thigh) ?: return@mapNotNull null
            val ankle = point(side.ankle)
            val kneeAngle = ankle?.let {
                val shin = it - knee
                val shinLength = shin.magnitude()
                if (!validSegment(shinLength) || shinLength / thighLength !in 0.35f..2.75f) {
                    return@mapNotNull null
                }
                angleBetween(hip - knee, shin) ?: return@mapNotNull null
            }
            SideResult(
                kneeAngle = kneeAngle,
                pose = classifySide(
                    hipAngle = hipAngle,
                    kneeAngle = kneeAngle,
                    torsoUp = -torso.y / torsoLength,
                    thighDown = thigh.y / thighLength,
                    headAboveHip = nose?.let { (hip.y - it.y) / torsoLength }
                )
            )
        }

        // A side may have an uncertain hip angle but still give strong leg evidence.
        // Keep that evidence: a confident straight leg contradicts a folded-leg sujud
        // estimate on the other side, even if the straight side's pose was UNKNOWN.
        if (sideResults.any { (it.kneeAngle ?: -1f) >= 145f } &&
            sideResults.any { it.kneeAngle != null && it.kneeAngle <= 120f }) {
            return PhysicalPose.UNKNOWN
        }
        val sidePoses = sideResults.map { it.pose }.filter { it != PhysicalPose.UNKNOWN }.distinct()

        // Do not average a visible straight leg with a conflicting folded-leg estimate.
        return sidePoses.singleOrNull() ?: PhysicalPose.UNKNOWN
    }

    /** A high presence score alone does not make an occluded/out-of-frame point reliable. */
    internal fun isReliableLandmark(landmark: NormalizedLandmark): Boolean =
        landmark.x().isFinite() && landmark.y().isFinite() && landmark.z().isFinite() &&
            landmark.x() in 0f..1f && landmark.y() in 0f..1f &&
            isConfidenceAtLeast(landmark.presence().orElse(0f), MIN_PRESENCE) &&
            isConfidenceAtLeast(landmark.visibility().orElse(0f), MIN_VISIBILITY)

    private fun classifySide(
        hipAngle: Float,
        kneeAngle: Float?,
        torsoUp: Float,
        thighDown: Float,
        headAboveHip: Float?
    ): PhysicalPose {
        if (kneeAngle != null) {
            return when {
                kneeAngle >= 150f && hipAngle >= 150f && torsoUp >= 0.55f ->
                    PhysicalPose.STANDING

                // Straight supporting legs distinguish a front-view bow even when its
                // nose projects below the hips. Never turn that image cue into sujud.
                kneeAngle >= 145f && hipAngle in 45f..135f && thighDown >= 0.5f ->
                    PhysicalPose.BOWING

                kneeAngle <= 120f && hipAngle in 55f..145f && torsoUp >= 0.6f ->
                    PhysicalPose.SITTING

                // Folded legs plus a lowered torso are positive sujud evidence. The face
                // may be hidden against the floor, but a clearly raised head contradicts it.
                kneeAngle <= 120f && hipAngle <= 110f && torsoUp <= 0.25f &&
                    (headAboveHip == null || headAboveHip <= 0.35f) ->
                    PhysicalPose.PROSTRATING

                else -> PhysicalPose.UNKNOWN
            }
        }

        // A front camera often loses ankles behind the body. Use a narrower set of
        // positive 3D cues when only shoulder/hip/knee can be trusted. Do not infer from
        // the number of visible points, the face's screen position, or a missing person.
        return when {
            hipAngle in 70f..130f && thighDown >= 0.85f && torsoUp in -0.45f..0.65f ->
                PhysicalPose.BOWING

            hipAngle in 60f..135f && torsoUp >= 0.7f && thighDown <= 0.55f ->
                PhysicalPose.SITTING

            hipAngle <= 65f && torsoUp <= 0.15f &&
                headAboveHip != null && headAboveHip <= 0.1f ->
                PhysicalPose.PROSTRATING

            else -> PhysicalPose.UNKNOWN
        }
    }

    private fun isConfidenceAtLeast(value: Float, minimum: Float): Boolean =
        value.isFinite() && value in minimum..1f

    private fun validSegment(length: Float): Boolean =
        length.isFinite() && length >= MIN_SEGMENT_METERS

    private fun angleBetween(a: Vec3, b: Vec3): Float? {
        val denominator = a.magnitude() * b.magnitude()
        if (!denominator.isFinite() || denominator <= 0f) return null
        val cosine = (a.dot(b) / denominator).coerceIn(-1f, 1f)
        return (acos(cosine) * (180f / PI.toFloat())).takeIf { it.isFinite() }
    }

    private data class BodySide(val shoulder: Int, val hip: Int, val knee: Int, val ankle: Int)
    private data class SideResult(val kneeAngle: Float?, val pose: PhysicalPose)

    private data class Vec3(val x: Float, val y: Float, val z: Float) {
        operator fun minus(other: Vec3): Vec3 = Vec3(x - other.x, y - other.y, z - other.z)
        fun dot(other: Vec3): Float = x * other.x + y * other.y + z * other.z
        fun magnitude(): Float = sqrt(x * x + y * y + z * z)
    }
}
