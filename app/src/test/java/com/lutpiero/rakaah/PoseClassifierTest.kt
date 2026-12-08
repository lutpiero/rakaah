package com.lutpiero.rakaah

import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import java.util.Optional
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

/** Synthetic geometric regression cases, not a measurement of real-camera accuracy. */
class PoseClassifierTest {
    @Test
    fun `classifies the four physical postures from a front view`() {
        expectedPoses.forEach { pose ->
            assertEquals(pose, fixture(pose).classify())
        }
    }

    @Test
    fun `ruku with nose below hips and straight knees is bowing not sujud`() {
        val frame = fixture(PhysicalPose.BOWING)
        check(frame.normalized[0].y() > frame.normalized[23].y())
        assertEquals(PhysicalPose.BOWING, frame.classify())
    }

    @Test
    fun `sujud remains visible when ankles project above the nose`() {
        val frame = fixture(PhysicalPose.PROSTRATING)
        check(frame.normalized[27].y() < frame.normalized[0].y())
        assertEquals(PhysicalPose.PROSTRATING, frame.classify())
    }

    @Test
    fun `image scale and placement do not change the posture`() {
        expectedPoses.forEach { pose ->
            val frame = fixture(pose)
            listOf(0.35f, 0.6f, 0.9f).forEach { scale ->
                val moved = frame.copy(normalized = frame.normalized.map {
                    NormalizedLandmark.create(
                        (it.x() - 0.5f) * scale + 0.65f,
                        (it.y() - 0.5f) * scale + 0.55f,
                        it.z() * scale,
                        it.visibility(), it.presence()
                    )
                }.toMutableList())
                assertEquals("$pose at scale $scale", pose, moved.classify())
            }
        }
    }

    @Test
    fun `moderate upward phone tilt preserves the four postures`() {
        expectedPoses.forEach { pose ->
            listOf(-20f, 15f, 30f).forEach { pitch ->
                assertEquals("$pose at pitch $pitch", pose, fixture(pose, pitch).classify())
            }
        }
    }

    @Test
    fun `one reliable side suffices when the other leg and shoulder are occluded`() {
        expectedPoses.forEach { pose ->
            val frame = fixture(pose).hide(12, 24, 26, 28)
            assertEquals(pose, frame.classify())
        }
    }

    @Test
    fun `one truncated side does not require a full 29 landmark list`() {
        val frame = fixture(PhysicalPose.STANDING)
        assertEquals(
            PhysicalPose.STANDING,
            frame.copy(
                world = frame.world.take(28).toMutableList(),
                normalized = frame.normalized.take(28).toMutableList()
            ).classify()
        )
    }

    @Test
    fun `front bow can use a vertical thigh when both ankles are hidden`() {
        listOf(0f, 15f, 30f).forEach { pitch ->
            assertEquals(
                PhysicalPose.BOWING,
                fixture(PhysicalPose.BOWING, pitch).hide(27, 28).classify()
            )
        }
    }

    @Test
    fun `positive folded torso and thigh evidence can recognize sujud without ankles`() {
        assertEquals(
            PhysicalPose.PROSTRATING,
            fixture(PhysicalPose.PROSTRATING).hide(27, 28).classify()
        )
    }

    @Test
    fun `upright kneeling geometry can recognize sitting without ankles`() {
        assertEquals(
            PhysicalPose.SITTING,
            fixture(PhysicalPose.SITTING).hide(27, 28).classify()
        )
    }

    @Test
    fun `sujud does not require a visible nose when folded legs and torso are clear`() {
        assertEquals(
            PhysicalPose.PROSTRATING,
            fixture(PhysicalPose.PROSTRATING).hide(0).classify()
        )
    }

    @Test
    fun `a face near the frame bottom alone never implies sujud`() {
        val frame = fixture(PhysicalPose.PROSTRATING).hide(11, 12, 23, 24, 25, 26, 27, 28)
        frame.normalized[0] = normalized(0.5f, 0.95f, 0f)
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `empty or short missing person results are unknown`() {
        assertEquals(PhysicalPose.UNKNOWN, PoseClassifier.classify(emptyList(), emptyList()))
        val frame = fixture(PhysicalPose.PROSTRATING)
        assertEquals(
            PhysicalPose.UNKNOWN,
            PoseClassifier.classify(frame.world.take(12), frame.normalized.take(12))
        )
        assertEquals(PhysicalPose.UNKNOWN, PoseClassifier.classify(emptyList(), frame.normalized))
    }

    @Test
    fun `hidden knees do not create a posture from a torso alone`() {
        expectedPoses.forEach { pose ->
            assertEquals(PhysicalPose.UNKNOWN, fixture(pose).hide(25, 26).classify())
        }
    }

    @Test
    fun `high presence does not override poor visibility`() {
        val frame = fixture(PhysicalPose.PROSTRATING)
        frame.normalized.replaceAll {
            NormalizedLandmark.create(it.x(), it.y(), it.z(), Optional.of(0.1f), Optional.of(0.99f))
        }
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `high visibility does not override poor presence`() {
        val frame = fixture(PhysicalPose.STANDING)
        frame.normalized.replaceAll {
            NormalizedLandmark.create(it.x(), it.y(), it.z(), Optional.of(0.99f), Optional.of(0.1f))
        }
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `missing or nonfinite confidence is not assumed reliable`() {
        assertFalse(PoseClassifier.isReliableLandmark(NormalizedLandmark.create(0.5f, 0.5f, 0f)))
        assertFalse(PoseClassifier.isReliableLandmark(
            NormalizedLandmark.create(0.5f, 0.5f, 0f, Optional.of(Float.NaN), Optional.of(1f))
        ))
    }

    @Test
    fun `out of frame essential points are rejected despite high confidence`() {
        val frame = fixture(PhysicalPose.STANDING)
        listOf(23, 24).forEach { index ->
            frame.normalized[index] = normalized(-0.1f, 0.5f, 0f)
        }
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `nonfinite world joints cannot produce a posture`() {
        val frame = fixture(PhysicalPose.STANDING)
        listOf(23, 24).forEach { index ->
            frame.world[index] = world(Float.NaN, 0f, 0f)
        }
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `coincident torso joints are unknown`() {
        val frame = fixture(PhysicalPose.PROSTRATING)
        frame.world[11] = frame.world[23]
        frame.world[12] = frame.world[24]
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `a confident but degenerate lower leg cannot invoke the ankle missing fallback`() {
        val frame = fixture(PhysicalPose.BOWING)
        frame.world[27] = frame.world[25]
        frame.world[28] = frame.world[26]
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `conflicting confident sides yield unknown instead of an averaged pose`() {
        val frame = fixture(PhysicalPose.BOWING)
        val sitting = fixture(PhysicalPose.SITTING)
        listOf(12, 24, 26, 28).forEach { index ->
            frame.world[index] = sitting.world[index]
            frame.normalized[index] = sitting.normalized[index]
        }
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    @Test
    fun `straight leg evidence still contradicts sujud when its hip angle is uncertain`() {
        val frame = fixture(PhysicalPose.PROSTRATING)
        val standing = fixture(PhysicalPose.STANDING)
        listOf(23, 25, 27).forEach { index ->
            frame.world[index] = standing.world[index]
            frame.normalized[index] = standing.normalized[index]
        }
        // This left hip angle is about 140 degrees: between standing and bowing.
        // Its straight knee must still veto the opposite side's folded-leg estimate.
        frame.world[11] = world(-0.2f, -0.383f, -0.321f)
        frame.normalized[11] = normalized(0.38f, 0.266f, -0.112f)
        assertEquals(PhysicalPose.UNKNOWN, frame.classify())
    }

    private data class Frame(
        val world: MutableList<Landmark>,
        val normalized: MutableList<NormalizedLandmark>
    ) {
        fun classify(): PhysicalPose = PoseClassifier.classify(world, normalized)

        fun hide(vararg indices: Int): Frame {
            indices.forEach { index ->
                val point = normalized[index]
                normalized[index] = NormalizedLandmark.create(
                    point.x(), point.y(), point.z(), Optional.of(0.05f), Optional.of(1f)
                )
            }
            return this
        }
    }

    private fun fixture(pose: PhysicalPose, pitchDegrees: Float = 0f): Frame {
        val points = mutableMapOf<Int, Triple<Float, Float, Float>>()
        fun symmetric(left: Int, right: Int, x: Float, y: Float, z: Float) {
            points[left] = Triple(-x, y, z)
            points[right] = Triple(x, y, z)
        }
        symmetric(23, 24, 0.15f, 0f, 0f)
        when (pose) {
            PhysicalPose.STANDING -> {
                points[0] = Triple(0f, -0.72f, -0.04f)
                symmetric(11, 12, 0.2f, -0.5f, 0f)
                symmetric(25, 26, 0.15f, 0.45f, 0f)
                symmetric(27, 28, 0.15f, 0.9f, 0.02f)
            }
            PhysicalPose.BOWING -> {
                points[0] = Triple(0f, 0.03f, -0.7f)
                symmetric(11, 12, 0.2f, -0.05f, -0.5f)
                symmetric(25, 26, 0.15f, 0.45f, 0f)
                symmetric(27, 28, 0.15f, 0.9f, 0f)
            }
            PhysicalPose.SITTING -> {
                points[0] = Triple(0f, -0.72f, -0.02f)
                symmetric(11, 12, 0.2f, -0.5f, 0f)
                symmetric(25, 26, 0.15f, 0.18f, -0.4f)
                symmetric(27, 28, 0.15f, 0.23f, -0.04f)
            }
            PhysicalPose.PROSTRATING -> {
                points[0] = Triple(0f, 0.35f, -0.6f)
                symmetric(11, 12, 0.2f, 0.2f, -0.4f)
                symmetric(25, 26, 0.15f, 0.3f, -0.2f)
                symmetric(27, 28, 0.15f, 0.32f, 0.15f)
            }
            PhysicalPose.UNKNOWN -> error("No fixture for UNKNOWN")
        }
        val radians = Math.toRadians(pitchDegrees.toDouble())
        val c = cos(radians).toFloat()
        val s = sin(radians).toFloat()
        val worldPoints = MutableList(33) { world(0f, 0f, 0f, 0f) }
        val imagePoints = MutableList(33) { normalized(0f, 0f, 0f, 0f) }
        points.forEach { (index, point) ->
            val (x, originalY, originalZ) = point
            val y = originalY * c - originalZ * s
            val z = originalY * s + originalZ * c
            worldPoints[index] = world(x, y, z)
            imagePoints[index] = normalized(0.5f + x * 0.6f, 0.4f + y * 0.35f, z * 0.35f)
        }
        return Frame(worldPoints, imagePoints)
    }

    private fun normalized(x: Float, y: Float, z: Float, confidence: Float = 1f): NormalizedLandmark =
        NormalizedLandmark.create(x, y, z, Optional.of(confidence), Optional.of(confidence))

    private fun world(x: Float, y: Float, z: Float, confidence: Float = 1f): Landmark =
        Landmark.create(x, y, z, Optional.of(confidence), Optional.of(confidence))

    private val expectedPoses = listOf(
        PhysicalPose.STANDING, PhysicalPose.BOWING, PhysicalPose.SITTING, PhysicalPose.PROSTRATING
    )
}
