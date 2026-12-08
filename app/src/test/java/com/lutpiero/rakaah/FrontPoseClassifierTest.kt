package com.lutpiero.rakaah

import com.google.mediapipe.tasks.components.containers.Landmark
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import java.util.Optional
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Test

/** Mechanical fallback regressions; these fixtures do not measure camera accuracy. */
class FrontPoseClassifierTest {
    @Test
    fun `partial bow cannot be guessed before a standing reference`() {
        assertEquals(PhysicalPose.UNKNOWN, FrontPoseClassifier().observe(frame(PhysicalPose.BOWING).hideLegs(), 0L))
    }

    @Test
    fun `learned standing reference permits bowing with both knees hidden`() {
        assertEquals(PhysicalPose.BOWING, calibrated().observe(frame(PhysicalPose.BOWING).hideLegs(), 900L))
    }

    @Test
    fun `lowered pelvis and torso permit sujud with hidden knees and face`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs().hide(0)
        assertEquals(PhysicalPose.PROSTRATING, calibrated().observe(partial, 900L))
    }

    @Test
    fun `lowered upright torso permits jalsa without knees or feet`() {
        assertEquals(PhysicalPose.SITTING, calibrated().observe(frame(PhysicalPose.SITTING).hideLegs(), 900L))
    }

    @Test
    fun `upright torso at standing height permits itidal with hidden legs`() {
        assertEquals(PhysicalPose.STANDING, calibrated().observe(frame(PhysicalPose.STANDING).hideLegs(), 900L))
    }

    @Test
    fun `reference direction accounts for a tilted camera coordinate system`() {
        val pitch = 35f
        val detector = calibrated(pitch)
        assertEquals(PhysicalPose.BOWING, detector.observe(frame(PhysicalPose.BOWING, pitch).hideLegs(), 900L))
        assertEquals(
            PhysicalPose.PROSTRATING,
            detector.observe(frame(PhysicalPose.PROSTRATING, pitch).hideLegs().hide(0), 1_200L)
        )
    }

    @Test
    fun `pelvis between the separated height bands stays unknown`() {
        val partial = frame(PhysicalPose.BOWING).hideLegs()
        partial.moveImagePoint(23, y = 0.60f)
        partial.moveImagePoint(24, y = 0.60f)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `empty frames do not become sujud`() {
        assertEquals(PhysicalPose.UNKNOWN, calibrated().classify(emptyList(), emptyList(), 900L))
    }

    @Test
    fun `missing hips are not inferred from visible head and shoulders`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs().hide(23, 24)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `one reliable hip still provides a torso observation`() {
        val partial = frame(PhysicalPose.BOWING).hideLegs().hide(24)
        assertEquals(PhysicalPose.BOWING, calibrated().observe(partial, 900L))
    }

    @Test
    fun `unreliable or absent shoulders cannot create a posture`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs().hide(11, 12)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `complete geometric results are preserved`() {
        listOf(PhysicalPose.STANDING, PhysicalPose.BOWING, PhysicalPose.SITTING, PhysicalPose.PROSTRATING).forEach { pose ->
            val frame = frame(pose)
            assertEquals(PoseClassifier.classify(frame.world, frame.image), FrontPoseClassifier().observe(frame, 0L))
        }
    }

    @Test
    fun `at least three standing samples spanning six hundred milliseconds are required`() {
        val detector = FrontPoseClassifier()
        val standing = frame(PhysicalPose.STANDING)
        detector.observe(standing, 0L)
        detector.observe(standing, 600L)
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 650L))
    }

    @Test
    fun `unknown observation interrupts standing reference learning`() {
        val detector = FrontPoseClassifier()
        val standing = frame(PhysicalPose.STANDING)
        detector.observe(standing, 0L)
        detector.observe(standing, 300L)
        detector.classify(emptyList(), emptyList(), 400L)
        detector.observe(standing, 600L)
        detector.observe(standing, 900L)
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 950L))
    }

    @Test
    fun `long frame gap interrupts reference learning`() {
        val detector = FrontPoseClassifier()
        val standing = frame(PhysicalPose.STANDING)
        detector.observe(standing, 0L)
        detector.observe(standing, 300L)
        detector.observe(standing, 1_100L)
        detector.observe(standing, 1_400L)
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 1_450L))
    }

    @Test
    fun `moving while standing does not establish a stable reference`() {
        val detector = FrontPoseClassifier()
        detector.observe(frame(PhysicalPose.STANDING), 0L)
        detector.observe(frame(PhysicalPose.STANDING).shiftX(0.08f), 300L)
        detector.observe(frame(PhysicalPose.STANDING), 600L)
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 900L))
    }

    @Test
    fun `large sideways movement invalidates the reference until standing is observed again`() {
        val detector = calibrated()
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs().shiftX(0.3f), 900L))
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 1_200L))
    }

    @Test
    fun `large shoulder scale jump invalidates the reference`() {
        val detector = calibrated()
        val partial = frame(PhysicalPose.BOWING).hideLegs()
        partial.moveImagePoint(11, x = 0.2f)
        partial.moveImagePoint(12, x = 0.8f)
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(partial, 900L))
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 1_200L))
    }

    @Test
    fun `head visibly rising contradicts a supposed bow`() {
        val partial = frame(PhysicalPose.BOWING).hideLegs()
        partial.moveImagePoint(0, y = 0.05f)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `visible raised hands contradict a supposed sujud`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs()
        partial.moveImagePoint(15, y = 0.25f)
        partial.moveImagePoint(16, y = 0.25f)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `degenerate torso cannot produce a partial pose`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs()
        partial.world[11] = partial.world[23]
        partial.world[12] = partial.world[24]
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `nonfinite world torso is rejected`() {
        val partial = frame(PhysicalPose.PROSTRATING).hideLegs()
        partial.world[23] = world(Float.NaN, 0f, 0f)
        partial.world[24] = world(Float.NaN, 0f, 0f)
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(partial, 900L))
    }

    @Test
    fun `partial torso fallback cannot override contradictory visible straight and folded legs`() {
        val contradictory = frame(PhysicalPose.PROSTRATING)
        val standing = frame(PhysicalPose.STANDING)
        listOf(23, 25, 27).forEach { index -> contradictory.world[index] = standing.world[index] }
        contradictory.world[11] = world(-0.2f, -0.383f, -0.321f)
        assertEquals(PhysicalPose.UNKNOWN, PoseClassifier.classify(contradictory.world, contradictory.image))
        assertEquals(PhysicalPose.UNKNOWN, calibrated().observe(contradictory, 900L))
    }

    @Test
    fun `invalid time cannot confirm a fallback`() {
        val detector = calibrated()
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 600L))
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), -1L))
    }

    @Test
    fun `reset discards the previous camera position reference`() {
        val detector = calibrated()
        detector.reset()
        assertEquals(PhysicalPose.UNKNOWN, detector.observe(frame(PhysicalPose.BOWING).hideLegs(), 900L))
    }

    private fun calibrated(pitchDegrees: Float = 0f): FrontPoseClassifier = FrontPoseClassifier().also { detector ->
        val standing = frame(PhysicalPose.STANDING, pitchDegrees)
        listOf(0L, 300L, 600L).forEach { detector.observe(standing, it) }
    }

    private fun FrontPoseClassifier.observe(frame: Frame, time: Long): PhysicalPose = classify(frame.world, frame.image, time)

    private data class Frame(val world: MutableList<Landmark>, val image: MutableList<NormalizedLandmark>) {
        fun hide(vararg indices: Int): Frame {
            indices.forEach { index ->
                val point = image[index]
                image[index] = NormalizedLandmark.create(point.x(), point.y(), point.z(), Optional.of(0.05f), Optional.of(1f))
            }
            return this
        }
        fun hideLegs(): Frame = hide(25, 26, 27, 28)
        fun moveImagePoint(index: Int, x: Float = image[index].x(), y: Float = image[index].y()) {
            val point = image[index]
            image[index] = NormalizedLandmark.create(x, y, point.z(), point.visibility(), point.presence())
        }
        fun shiftX(amount: Float): Frame {
            image.indices.forEach { index -> moveImagePoint(index, x = image[index].x() + amount) }
            return this
        }
    }

    private fun frame(pose: PhysicalPose, pitchDegrees: Float = 0f): Frame {
        val points = mutableMapOf<Int, Triple<Float, Float, Float>>()
        fun pair(left: Int, right: Int, x: Float, y: Float, z: Float) {
            points[left] = Triple(-x, y, z)
            points[right] = Triple(x, y, z)
        }
        pair(23, 24, 0.15f, 0f, 0f)
        when (pose) {
            PhysicalPose.STANDING -> {
                points[0] = Triple(0f, -0.72f, -0.04f)
                pair(11, 12, 0.2f, -0.5f, 0f)
                pair(25, 26, 0.15f, 0.45f, 0f)
                pair(27, 28, 0.15f, 0.9f, 0.02f)
            }
            PhysicalPose.BOWING -> {
                points[0] = Triple(0f, 0.03f, -0.7f)
                pair(11, 12, 0.2f, -0.05f, -0.5f)
                pair(25, 26, 0.15f, 0.45f, 0f)
                pair(27, 28, 0.15f, 0.9f, 0f)
            }
            PhysicalPose.SITTING -> {
                points[0] = Triple(0f, -0.72f, -0.02f)
                pair(11, 12, 0.2f, -0.5f, 0f)
                pair(25, 26, 0.15f, 0.18f, -0.4f)
                pair(27, 28, 0.15f, 0.23f, -0.04f)
            }
            PhysicalPose.PROSTRATING -> {
                points[0] = Triple(0f, 0.35f, -0.6f)
                pair(11, 12, 0.2f, 0.2f, -0.4f)
                pair(25, 26, 0.15f, 0.3f, -0.2f)
                pair(27, 28, 0.15f, 0.32f, 0.15f)
            }
            PhysicalPose.UNKNOWN -> error("No unknown fixture")
        }
        val worldPoints = MutableList(33) { world(0f, 0f, 0f, 0f) }
        val imagePoints = MutableList(33) { normalized(0f, 0f, 0f) }
        val radians = Math.toRadians(pitchDegrees.toDouble())
        val c = cos(radians).toFloat()
        val s = sin(radians).toFloat()
        points.forEach { (index, point) ->
            val (x, y, z) = point
            worldPoints[index] = world(x, y * c - z * s, y * s + z * c)
            imagePoints[index] = normalized(0.5f + x * 0.5f, 0.5f + y * 0.4f)
        }
        val result = Frame(worldPoints, imagePoints)
        when (pose) {
            PhysicalPose.STANDING -> {
                result.moveImagePoint(0, y = 0.18f)
                result.moveImagePoint(11, y = 0.3f)
                result.moveImagePoint(12, y = 0.3f)
            }
            PhysicalPose.BOWING -> {
                result.moveImagePoint(0, y = 0.53f)
                result.moveImagePoint(11, y = 0.48f)
                result.moveImagePoint(12, y = 0.48f)
            }
            PhysicalPose.SITTING, PhysicalPose.PROSTRATING -> {
                val shoulderY = if (pose == PhysicalPose.SITTING) 0.5f else 0.78f
                result.moveImagePoint(0, y = if (pose == PhysicalPose.SITTING) 0.38f else 0.86f)
                listOf(11, 12).forEach { result.moveImagePoint(it, y = shoulderY) }
                listOf(23, 24).forEach { result.moveImagePoint(it, y = 0.7f) }
                if (pose == PhysicalPose.PROSTRATING) {
                    imagePoints[15] = normalized(0.35f, 0.9f)
                    imagePoints[16] = normalized(0.65f, 0.9f)
                }
            }
            else -> Unit
        }
        return result
    }

    private fun world(x: Float, y: Float, z: Float, confidence: Float = 1f): Landmark =
        Landmark.create(x, y, z, Optional.of(confidence), Optional.of(confidence))

    private fun normalized(x: Float, y: Float, confidence: Float = 1f): NormalizedLandmark =
        NormalizedLandmark.create(x, y, 0f, Optional.of(confidence), Optional.of(confidence))
}
