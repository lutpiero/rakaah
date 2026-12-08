package com.lutpiero.rakaah

import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Optional

class PersonalizedPoseMatcherTest {
    @Test
    fun `all four fixed-camera poses match with no hips knees or ankles`() {
        val matcher = calibratedMatcher()
        PHYSICAL_POSES.forEach { pose ->
            val points = upperBody(pose)
            assertTrue(PersonalizedPoseMatcher.hasUsableSample(pose, points))
            assertEquals(pose, matcher.classify(live(points)))
            assertEquals(pose, matcher.resolve(PhysicalPose.UNKNOWN, live(points)))
        }
    }

    @Test
    fun `frontal bow and sujud remain distinct by frame position and apparent size`() {
        val matcher = calibratedMatcher()
        assertEquals(PhysicalPose.BOWING, matcher.classify(live(upperBody(PhysicalPose.BOWING))))
        assertEquals(PhysicalPose.PROSTRATING, matcher.classify(live(upperBody(PhysicalPose.PROSTRATING))))
    }

    @Test
    fun `ear evidence can replace hidden nose during prostration`() {
        val points = upperBody(PhysicalPose.PROSTRATING).toMutableList().apply {
            this[0] = this[0].copy(visibility = 0f)
            this[7] = this[7].copy(visibility = 0f)
        }
        assertTrue(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, points))
        assertEquals(PhysicalPose.PROSTRATING, calibratedMatcher().classify(live(points)))
    }

    @Test
    fun `sujud with every head point hidden can match two visible shoulders and hips`() {
        val stored = withHips(PhysicalPose.PROSTRATING)
        val headHidden = withoutHead(stored)
        val matcher = PersonalizedPoseMatcher(PHYSICAL_POSES.map { sample(it, withHips(it)) })
        assertTrue(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, headHidden))
        assertEquals(PhysicalPose.PROSTRATING, matcher.classify(live(headHidden)))
        assertEquals(PhysicalPose.PROSTRATING, matcher.resolve(PhysicalPose.BOWING, live(headHidden)))
    }

    @Test
    fun `headless calibration requires both hips and rejects a collapsed torso`() {
        val headHidden = withoutHead(withHips(PhysicalPose.PROSTRATING))
        val oneHip = headHidden.toMutableList().apply { this[23] = this[23].copy(visibility = 0f) }
        val collapsedTorso = headHidden.toMutableList().apply {
            this[23] = this[11]
            this[24] = this[12]
        }
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, oneHip))
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, collapsedTorso))
        assertNull(PersonalizedPoseMatcher(listOf(sample(PhysicalPose.PROSTRATING, headHidden))).classify(live(oneHip)))
    }

    @Test
    fun `a foreshortened torso may have overlapping centers but still distinct shoulder and hip widths`() {
        val headHidden = withoutHead(withHips(PhysicalPose.BOWING)).toMutableList().apply {
            this[23] = this[23].copy(y = this[11].y)
            this[24] = this[24].copy(y = this[12].y)
        }
        assertTrue(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, headHidden))
        assertEquals(
            PhysicalPose.BOWING,
            PersonalizedPoseMatcher(listOf(sample(PhysicalPose.BOWING, headHidden))).classify(live(headHidden))
        )
    }

    @Test
    fun `competing classes remain ambiguous when only their common shoulder and hip template is visible`() {
        val bow = withHips(PhysicalPose.BOWING)
        val sujudWithSameTorso = bow.toMutableList().apply {
            this[0] = this[0].copy(y = 0.88f)
            this[7] = this[7].copy(y = 0.88f)
            this[8] = this[8].copy(y = 0.88f)
        }
        val matcher = PersonalizedPoseMatcher(listOf(
            sample(PhysicalPose.BOWING, bow),
            sample(PhysicalPose.PROSTRATING, sujudWithSameTorso)
        ))
        val headHidden = live(withoutHead(bow))
        assertNull(matcher.classify(headHidden))
        assertEquals(PhysicalPose.UNKNOWN, matcher.resolve(PhysicalPose.PROSTRATING, headHidden))
    }

    @Test
    fun `calibrated visibility may be lower while positive presence remains required`() {
        val points = upperBody(PhysicalPose.BOWING).map {
            if (it.presence == 1f) it.copy(visibility = 0.2f, presence = 0.5f) else it
        }
        assertTrue(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, points))
        assertEquals(PhysicalPose.BOWING, calibratedMatcher().classify(live(points)))
        assertNull(calibratedMatcher().classify(live(points.map { it.copy(visibility = 0.19f) })))
        assertNull(calibratedMatcher().classify(live(points.map { it.copy(presence = 0.49f) })))
    }

    @Test
    fun `shoulders alone face alone or one shoulder cannot establish a calibration match`() {
        val points = upperBody(PhysicalPose.BOWING)
        val faceOnly = points.mapIndexed { index, point ->
            if (index == 11 || index == 12) point.copy(visibility = 0f) else point
        }
        val oneShoulder = points.toMutableList().apply { this[11] = this[11].copy(visibility = 0f) }
        val noHead = points.mapIndexed { index, point ->
            if (index in setOf(0, 7, 8)) point.copy(visibility = 0f) else point
        }
        listOf(faceOnly, oneShoulder, noHead).forEach {
            assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, it))
            assertNull(calibratedMatcher().classify(live(it)))
        }
    }

    @Test
    fun `moving the phone or changing scale needs new calibration`() {
        val points = upperBody(PhysicalPose.STANDING)
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, points)))
        val moved = points.map { it.copy(x = it.x + 0.12f, y = it.y + 0.08f) }
        val smaller = points.map { it.copy(x = 0.5f + (it.x - 0.5f) * 0.5f, y = 0.5f + (it.y - 0.5f) * 0.5f) }
        assertNull(matcher.classify(live(moved)))
        assertNull(matcher.classify(live(smaller)))
    }

    @Test
    fun `small motion around a calibrated posture is tolerated`() {
        val points = upperBody(PhysicalPose.BOWING).mapIndexed { index, point ->
            point.copy(x = point.x + if (index % 2 == 0) 0.01f else -0.01f, y = point.y + 0.008f)
        }
        assertEquals(PhysicalPose.BOWING, calibratedMatcher().classify(live(points)))
    }

    @Test
    fun `missing confidence out of frame and nonfinite evidence cannot match`() {
        val points = upperBody(PhysicalPose.BOWING)
        val matcher = calibratedMatcher()
        assertNull(matcher.classify(live(points.map { it.copy(visibility = null, presence = null) })))
        assertNull(matcher.classify(live(points.map { it.copy(x = it.x + 2f) })))
        assertNull(matcher.classify(live(points.map { it.copy(y = Float.NaN) })))
        assertNull(matcher.classify(live(points.map { it.copy(z = Float.POSITIVE_INFINITY) })))
        assertNull(matcher.classify(emptyList()))
        assertEquals(PhysicalPose.UNKNOWN, matcher.resolve(PhysicalPose.STANDING, emptyList()))
    }

    @Test
    fun `hidden hallucinated lower body points cannot dominate calibration`() {
        val points = upperBody(PhysicalPose.PROSTRATING).mapIndexed { index, point ->
            if (index !in CORE) point.copy(x = -100f, y = 100f, visibility = 0f) else point
        }
        assertEquals(PhysicalPose.PROSTRATING, calibratedMatcher().classify(live(points)))
    }

    @Test
    fun `strong calibration can correct a different known heuristic when its rival was recorded`() {
        val matcher = calibratedMatcher()
        assertEquals(
            PhysicalPose.BOWING,
            matcher.resolve(PhysicalPose.STANDING, live(upperBody(PhysicalPose.BOWING)))
        )
        assertEquals(
            PhysicalPose.PROSTRATING,
            matcher.resolve(PhysicalPose.BOWING, live(upperBody(PhysicalPose.PROSTRATING)))
        )
    }

    @Test
    fun `one isolated class cannot override an uncalibrated known rival`() {
        val points = upperBody(PhysicalPose.BOWING)
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.BOWING, points)))
        assertEquals(PhysicalPose.BOWING, matcher.classify(live(points)))
        assertEquals(PhysicalPose.BOWING, matcher.resolve(PhysicalPose.UNKNOWN, live(points)))
        assertEquals(PhysicalPose.STANDING, matcher.resolve(PhysicalPose.STANDING, live(points)))
    }

    @Test
    fun `rival calibration must have comparable head evidence before overriding geometry`() {
        val bow = upperBody(PhysicalPose.BOWING).mapIndexed { index, point ->
            if (index == 7 || index == 8) point.copy(visibility = 0f) else point
        }
        val standingWithEarsOnly = upperBody(PhysicalPose.STANDING).toMutableList().apply {
            this[0] = this[0].copy(visibility = 0f)
        }
        val matcher = PersonalizedPoseMatcher(listOf(
            sample(PhysicalPose.BOWING, bow),
            sample(PhysicalPose.STANDING, standingWithEarsOnly)
        ))
        assertEquals(PhysicalPose.STANDING, matcher.resolve(PhysicalPose.STANDING, live(bow)))
    }

    @Test
    fun `nearby competing calibration returns unknown instead of reverting to a heuristic`() {
        val bow = upperBody(PhysicalPose.BOWING)
        val overlappingSujud = bow.map { it.copy(y = it.y + 0.008f) }
        val matcher = PersonalizedPoseMatcher(listOf(
            sample(PhysicalPose.BOWING, bow),
            sample(PhysicalPose.PROSTRATING, overlappingSujud)
        ))
        assertNull(matcher.classify(live(bow)))
        assertEquals(PhysicalPose.UNKNOWN, matcher.resolve(PhysicalPose.PROSTRATING, live(bow)))
        assertEquals(PhysicalPose.UNKNOWN, matcher.resolve(PhysicalPose.STANDING, live(bow)))
    }

    @Test
    fun `distant competing samples do not block an unrelated geometric classification`() {
        val bow = upperBody(PhysicalPose.BOWING)
        val overlappingSujud = bow.map { it.copy(y = it.y + 0.008f) }
        val matcher = PersonalizedPoseMatcher(listOf(
            sample(PhysicalPose.BOWING, bow),
            sample(PhysicalPose.PROSTRATING, overlappingSujud)
        ))
        assertEquals(PhysicalPose.STANDING, matcher.resolve(PhysicalPose.STANDING, live(upperBody(PhysicalPose.STANDING))))
    }

    @Test
    fun `duplicate prayer labels within the same physical class are not ambiguity`() {
        val points = upperBody(PhysicalPose.STANDING)
        val first = sample(PhysicalPose.STANDING, points)
        val matcher = PersonalizedPoseMatcher(listOf(first, first.copy(poseId = "itidal")))
        assertEquals(PhysicalPose.STANDING, matcher.classify(live(points)))
    }

    @Test
    fun `an unmatched frame falls back to geometry`() {
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, upperBody(PhysicalPose.STANDING))))
        val sitting = live(upperBody(PhysicalPose.SITTING))
        assertNull(matcher.classify(sitting))
        assertEquals(PhysicalPose.SITTING, matcher.resolve(PhysicalPose.SITTING, sitting))
        assertEquals(PhysicalPose.UNKNOWN, matcher.resolve(PhysicalPose.UNKNOWN, sitting))
    }

    @Test
    fun `a weak head outlier cannot be hidden by matching shoulders`() {
        val points = upperBody(PhysicalPose.BOWING)
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.BOWING, points)))
        val livePoints = points.mapIndexed { index, point ->
            when (index) {
                0 -> point.copy(y = point.y + 0.15f, visibility = 0.2f)
                7, 8 -> point.copy(visibility = 0f)
                else -> point
            }
        }
        assertNull(matcher.classify(live(livePoints)))
    }

    @Test
    fun `collapsed shoulders and unknown sample labels are unusable`() {
        val points = upperBody(PhysicalPose.BOWING)
        val collapsed = points.toMutableList().apply { this[12] = this[11] }
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, collapsed))
        assertNull(PersonalizedPoseMatcher(listOf(sample(PhysicalPose.BOWING, collapsed))).classify(live(collapsed)))
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.UNKNOWN, points))
        assertNull(PersonalizedPoseMatcher(listOf(sample(PhysicalPose.UNKNOWN, points))).classify(live(points)))
    }

    @Test
    fun `legacy image samples retain their absolute coordinate meaning`() {
        val points = upperBody(PhysicalPose.BOWING)
        val legacy = sample(PhysicalPose.BOWING, points).copy(profileVersion = 1)
        assertEquals(PhysicalPose.BOWING, PersonalizedPoseMatcher(listOf(legacy)).classify(live(points)))
        assertNull(PersonalizedPoseMatcher(listOf(legacy.copy(profileVersion = 99))).classify(live(points)))
        assertNull(PersonalizedPoseMatcher(listOf(legacy.copy(coordinateSpace = "world_meters"))).classify(live(points)))
    }

    @Test
    fun `new fixed-camera recording replaces every legacy label for that physical class`() {
        val oldPosition = upperBody(PhysicalPose.BOWING)
        val newPosition = oldPosition.map { it.copy(y = it.y - 0.18f) }
        val legacy = sample(PhysicalPose.BOWING, oldPosition).copy(profileVersion = 1, capturedAtMs = 999L)
        val latest = sample(PhysicalPose.BOWING, newPosition).copy(profileVersion = 2, capturedAtMs = 100L)
        val matcher = PersonalizedPoseMatcher(listOf(legacy, latest))
        assertEquals(PhysicalPose.BOWING, matcher.classify(live(newPosition)))
        assertNull(matcher.classify(live(oldPosition)))
    }

    @Test
    fun `newest fixed-camera sample replaces older calibration with another prayer label`() {
        val oldPosition = upperBody(PhysicalPose.PROSTRATING)
        val newPosition = oldPosition.map { it.copy(y = it.y - 0.18f) }
        val oldSecondSujud = sample(PhysicalPose.PROSTRATING, oldPosition).copy(poseId = "sujud_second", capturedAtMs = 100L)
        val newFirstSujud = sample(PhysicalPose.PROSTRATING, newPosition).copy(poseId = "sujud_first", capturedAtMs = 200L)
        val matcher = PersonalizedPoseMatcher(listOf(newFirstSujud, oldSecondSujud))
        assertEquals(PhysicalPose.PROSTRATING, matcher.classify(live(newPosition)))
        assertNull(matcher.classify(live(oldPosition)))
    }

    @Test
    fun `a different class can keep legacy calibration until that class is recorded again`() {
        val legacyStanding = sample(PhysicalPose.STANDING, upperBody(PhysicalPose.STANDING)).copy(profileVersion = 1)
        val newBowing = sample(PhysicalPose.BOWING, upperBody(PhysicalPose.BOWING))
        val matcher = PersonalizedPoseMatcher(listOf(legacyStanding, newBowing))
        assertEquals(PhysicalPose.STANDING, matcher.classify(live(upperBody(PhysicalPose.STANDING))))
        assertEquals(PhysicalPose.BOWING, matcher.resolve(PhysicalPose.STANDING, live(upperBody(PhysicalPose.BOWING))))
    }

    @Test
    fun `recording anchors tolerate minor jitter but reject accumulated drift`() {
        val reference = upperBody(PhysicalPose.BOWING)
        fun shifted(amount: Float) = reference.map { it.copy(x = it.x + amount) }
        assertTrue(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(reference), live(shifted(0.01f))))
        assertTrue(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(shifted(0.02f)), live(shifted(0.04f))))
        assertTrue(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(shifted(0.04f)), live(shifted(0.06f))))
        assertFalse(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(reference), live(shifted(0.06f))))
    }

    @Test
    fun `recording anchors reject one moving landmark even if all others are stationary`() {
        val reference = upperBody(PhysicalPose.BOWING)
        val movingHead = reference.toMutableList().apply { this[0] = this[0].copy(y = this[0].y + 0.05f) }
        assertFalse(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(reference), live(movingHead)))
    }

    @Test
    fun `headless sujud can stay stable through shared shoulder and hip anchors`() {
        val reference = withoutHead(withHips(PhysicalPose.PROSTRATING))
        val slightlyMoved = withHips(PhysicalPose.PROSTRATING).map { it.copy(x = it.x + 0.01f, y = it.y - 0.008f) }
        assertTrue(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(reference), live(slightlyMoved)))
    }

    @Test
    fun `stability rejects missing body evidence and alternating incompatible anchor groups`() {
        val withHead = upperBody(PhysicalPose.BOWING)
        val withTorsoOnly = withoutHead(withHips(PhysicalPose.BOWING))
        val shouldersOnly = withoutHead(withHead)
        assertFalse(PersonalizedPoseMatcher.hasStableCalibrationAnchors(emptyList(), live(withHead)))
        assertFalse(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(withHead), live(shouldersOnly)))
        assertFalse(PersonalizedPoseMatcher.hasStableCalibrationAnchors(live(withHead), live(withTorsoOnly)))
    }

    private fun calibratedMatcher() = PersonalizedPoseMatcher(
        PHYSICAL_POSES.map { sample(it, upperBody(it)) }
    )

    private fun withoutHead(points: List<PoseDataStore.LandmarkSample>) = points.mapIndexed { index, point ->
        if (index in setOf(0, 7, 8)) point.copy(visibility = 0f) else point
    }

    private fun withHips(pose: PhysicalPose): List<PoseDataStore.LandmarkSample> = upperBody(pose).toMutableList().apply {
        val hipY = when (pose) {
            PhysicalPose.STANDING -> 0.58f
            PhysicalPose.BOWING -> 0.43f
            PhysicalPose.PROSTRATING -> 0.64f
            PhysicalPose.SITTING -> 0.80f
            PhysicalPose.UNKNOWN -> error("Test fixture needs a physical pose")
        }
        this[23] = PoseDataStore.LandmarkSample(0.42f, hipY, 0f, 1f, 1f)
        this[24] = PoseDataStore.LandmarkSample(0.58f, hipY, 0f, 1f, 1f)
    }

    private fun upperBody(pose: PhysicalPose): List<PoseDataStore.LandmarkSample> {
        val points = MutableList(33) { PoseDataStore.LandmarkSample(0.5f, 0.5f, 0f, 0f, 0f) }
        fun set(index: Int, x: Float, y: Float) {
            points[index] = PoseDataStore.LandmarkSample(x, y, 0f, 1f, 1f)
        }
        val (headY, shoulderY, halfWidth) = when (pose) {
            PhysicalPose.STANDING -> Triple(0.18f, 0.30f, 0.10f)
            PhysicalPose.BOWING -> Triple(0.54f, 0.46f, 0.16f)
            PhysicalPose.PROSTRATING -> Triple(0.86f, 0.76f, 0.22f)
            PhysicalPose.SITTING -> Triple(0.50f, 0.63f, 0.10f)
            PhysicalPose.UNKNOWN -> error("Test fixture needs a physical pose")
        }
        set(0, 0.5f, headY)
        set(7, 0.5f - halfWidth / 2, headY)
        set(8, 0.5f + halfWidth / 2, headY)
        set(11, 0.5f - halfWidth, shoulderY)
        set(12, 0.5f + halfWidth, shoulderY)
        return points
    }

    private fun live(points: List<PoseDataStore.LandmarkSample>): List<NormalizedLandmark> = points.map {
        NormalizedLandmark.create(it.x, it.y, it.z, Optional.ofNullable(it.visibility), Optional.ofNullable(it.presence))
    }

    private fun sample(pose: PhysicalPose, points: List<PoseDataStore.LandmarkSample>) =
        PoseDataStore.StoredPoseSample(pose.name.lowercase(), pose, 0L, points, emptyList())

    companion object {
        private val CORE = setOf(0, 7, 8, 11, 12, 23, 24)
        private val PHYSICAL_POSES = listOf(
            PhysicalPose.STANDING, PhysicalPose.BOWING, PhysicalPose.PROSTRATING, PhysicalPose.SITTING
        )
    }
}
