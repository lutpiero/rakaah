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
    fun `matches posture after camera distance and framing change`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))
        val moved = stored.map {
            it.copy(x = 0.5f + (it.x - 0.5f) * 0.65f + 0.08f, y = 0.5f + (it.y - 0.5f) * 0.65f + 0.02f)
        }

        assertEquals(PhysicalPose.STANDING, matcher.classify(live(moved)))
    }

    @Test
    fun `a single reliable side can match when the other side is occluded`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))
        val partial = stored.mapIndexed { index, point ->
            if (index in setOf(11, 23, 25, 27)) point.copy(visibility = 0.1f) else point
        }

        assertEquals(PhysicalPose.STANDING, matcher.classify(live(partial)))
    }

    @Test
    fun `high presence cannot compensate for low visibility`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))

        assertNull(matcher.classify(live(stored.map { it.copy(visibility = 0.1f, presence = 1f) })))
        assertNull(matcher.classify(live(stored.map { it.copy(visibility = 1f, presence = 0.1f) })))
    }

    @Test
    fun `missing confidence and out of frame coordinates cannot match`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))

        assertNull(matcher.classify(live(stored.map { it.copy(visibility = null, presence = null) })))
        assertNull(matcher.classify(live(stored.map { it.copy(x = it.x + 2f) })))
        assertNull(matcher.classify(live(stored.map { it.copy(y = Float.NaN) })))
    }

    @Test
    fun `a face and torso without legs cannot invent standing or sitting`() {
        val stored = standing()
        val hiddenLegs = stored.mapIndexed { index, point ->
            if (index >= 25) point.copy(visibility = 0f) else point
        }
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))

        assertNull(matcher.classify(live(hiddenLegs)))
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.SITTING, hiddenLegs))
    }

    @Test
    fun `hidden hallucinated points do not dominate the body match`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, stored)))
        val noisyFaceAndArms = stored.mapIndexed { index, point ->
            if (index !in BODY) point.copy(x = -100f, y = 100f, visibility = 0f) else point
        }

        assertEquals(PhysicalPose.STANDING, matcher.classify(live(noisyFaceAndArms)))
    }

    @Test
    fun `indistinguishable samples from different physical classes are rejected`() {
        val stored = standing()
        val matcher = PersonalizedPoseMatcher(listOf(
            sample(PhysicalPose.STANDING, stored),
            sample(PhysicalPose.SITTING, stored)
        ))

        assertNull(matcher.classify(live(stored)))
    }

    @Test
    fun `multiple prayer labels for the same physical pose are not an ambiguity`() {
        val stored = standing()
        val first = sample(PhysicalPose.STANDING, stored)
        val matcher = PersonalizedPoseMatcher(listOf(first, first.copy(poseId = "itidal")))

        assertEquals(PhysicalPose.STANDING, matcher.classify(live(stored)))
    }

    @Test
    fun `nearest stored class is rejected when posture is too different`() {
        val matcher = PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, standing())))
        val seated = standing().toMutableList().apply {
            this[25] = this[25].copy(x = 0.35f, y = 0.54f)
            this[26] = this[26].copy(x = 0.65f, y = 0.54f)
            this[27] = this[27].copy(y = 0.51f)
            this[28] = this[28].copy(y = 0.51f)
        }

        assertNull(matcher.classify(live(seated)))
    }

    @Test
    fun `bowing calibration may omit ankles but requires a visible thigh`() {
        val upperBody = standing().mapIndexed { index, point ->
            if (index >= 27) point.copy(visibility = 0f) else point
        }

        assertTrue(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, upperBody))
        val noHead = upperBody.toMutableList().apply { this[0] = this[0].copy(visibility = 0f) }
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, noHead))
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, noHead))
        val noThigh = upperBody.mapIndexed { index, point ->
            if (index >= 25) point.copy(visibility = 0f) else point
        }
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.BOWING, noThigh))
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.PROSTRATING, noThigh))
    }

    @Test
    fun `degenerate and unknown samples never match`() {
        val collapsed = standing().map { it.copy(x = 0.5f, y = 0.5f) }
        assertFalse(PersonalizedPoseMatcher.hasUsableSample(PhysicalPose.STANDING, collapsed))
        assertNull(PersonalizedPoseMatcher(listOf(sample(PhysicalPose.STANDING, collapsed))).classify(live(collapsed)))
        assertNull(PersonalizedPoseMatcher(listOf(sample(PhysicalPose.UNKNOWN, standing()))).classify(live(standing())))
        assertNull(PersonalizedPoseMatcher(emptyList()).classify(live(standing())))
    }

    private fun standing(): List<PoseDataStore.LandmarkSample> {
        val points = MutableList(33) { PoseDataStore.LandmarkSample(0.5f, 0.5f, 0f, 0f, 0f) }
        fun set(index: Int, x: Float, y: Float) {
            points[index] = PoseDataStore.LandmarkSample(x, y, 0f, 1f, 1f)
        }
        set(0, 0.5f, 0.15f)
        set(11, 0.4f, 0.28f)
        set(12, 0.6f, 0.28f)
        set(23, 0.44f, 0.5f)
        set(24, 0.56f, 0.5f)
        set(25, 0.44f, 0.7f)
        set(26, 0.56f, 0.7f)
        set(27, 0.44f, 0.92f)
        set(28, 0.56f, 0.92f)
        return points
    }

    private fun live(points: List<PoseDataStore.LandmarkSample>): List<NormalizedLandmark> = points.map {
        NormalizedLandmark.create(it.x, it.y, it.z, Optional.ofNullable(it.visibility), Optional.ofNullable(it.presence))
    }

    private fun sample(pose: PhysicalPose, points: List<PoseDataStore.LandmarkSample>) =
        PoseDataStore.StoredPoseSample(pose.name.lowercase(), pose, 0L, points, emptyList())

    companion object {
        private val BODY = setOf(0, 11, 12, 23, 24, 25, 26, 27, 28)
    }
}
