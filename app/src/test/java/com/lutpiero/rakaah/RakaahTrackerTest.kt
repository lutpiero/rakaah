package com.lutpiero.rakaah

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RakaahTrackerTest {
    private val oneRakaah = listOf(
        PhysicalPose.BOWING,
        PhysicalPose.STANDING,
        PhysicalPose.PROSTRATING,
        PhysicalPose.SITTING,
        PhysicalPose.PROSTRATING
    )

    @Test
    fun `starts on first rakaah with none completed and waits for standing`() {
        val tracker = RakaahTracker()
        val state = tracker.currentState()

        assertEquals(Movement.QIYAM, state.movement)
        assertEquals(1, state.rakaahCount)
        assertEquals(0, state.completedRakaahs)
        assertFalse(state.isInitialized)
        assertEquals(setOf(PhysicalPose.STANDING), tracker.expectedPhysicalPoses())
    }

    @Test
    fun `starting camera in the middle of a rakaah does not create a count`() {
        val tracker = RakaahTracker()
        listOf(
            PhysicalPose.UNKNOWN, PhysicalPose.BOWING, PhysicalPose.PROSTRATING,
            PhysicalPose.SITTING, PhysicalPose.PROSTRATING
        ).forEach { tracker.observePose(it) }

        assertEquals(Movement.QIYAM, tracker.currentState().movement)
        assertEquals(0, tracker.currentState().completedRakaahs)
        assertFalse(tracker.currentState().isInitialized)

        tracker.observePose(PhysicalPose.STANDING)
        assertTrue(tracker.currentState().isInitialized)
        assertEquals(setOf(PhysicalPose.BOWING), tracker.expectedPhysicalPoses())
    }

    @Test
    fun `second sujud completes rakaah before standing again`() {
        val tracker = startedTracker()
        oneRakaah.dropLast(1).forEach { tracker.observePose(it) }
        assertEquals(0, tracker.currentState().completedRakaahs)

        val secondSujud = tracker.observePose(PhysicalPose.PROSTRATING)
        assertEquals(Movement.SUJUD, secondSujud.movement)
        assertEquals(2, secondSujud.sujudNumber)
        assertEquals(1, secondSujud.rakaahCount)
        assertEquals(1, secondSujud.completedRakaahs)
        assertEquals(
            setOf(PhysicalPose.STANDING, PhysicalPose.SITTING),
            tracker.expectedPhysicalPoses()
        )
    }

    @Test
    fun `a single return to standing starts next rakaah without duplicate Qiyam`() {
        val tracker = startedTracker()
        oneRakaah.forEach { tracker.observePose(it) }

        val standing = tracker.observePose(PhysicalPose.STANDING)
        assertEquals(Movement.QIYAM, standing.movement)
        assertEquals(2, standing.rakaahCount)
        assertEquals(1, standing.completedRakaahs)
        assertEquals(Movement.RUKU, tracker.peekNextMovement())

        tracker.observePose(PhysicalPose.BOWING)
        assertEquals(Movement.RUKU, tracker.currentState().movement)
    }

    @Test
    fun `two three and four rakaah prayers count final rakaah while sitting`() {
        for (total in listOf(2, 3, 4)) {
            val tracker = startedTracker()
            for (rakaah in 1..total) {
                oneRakaah.forEach { tracker.observePose(it) }
                assertEquals(rakaah, tracker.currentState().completedRakaahs)
                assertEquals(rakaah, tracker.currentState().rakaahCount)

                if (rakaah == 2 || rakaah == total) {
                    tracker.observePose(PhysicalPose.SITTING)
                    assertEquals(Movement.TASHAHHUD, tracker.currentState().movement)
                    assertEquals(rakaah, tracker.currentState().completedRakaahs)
                }
                if (rakaah < total) tracker.observePose(PhysicalPose.STANDING)
            }

            repeat(30) { tracker.observePose(PhysicalPose.SITTING) }
            assertEquals(Movement.TASHAHHUD, tracker.currentState().movement)
            assertEquals(total, tracker.currentState().rakaahCount)
            assertEquals(total, tracker.currentState().completedRakaahs)
        }
    }

    @Test
    fun `short sitting after first rakaah does not count as another between-sujud sitting`() {
        val tracker = startedTracker()
        oneRakaah.forEach { tracker.observePose(it) }
        tracker.observePose(PhysicalPose.SITTING)

        // Repeated or spurious prostration during this sitting cannot count another sujud pair.
        repeat(5) {
            tracker.observePose(PhysicalPose.PROSTRATING)
            tracker.observePose(PhysicalPose.SITTING)
        }
        assertEquals(1, tracker.currentState().completedRakaahs)
        assertEquals(Movement.TASHAHHUD, tracker.currentState().movement)

        tracker.observePose(PhysicalPose.STANDING)
        oneRakaah.forEach { tracker.observePose(it) }
        assertEquals(2, tracker.currentState().completedRakaahs)
    }

    @Test
    fun `held poses and duplicate callbacks only count once`() {
        val tracker = startedTracker()
        oneRakaah.forEach { pose -> repeat(30) { tracker.observePose(pose) } }
        assertEquals(1, tracker.currentState().completedRakaahs)

        repeat(30) { tracker.observePose(PhysicalPose.STANDING) }
        assertEquals(2, tracker.currentState().rakaahCount)
        assertEquals(1, tracker.currentState().completedRakaahs)
        assertEquals(Movement.QIYAM, tracker.currentState().movement)
    }

    @Test
    fun `unknown tracking gaps never manufacture a prostration or reset a confirmed count`() {
        val tracker = startedTracker()
        tracker.observePose(PhysicalPose.BOWING)
        repeat(20) { tracker.observePose(PhysicalPose.UNKNOWN) }
        assertEquals(Movement.RUKU, tracker.currentState().movement)
        assertEquals(0, tracker.currentState().completedRakaahs)

        oneRakaah.drop(1).forEach { tracker.observePose(it) }
        repeat(20) { tracker.observePose(PhysicalPose.UNKNOWN) }
        assertEquals(1, tracker.currentState().completedRakaahs)
        assertEquals(2, tracker.currentState().sujudNumber)
    }

    @Test
    fun `missing Itidal blocks the sequence rather than skipping a required movement`() {
        val tracker = startedTracker()
        listOf(
            PhysicalPose.BOWING,
            PhysicalPose.PROSTRATING,
            PhysicalPose.SITTING,
            PhysicalPose.PROSTRATING
        ).forEach { tracker.observePose(it) }

        assertEquals(Movement.RUKU, tracker.currentState().movement)
        assertEquals(0, tracker.currentState().completedRakaahs)
    }

    @Test
    fun `one sujud and standing is not a completed rakaah`() {
        val tracker = startedTracker()
        listOf(
            PhysicalPose.BOWING, PhysicalPose.STANDING,
            PhysicalPose.PROSTRATING, PhysicalPose.STANDING
        ).forEach { tracker.observePose(it) }

        assertEquals(Movement.SUJUD, tracker.currentState().movement)
        assertEquals(1, tracker.currentState().sujudNumber)
        assertEquals(0, tracker.currentState().completedRakaahs)
    }

    @Test
    fun `unexpected pose jitter cannot advance the current phase`() {
        val tracker = startedTracker()
        repeat(10) {
            tracker.observePose(PhysicalPose.SITTING)
            tracker.observePose(PhysicalPose.UNKNOWN)
            tracker.observePose(PhysicalPose.PROSTRATING)
            tracker.observePose(PhysicalPose.STANDING)
        }
        assertEquals(Movement.QIYAM, tracker.currentState().movement)
        assertEquals(0, tracker.currentState().completedRakaahs)
    }

    @Test
    fun `manual cycle contains six advances and no duplicate Qiyam`() {
        val tracker = RakaahTracker()
        val expectedMovements = listOf(
            Movement.RUKU, Movement.ITIDAL, Movement.SUJUD,
            Movement.JALSA, Movement.SUJUD, Movement.QIYAM
        )
        expectedMovements.forEach { expected ->
            assertEquals(expected, tracker.peekNextMovement())
            assertEquals(expected, tracker.nextState().movement)
        }
        assertEquals(2, tracker.currentState().rakaahCount)
        assertEquals(1, tracker.currentState().completedRakaahs)
        assertEquals(Movement.RUKU, tracker.peekNextMovement())
    }

    @Test
    fun `reset clears counts and requires standing to arm camera again`() {
        val tracker = startedTracker()
        oneRakaah.forEach { tracker.observePose(it) }
        tracker.observePose(PhysicalPose.SITTING)

        val resetState = tracker.reset()
        assertEquals(RakaahTracker().currentState(), resetState)
        tracker.observePose(PhysicalPose.PROSTRATING)
        assertEquals(resetState, tracker.currentState())
    }

    @Test
    fun `state survives activity recreation at every phase without recounting`() {
        var tracker = RakaahTracker()
        val sequence = listOf(PhysicalPose.STANDING) + oneRakaah +
            listOf(PhysicalPose.SITTING, PhysicalPose.STANDING) + oneRakaah +
            listOf(PhysicalPose.SITTING)

        sequence.forEach { pose ->
            val state = tracker.observePose(pose)
            val expected = tracker.expectedPhysicalPoses()
            val replacement = RakaahTracker()
            assertEquals(state, replacement.restore(tracker.snapshot()))
            assertEquals(expected, replacement.expectedPhysicalPoses())
            assertEquals(state, replacement.observePose(pose))
            tracker = replacement
        }
        assertEquals(2, tracker.currentState().completedRakaahs)
        assertEquals(Movement.TASHAHHUD, tracker.currentState().movement)
    }

    @Test
    fun `invalid saved states reset safely`() {
        val tracker = startedTracker()
        val invalidSnapshots = listOf(
            RakaahTracker.Snapshot("missing-phase", 3, true),
            RakaahTracker.Snapshot("QIYAM", -1, true),
            RakaahTracker.Snapshot("QIYAM", Int.MAX_VALUE, true),
            RakaahTracker.Snapshot("SECOND_SUJUD", 0, true),
            RakaahTracker.Snapshot("POST_RAKAAH_SITTING", 0, true),
            RakaahTracker.Snapshot("RUKU", 0, false),
            RakaahTracker.Snapshot("QIYAM", 2, false)
        )
        invalidSnapshots.forEach { snapshot ->
            assertEquals(RakaahTracker().currentState(), tracker.restore(snapshot))
        }
    }

    @Test
    fun `movementName on PrayerState returns enum display name`() {
        val state = PrayerState(Movement.ITIDAL, 1)
        assertEquals("I'tidal", state.movementName)
    }

    private fun startedTracker(): RakaahTracker = RakaahTracker().also {
        it.observePose(PhysicalPose.STANDING)
    }
}

class MovementToPhysicalPoseTest {
    @Test
    fun `all movement categories have a camera pose mapping`() {
        val expected = mapOf(
            Movement.QIYAM to PhysicalPose.STANDING,
            Movement.ITIDAL to PhysicalPose.STANDING,
            Movement.RUKU to PhysicalPose.BOWING,
            Movement.SUJUD to PhysicalPose.PROSTRATING,
            Movement.JALSA to PhysicalPose.SITTING,
            Movement.TASHAHHUD to PhysicalPose.SITTING
        )
        assertEquals(Movement.entries.toSet(), expected.keys)
        expected.forEach { (movement, pose) ->
            assertEquals(pose, movementToPhysicalPose(movement))
        }
    }
}
