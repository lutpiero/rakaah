package com.lutpiero.rakaah

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Exercises the actual debounce-to-counter boundary with simulated 10 fps observations. */
class PrayerCountingPipelineTest {
    @Test
    fun `two three and four rakaah frame streams include the final sitting count`() {
        for (total in listOf(2, 3, 4)) {
            val camera = CameraFrames()
            camera.hold(PhysicalPose.STANDING)
            for (rakaah in 1..total) {
                camera.hold(PhysicalPose.BOWING)
                camera.hold(PhysicalPose.STANDING)
                camera.hold(PhysicalPose.PROSTRATING)
                camera.hold(PhysicalPose.SITTING)
                assertEquals(rakaah - 1, camera.state.completedRakaahs)
                camera.hold(PhysicalPose.PROSTRATING)
                assertEquals(rakaah, camera.state.completedRakaahs)

                if (rakaah == 2 || rakaah == total) camera.hold(PhysicalPose.SITTING)
                if (rakaah < total) camera.hold(PhysicalPose.STANDING)
            }

            camera.hold(PhysicalPose.SITTING, frames = 100)
            assertEquals(total, camera.state.completedRakaahs)
            assertEquals(total, camera.state.rakaahCount)
            assertEquals(Movement.TASHAHHUD, camera.state.movement)
            assertEquals(total * 2, camera.confirmedPoses.count { it == PhysicalPose.PROSTRATING })
        }
    }

    @Test
    fun `long first sujud with brief sitting jitter cannot become two sujud`() {
        val camera = CameraFrames()
        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.BOWING)
        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.PROSTRATING, frames = 100)
        camera.hold(PhysicalPose.SITTING, frames = 2) // Only 100 ms between samples.
        camera.hold(PhysicalPose.PROSTRATING, frames = 100)
        camera.hold(PhysicalPose.UNKNOWN, frames = 2)
        camera.hold(PhysicalPose.PROSTRATING, frames = 100)

        assertEquals(Movement.SUJUD, camera.state.movement)
        assertEquals(1, camera.state.sujudNumber)
        assertEquals(0, camera.state.completedRakaahs)
        assertFalse(PhysicalPose.SITTING in camera.confirmedPoses)

        camera.hold(PhysicalPose.SITTING)
        camera.hold(PhysicalPose.PROSTRATING, frames = 100)
        assertEquals(1, camera.state.completedRakaahs)
        assertEquals(2, camera.state.sujudNumber)
    }

    @Test
    fun `unknown frames after bowing or sitting never fabricate a sujud`() {
        val camera = CameraFrames()
        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.BOWING)
        camera.hold(PhysicalPose.UNKNOWN, frames = 100)
        assertEquals(Movement.RUKU, camera.state.movement)
        assertEquals(0, camera.state.completedRakaahs)
        assertFalse(PhysicalPose.PROSTRATING in camera.confirmedPoses)

        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.PROSTRATING)
        camera.hold(PhysicalPose.SITTING)
        camera.hold(PhysicalPose.UNKNOWN, frames = 100)
        assertEquals(Movement.JALSA, camera.state.movement)
        assertEquals(0, camera.state.completedRakaahs)
        assertEquals(1, camera.confirmedPoses.count { it == PhysicalPose.PROSTRATING })

        camera.hold(PhysicalPose.PROSTRATING)
        assertEquals(1, camera.state.completedRakaahs)
    }

    @Test
    fun `camera silence cannot satisfy a pending hold and reacquisition preserves count`() {
        val camera = CameraFrames()
        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.BOWING)
        camera.hold(PhysicalPose.STANDING)
        camera.hold(PhysicalPose.PROSTRATING, frames = 1)
        camera.silence(5_000L)
        camera.hold(PhysicalPose.PROSTRATING, frames = 1)
        assertEquals(Movement.ITIDAL, camera.state.movement)
        assertFalse(PhysicalPose.PROSTRATING in camera.confirmedPoses)

        camera.hold(PhysicalPose.PROSTRATING)
        camera.hold(PhysicalPose.SITTING)
        camera.hold(PhysicalPose.PROSTRATING)
        assertEquals(1, camera.state.completedRakaahs)

        camera.silence(30_000L)
        camera.hold(PhysicalPose.PROSTRATING, frames = 100)
        camera.hold(PhysicalPose.SITTING)
        assertEquals(1, camera.state.completedRakaahs)
        assertEquals(1, camera.state.rakaahCount)
        assertEquals(Movement.TASHAHHUD, camera.state.movement)
    }

    @Test
    fun `reset while standing rearms the sequence using fresh frames`() {
        val camera = CameraFrames()
        camera.hold(PhysicalPose.STANDING)
        assertTrue(camera.state.isInitialized)

        camera.tracker.reset()
        camera.stabilizer.reset()
        assertFalse(camera.state.isInitialized)
        camera.hold(PhysicalPose.STANDING, frames = 1)
        assertFalse(camera.state.isInitialized)
        camera.hold(PhysicalPose.STANDING)
        assertTrue(camera.state.isInitialized)
        camera.hold(PhysicalPose.BOWING)
        assertEquals(Movement.RUKU, camera.state.movement)
        assertEquals(0, camera.state.completedRakaahs)
    }

    @Test
    fun `ruku and both sujud confirm despite alternating brief tracking dropouts`() {
        val camera = CameraFrames()
        camera.hold(PhysicalPose.STANDING)
        for (rakaah in 1..4) {
            repeat(12) { frame ->
                camera.hold(if (frame % 2 == 0) PhysicalPose.BOWING else PhysicalPose.UNKNOWN, frames = 1)
            }
            assertEquals(Movement.RUKU, camera.state.movement)
            camera.hold(PhysicalPose.STANDING)
            repeat(12) { frame ->
                camera.hold(if (frame % 2 == 0) PhysicalPose.PROSTRATING else PhysicalPose.UNKNOWN, frames = 1)
            }
            assertEquals(Movement.SUJUD, camera.state.movement)
            assertEquals(1, camera.state.sujudNumber)
            assertEquals(rakaah - 1, camera.state.completedRakaahs)

            camera.hold(PhysicalPose.SITTING)
            repeat(12) { frame ->
                camera.hold(if (frame % 2 == 0) PhysicalPose.PROSTRATING else PhysicalPose.UNKNOWN, frames = 1)
            }
            assertEquals(2, camera.state.sujudNumber)
            assertEquals(rakaah, camera.state.completedRakaahs)
            if (rakaah == 2 || rakaah == 4) camera.hold(PhysicalPose.SITTING)
            if (rakaah < 4) camera.hold(PhysicalPose.STANDING)
        }
        assertEquals(4, camera.state.completedRakaahs)
        assertEquals(Movement.TASHAHHUD, camera.state.movement)
    }

    private class CameraFrames {
        val tracker = RakaahTracker()
        val stabilizer = PoseStabilizer()
        val confirmedPoses = mutableListOf<PhysicalPose>()
        val state: PrayerState get() = tracker.currentState()
        private var timestampMs = 0L

        fun hold(pose: PhysicalPose, frames: Int = 8) {
            repeat(frames) {
                stabilizer.update(pose, timestampMs)?.let { confirmed ->
                    confirmedPoses += confirmed
                    tracker.observePose(confirmed)
                }
                timestampMs += 100L
            }
        }

        fun silence(durationMs: Long) {
            timestampMs += durationMs
        }
    }
}
