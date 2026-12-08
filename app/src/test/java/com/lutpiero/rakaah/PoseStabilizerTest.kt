package com.lutpiero.rakaah

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PoseStabilizerTest {
    @Test
    fun `held pose emits once after enough consecutive observations`() {
        val filter = PoseStabilizer()
        assertNull(filter.update(PhysicalPose.STANDING, 0))
        assertNull(filter.update(PhysicalPose.STANDING, 200))
        assertEquals(PhysicalPose.STANDING, filter.update(PhysicalPose.STANDING, 400))
        assertNull(filter.update(PhysicalPose.STANDING, 600))
        assertNull(filter.update(PhysicalPose.STANDING, 800))
    }

    @Test
    fun `one noisy sitting frame cannot split a held sujud into two`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.PROSTRATING, 0)
        filter.update(PhysicalPose.PROSTRATING, 200)
        assertEquals(PhysicalPose.PROSTRATING, filter.update(PhysicalPose.PROSTRATING, 400))
        assertNull(filter.update(PhysicalPose.SITTING, 600))
        assertNull(filter.update(PhysicalPose.PROSTRATING, 800))
        assertNull(filter.update(PhysicalPose.PROSTRATING, 1000))
        assertNull(filter.update(PhysicalPose.PROSTRATING, 1200))
    }

    @Test
    fun `missing landmarks cannot finish a pose hold or generate sujud`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.SITTING, 0)
        filter.update(PhysicalPose.SITTING, 200)
        assertNull(filter.update(PhysicalPose.UNKNOWN, 400))
        assertNull(filter.update(PhysicalPose.UNKNOWN, 4000))
        assertNull(filter.update(PhysicalPose.SITTING, 4200))
        assertNull(filter.update(PhysicalPose.SITTING, 4400))
        assertEquals(PhysicalPose.SITTING, filter.update(PhysicalPose.SITTING, 4600))
    }

    @Test
    fun `camera stall does not count toward holding time`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.BOWING, 0)
        filter.update(PhysicalPose.BOWING, 200)
        assertNull(filter.update(PhysicalPose.BOWING, 5000))
        assertNull(filter.update(PhysicalPose.BOWING, 5200))
        assertEquals(PhysicalPose.BOWING, filter.update(PhysicalPose.BOWING, 5400))
    }

    @Test
    fun `duplicate or out of order frames cannot satisfy hold`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.STANDING, 1000)
        assertNull(filter.update(PhysicalPose.STANDING, 1000))
        assertNull(filter.update(PhysicalPose.STANDING, 900))
        assertNull(filter.update(PhysicalPose.STANDING, 1400))
        assertEquals(PhysicalPose.STANDING, filter.update(PhysicalPose.STANDING, 1600))
    }

    @Test
    fun `reset requires new evidence even for same pose`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.STANDING, 0)
        filter.update(PhysicalPose.STANDING, 200)
        filter.update(PhysicalPose.STANDING, 400)
        filter.reset()
        assertNull(filter.update(PhysicalPose.STANDING, 600))
        assertNull(filter.update(PhysicalPose.STANDING, 800))
        assertEquals(PhysicalPose.STANDING, filter.update(PhysicalPose.STANDING, 1000))
    }

    @Test
    fun `alternating positive and uncertain frames eventually confirm positive evidence`() {
        val filter = PoseStabilizer()
        for (time in 0L..700L step 100L) {
            val pose = if (time % 200L == 0L) PhysicalPose.BOWING else PhysicalPose.UNKNOWN
            assertNull(filter.update(pose, time))
        }
        assertEquals(PhysicalPose.BOWING, filter.update(PhysicalPose.BOWING, 800))
    }

    @Test
    fun `brief unknown time is paused rather than added to hold duration`() {
        val filter = PoseStabilizer()
        assertNull(filter.update(PhysicalPose.BOWING, 0))
        assertNull(filter.update(PhysicalPose.BOWING, 100))
        assertNull(filter.update(PhysicalPose.UNKNOWN, 200))
        assertNull(filter.update(PhysicalPose.UNKNOWN, 300))
        assertNull(filter.update(PhysicalPose.UNKNOWN, 400))
        // The 250 ms UNKNOWN interval adds no evidence: only 200 ms were positive.
        assertNull(filter.update(PhysicalPose.BOWING, 450))
        assertNull(filter.update(PhysicalPose.BOWING, 550))
        assertEquals(PhysicalPose.BOWING, filter.update(PhysicalPose.BOWING, 650))
    }

    @Test
    fun `unknown frame cannot confirm even when prior positive interval reaches hold`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.PROSTRATING, 0)
        filter.update(PhysicalPose.PROSTRATING, 100)
        filter.update(PhysicalPose.PROSTRATING, 200)
        filter.update(PhysicalPose.PROSTRATING, 300)
        assertNull(filter.update(PhysicalPose.UNKNOWN, 400))
        assertNull(filter.update(PhysicalPose.UNKNOWN, 500))
        assertEquals(PhysicalPose.PROSTRATING, filter.update(PhysicalPose.PROSTRATING, 600))
    }

    @Test
    fun `unknown gap over grace clears previous positive evidence`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.BOWING, 0)
        filter.update(PhysicalPose.BOWING, 100)
        filter.update(PhysicalPose.BOWING, 200)
        filter.update(PhysicalPose.UNKNOWN, 300)
        assertNull(filter.update(PhysicalPose.BOWING, 551))
        assertNull(filter.update(PhysicalPose.BOWING, 651))
        assertNull(filter.update(PhysicalPose.BOWING, 751))
        assertNull(filter.update(PhysicalPose.BOWING, 851))
        assertEquals(PhysicalPose.BOWING, filter.update(PhysicalPose.BOWING, 951))
    }

    @Test
    fun `contradictory known pose clears partial evidence immediately`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.BOWING, 0)
        filter.update(PhysicalPose.BOWING, 100)
        filter.update(PhysicalPose.BOWING, 200)
        assertNull(filter.update(PhysicalPose.SITTING, 250))
        assertNull(filter.update(PhysicalPose.BOWING, 300))
        assertNull(filter.update(PhysicalPose.BOWING, 400))
        assertNull(filter.update(PhysicalPose.BOWING, 500))
        assertNull(filter.update(PhysicalPose.BOWING, 600))
        assertEquals(PhysicalPose.BOWING, filter.update(PhysicalPose.BOWING, 700))
    }

    @Test
    fun `brief uncertainty in held sujud does not emit duplicate stable events`() {
        val filter = PoseStabilizer()
        filter.update(PhysicalPose.PROSTRATING, 0)
        filter.update(PhysicalPose.PROSTRATING, 200)
        assertEquals(PhysicalPose.PROSTRATING, filter.update(PhysicalPose.PROSTRATING, 400))
        for (time in 500L..1500L step 100L) {
            val pose = if (time % 200L == 0L) PhysicalPose.PROSTRATING else PhysicalPose.UNKNOWN
            assertNull(filter.update(pose, time))
        }
    }

    @Test
    fun `sparse isolated positives cannot accumulate forever`() {
        val filter = PoseStabilizer()
        for (cycle in 0L..40L) {
            // Only 30 ms positive evidence every 260 ms; each individual dropout is
            // short, but the bounded evidence window rejects this very weak signal.
            assertNull(filter.update(PhysicalPose.PROSTRATING, cycle * 260))
            assertNull(filter.update(PhysicalPose.UNKNOWN, cycle * 260 + 30))
        }
    }

}
