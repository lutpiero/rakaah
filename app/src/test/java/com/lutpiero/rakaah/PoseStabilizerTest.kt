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
}
