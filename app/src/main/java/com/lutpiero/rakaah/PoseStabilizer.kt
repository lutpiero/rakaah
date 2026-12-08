package com.lutpiero.rakaah

/**
 * Confirms poses using consecutive, timestamped observations, not wall-clock time.
 * A missing/uncertain frame interrupts the hold; silence never becomes a prayer movement.
 */
class PoseStabilizer(
    private val holdDurationMs: Long = 400L,
    private val minimumSamples: Int = 3,
    private val maximumFrameGapMs: Long = 750L
) {
    private var candidate = PhysicalPose.UNKNOWN
    private var candidateSince = 0L
    private var samples = 0
    private var lastTimestamp: Long? = null
    private var stablePose = PhysicalPose.UNKNOWN

    init {
        require(holdDurationMs >= 0 && minimumSamples >= 2 && maximumFrameGapMs > 0)
    }

    /** Returns a newly confirmed pose, or null when no new confirmation is available. */
    fun update(pose: PhysicalPose, timestampMs: Long): PhysicalPose? {
        val previousTimestamp = lastTimestamp
        if (timestampMs < 0 || (previousTimestamp != null && timestampMs <= previousTimestamp)) {
            return null
        }
        lastTimestamp = timestampMs

        if (previousTimestamp != null && timestampMs - previousTimestamp > maximumFrameGapMs) {
            clearCandidate()
            stablePose = PhysicalPose.UNKNOWN
        }

        if (pose == PhysicalPose.UNKNOWN) {
            clearCandidate()
            // Let a reacquired pose be confirmed again. The tracker itself is idempotent.
            stablePose = PhysicalPose.UNKNOWN
            return null
        }

        if (pose != candidate) {
            candidate = pose
            candidateSince = timestampMs
            samples = 1
            return null
        }

        samples++
        if (samples < minimumSamples || timestampMs - candidateSince < holdDurationMs) return null
        if (pose == stablePose) return null

        stablePose = pose
        return pose
    }

    fun reset() {
        clearCandidate()
        stablePose = PhysicalPose.UNKNOWN
        lastTimestamp = null
    }

    private fun clearCandidate() {
        candidate = PhysicalPose.UNKNOWN
        candidateSince = 0L
        samples = 0
    }
}
