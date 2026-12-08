package com.lutpiero.rakaah

/**
 * Confirms poses from timestamped positive evidence, tolerating brief uncertain frames.
 * UNKNOWN pauses evidence accumulation and never emits a prayer movement. A prolonged
 * loss of tracking, camera stall, or contradictory known pose discards the candidate.
 */
class PoseStabilizer(
    private val holdDurationMs: Long = 400L,
    private val minimumSamples: Int = 3,
    private val maximumFrameGapMs: Long = 750L,
    private val maximumUnknownDurationMs: Long = 250L
) {
    private var candidate = PhysicalPose.UNKNOWN
    private var candidateSince = 0L
    private var positiveEvidenceMs = 0L
    private var samples = 0
    private var lastTimestamp: Long? = null
    private var previousObservation = PhysicalPose.UNKNOWN
    private var unknownSince: Long? = null
    private var stablePose = PhysicalPose.UNKNOWN

    // Do not accumulate isolated positive frames indefinitely. Also allow the configured
    // minimum samples to arrive at the slowest accepted camera rate.
    private val evidenceWindowMs = maxOf(
        holdDurationMs * 3,
        maximumFrameGapMs * (minimumSamples - 1)
    )

    init {
        require(holdDurationMs >= 0 && minimumSamples >= 2 && maximumFrameGapMs > 0)
        require(maximumUnknownDurationMs >= 0)
    }

    /**
     * Returns a newly confirmed pose, or null. Only intervals following a positive
     * candidate observation add evidence; intervals following UNKNOWN add none.
     * Confirmation also requires a positive observation at the current timestamp.
     */
    fun update(pose: PhysicalPose, timestampMs: Long): PhysicalPose? {
        val previousTimestamp = lastTimestamp
        if (timestampMs < 0 || (previousTimestamp != null && timestampMs <= previousTimestamp)) {
            return null
        }
        val elapsed = previousTimestamp?.let { timestampMs - it } ?: 0L
        lastTimestamp = timestampMs

        if (elapsed > maximumFrameGapMs) {
            clearCandidate()
            previousObservation = PhysicalPose.UNKNOWN
            unknownSince = null
            stablePose = PhysicalPose.UNKNOWN
        }
        if (candidate != PhysicalPose.UNKNOWN && timestampMs - candidateSince > evidenceWindowMs) {
            clearCandidate()
            previousObservation = PhysicalPose.UNKNOWN
        }

        if (pose == PhysicalPose.UNKNOWN) {
            // This observation ends the preceding positive interval, then pauses the
            // clock. It cannot confirm a pose, even if that interval reaches the hold.
            if (candidate != PhysicalPose.UNKNOWN && previousObservation == candidate) {
                positiveEvidenceMs += elapsed
            }
            val missingSince = unknownSince ?: timestampMs.also { unknownSince = it }
            if (timestampMs - missingSince > maximumUnknownDurationMs) {
                clearCandidate()
                stablePose = PhysicalPose.UNKNOWN
            }
            previousObservation = PhysicalPose.UNKNOWN
            return null
        }

        if (unknownSince?.let { timestampMs - it > maximumUnknownDurationMs } == true) {
            clearCandidate()
            stablePose = PhysicalPose.UNKNOWN
        }
        unknownSince = null

        if (pose != candidate) {
            // Positive contradictory evidence starts a new candidate immediately.
            candidate = pose
            candidateSince = timestampMs
            positiveEvidenceMs = 0L
            samples = 1
            previousObservation = pose
            return null
        }

        if (previousObservation == candidate) positiveEvidenceMs += elapsed
        previousObservation = pose
        samples++
        if (samples < minimumSamples || positiveEvidenceMs < holdDurationMs) return null
        if (pose == stablePose) return null

        stablePose = pose
        return pose
    }

    fun reset() {
        clearCandidate()
        stablePose = PhysicalPose.UNKNOWN
        previousObservation = PhysicalPose.UNKNOWN
        unknownSince = null
        lastTimestamp = null
    }

    private fun clearCandidate() {
        candidate = PhysicalPose.UNKNOWN
        candidateSince = 0L
        positiveEvidenceMs = 0L
        samples = 0
    }
}
