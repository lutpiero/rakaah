package com.lutpiero.rakaah

/**
 * [rakaahCount] is the rakaah currently being performed (one based).
 * [completedRakaahs] advances when the second distinct sujud is confirmed, including
 * the last rakaah, which is not followed by standing up again.
 */
data class PrayerState(
    val movement: Movement,
    val rakaahCount: Int,
    val completedRakaahs: Int = 0,
    val sujudNumber: Int = 0,
    val isInitialized: Boolean = false
) {
    val movementName: String get() = movement.displayName
}

/**
 * Counts an observed, ordered prayer sequence. Camera callers supply stable poses to
 * [observePose]; UNKNOWN or unexpected poses never substitute for a missing movement.
 * In particular, loss of tracking cannot manufacture a sujud.
 *
 * The two sujud have distinct internal phases even though both display [Movement.SUJUD].
 * There is only one Qiyam between rakaahs, so a single return to standing starts the
 * next rakaah. Sitting after the second sujud is kept separate from the sitting between
 * the two sujud. It may be a short rest or Tashahhud; this tracker does not infer that
 * the prayer has finished.
 *
 * All calls should be made on the same thread (the activity's main thread).
 */
class RakaahTracker {
    private enum class Phase(val movement: Movement, val sujudNumber: Int = 0) {
        QIYAM(Movement.QIYAM),
        RUKU(Movement.RUKU),
        ITIDAL(Movement.ITIDAL),
        FIRST_SUJUD(Movement.SUJUD, 1),
        BETWEEN_SUJUD(Movement.JALSA),
        SECOND_SUJUD(Movement.SUJUD, 2),
        POST_RAKAAH_SITTING(Movement.TASHAHHUD);

        val completesRakaah: Boolean
            get() = this == SECOND_SUJUD || this == POST_RAKAAH_SITTING
    }

    /** A small, version-independent value suitable for an Android saved-state Bundle. */
    data class Snapshot(
        val phase: String,
        val completedRakaahs: Int,
        val initialized: Boolean
    )

    private var phase = Phase.QIYAM
    private var completedRakaahs = 0
    private var initialized = false

    fun currentState(): PrayerState = PrayerState(
        movement = phase.movement,
        rakaahCount = if (phase.completesRakaah) completedRakaahs else completedRakaahs + 1,
        completedRakaahs = completedRakaahs,
        sujudNumber = phase.sujudNumber,
        isInitialized = initialized
    )

    /**
     * Poses that can advance/initialize the camera sequence. After the second sujud,
     * both standing for the next rakaah and sitting are legitimate next observations.
     */
    fun expectedPhysicalPoses(): Set<PhysicalPose> {
        if (!initialized) return setOf(PhysicalPose.STANDING)
        return when (phase) {
            Phase.QIYAM -> setOf(PhysicalPose.BOWING)
            Phase.RUKU -> setOf(PhysicalPose.STANDING)
            Phase.ITIDAL, Phase.BETWEEN_SUJUD -> setOf(PhysicalPose.PROSTRATING)
            Phase.FIRST_SUJUD -> setOf(PhysicalPose.SITTING)
            Phase.SECOND_SUJUD -> setOf(PhysicalPose.STANDING, PhysicalPose.SITTING)
            Phase.POST_RAKAAH_SITTING -> setOf(PhysicalPose.STANDING)
        }
    }

    /**
     * Accepts a debounced camera pose. The first standing pose arms automatic tracking;
     * starting the camera while sitting or prostrating cannot create a partial rakaah.
     * Repeated observations of the same accepted pose are harmless.
     */
    fun observePose(pose: PhysicalPose): PrayerState {
        if (pose !in expectedPhysicalPoses()) return currentState()
        if (!initialized) {
            initialized = true
            return currentState()
        }

        val nextPhase = when (phase) {
            Phase.QIYAM -> Phase.RUKU
            Phase.RUKU -> Phase.ITIDAL
            Phase.ITIDAL -> Phase.FIRST_SUJUD
            Phase.FIRST_SUJUD -> Phase.BETWEEN_SUJUD
            Phase.BETWEEN_SUJUD -> Phase.SECOND_SUJUD
            Phase.SECOND_SUJUD -> if (pose == PhysicalPose.SITTING) {
                Phase.POST_RAKAAH_SITTING
            } else {
                Phase.QIYAM
            }
            Phase.POST_RAKAAH_SITTING -> Phase.QIYAM
        }
        return advanceTo(nextPhase)
    }

    /** Returns the manual next movement without changing the tracker. */
    fun peekNextMovement(): Movement = manualNextPhase().movement

    /**
     * Explicit manual correction. A manual step can initialize the tracker without a
     * camera observation. From the second sujud it goes directly to the next Qiyam;
     * optional sitting is handled by [observePose] instead of requiring an extra tap.
     */
    fun nextState(): PrayerState {
        initialized = true
        return advanceTo(manualNextPhase())
    }

    private fun manualNextPhase(): Phase = when (phase) {
        Phase.QIYAM -> Phase.RUKU
        Phase.RUKU -> Phase.ITIDAL
        Phase.ITIDAL -> Phase.FIRST_SUJUD
        Phase.FIRST_SUJUD -> Phase.BETWEEN_SUJUD
        Phase.BETWEEN_SUJUD -> Phase.SECOND_SUJUD
        Phase.SECOND_SUJUD, Phase.POST_RAKAAH_SITTING -> Phase.QIYAM
    }

    private fun advanceTo(nextPhase: Phase): PrayerState {
        if (nextPhase == Phase.SECOND_SUJUD) completedRakaahs++
        phase = nextPhase
        return currentState()
    }

    fun snapshot(): Snapshot = Snapshot(phase.name, completedRakaahs, initialized)

    /** Rejects incomplete or inconsistent saved state rather than restoring a false count. */
    fun restore(snapshot: Snapshot): PrayerState {
        val restoredPhase = Phase.entries.firstOrNull { it.name == snapshot.phase }
        if (restoredPhase == null || snapshot.completedRakaahs !in 0 until Int.MAX_VALUE ||
            (restoredPhase.completesRakaah && snapshot.completedRakaahs == 0) ||
            (!snapshot.initialized && (restoredPhase != Phase.QIYAM || snapshot.completedRakaahs != 0))
        ) {
            return reset()
        }
        phase = restoredPhase
        completedRakaahs = snapshot.completedRakaahs
        initialized = snapshot.initialized
        return currentState()
    }

    fun reset(): PrayerState {
        phase = Phase.QIYAM
        completedRakaahs = 0
        initialized = false
        return currentState()
    }
}
