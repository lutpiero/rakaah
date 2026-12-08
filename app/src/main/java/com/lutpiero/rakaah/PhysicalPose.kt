package com.lutpiero.rakaah

/** Physical postures shared by the detector, personalized samples, and prayer tracker. */
enum class PhysicalPose {
    STANDING,
    BOWING,
    PROSTRATING,
    SITTING,
    UNKNOWN
}

/** Maps a [Movement] to a physical camera-detectable pose. */
fun movementToPhysicalPose(movement: Movement): PhysicalPose = when (movement) {
    Movement.QIYAM, Movement.ITIDAL -> PhysicalPose.STANDING
    Movement.RUKU -> PhysicalPose.BOWING
    Movement.SUJUD -> PhysicalPose.PROSTRATING
    Movement.JALSA, Movement.TASHAHHUD -> PhysicalPose.SITTING
}
