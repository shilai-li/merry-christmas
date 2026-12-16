package com.merrychristmas.spatial.spatial

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Sample emitted when evaluating a frame of two-hand or dual-controller poses.
 */
data class TwoHandGestureOutput(
    /** True while both hands/controllers are actively engaged in the ceiling push-apart gesture. */
    val engaged: Boolean,
    /** Signed horizontal separation delta in meters (+ = pushing apart to open, - = bringing together to close). */
    val separationDeltaMeters: Float,
    /** True on the frame when an engaged gesture ends (used to trigger magnetic snap-assist). */
    val justReleased: Boolean,
    /** True if the last active movement direction was outward (opening). */
    val lastDirectionOpening: Boolean
)

/**
 * Pure-Kotlin detector for the Act 1 two-hand horizontal ceiling push-apart (`平推开`) gesture.
 *
 * Engagement criteria:
 * - Both left and right hands (or controllers) are tracked and lifted above shoulder/upper-chest height
 *   (`y >= headY - ENGAGE_BELOW_HEAD_METERS`), so resting hands in the user's lap never trigger
 *   accidental ceiling slides.
 * - Horizontal distance between left & right palms (`hypot(dx, dz)`) is tracked smoothly; changes
 *   above a tiny jitter deadzone emit signed `separationDeltaMeters`.
 */
class TwoHandGestureDetector {
    private var wasEngaged: Boolean = false
    private var lastSeparationMeters: Float = 0f
    private var lastDirectionOpening: Boolean = true

    @Synchronized
    fun reset() {
        wasEngaged = false
        lastSeparationMeters = 0f
        lastDirectionOpening = true
    }

    @Synchronized
    fun update(
        headY: Float,
        leftX: Float?,
        leftY: Float?,
        leftZ: Float?,
        rightX: Float?,
        rightY: Float?,
        rightZ: Float?,
        pinchBoost: Boolean = false
    ): TwoHandGestureOutput {
        if (leftX == null || leftY == null || leftZ == null ||
            rightX == null || rightY == null || rightZ == null
        ) {
            return handleDisengage()
        }

        val minEngageY = headY - ENGAGE_BELOW_HEAD_METERS
        val bothRaised = leftY >= minEngageY && rightY >= minEngageY
        if (!bothRaised) {
            return handleDisengage()
        }

        val separation = hypot(rightX - leftX, rightZ - leftZ)
        if (!wasEngaged) {
            wasEngaged = true
            lastSeparationMeters = separation
            return TwoHandGestureOutput(
                engaged = true,
                separationDeltaMeters = 0f,
                justReleased = false,
                lastDirectionOpening = lastDirectionOpening
            )
        }

        val rawDelta = separation - lastSeparationMeters
        lastSeparationMeters = separation

        // Guard against tracking teleports and tiny hand-tracking jitter
        if (abs(rawDelta) < JITTER_DEADZONE_METERS || abs(rawDelta) > MAX_FRAME_DELTA_METERS) {
            return TwoHandGestureOutput(
                engaged = true,
                separationDeltaMeters = 0f,
                justReleased = false,
                lastDirectionOpening = lastDirectionOpening
            )
        }

        lastDirectionOpening = rawDelta > 0f
        val gain = if (pinchBoost) PINCH_BOOST_GAIN else BASE_SPREAD_GAIN
        return TwoHandGestureOutput(
            engaged = true,
            separationDeltaMeters = rawDelta * gain,
            justReleased = false,
            lastDirectionOpening = lastDirectionOpening
        )
    }

    private fun handleDisengage(): TwoHandGestureOutput {
        val released = wasEngaged
        wasEngaged = false
        lastSeparationMeters = 0f
        return TwoHandGestureOutput(
            engaged = false,
            separationDeltaMeters = 0f,
            justReleased = released,
            lastDirectionOpening = lastDirectionOpening
        )
    }

    companion object {
        const val ENGAGE_BELOW_HEAD_METERS: Float = 0.28f
        const val JITTER_DEADZONE_METERS: Float = 0.0025f
        const val MAX_FRAME_DELTA_METERS: Float = 0.35f
        const val BASE_SPREAD_GAIN: Float = 1.15f
        const val PINCH_BOOST_GAIN: Float = 1.40f
    }
}
