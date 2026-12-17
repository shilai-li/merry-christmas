package com.merrychristmas.spatial.spatial

import kotlin.math.abs
import kotlin.math.hypot

/**
 * Sample emitted when evaluating a frame of raised-hand or controller left-to-right ceiling swipes.
 */
data class TwoHandGestureOutput(
    /** True while at least one raised hand/controller is actively engaged in the ceiling swipe zone. */
    val engaged: Boolean,
    /**
     * Signed horizontal sweep delta in meters along the ceiling's left-to-right `+U` axis
     * (`+` = sweeping left -> right to open, `-` = sweeping right -> left to close).
     */
    val swipeDeltaMeters: Float,
    /** True on the frame when an engaged gesture ends (used to trigger magnetic snap-assist). */
    val justReleased: Boolean,
    /** True if the last active movement direction was left -> right (opening). */
    val lastDirectionOpening: Boolean
) {
    /** Backward-compatible alias for [swipeDeltaMeters]. */
    val separationDeltaMeters: Float
        get() = swipeDeltaMeters
}

/**
 * Pure-Kotlin detector for the overhead/raised-hand left-to-right ceiling swipe gesture.
 *
 * Supports both **single-hand** and **two-hand** natural overhead sweeps:
 * - Any hand (or controller) lifted above upper-chest/shoulder height (`y >= headY - ENGAGE_BELOW_HEAD_METERS`)
 *   engages the swipe detector so resting hands in the user's lap never cause accidental slides.
 * - Movement is projected onto the ceiling's horizontal left-to-right `+U` axis `(axisX, axisZ)`:
 *   sweeping **left -> right** emits positive `swipeDeltaMeters` (opens sky); sweeping
 *   **right -> left** emits negative `swipeDeltaMeters` (closes sky).
 * - Smoothly re-baselines whenever the active hand set changes (1 hand <-> 2 hands) so lifting or
 *   lowering a second hand never injects a phantom position jump.
 */
class TwoHandGestureDetector {
    private var wasEngaged: Boolean = false
    private var activeHandMask: Int = 0
    private var lastAxisPosMeters: Float = 0f
    private var lastDirectionOpening: Boolean = true

    @Synchronized
    fun reset() {
        wasEngaged = false
        activeHandMask = 0
        lastAxisPosMeters = 0f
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
        pinchBoost: Boolean = false,
        axisX: Float = 1f,
        axisZ: Float = 0f
    ): TwoHandGestureOutput {
        val minEngageY = headY - ENGAGE_BELOW_HEAD_METERS
        val leftRaised = leftX != null && leftY != null && leftZ != null &&
            leftX.isFinite() && leftY.isFinite() && leftZ.isFinite() &&
            leftY >= minEngageY
        val rightRaised = rightX != null && rightY != null && rightZ != null &&
            rightX.isFinite() && rightY.isFinite() && rightZ.isFinite() &&
            rightY >= minEngageY

        val mask = (if (leftRaised) 1 else 0) or (if (rightRaised) 2 else 0)
        if (mask == 0) {
            return handleDisengage()
        }

        val axisLen = hypot(axisX, axisZ)
        val ux = if (axisLen.isFinite() && axisLen > 1e-4f) axisX / axisLen else 1f
        val uz = if (axisLen.isFinite() && axisLen > 1e-4f) axisZ / axisLen else 0f

        val currentAxisPos = when (mask) {
            1 -> leftX!! * ux + leftZ!! * uz
            2 -> rightX!! * ux + rightZ!! * uz
            else -> 0.5f * ((leftX!! + rightX!!) * ux + (leftZ!! + rightZ!!) * uz)
        }

        // First engagement frame or hand-count transition -> re-baseline cleanly without a jump
        if (!wasEngaged || mask != activeHandMask) {
            wasEngaged = true
            activeHandMask = mask
            lastAxisPosMeters = currentAxisPos
            return TwoHandGestureOutput(
                engaged = true,
                swipeDeltaMeters = 0f,
                justReleased = false,
                lastDirectionOpening = lastDirectionOpening
            )
        }

        val rawDelta = currentAxisPos - lastAxisPosMeters
        lastAxisPosMeters = currentAxisPos

        // Guard against tracking teleports and sub-millimeter hand-tracking jitter
        if (abs(rawDelta) < JITTER_DEADZONE_METERS || abs(rawDelta) > MAX_FRAME_DELTA_METERS) {
            return TwoHandGestureOutput(
                engaged = true,
                swipeDeltaMeters = 0f,
                justReleased = false,
                lastDirectionOpening = lastDirectionOpening
            )
        }

        lastDirectionOpening = rawDelta > 0f
        val gain = if (pinchBoost) PINCH_BOOST_GAIN else BASE_SWIPE_GAIN
        return TwoHandGestureOutput(
            engaged = true,
            swipeDeltaMeters = rawDelta * gain,
            justReleased = false,
            lastDirectionOpening = lastDirectionOpening
        )
    }

    private fun handleDisengage(): TwoHandGestureOutput {
        val released = wasEngaged
        wasEngaged = false
        activeHandMask = 0
        lastAxisPosMeters = 0f
        return TwoHandGestureOutput(
            engaged = false,
            swipeDeltaMeters = 0f,
            justReleased = released,
            lastDirectionOpening = lastDirectionOpening
        )
    }

    companion object {
        const val ENGAGE_BELOW_HEAD_METERS: Float = 0.28f
        const val JITTER_DEADZONE_METERS: Float = 0.0025f
        const val MAX_FRAME_DELTA_METERS: Float = 0.35f
        const val BASE_SWIPE_GAIN: Float = 0.85f
        const val BASE_SPREAD_GAIN: Float = BASE_SWIPE_GAIN
        const val PINCH_BOOST_GAIN: Float = 1.05f
    }
}
