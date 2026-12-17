package com.merrychristmas.spatial

import com.merrychristmas.spatial.spatial.TwoHandGestureDetector
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TwoHandGestureDetectorTest {

    @Test
    fun handsBelowShoulderZoneDoNotEngage() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f

        val result = detector.update(
            headY = headY,
            leftX = -0.15f, leftY = 1.00f, leftZ = -0.4f,
            rightX = 0.15f, rightY = 1.00f, rightZ = -0.4f
        )
        assertFalse(result.engaged)
        assertEquals(0f, result.swipeDeltaMeters, 0.0001f)
        assertFalse(result.justReleased)
    }

    @Test
    fun singleHandLeftToRightSwipeOpensAndRightToLeftCloses() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f
        val raisedY = 1.48f

        // Frame 1: Right hand raised on left side -> engage (0 delta on lock frame)
        val engage = detector.update(
            headY = headY,
            leftX = null, leftY = null, leftZ = null,
            rightX = -0.25f, rightY = raisedY, rightZ = -0.40f
        )
        assertTrue(engage.engaged)
        assertEquals(0f, engage.swipeDeltaMeters, 0.0001f)

        // Frame 2: Sweep left -> right (+0.20m along +X) -> opens smoothly with softened ceremonial gain
        val swipeRight = detector.update(
            headY = headY,
            leftX = null, leftY = null, leftZ = null,
            rightX = -0.05f, rightY = raisedY, rightZ = -0.40f
        )
        assertTrue(swipeRight.engaged)
        assertEquals(0.20f * TwoHandGestureDetector.BASE_SWIPE_GAIN, swipeRight.swipeDeltaMeters, 0.002f)
        assertTrue(swipeRight.swipeDeltaMeters in 0.14f..0.19f)
        assertTrue(swipeRight.lastDirectionOpening)

        // Frame 3: Sweep right -> left (-0.15m along +X) with pinch boost -> closes smoothly
        val swipeLeft = detector.update(
            headY = headY,
            leftX = null, leftY = null, leftZ = null,
            rightX = -0.20f, rightY = raisedY, rightZ = -0.40f,
            pinchBoost = true
        )
        assertTrue(swipeLeft.engaged)
        assertEquals(-0.15f * TwoHandGestureDetector.PINCH_BOOST_GAIN, swipeLeft.swipeDeltaMeters, 0.002f)
        assertTrue(swipeLeft.swipeDeltaMeters in -0.18f..-0.14f)
        assertFalse(swipeLeft.lastDirectionOpening)

        // Frame 4: Lower hand -> releases cleanly preserving last direction
        val release = detector.update(
            headY = headY,
            leftX = null, leftY = null, leftZ = null,
            rightX = -0.20f, rightY = 0.90f, rightZ = -0.40f
        )
        assertFalse(release.engaged)
        assertTrue(release.justReleased)
        assertFalse(release.lastDirectionOpening)
    }

    @Test
    fun twoHandSweepAlongRotatedAxisOpensLeftToRightAndRebaselinesOnHandCountChange() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f
        val raisedY = 1.50f
        // Ceiling left-to-right axis points along +Z (user facing +X)
        val axisX = 0f
        val axisZ = 1f

        // Engage with both hands raised
        val engage = detector.update(
            headY = headY,
            leftX = 0.30f, leftY = raisedY, leftZ = -0.20f,
            rightX = 0.30f, rightY = raisedY, rightZ = 0.00f,
            axisX = axisX, axisZ = axisZ
        )
        assertTrue(engage.engaged)
        assertEquals(0f, engage.swipeDeltaMeters, 0.0001f)

        // Sweep both hands together along +Z (+0.18m) -> opens
        val openSweep = detector.update(
            headY = headY,
            leftX = 0.30f, leftY = raisedY, leftZ = -0.02f,
            rightX = 0.30f, rightY = raisedY, rightZ = 0.18f,
            axisX = axisX, axisZ = axisZ
        )
        assertTrue(openSweep.engaged)
        assertEquals(0.18f * TwoHandGestureDetector.BASE_SWIPE_GAIN, openSweep.swipeDeltaMeters, 0.002f)
        assertTrue(openSweep.lastDirectionOpening)

        // Drop left hand while right hand stays raised -> re-baselines cleanly with 0 jump
        val transition = detector.update(
            headY = headY,
            leftX = 0.30f, leftY = 0.85f, leftZ = -0.02f,
            rightX = 0.30f, rightY = raisedY, rightZ = 0.18f,
            axisX = axisX, axisZ = axisZ
        )
        assertTrue(transition.engaged)
        assertEquals(0f, transition.swipeDeltaMeters, 0.0001f)

        // Continue sweeping right hand backward (-Z, -0.16m) -> closes
        val closeSweep = detector.update(
            headY = headY,
            leftX = 0.30f, leftY = 0.85f, leftZ = -0.02f,
            rightX = 0.30f, rightY = raisedY, rightZ = 0.02f,
            axisX = axisX, axisZ = axisZ
        )
        assertTrue(closeSweep.engaged)
        assertEquals(-0.16f * TwoHandGestureDetector.BASE_SWIPE_GAIN, closeSweep.swipeDeltaMeters, 0.002f)
        assertFalse(closeSweep.lastDirectionOpening)
    }

    @Test
    fun deadzoneAndTeleportGuardSuppressMicroJitterAndTrackingGlitches() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f

        detector.update(headY, -0.10f, 1.50f, -0.4f, 0.10f, 1.50f, -0.4f)

        // Sub-millimeter jitter suppressed
        val jitter = detector.update(headY, -0.099f, 1.50f, -0.4f, 0.101f, 1.50f, -0.4f)
        assertEquals(0f, jitter.swipeDeltaMeters, 0.0001f)

        // Sudden 1.2m teleport glitch suppressed
        val teleport = detector.update(headY, 1.10f, 1.50f, -0.4f, 1.30f, 1.50f, -0.4f)
        assertEquals(0f, teleport.swipeDeltaMeters, 0.0001f)
    }
}
