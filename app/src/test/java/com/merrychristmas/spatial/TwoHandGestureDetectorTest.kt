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
        assertEquals(0f, result.separationDeltaMeters, 0.0001f)
        assertFalse(result.justReleased)
    }

    @Test
    fun raisedHandsSpreadingApartAndClosingEmitSignedDeltasAndReleaseSnap() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f
        val raisedY = 1.48f

        // Frame 1: Engage (zero delta on initial lock)
        val engage = detector.update(
            headY = headY,
            leftX = -0.10f, leftY = raisedY, leftZ = -0.45f,
            rightX = 0.10f, rightY = raisedY, rightZ = -0.45f
        )
        assertTrue(engage.engaged)
        assertEquals(0f, engage.separationDeltaMeters, 0.0001f)

        // Frame 2: Push apart by 0.20m (separation 0.20 -> 0.40m)
        val spread = detector.update(
            headY = headY,
            leftX = -0.20f, leftY = raisedY, leftZ = -0.45f,
            rightX = 0.20f, rightY = raisedY, rightZ = -0.45f,
            pinchBoost = false
        )
        assertTrue(spread.engaged)
        assertTrue(spread.separationDeltaMeters > 0.20f)
        assertTrue(spread.lastDirectionOpening)

        // Frame 3: Pinch boost amplifies inward closing movement
        val close = detector.update(
            headY = headY,
            leftX = -0.12f, leftY = raisedY, leftZ = -0.45f,
            rightX = 0.12f, rightY = raisedY, rightZ = -0.45f,
            pinchBoost = true
        )
        assertTrue(close.engaged)
        assertTrue(close.separationDeltaMeters < -0.16f)
        assertFalse(close.lastDirectionOpening)

        // Frame 4: Lower hands -> releases gesture cleanly preserving last direction
        val release = detector.update(
            headY = headY,
            leftX = -0.12f, leftY = 0.90f, leftZ = -0.45f,
            rightX = 0.12f, rightY = 0.90f, rightZ = -0.45f
        )
        assertFalse(release.engaged)
        assertTrue(release.justReleased)
        assertFalse(release.lastDirectionOpening)
    }

    @Test
    fun deadzoneAndTeleportGuardSuppressMicroJitterAndTrackingGlitches() {
        val detector = TwoHandGestureDetector()
        val headY = 1.55f

        detector.update(headY, -0.10f, 1.50f, -0.4f, 0.10f, 1.50f, -0.4f)

        // Sub-millimeter jitter suppressed
        val jitter = detector.update(headY, -0.1005f, 1.50f, -0.4f, 0.1005f, 1.50f, -0.4f)
        assertEquals(0f, jitter.separationDeltaMeters, 0.0001f)

        // Sudden 1.2m teleport glitch suppressed
        val teleport = detector.update(headY, -0.70f, 1.50f, -0.4f, 0.70f, 1.50f, -0.4f)
        assertEquals(0f, teleport.separationDeltaMeters, 0.0001f)
    }
}
