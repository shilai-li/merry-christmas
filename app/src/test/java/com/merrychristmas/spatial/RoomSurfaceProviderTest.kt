package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.SurfaceSource
import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.ObservedPlane
import com.merrychristmas.spatial.spatial.PlaneKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RoomSurfaceProviderTest {

    @Test
    fun selectBestCeilingPlanePrefersSemanticCeilingAndLargestAreaAboveHead() {
        val headY = 1.55f
        val planes = listOf(
            ObservedPlane("low_shelf", yMeters = 1.70f, widthMeters = 4f, depthMeters = 4f, kind = PlaneKind.HORIZONTAL_DOWNWARD),
            ObservedPlane("generic_top", yMeters = 2.80f, widthMeters = 6f, depthMeters = 6f, kind = PlaneKind.HORIZONTAL_DOWNWARD),
            ObservedPlane("small_ceiling", yMeters = 2.85f, widthMeters = 2f, depthMeters = 2f, kind = PlaneKind.CEILING),
            ObservedPlane("main_ceiling", yMeters = 2.82f, widthMeters = 5.4f, depthMeters = 5.2f, kind = PlaneKind.CEILING)
        )

        val chosen = DefaultRoomSurfaceProvider.selectBestCeilingPlane(planes, headY)
        assertEquals("main_ceiling", chosen?.id)
    }

    @Test
    fun selectBestCeilingPlaneFallsBackToDownwardPlaneWhenNoSemanticLabelExists() {
        val planes = listOf(
            ObservedPlane("wall", yMeters = 2.60f, widthMeters = 5f, depthMeters = 5f, kind = PlaneKind.OTHER),
            ObservedPlane("downward_a", yMeters = 2.72f, widthMeters = 4.5f, depthMeters = 4.0f, kind = PlaneKind.HORIZONTAL_DOWNWARD)
        )
        val chosen = DefaultRoomSurfaceProvider.selectBestCeilingPlane(planes, headY = 1.50f)
        assertEquals("downward_a", chosen?.id)
    }

    @Test
    fun selectBestFloorOrTablePlanePrefersFloorThenTableBelowHead() {
        val headY = 1.60f
        val tableOnly = listOf(
            ObservedPlane("high_beam", yMeters = 1.50f, widthMeters = 2f, depthMeters = 2f, kind = PlaneKind.TABLE),
            ObservedPlane("coffee_table", yMeters = 0.55f, widthMeters = 1.2f, depthMeters = 0.8f, kind = PlaneKind.TABLE),
            ObservedPlane("upward_mat", yMeters = 0.02f, widthMeters = 3.0f, depthMeters = 3.0f, kind = PlaneKind.HORIZONTAL_UPWARD)
        )
        assertEquals("coffee_table", DefaultRoomSurfaceProvider.selectBestFloorOrTablePlane(tableOnly, headY)?.id)

        val withFloor = tableOnly + ObservedPlane("living_floor", yMeters = 0.0f, widthMeters = 5f, depthMeters = 5f, kind = PlaneKind.FLOOR)
        assertEquals("living_floor", DefaultRoomSurfaceProvider.selectBestFloorOrTablePlane(withFloor, headY)?.id)

        assertNull(DefaultRoomSurfaceProvider.selectBestFloorOrTablePlane(emptyList(), headY))
    }

    @Test
    fun engineManualCeilingOverrideTakesPrecedenceOverDetectedPlane() {
        val engine = RitualEngine()
        engine.updateDetectedPlanes(
            ceilingY = 2.95f,
            ceilingSpanX = 6.2f,
            ceilingSpanZ = 5.4f,
            floorY = 0.05f,
            planeCount = 3
        )
        assertEquals(2.95f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(6.2f, engine.ceilingPlacement.widthMeters, 0.001f)
        assertEquals(SurfaceSource.PLANE_TRACKING, engine.ceilingPlacement.source)
        assertEquals(0.05f, engine.floorPlacement.yMeters, 0.001f)
        assertEquals(SurfaceSource.PLANE_TRACKING, engine.floorPlacement.source)

        // Manual slider override switches ceiling source back to MANUAL_FALLBACK
        engine.setManualCeilingHeightOverride(2.50f)
        assertEquals(2.50f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(SurfaceSource.MANUAL_FALLBACK, engine.ceilingPlacement.source)

        // Tree distance slider updates negative Z cleanly inside bounds
        engine.setManualTreeDistance(2.40f)
        assertEquals(-2.40f, engine.floorPlacement.zMeters, 0.001f)

        engine.setManualTreeDistance(0.20f)
        assertEquals(-FloorPlacement.MIN_TREE_DISTANCE_METERS, engine.floorPlacement.zMeters, 0.001f)

        // Clearing override returns to detected plane lock
        engine.setManualCeilingHeightOverride(null)
        assertEquals(2.95f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(SurfaceSource.PLANE_TRACKING, engine.ceilingPlacement.source)
        assertEquals(3, engine.detectedPlaneCount)
    }

    @Test
    fun headHeightUpdateAdjustsFallbackCeilingUntilPlaneLocks() {
        val engine = RitualEngine()
        engine.updateHeadHeight(1.70f)
        assertEquals(
            1.70f + CeilingPlacement.DEFAULT_CEILING_OFFSET_ABOVE_HEAD_METERS,
            engine.ceilingPlacement.heightMeters,
            0.001f
        )
        assertEquals(SurfaceSource.MANUAL_FALLBACK, engine.ceilingPlacement.source)
    }
}
