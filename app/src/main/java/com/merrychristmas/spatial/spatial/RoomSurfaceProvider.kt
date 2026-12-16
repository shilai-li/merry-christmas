package com.merrychristmas.spatial.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.SurfaceSource

/**
 * Runtime permission required on PICO OS 6 for PlaneTrackingManager and WorldTrackingManager.
 */
const val PICO_SPATIAL_DATA_PERMISSION: String = "com.picovr.permission.SPATIAL_DATA"

/**
 * SDK-agnostic summary of a detected real-world plane used for ceiling/floor resolution and JVM tests.
 */
data class ObservedPlane(
    val id: String,
    val yMeters: Float,
    val widthMeters: Float,
    val depthMeters: Float,
    val kind: PlaneKind
) {
    val areaSquareMeters: Float
        get() = (widthMeters.coerceAtLeast(0f)) * (depthMeters.coerceAtLeast(0f))
}

enum class PlaneKind {
    CEILING,
    FLOOR,
    TABLE,
    HORIZONTAL_DOWNWARD,
    HORIZONTAL_UPWARD,
    OTHER
}

/**
 * Abstraction over PICO OS 6 plane/world tracking with guaranteed manual height/position fallback.
 *
 * Plain white ceilings can be slow to detect on real headsets, so callers always receive valid
 * metric placements derived from head height (`headY + 1.20 m` ceiling, `headY - 1.45 m` floor)
 * until a plane detection lock or explicit user override takes over.
 */
interface RoomSurfaceProvider {
    fun resolveCeilingPlacement(
        headY: Float = CeilingPlacement.DEFAULT_HEAD_Y_METERS,
        detectedCeilingY: Float? = null,
        manualOverrideHeight: Float? = null
    ): CeilingPlacement

    fun resolveFloorPlacement(
        headY: Float = CeilingPlacement.DEFAULT_HEAD_Y_METERS,
        detectedFloorY: Float? = null,
        manualTargetX: Float = 0f,
        manualTargetZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
    ): FloorPlacement
}

/**
 * Pure-Kotlin default surface resolver usable both on headset and in JVM unit tests.
 */
class DefaultRoomSurfaceProvider : RoomSurfaceProvider {
    override fun resolveCeilingPlacement(
        headY: Float,
        detectedCeilingY: Float?,
        manualOverrideHeight: Float?
    ): CeilingPlacement {
        val clampedHeight = when {
            manualOverrideHeight != null -> manualOverrideHeight
            detectedCeilingY != null -> detectedCeilingY
            else -> headY + CeilingPlacement.DEFAULT_CEILING_OFFSET_ABOVE_HEAD_METERS
        }.coerceIn(
            CeilingPlacement.MIN_CEILING_HEIGHT_METERS,
            CeilingPlacement.MAX_CEILING_HEIGHT_METERS
        )

        val source = if (manualOverrideHeight == null && detectedCeilingY != null) {
            SurfaceSource.PLANE_TRACKING
        } else {
            SurfaceSource.MANUAL_FALLBACK
        }

        return CeilingPlacement(
            heightMeters = clampedHeight,
            source = source
        )
    }

    override fun resolveFloorPlacement(
        headY: Float,
        detectedFloorY: Float?,
        manualTargetX: Float,
        manualTargetZ: Float
    ): FloorPlacement {
        val resolvedY = (detectedFloorY
            ?: (headY - FloorPlacement.DEFAULT_FLOOR_OFFSET_BELOW_HEAD_METERS).coerceAtLeast(0f))
            .coerceIn(FloorPlacement.MIN_FLOOR_Y_METERS, FloorPlacement.MAX_FLOOR_Y_METERS)

        val source = if (detectedFloorY != null) {
            SurfaceSource.PLANE_TRACKING
        } else {
            SurfaceSource.MANUAL_FALLBACK
        }

        return FloorPlacement(
            xMeters = manualTargetX,
            yMeters = resolvedY,
            zMeters = manualTargetZ,
            source = source
        )
    }

    companion object {
        /**
         * Selects the strongest ceiling plane candidate above the user's head, preferring explicit
         * `CEILING` semantic labels and largest horizontal area.
         */
        fun selectBestCeilingPlane(
            planes: Collection<ObservedPlane>,
            headY: Float
        ): ObservedPlane? {
            val minCeilingY = headY + 0.50f
            val candidates = planes.filter { plane ->
                (plane.kind == PlaneKind.CEILING || plane.kind == PlaneKind.HORIZONTAL_DOWNWARD) &&
                    plane.yMeters >= minCeilingY &&
                    plane.yMeters <= CeilingPlacement.MAX_CEILING_HEIGHT_METERS + 0.6f
            }
            if (candidates.isEmpty()) return null
            val semanticCeilings = candidates.filter { it.kind == PlaneKind.CEILING }
            val pool = semanticCeilings.ifEmpty { candidates }
            return pool.maxByOrNull { it.areaSquareMeters }
        }

        /**
         * Selects the strongest floor or table landing surface below the user's head, preferring
         * explicit `FLOOR`, then `TABLE`, then largest upward horizontal plane.
         */
        fun selectBestFloorOrTablePlane(
            planes: Collection<ObservedPlane>,
            headY: Float
        ): ObservedPlane? {
            val maxLandingY = headY - 0.30f
            val candidates = planes.filter { plane ->
                (plane.kind == PlaneKind.FLOOR ||
                    plane.kind == PlaneKind.TABLE ||
                    plane.kind == PlaneKind.HORIZONTAL_UPWARD) &&
                    plane.yMeters <= maxLandingY &&
                    plane.yMeters >= FloorPlacement.MIN_FLOOR_Y_METERS
            }
            if (candidates.isEmpty()) return null
            val floors = candidates.filter { it.kind == PlaneKind.FLOOR }
            if (floors.isNotEmpty()) return floors.maxByOrNull { it.areaSquareMeters }
            val tables = candidates.filter { it.kind == PlaneKind.TABLE }
            if (tables.isNotEmpty()) return tables.maxByOrNull { it.areaSquareMeters }
            return candidates.maxByOrNull { it.areaSquareMeters }
        }
    }
}
