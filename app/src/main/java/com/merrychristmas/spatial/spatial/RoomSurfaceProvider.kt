package com.merrychristmas.spatial.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.SurfaceSource
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * Runtime permission required on PICO OS 6 for PlaneTrackingManager, MeshTrackingManager,
 * and WorldTrackingManager.
 */
const val PICO_SPATIAL_DATA_PERMISSION: String = "com.picovr.permission.SPATIAL_DATA"

/**
 * Pure-Kotlin 3D vector in Stage world meters (right-handed, +X right, +Y up, +Z toward user),
 * allowing exact geometry math to run in JVM unit tests without native SDK dependencies.
 */
data class Vec3(
    val x: Float = 0f,
    val y: Float = 0f,
    val z: Float = 0f
) {
    operator fun plus(other: Vec3): Vec3 = Vec3(x + other.x, y + other.y, z + other.z)
    operator fun minus(other: Vec3): Vec3 = Vec3(x - other.x, y - other.y, z - other.z)
    operator fun times(scalar: Float): Vec3 = Vec3(x * scalar, y * scalar, z * scalar)

    fun isFinite(): Boolean = x.isFinite() && y.isFinite() && z.isFinite()
}

/**
 * Pure-Kotlin unit quaternion `(x, y, z, w)` matching PICO Spatial SDK's right-handed `Quat`.
 */
data class Quat4(
    val x: Float = 0f,
    val y: Float = 0f,
    val z: Float = 0f,
    val w: Float = 1f
) {
    /**
     * Rotates vector [v] by this quaternion using the normalized Hamilton product `q * v * q^-1`.
     */
    fun rotate(v: Vec3): Vec3 {
        val len = kotlin.math.sqrt(x * x + y * y + z * z + w * w)
        if (!len.isFinite() || len < 1e-6f) return v
        val qx = x / len
        val qy = y / len
        val qz = z / len
        val qw = w / len

        // t = 2 * cross(q.xyz, v)
        val tx = 2f * (qy * v.z - qz * v.y)
        val ty = 2f * (qz * v.x - qx * v.z)
        val tz = 2f * (qx * v.y - qy * v.x)

        // v' = v + qw * t + cross(q.xyz, t)
        return Vec3(
            x = v.x + qw * tx + (qy * tz - qz * ty),
            y = v.y + qw * ty + (qz * tx - qx * tz),
            z = v.z + qw * tz + (qx * ty - qy * tx)
        )
    }

    companion object {
        val IDENTITY = Quat4(0f, 0f, 0f, 1f)

        /** Creates a right-handed quaternion from an axis and angle in degrees. */
        fun fromAxisAngleDegrees(axis: Vec3, angleDegrees: Float): Quat4 {
            val len = kotlin.math.sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z)
            if (len < 1e-6f) return IDENTITY
            val halfRad = (angleDegrees * PI / 360.0).toFloat()
            val s = sin(halfRad) / len
            return Quat4(axis.x * s, axis.y * s, axis.z * s, cos(halfRad))
        }

        /** Right-handed quaternion composition `a * b` (applies `b` first, then `a`). */
        fun multiply(a: Quat4, b: Quat4): Quat4 {
            return Quat4(
                x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
            )
        }
    }
}

enum class PlaneKind {
    CEILING,
    FLOOR,
    WALL,
    TABLE,
    HORIZONTAL_DOWNWARD,
    HORIZONTAL_UPWARD,
    VERTICAL,
    OTHER
}

/**
 * SDK-agnostic summary of a detected real-world Room Capture / plane anchor in Stage space.
 *
 * For horizontal planes (`CEILING`, `FLOOR`, `TABLE`, `HORIZONTAL_*`), [centerX], [yMeters],
 * [centerZ], [yawDegrees], [widthMeters], and [depthMeters] define an exact oriented rectangle
 * in Stage XZ with [yawDegrees] normalized to `(-45°, +45°]`.
 *
 * For vertical planes (`WALL`, `VERTICAL`), [minY]..[maxY] give the real floor-to-ceiling height
 * span and [worldVertices] preserve the wall's exact world-space geometry for room-footprint fitting.
 */
data class ObservedPlane(
    val id: String,
    val yMeters: Float,
    val widthMeters: Float,
    val depthMeters: Float,
    val kind: PlaneKind,
    val centerX: Float = 0f,
    val centerZ: Float = 0f,
    val yawDegrees: Float = 0f,
    val minY: Float = yMeters,
    val maxY: Float = yMeters,
    val worldVertices: List<Vec3> = emptyList()
) {
    val areaSquareMeters: Float
        get() = (widthMeters.coerceAtLeast(0f)) * (depthMeters.coerceAtLeast(0f))

    /**
     * Checks whether the horizontal Stage point `(x, z)` lies within this plane's oriented rectangle
     * (with an optional [marginMeters] tolerance).
     */
    fun containsHorizontalPoint(x: Float, z: Float, marginMeters: Float = 0.25f): Boolean {
        val rad = (yawDegrees * PI / 180.0).toFloat()
        val ux = cos(rad)
        val uz = -sin(rad)
        val wx = sin(rad)
        val wz = cos(rad)
        val dx = x - centerX
        val dz = z - centerZ
        val localU = dx * ux + dz * uz
        val localW = dx * wx + dz * wz
        return abs(localU) <= widthMeters * 0.5f + marginMeters &&
            abs(localW) <= depthMeters * 0.5f + marginMeters
    }

    /** Horizontal distance from `(x, z)` to this plane's center. */
    fun horizontalDistanceTo(x: Float, z: Float): Float = hypot(x - centerX, z - centerZ)

    companion object {
        /**
         * Converts raw PICO `PlaneAnchor` fields (`position`, `quaternion`, `boundingBoxSize`,
         * and anchor-local `vertices`) into a Stage-space [ObservedPlane].
         *
         * Automatically handles both OpenXR plane-local XY (normal along local ±Z) and plane-local
         * XZ (normal along local ±Y) anchor conventions by inspecting the rotated anchor basis axes
         * and transforming local polygon vertices directly into Stage world space.
         */
        fun fromAnchorData(
            id: String,
            position: Vec3,
            rotation: Quat4,
            boundingBoxX: Float,
            boundingBoxY: Float,
            localVertices: List<Vec3>,
            kind: PlaneKind
        ): ObservedPlane {
            val ax = rotation.rotate(Vec3(1f, 0f, 0f))
            val ay = rotation.rotate(Vec3(0f, 1f, 0f))
            val az = rotation.rotate(Vec3(0f, 0f, 1f))

            val finiteLocalVerts = localVertices.filter { it.isFinite() }
            val worldVerts = finiteLocalVerts.map { v -> position + rotation.rotate(v) }
            val safeBx = boundingBoxX.takeIf { it.isFinite() && it > 0f } ?: 0f
            val safeBy = boundingBoxY.takeIf { it.isFinite() && it > 0f } ?: 0f

            val isHorizontal = kind == PlaneKind.CEILING ||
                kind == PlaneKind.FLOOR ||
                kind == PlaneKind.TABLE ||
                kind == PlaneKind.HORIZONTAL_DOWNWARD ||
                kind == PlaneKind.HORIZONTAL_UPWARD

            if (isHorizontal) {
                // Determine which rotated local basis axis is vertical (the plane normal)
                val absAxY = abs(ax.y)
                val absAyY = abs(ay.y)
                val absAzY = abs(az.y)

                val uAxis: Vec3
                val extentU: Float
                val extentV: Float
                when {
                    absAzY >= absAyY && absAzY >= absAxY -> {
                        // Local XY is the plane (normal along local ±Z) — standard OpenXR/PICO convention
                        uAxis = ax
                        extentU = safeBx
                        extentV = safeBy
                    }

                    absAyY >= absAxY -> {
                        // Local XZ is the plane (normal along local ±Y)
                        uAxis = ax
                        extentU = safeBx
                        extentV = safeBy
                    }

                    else -> {
                        // Local YZ is the plane (normal along local ±X)
                        uAxis = ay
                        extentU = safeBx
                        extentV = safeBy
                    }
                }

                val (rawUx, rawUz) = normalizeHorizontal(uAxis.x, uAxis.z)
                val rawYaw = Math.toDegrees(atan2(-rawUz.toDouble(), rawUx.toDouble())).toFloat()
                val (normYaw, swapped) = normalizeRoomYawDegrees(rawYaw)
                val normRad = (normYaw * PI / 180.0).toFloat()
                val ux = cos(normRad)
                val uz = -sin(normRad)
                val wx = sin(normRad)
                val wz = cos(normRad)

                val fallbackWidth = if (swapped) extentV else extentU
                val fallbackDepth = if (swapped) extentU else extentV

                if (worldVerts.size >= 3) {
                    var minU = Float.POSITIVE_INFINITY
                    var maxU = Float.NEGATIVE_INFINITY
                    var minW = Float.POSITIVE_INFINITY
                    var maxW = Float.NEGATIVE_INFINITY
                    var minY = Float.POSITIVE_INFINITY
                    var maxY = Float.NEGATIVE_INFINITY
                    var sumY = 0.0

                    for (v in worldVerts) {
                        val pu = v.x * ux + v.z * uz
                        val pw = v.x * wx + v.z * wz
                        if (pu < minU) minU = pu
                        if (pu > maxU) maxU = pu
                        if (pw < minW) minW = pw
                        if (pw > maxW) maxW = pw
                        if (v.y < minY) minY = v.y
                        if (v.y > maxY) maxY = v.y
                        sumY += v.y
                    }

                    val spanU = (maxU - minU).takeIf { it > 0.05f } ?: fallbackWidth
                    val spanW = (maxW - minW).takeIf { it > 0.05f } ?: fallbackDepth
                    val midU = 0.5f * (minU + maxU)
                    val midW = 0.5f * (minW + maxW)
                    val cx = midU * ux + midW * wx
                    val cz = midU * uz + midW * wz
                    val meanY = (sumY / worldVerts.size).toFloat()

                    return ObservedPlane(
                        id = id,
                        yMeters = meanY,
                        widthMeters = spanU,
                        depthMeters = spanW,
                        kind = kind,
                        centerX = cx,
                        centerZ = cz,
                        yawDegrees = normYaw,
                        minY = minY,
                        maxY = maxY,
                        worldVertices = worldVerts
                    )
                }

                return ObservedPlane(
                    id = id,
                    yMeters = position.y,
                    widthMeters = fallbackWidth,
                    depthMeters = fallbackDepth,
                    kind = kind,
                    centerX = position.x,
                    centerZ = position.z,
                    yawDegrees = normYaw,
                    minY = position.y,
                    maxY = position.y,
                    worldVertices = worldVerts
                )
            }

            // Vertical / Wall / Other plane: synthesize world corners if vertices are missing
            val effectiveWorldVerts = if (worldVerts.size >= 2) {
                worldVerts
            } else if (safeBx > 0.05f && safeBy > 0.05f) {
                // Pick the two in-plane axes (one vertical, one horizontal) using OpenXR XY or XZ fallback
                val (axisA, axisB) = selectVerticalPlaneAxes(ax, ay, az)
                val hx = axisA * (safeBx * 0.5f)
                val hy = axisB * (safeBy * 0.5f)
                listOf(
                    position - hx - hy,
                    position + hx - hy,
                    position + hx + hy,
                    position - hx + hy
                )
            } else {
                emptyList()
            }

            if (effectiveWorldVerts.size >= 2) {
                val minY = effectiveWorldVerts.minOf { it.y }
                val maxY = effectiveWorldVerts.maxOf { it.y }
                val cx = 0.5f * (effectiveWorldVerts.minOf { it.x } + effectiveWorldVerts.maxOf { it.x })
                val cz = 0.5f * (effectiveWorldVerts.minOf { it.z } + effectiveWorldVerts.maxOf { it.z })

                // Determine horizontal direction along the wall from its farthest XZ vertex pair
                var bestDistSq = -1f
                var dirX = 1f
                var dirZ = 0f
                for (i in effectiveWorldVerts.indices) {
                    val vi = effectiveWorldVerts[i]
                    for (j in i + 1 until effectiveWorldVerts.size) {
                        val vj = effectiveWorldVerts[j]
                        val dx = vj.x - vi.x
                        val dz = vj.z - vi.z
                        val d2 = dx * dx + dz * dz
                        if (d2 > bestDistSq) {
                            bestDistSq = d2
                            dirX = dx
                            dirZ = dz
                        }
                    }
                }
                val horizLen = if (bestDistSq > 1e-6f) kotlin.math.sqrt(bestDistSq) else safeBx
                val (nx, nz) = normalizeHorizontal(dirX, dirZ)
                val wallYaw = Math.toDegrees(atan2(-nz.toDouble(), nx.toDouble())).toFloat()
                val (normYaw, _) = normalizeRoomYawDegrees(wallYaw)

                return ObservedPlane(
                    id = id,
                    yMeters = 0.5f * (minY + maxY),
                    widthMeters = horizLen,
                    depthMeters = (maxY - minY).coerceAtLeast(0f),
                    kind = kind,
                    centerX = cx,
                    centerZ = cz,
                    yawDegrees = normYaw,
                    minY = minY,
                    maxY = maxY,
                    worldVertices = effectiveWorldVerts
                )
            }

            return ObservedPlane(
                id = id,
                yMeters = position.y,
                widthMeters = safeBx,
                depthMeters = safeBy,
                kind = kind,
                centerX = position.x,
                centerZ = position.z,
                yawDegrees = 0f,
                minY = position.y,
                maxY = position.y,
                worldVertices = effectiveWorldVerts
            )
        }

        private fun selectVerticalPlaneAxes(ax: Vec3, ay: Vec3, az: Vec3): Pair<Vec3, Vec3> {
            // For a vertical plane, one axis is vertical (|y| near 1) and the other two are horizontal
            // (one tangent along wall, one normal out of wall). Prefer OpenXR local XY (ax, ay) unless
            // az is clearly the vertical axis.
            return if (abs(az.y) > abs(ay.y) && abs(az.y) > abs(ax.y)) {
                ax to az
            } else {
                ax to ay
            }
        }
    }
}

/**
 * Resolved real-world ceiling geometry extracted from PICO OS 6 Room Capture (planes, walls, or mesh).
 */
data class DetectedCeilingEstimate(
    val centerXMeters: Float,
    val heightMeters: Float,
    val centerZMeters: Float,
    val yawDegrees: Float,
    val widthMeters: Float,
    val depthMeters: Float,
    val source: SurfaceSource
)

/**
 * Resolved real-world floor or table landing surface extracted from PICO OS 6 Room Capture.
 */
data class DetectedFloorEstimate(
    val yMeters: Float,
    val source: SurfaceSource
)

/**
 * Complete snapshot of currently resolved real-world room surfaces from PICO OS 6 Room Capture.
 */
data class RoomSurfaceSnapshot(
    val ceiling: DetectedCeilingEstimate?,
    val floor: DetectedFloorEstimate?,
    val planeCount: Int,
    val wallCount: Int = 0
)

/**
 * Evaluated exact transform layout for the Act 1 ceiling portal, sliding trim halves, and seam
 * guide in Stage world coordinates (meters, Y-up).
 *
 * Used identically by [com.merrychristmas.spatial.scene.ChristmasSceneController] and JVM unit tests.
 */
data class CeilingPortalLayout(
    val portalCenter: Vec3,
    val yawDegrees: Float,
    val fullWidthMeters: Float,
    val fullDepthMeters: Float,
    val openWidthMeters: Float,
    val halfOpenOffsetMeters: Float,
    val rightAxisXZ: Vec3,
    val depthAxisXZ: Vec3,
    val leftTrimWorldPos: Vec3,
    val rightTrimWorldPos: Vec3,
    val seamCenterWorldPos: Vec3,
    val openCornersWorld: List<Vec3>
)

/**
 * Computes exact Stage-space transforms for the ceiling portal, left/right sliding trim halves,
 * center seam guide, and open portal corners from a [CeilingPlacement] and [openProgress].
 */
fun computeCeilingPortalLayout(
    ceiling: CeilingPlacement,
    openProgress: Float,
    trimDropMeters: Float = 0.008f,
    seamDropMeters: Float = 0.010f
): CeilingPortalLayout {
    val open = openProgress.coerceIn(0f, 1f)
    val rad = (ceiling.yawDegrees * PI / 180.0).toFloat()
    val right = Vec3(cos(rad), 0f, -sin(rad))
    val depth = Vec3(sin(rad), 0f, cos(rad))

    val fullW = ceiling.widthMeters.coerceAtLeast(0.1f)
    val fullD = ceiling.depthMeters.coerceAtLeast(0.1f)
    val openW = (open * fullW).coerceAtLeast(0.001f)
    val halfOpen = open * fullW * 0.5f
    val halfD = fullD * 0.5f

    val center = Vec3(ceiling.centerXMeters, ceiling.heightMeters, ceiling.centerZMeters)
    val leftTrim = Vec3(
        x = center.x - right.x * halfOpen,
        y = center.y - trimDropMeters,
        z = center.z - right.z * halfOpen
    )
    val rightTrim = Vec3(
        x = center.x + right.x * halfOpen,
        y = center.y - trimDropMeters,
        z = center.z + right.z * halfOpen
    )
    val seamCenter = Vec3(center.x, center.y - seamDropMeters, center.z)

    val halfOpenX = openW * 0.5f
    val corners = listOf(
        center - right * halfOpenX - depth * halfD,
        center + right * halfOpenX - depth * halfD,
        center + right * halfOpenX + depth * halfD,
        center - right * halfOpenX + depth * halfD
    )

    return CeilingPortalLayout(
        portalCenter = center,
        yawDegrees = ceiling.yawDegrees,
        fullWidthMeters = fullW,
        fullDepthMeters = fullD,
        openWidthMeters = openW,
        halfOpenOffsetMeters = halfOpen,
        rightAxisXZ = right,
        depthAxisXZ = depth,
        leftTrimWorldPos = leftTrim,
        rightTrimWorldPos = rightTrim,
        seamCenterWorldPos = seamCenter,
        openCornersWorld = corners
    )
}

/**
 * Normalizes a room yaw angle (in degrees) modulo 90° into `(-45°, +45°]`, returning
 * `(normalizedYawDegrees, swappedAxes)`.
 *
 * Because a rectangular room is symmetric under 90° rotations, folding yaw into `(-45°, +45°]`
 * keeps the portal's sliding +X axis aligned as closely as possible to Stage +X while remaining
 * 100% flush and parallel to the real room walls (0.0° error) regardless of anchor basis ordering.
 */
fun normalizeRoomYawDegrees(rawYawDegrees: Float): Pair<Float, Boolean> {
    if (!rawYawDegrees.isFinite()) return 0f to false
    // Wrap into (-180, 180]
    var a = ((rawYawDegrees % 360f) + 540f) % 360f - 180f
    var quarterTurns = 0
    while (a > 45f) {
        a -= 90f
        quarterTurns++
    }
    while (a <= -45f) {
        a += 90f
        quarterTurns++
    }
    val swapped = (quarterTurns and 1) == 1
    // Clean -0.0f
    val cleaned = if (abs(a) < 1e-4f) 0f else a
    return cleaned to swapped
}

private fun normalizeHorizontal(x: Float, z: Float): Pair<Float, Float> {
    val len = hypot(x, z)
    return if (len.isFinite() && len > 1e-5f) {
        (x / len) to (z / len)
    } else {
        1f to 0f
    }
}

/**
 * Abstraction over PICO OS 6 Room Capture / plane / mesh tracking with guaranteed manual
 * height/position fallback.
 */
interface RoomSurfaceProvider {
    fun resolveCeilingPlacement(
        headY: Float = CeilingPlacement.DEFAULT_HEAD_Y_METERS,
        detectedCeiling: DetectedCeilingEstimate? = null,
        manualOverrideHeight: Float? = null,
        headX: Float = 0f,
        headZ: Float = 0f
    ): CeilingPlacement

    fun resolveFloorPlacement(
        headY: Float = CeilingPlacement.DEFAULT_HEAD_Y_METERS,
        detectedFloor: DetectedFloorEstimate? = null,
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
        detectedCeiling: DetectedCeilingEstimate?,
        manualOverrideHeight: Float?,
        headX: Float,
        headZ: Float
    ): CeilingPlacement {
        val minHeight = CeilingPlacement.minHeightForHead(headY)
        val maxHeight = CeilingPlacement.maxHeightForHead(headY)
        val clampedHeight = when {
            manualOverrideHeight != null -> manualOverrideHeight
            detectedCeiling != null -> detectedCeiling.heightMeters
            else -> headY + CeilingPlacement.DEFAULT_CEILING_OFFSET_ABOVE_HEAD_METERS
        }.coerceIn(minHeight, maxHeight)

        val source = if (manualOverrideHeight == null && detectedCeiling != null) {
            detectedCeiling.source
        } else {
            SurfaceSource.MANUAL_FALLBACK
        }

        val width = (detectedCeiling?.widthMeters ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS)
            .coerceIn(CeilingPlacement.MIN_ROOM_SPAN_METERS, CeilingPlacement.MAX_ROOM_SPAN_METERS)
        val depth = (detectedCeiling?.depthMeters ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS)
            .coerceIn(CeilingPlacement.MIN_ROOM_SPAN_METERS, CeilingPlacement.MAX_ROOM_SPAN_METERS)

        // When locked to Room Capture, keep the real room's center & yaw even while fine-tuning height
        val centerX = detectedCeiling?.centerXMeters ?: headX
        val centerZ = detectedCeiling?.centerZMeters ?: headZ
        val yaw = detectedCeiling?.yawDegrees ?: 0f

        return CeilingPlacement(
            centerXMeters = centerX,
            heightMeters = clampedHeight,
            centerZMeters = centerZ,
            yawDegrees = yaw,
            widthMeters = width,
            depthMeters = depth,
            source = source
        )
    }

    override fun resolveFloorPlacement(
        headY: Float,
        detectedFloor: DetectedFloorEstimate?,
        manualTargetX: Float,
        manualTargetZ: Float
    ): FloorPlacement {
        val minFloorY = FloorPlacement.minFloorYForHead(headY)
        val maxFloorY = FloorPlacement.maxFloorYForHead(headY)
        val resolvedY = (detectedFloor?.yMeters
            ?: (headY - FloorPlacement.DEFAULT_FLOOR_OFFSET_BELOW_HEAD_METERS))
            .coerceIn(minFloorY, maxFloorY)

        val source = detectedFloor?.source ?: SurfaceSource.MANUAL_FALLBACK

        return FloorPlacement(
            xMeters = manualTargetX,
            yMeters = resolvedY,
            zMeters = manualTargetZ,
            source = source
        )
    }

    companion object {
        private const val MIN_CEILING_CLEARANCE_ABOVE_HEAD = CeilingPlacement.MIN_CLEARANCE_ABOVE_HEAD_METERS
        private const val MAX_CEILING_CLEARANCE_ABOVE_HEAD = 4.00f
        private const val MAX_WALL_CEILING_CLEARANCE_ABOVE_HEAD = 3.80f
        private const val MIN_PARTIAL_CEILING_SPAN = 1.40f
        private const val MAX_SINGLE_ROOM_WALL_RADIUS = 6.00f
        private const val MAX_OPEN_SIDE_ROOM_SPAN = 6.50f
        private const val DEFAULT_OPEN_SIDE_HALF_EXTENT = 2.20f
        private const val MESH_ROOM_RADIUS_METERS = 5.50f

        /**
         * Solves the complete room ceiling and floor estimates from PICO OS 6 Room Capture planes
         * (CEILING, WALL, FLOOR, TABLE, generic horizontal) plus optional Spatial Mesh ceiling points.
         *
         * All height filtering is strictly relative to [headY] so multi-story buildings (e.g.
         * downstairs floor at 0.59m, upstairs floor at 4.07m and ceiling at 6.90m) resolve cleanly
         * without clipping or leaking surfaces from another story.
         */
        fun solveRoomSurfaces(
            planes: Collection<ObservedPlane>,
            headY: Float,
            headX: Float = 0f,
            headZ: Float = 0f,
            ceilingMeshPoints: List<Vec3> = emptyList()
        ): RoomSurfaceSnapshot {
            val wallCount = planes.count { it.kind == PlaneKind.WALL }
            val ceiling = resolveCeilingEstimate(planes, headX, headY, headZ, ceilingMeshPoints)
            val floor = resolveFloorEstimate(planes, headX, headY, headZ)
            return RoomSurfaceSnapshot(
                ceiling = ceiling,
                floor = floor,
                planeCount = planes.size,
                wallCount = wallCount
            )
        }

        /**
         * Resolves the best real-world ceiling estimate in strict priority order:
         * 1. Semantic `CEILING` anchor from PICO Room Capture on the user's current story & room
         *    (refined with current-room `WALL` bounds only if the ceiling anchor is a tiny patch).
         * 2. Room footprint & height synthesized from enclosing current-story `WALL` anchors around
         *    `(headX, headZ)` (with optional `MeshTrackingManager` ceiling-height refinement).
         * 3. Semantic `CEILING` vertices from `MeshTrackingManager` scoped around `(headX, headZ)`.
         * 4. Unlabeled `HORIZONTAL_DOWNWARD` plane above the user's head on the current story.
         */
        fun resolveCeilingEstimate(
            planes: Collection<ObservedPlane>,
            headX: Float = 0f,
            headY: Float,
            headZ: Float = 0f,
            ceilingMeshPoints: List<Vec3> = emptyList()
        ): DetectedCeilingEstimate? {
            val bestPlane = selectBestCeilingPlane(planes, headY, headX, headZ)
            val wallEstimate = synthesizeCeilingFromWalls(planes, headY, headX, headZ)
            val meshEstimate = synthesizeCeilingFromMeshPoints(ceilingMeshPoints, headY, headX, headZ)

            if (bestPlane != null && bestPlane.kind == PlaneKind.CEILING) {
                val isTinyPartialPatch =
                    bestPlane.widthMeters < MIN_PARTIAL_CEILING_SPAN ||
                        bestPlane.depthMeters < MIN_PARTIAL_CEILING_SPAN

                if (isTinyPartialPatch && wallEstimate != null) {
                    return wallEstimate.copy(
                        heightMeters = bestPlane.yMeters,
                        source = SurfaceSource.ROOM_CAPTURE_CEILING
                    )
                }

                return DetectedCeilingEstimate(
                    centerXMeters = bestPlane.centerX,
                    heightMeters = bestPlane.yMeters,
                    centerZMeters = bestPlane.centerZ,
                    yawDegrees = bestPlane.yawDegrees,
                    widthMeters = bestPlane.widthMeters.coerceAtLeast(CeilingPlacement.MIN_ROOM_SPAN_METERS),
                    depthMeters = bestPlane.depthMeters.coerceAtLeast(CeilingPlacement.MIN_ROOM_SPAN_METERS),
                    source = SurfaceSource.ROOM_CAPTURE_CEILING
                )
            }

            if (wallEstimate != null) {
                // If spatial mesh ALSO detected real CEILING vertices right overhead in this room,
                // prefer the mesh's exact overhead ceiling height while preserving wall room bounds.
                return if (meshEstimate != null && abs(meshEstimate.heightMeters - wallEstimate.heightMeters) <= 0.75f) {
                    wallEstimate.copy(heightMeters = meshEstimate.heightMeters)
                } else {
                    wallEstimate
                }
            }

            if (meshEstimate != null) {
                return meshEstimate
            }

            if (bestPlane != null) {
                return DetectedCeilingEstimate(
                    centerXMeters = bestPlane.centerX,
                    heightMeters = bestPlane.yMeters,
                    centerZMeters = bestPlane.centerZ,
                    yawDegrees = bestPlane.yawDegrees,
                    widthMeters = bestPlane.widthMeters.coerceAtLeast(CeilingPlacement.MIN_ROOM_SPAN_METERS),
                    depthMeters = bestPlane.depthMeters.coerceAtLeast(CeilingPlacement.MIN_ROOM_SPAN_METERS),
                    source = SurfaceSource.PLANE_TRACKING
                )
            }

            return null
        }

        /**
         * Selects the strongest ceiling plane candidate above the user's head on the current story,
         * preferring:
         * 1. Explicit `CEILING` semantic label over generic `HORIZONTAL_DOWNWARD`
         * 2. Plane whose horizontal footprint contains `(headX, headZ)` (for multi-room captures)
         * 3. Closest / largest horizontal plane on the user's current story
         */
        fun selectBestCeilingPlane(
            planes: Collection<ObservedPlane>,
            headY: Float,
            headX: Float = 0f,
            headZ: Float = 0f
        ): ObservedPlane? {
            val minCeilingY = headY + MIN_CEILING_CLEARANCE_ABOVE_HEAD
            val maxCeilingY = headY + MAX_CEILING_CLEARANCE_ABOVE_HEAD
            val candidates = planes.filter { plane ->
                (plane.kind == PlaneKind.CEILING || plane.kind == PlaneKind.HORIZONTAL_DOWNWARD) &&
                    plane.yMeters >= minCeilingY &&
                    plane.yMeters <= maxCeilingY
            }
            if (candidates.isEmpty()) return null
            val semanticCeilings = candidates.filter { it.kind == PlaneKind.CEILING }
            val pool = semanticCeilings.ifEmpty { candidates }
            val overheadPool = pool.filter { it.containsHorizontalPoint(headX, headZ) }
            if (overheadPool.isNotEmpty()) {
                return overheadPool.maxByOrNull { it.areaSquareMeters }
            }
            // If no plane strictly contains (headX, headZ), only accept nearby planes on this story
            // rather than locking onto a distant room on the other side of the building.
            val nearbyPool = pool.filter {
                it.horizontalDistanceTo(headX, headZ) <= MAX_SINGLE_ROOM_WALL_RADIUS +
                    0.5f * maxOf(it.widthMeters, it.depthMeters)
            }
            return nearbyPool.maxByOrNull { it.areaSquareMeters }
        }

        /**
         * Derives room center `(x, z)`, room yaw, room `width × depth`, and ceiling height from
         * current-story `WALL` anchors enclosing `(headX, headZ)` when a `CEILING` plane is absent
         * or partial.
         *
         * Isolates walls belonging to the user's current story and finds the nearest enclosing walls
         * on each side (`-U`, `+U`, `-W`, `+W`) around `(headX, headZ)` so adjacent rooms and
         * multi-story stairwells cannot pull the ceiling off-center.
         */
        fun synthesizeCeilingFromWalls(
            planes: Collection<ObservedPlane>,
            headY: Float,
            headX: Float = 0f,
            headZ: Float = 0f
        ): DetectedCeilingEstimate? {
            val minCeilingY = headY + MIN_CEILING_CLEARANCE_ABOVE_HEAD
            val maxCeilingY = headY + MAX_WALL_CEILING_CLEARANCE_ABOVE_HEAD
            val minStoryFloorY = FloorPlacement.minFloorYForHead(headY) - 0.30f
            val maxWallBottomY = headY - 0.25f

            val storyWalls = planes.filter { plane ->
                (plane.kind == PlaneKind.WALL || plane.kind == PlaneKind.VERTICAL) &&
                    plane.maxY >= minCeilingY &&
                    plane.maxY <= maxCeilingY &&
                    plane.minY in minStoryFloorY..maxWallBottomY &&
                    plane.worldVertices.size >= 2
            }
            val semanticWalls = storyWalls.filter { it.kind == PlaneKind.WALL }
            val storyPool = semanticWalls.ifEmpty { storyWalls }
            if (storyPool.size < 2) return null

            // Restrict to walls within a single-room horizontal distance of the user
            val nearbyWalls = storyPool.filter { wall ->
                minHorizontalDistanceToVertices(wall.worldVertices, headX, headZ) <= MAX_SINGLE_ROOM_WALL_RADIUS
            }
            if (nearbyWalls.size < 2) return null

            // Dominant room yaw from the longest nearby wall (normalized into (-45°, +45°])
            val dominantWall = nearbyWalls.maxByOrNull { it.widthMeters } ?: return null
            val (roomYaw, _) = normalizeRoomYawDegrees(dominantWall.yawDegrees)
            val rad = (roomYaw * PI / 180.0).toFloat()
            val ux = cos(rad)
            val uz = -sin(rad)
            val wx = sin(rad)
            val wz = cos(rad)

            val headU = headX * ux + headZ * uz
            val headW = headX * wx + headZ * wz

            data class ProjectedWall(
                val plane: ObservedPlane,
                val uMin: Float,
                val uMax: Float,
                val wMin: Float,
                val wMax: Float
            ) {
                val uSpan: Float get() = uMax - uMin
                val wSpan: Float get() = wMax - wMin
                val uMid: Float get() = 0.5f * (uMin + uMax)
                val wMid: Float get() = 0.5f * (wMin + wMax)
                val runsAlongW: Boolean get() = wSpan >= uSpan
            }

            val projected = nearbyWalls.map { wall ->
                var uMin = Float.POSITIVE_INFINITY
                var uMax = Float.NEGATIVE_INFINITY
                var wMin = Float.POSITIVE_INFINITY
                var wMax = Float.NEGATIVE_INFINITY
                for (v in wall.worldVertices) {
                    val pu = v.x * ux + v.z * uz
                    val pw = v.x * wx + v.z * wz
                    if (pu < uMin) uMin = pu
                    if (pu > uMax) uMax = pu
                    if (pw < wMin) wMin = pw
                    if (pw > wMax) wMax = pw
                }
                ProjectedWall(wall, uMin, uMax, wMin, wMax)
            }

            val overlapMargin = 1.50f
            val minWallOffset = 0.25f

            // Find nearest enclosing wall on each of the 4 sides around (headU, headW)
            val uWalls = projected.filter { it.runsAlongW && headW in (it.wMin - overlapMargin)..(it.wMax + overlapMargin) }
            val wWalls = projected.filter { !it.runsAlongW && headU in (it.uMin - overlapMargin)..(it.uMax + overlapMargin) }

            val negUWall = uWalls.filter { it.uMid < headU - minWallOffset }.maxByOrNull { it.uMid }
            val posUWall = uWalls.filter { it.uMid > headU + minWallOffset }.minByOrNull { it.uMid }
            val negWWall = wWalls.filter { it.wMid < headW - minWallOffset }.maxByOrNull { it.wMid }
            val posWWall = wWalls.filter { it.wMid > headW + minWallOffset }.minByOrNull { it.wMid }

            val enclosingWalls = listOfNotNull(negUWall, posUWall, negWWall, posWWall)
            if (enclosingWalls.size < 2) return null

            val enclosingUMin = enclosingWalls.minOf { it.uMin }
            val enclosingUMax = enclosingWalls.maxOf { it.uMax }
            val enclosingWMin = enclosingWalls.minOf { it.wMin }
            val enclosingWMax = enclosingWalls.maxOf { it.wMax }

            val resolvedMinU = when {
                negUWall != null -> negUWall.uMid
                posUWall != null -> maxOf(
                    minOf(enclosingUMin, headU - 1.20f),
                    posUWall.uMid - MAX_OPEN_SIDE_ROOM_SPAN
                )
                else -> minOf(enclosingUMin, headU - DEFAULT_OPEN_SIDE_HALF_EXTENT)
            }
            val resolvedMaxU = when {
                posUWall != null -> posUWall.uMid
                negUWall != null -> minOf(
                    maxOf(enclosingUMax, headU + 1.20f),
                    negUWall.uMid + MAX_OPEN_SIDE_ROOM_SPAN
                )
                else -> maxOf(enclosingUMax, headU + DEFAULT_OPEN_SIDE_HALF_EXTENT)
            }
            val resolvedMinW = when {
                negWWall != null -> negWWall.wMid
                posWWall != null -> maxOf(
                    minOf(enclosingWMin, headW - 1.20f),
                    posWWall.wMid - MAX_OPEN_SIDE_ROOM_SPAN
                )
                else -> minOf(enclosingWMin, headW - DEFAULT_OPEN_SIDE_HALF_EXTENT)
            }
            val resolvedMaxW = when {
                posWWall != null -> posWWall.wMid
                negWWall != null -> minOf(
                    maxOf(enclosingWMax, headW + 1.20f),
                    negWWall.wMid + MAX_OPEN_SIDE_ROOM_SPAN
                )
                else -> maxOf(enclosingWMax, headW + DEFAULT_OPEN_SIDE_HALF_EXTENT)
            }

            val spanU = resolvedMaxU - resolvedMinU
            val spanW = resolvedMaxW - resolvedMinW
            if (spanU < CeilingPlacement.MIN_ROOM_SPAN_METERS || spanW < CeilingPlacement.MIN_ROOM_SPAN_METERS) {
                return null
            }

            val midU = 0.5f * (resolvedMinU + resolvedMaxU)
            val midW = 0.5f * (resolvedMinW + resolvedMaxW)
            val centerX = midU * ux + midW * wx
            val centerZ = midU * uz + midW * wz

            // Median of only the selected enclosing walls' top edges -> clean current-room ceiling height
            val sortedTops = enclosingWalls.map { it.plane.maxY }.sorted()
            val ceilingY = sortedTops[sortedTops.size / 2]

            return DetectedCeilingEstimate(
                centerXMeters = centerX,
                heightMeters = ceilingY,
                centerZMeters = centerZ,
                yawDegrees = roomYaw,
                widthMeters = spanU.coerceIn(
                    CeilingPlacement.MIN_ROOM_SPAN_METERS,
                    CeilingPlacement.MAX_ROOM_SPAN_METERS
                ),
                depthMeters = spanW.coerceIn(
                    CeilingPlacement.MIN_ROOM_SPAN_METERS,
                    CeilingPlacement.MAX_ROOM_SPAN_METERS
                ),
                source = SurfaceSource.ROOM_CAPTURE_WALLS
            )
        }

        /**
         * Derives a ceiling estimate from world-space `SemanticLabelType.CEILING` mesh vertices
         * supplied by `MeshTrackingManager`, scoped to the user's current story and room radius.
         */
        fun synthesizeCeilingFromMeshPoints(
            ceilingMeshPoints: List<Vec3>,
            headY: Float,
            headX: Float = 0f,
            headZ: Float = 0f
        ): DetectedCeilingEstimate? {
            val minCeilingY = headY + MIN_CEILING_CLEARANCE_ABOVE_HEAD
            val maxCeilingY = headY + MAX_CEILING_CLEARANCE_ABOVE_HEAD
            val valid = ceilingMeshPoints.filter {
                it.isFinite() &&
                    it.y >= minCeilingY &&
                    it.y <= maxCeilingY &&
                    hypot(it.x - headX, it.z - headZ) <= MESH_ROOM_RADIUS_METERS
            }
            if (valid.size < 6) return null

            val sortedY = valid.map { it.y }.sorted()
            val medianY = sortedY[sortedY.size / 2]
            val minX = valid.minOf { it.x }
            val maxX = valid.maxOf { it.x }
            val minZ = valid.minOf { it.z }
            val maxZ = valid.maxOf { it.z }
            val spanX = maxX - minX
            val spanZ = maxZ - minZ
            if (spanX < 0.8f || spanZ < 0.8f) return null

            return DetectedCeilingEstimate(
                centerXMeters = 0.5f * (minX + maxX),
                heightMeters = medianY,
                centerZMeters = 0.5f * (minZ + maxZ),
                yawDegrees = 0f,
                widthMeters = spanX.coerceIn(
                    CeilingPlacement.MIN_ROOM_SPAN_METERS,
                    CeilingPlacement.MAX_ROOM_SPAN_METERS
                ),
                depthMeters = spanZ.coerceIn(
                    CeilingPlacement.MIN_ROOM_SPAN_METERS,
                    CeilingPlacement.MAX_ROOM_SPAN_METERS
                ),
                source = SurfaceSource.ROOM_CAPTURE_MESH
            )
        }

        /**
         * Resolves the best floor/table landing surface below the user's head on the current story,
         * falling back to nearby current-story wall bottom edges if no floor anchor exists yet.
         */
        fun resolveFloorEstimate(
            planes: Collection<ObservedPlane>,
            headX: Float = 0f,
            headY: Float,
            headZ: Float = 0f
        ): DetectedFloorEstimate? {
            val bestPlane = selectBestFloorOrTablePlane(planes, headY, headX, headZ)
            if (bestPlane != null) {
                val src = if (bestPlane.kind == PlaneKind.FLOOR || bestPlane.kind == PlaneKind.TABLE) {
                    SurfaceSource.ROOM_CAPTURE_CEILING
                } else {
                    SurfaceSource.PLANE_TRACKING
                }
                return DetectedFloorEstimate(yMeters = bestPlane.yMeters, source = src)
            }

            // Fallback: bottom edge of nearby current-story captured walls defines floor height
            val minFloorY = FloorPlacement.minFloorYForHead(headY)
            val maxWallBottomY = headY - 0.60f
            val wallBottoms = planes
                .filter {
                    it.kind == PlaneKind.WALL &&
                        it.minY in minFloorY..maxWallBottomY &&
                        (it.worldVertices.isEmpty() ||
                            minHorizontalDistanceToVertices(it.worldVertices, headX, headZ) <= MAX_SINGLE_ROOM_WALL_RADIUS)
                }
                .map { it.minY }
                .sorted()
            if (wallBottoms.isNotEmpty()) {
                return DetectedFloorEstimate(
                    yMeters = wallBottoms[wallBottoms.size / 2],
                    source = SurfaceSource.ROOM_CAPTURE_WALLS
                )
            }
            return null
        }

        /**
         * Selects the strongest floor or table landing surface below the user's head on the current
         * story, preferring explicit `FLOOR`, then `TABLE`, then largest upward horizontal plane
         * beneath `(headX, headZ)`.
         */
        fun selectBestFloorOrTablePlane(
            planes: Collection<ObservedPlane>,
            headY: Float,
            headX: Float = 0f,
            headZ: Float = 0f
        ): ObservedPlane? {
            val minLandingY = FloorPlacement.minFloorYForHead(headY)
            val maxLandingY = FloorPlacement.maxFloorYForHead(headY)
            val candidates = planes.filter { plane ->
                (plane.kind == PlaneKind.FLOOR ||
                    plane.kind == PlaneKind.TABLE ||
                    plane.kind == PlaneKind.HORIZONTAL_UPWARD) &&
                    plane.yMeters in minLandingY..maxLandingY
            }
            if (candidates.isEmpty()) return null
            val floors = candidates.filter { it.kind == PlaneKind.FLOOR }
            if (floors.isNotEmpty()) {
                val underfoot = floors.filter { it.containsHorizontalPoint(headX, headZ) }
                return underfoot.ifEmpty { floors }.maxByOrNull { it.areaSquareMeters }
            }
            val tables = candidates.filter { it.kind == PlaneKind.TABLE }
            if (tables.isNotEmpty()) {
                val nearby = tables.filter { it.containsHorizontalPoint(headX, headZ, marginMeters = 1.5f) }
                return nearby.ifEmpty { tables }.maxByOrNull { it.areaSquareMeters }
            }
            return candidates.maxByOrNull { it.areaSquareMeters }
        }

        /**
         * Clamps a horizontal Stage point `(x, z)` cleanly inside an oriented [ceiling] rectangle
         * with an inward [wallMarginMeters] clearance so spawned floor objects stay inside the room.
         */
        fun clampPointInsideCeilingFootprint(
            x: Float,
            z: Float,
            ceiling: CeilingPlacement,
            wallMarginMeters: Float = 0.55f
        ): Pair<Float, Float> {
            val halfU = (ceiling.widthMeters * 0.5f - wallMarginMeters).coerceAtLeast(0.15f)
            val halfW = (ceiling.depthMeters * 0.5f - wallMarginMeters).coerceAtLeast(0.15f)
            val rad = (ceiling.yawDegrees * PI / 180.0).toFloat()
            val ux = cos(rad)
            val uz = -sin(rad)
            val wx = sin(rad)
            val wz = cos(rad)
            val dx = x - ceiling.centerXMeters
            val dz = z - ceiling.centerZMeters
            val clampedU = (dx * ux + dz * uz).coerceIn(-halfU, halfU)
            val clampedW = (dx * wx + dz * wz).coerceIn(-halfW, halfW)
            return Pair(
                ceiling.centerXMeters + clampedU * ux + clampedW * wx,
                ceiling.centerZMeters + clampedU * uz + clampedW * wz
            )
        }

        private fun minHorizontalDistanceToVertices(
            vertices: List<Vec3>,
            x: Float,
            z: Float
        ): Float {
            if (vertices.isEmpty()) return Float.POSITIVE_INFINITY
            var best = Float.POSITIVE_INFINITY
            for (v in vertices) {
                val d = hypot(v.x - x, v.z - z)
                if (d < best) best = d
            }
            // Also check horizontal segment closest point between consecutive vertices
            for (i in 0 until vertices.size - 1) {
                val a = vertices[i]
                val b = vertices[i + 1]
                val abx = b.x - a.x
                val abz = b.z - a.z
                val lenSq = abx * abx + abz * abz
                if (lenSq > 1e-6f) {
                    val t = (((x - a.x) * abx + (z - a.z) * abz) / lenSq).coerceIn(0f, 1f)
                    val px = a.x + t * abx
                    val pz = a.z + t * abz
                    val d = hypot(px - x, pz - z)
                    if (d < best) best = d
                }
            }
            return best
        }
    }
}
