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
 * Dangerous runtime permission required on PICO OS 6 for `HandTrackingProvider` in Full Space.
 * Must be declared in `AndroidManifest.xml` and granted at runtime before starting hand tracking.
 */
const val PICO_HAND_TRACKING_PERMISSION: String = "com.picovr.permission.HAND_TRACKING"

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
 * Opening progress threshold above which the ceiling portal and its 4 boundary rails become
 * visible (`open <= 0.005f` keeps the ceiling 100% clean real-world passthrough).
 */
const val CEILING_OPEN_VISIBILITY_THRESHOLD: Float = 0.005f

/**
 * Opening progress at which the 4-edge blurred ceiling-to-wall gradient veils reach full
 * opacity (`open ∈ [0.005 .. 0.14]` eases in smoothly).
 */
const val CEILING_EDGE_FADE_IN_END: Float = 0.14f

/** Vertical downward drop of the 4 wall-wash gradient curtains from `y = 0` to `y = -0.42 m`. */
const val WALL_BLEND_HEIGHT_METERS: Float = 0.42f

/** Tiny inward wall inset (`4 mm`) so vertical wall-wash curtains sit cleanly inside the walls. */
const val WALL_BLEND_INSET_METERS: Float = 0.004f

/** Inward horizontal reach (`38 cm`) of the 4 ceiling-edge blur veils from each wall into the sky. */
const val CEILING_FEATHER_DEPTH_METERS: Float = 0.38f

/** Vertical offset (`-4 mm`) of Left/Right ceiling-edge blur veils just below the ceiling plane. */
const val CEILING_FEATHER_DROP_METERS: Float = 0.004f

/** Slight extra vertical offset (`-4.8 mm`) for Front/Back blur veils to prevent corner z-fighting. */
const val CEILING_FEATHER_CROSS_DROP_METERS: Float = 0.0048f

/**
 * Half of `ceiling_trim_panel.glb`'s `0.06 m` thickness along local Z (kept for boundary rail
 * geometry helpers).
 */
const val CEILING_BOUNDARY_HALF_THICKNESS_METERS: Float = 0.03f

/**
 * Smooth cubic opacity envelope `[0f, 1f]` for all 4-edge blurred wall-blend curtains and
 * inward ceiling-edge feather veils: exact `0f` while closed (`open <= 0.005f`), silky smoothstep
 * fade-in over `[0.005f .. 0.14f]`, and `1f` once open past `14%`.
 */
fun computeCeilingEdgeBlendOpacity(openProgress: Float): Float {
    val open = openProgress.coerceIn(0f, 1f)
    if (open <= CEILING_OPEN_VISIBILITY_THRESHOLD) return 0f
    if (open >= CEILING_EDGE_FADE_IN_END) return 1f
    val t = ((open - CEILING_OPEN_VISIBILITY_THRESHOLD) /
        (CEILING_EDGE_FADE_IN_END - CEILING_OPEN_VISIBILITY_THRESHOLD)).coerceIn(0f, 1f)
    return t * t * (3f - 2f * t)
}

/**
 * Local-space (under `portalRoot`) transform specification for one unit-plane edge-blend strip
 * (either a vertical wall-wash gradient curtain or a horizontal ceiling-edge feather strip).
 */
data class CeilingEdgeBlendStripLayout(
    val localPosition: Vec3,
    val localRotation: Quat4,
    val scaleX: Float,
    val scaleY: Float
)

/**
 * Complete local-space layout for all 4 vertical wall-wash gradient curtains and all 4 horizontal
 * ceiling-edge feather strips framing `[-halfW, leadingEdgeLocalX] × [-halfD, +halfD]`.
 */
data class CeilingEdgeBlendLayout(
    val visible: Boolean,
    val fadeAlpha: Float,
    val leftWallCurtain: CeilingEdgeBlendStripLayout,
    val rightWallCurtain: CeilingEdgeBlendStripLayout,
    val frontWallCurtain: CeilingEdgeBlendStripLayout,
    val backWallCurtain: CeilingEdgeBlendStripLayout,
    val leftCeilingFeather: CeilingEdgeBlendStripLayout,
    val rightCeilingFeather: CeilingEdgeBlendStripLayout,
    val frontCeilingFeather: CeilingEdgeBlendStripLayout,
    val backCeilingFeather: CeilingEdgeBlendStripLayout
)

private val EDGE_WALL_ROT_LEFT = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), 90f)
private val EDGE_WALL_ROT_RIGHT = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), -90f)
private val EDGE_WALL_ROT_FRONT = Quat4.IDENTITY
private val EDGE_WALL_ROT_BACK = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), 180f)

private val EDGE_PITCH_DOWN = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), 90f)
private val EDGE_FEATHER_ROT_LEFT = Quat4.multiply(
    Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), -90f),
    EDGE_PITCH_DOWN
)
private val EDGE_FEATHER_ROT_RIGHT = Quat4.multiply(
    Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), 90f),
    EDGE_PITCH_DOWN
)
private val EDGE_FEATHER_ROT_FRONT = Quat4.multiply(
    Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), 180f),
    EDGE_PITCH_DOWN
)
private val EDGE_FEATHER_ROT_BACK = EDGE_PITCH_DOWN

/**
 * Computes exact local-space placements for the 4 vertical wall-wash gradient curtains
 * (`y ∈ [-0.36 m, 0]`, facing inward) and 4 horizontal ceiling-edge feather strips
 * (`y ≈ -0.004 m`, extending up to `0.26 m` inward into the open sky).
 */
fun computeCeilingEdgeBlendLayout(
    portalLayout: CeilingPortalLayout,
    openProgress: Float
): CeilingEdgeBlendLayout {
    val fadeAlpha = computeCeilingEdgeBlendOpacity(openProgress)
    val visible = portalLayout.showBoundaries && fadeAlpha > 0f

    val fullD = portalLayout.fullDepthMeters
    val halfD = fullD * 0.5f
    val openW = portalLayout.openWidthMeters
    val leftX = portalLayout.leftEdgeLocalX
    val rightX = portalLayout.leadingEdgeLocalX
    val centerX = portalLayout.openCenterLocalX

    val wallInsetX = minOf(WALL_BLEND_INSET_METERS, openW * 0.25f)
    val wallInsetZ = minOf(WALL_BLEND_INSET_METERS, fullD * 0.25f)
    val wallCenterY = -WALL_BLEND_HEIGHT_METERS * 0.5f

    // Keep inward ceiling feathers strictly inside the currently open rectangle
    val lrFeatherDepth = minOf(CEILING_FEATHER_DEPTH_METERS, openW * 0.5f).coerceAtLeast(0.001f)
    val fbFeatherDepth = minOf(CEILING_FEATHER_DEPTH_METERS, fullD * 0.5f).coerceAtLeast(0.001f)

    return CeilingEdgeBlendLayout(
        visible = visible,
        fadeAlpha = fadeAlpha,
        leftWallCurtain = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(leftX + wallInsetX, wallCenterY, 0f),
            localRotation = EDGE_WALL_ROT_LEFT,
            scaleX = fullD,
            scaleY = WALL_BLEND_HEIGHT_METERS
        ),
        rightWallCurtain = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(rightX - wallInsetX, wallCenterY, 0f),
            localRotation = EDGE_WALL_ROT_RIGHT,
            scaleX = fullD,
            scaleY = WALL_BLEND_HEIGHT_METERS
        ),
        frontWallCurtain = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(centerX, wallCenterY, -halfD + wallInsetZ),
            localRotation = EDGE_WALL_ROT_FRONT,
            scaleX = openW,
            scaleY = WALL_BLEND_HEIGHT_METERS
        ),
        backWallCurtain = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(centerX, wallCenterY, halfD - wallInsetZ),
            localRotation = EDGE_WALL_ROT_BACK,
            scaleX = openW,
            scaleY = WALL_BLEND_HEIGHT_METERS
        ),
        leftCeilingFeather = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(leftX + lrFeatherDepth * 0.5f, -CEILING_FEATHER_DROP_METERS, 0f),
            localRotation = EDGE_FEATHER_ROT_LEFT,
            scaleX = fullD,
            scaleY = lrFeatherDepth
        ),
        rightCeilingFeather = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(rightX - lrFeatherDepth * 0.5f, -CEILING_FEATHER_DROP_METERS, 0f),
            localRotation = EDGE_FEATHER_ROT_RIGHT,
            scaleX = fullD,
            scaleY = lrFeatherDepth
        ),
        frontCeilingFeather = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(centerX, -CEILING_FEATHER_CROSS_DROP_METERS, -halfD + fbFeatherDepth * 0.5f),
            localRotation = EDGE_FEATHER_ROT_FRONT,
            scaleX = openW,
            scaleY = fbFeatherDepth
        ),
        backCeilingFeather = CeilingEdgeBlendStripLayout(
            localPosition = Vec3(centerX, -CEILING_FEATHER_CROSS_DROP_METERS, halfD - fbFeatherDepth * 0.5f),
            localRotation = EDGE_FEATHER_ROT_BACK,
            scaleX = openW,
            scaleY = fbFeatherDepth
        )
    )
}

/**
 * Local-space (under `portalRoot`) and Stage world-space placement of one architectural ceiling
 * boundary rail (`ceiling_trim_panel.glb`: `1.00 m` along X, `0.08 m` Y, `0.06 m` Z, underside
 * flush at `y = 0`).
 */
data class CeilingBoundaryRailLayout(
    val localPosition: Vec3,
    val localYawDegrees: Float,
    val scaleX: Float,
    val worldPosition: Vec3
)

/**
 * Evaluated exact transform layout for the Act 1 left-to-right ceiling portal, all 4 architectural
 * boundary rails (Left, Right/Leading, Front, Back), and open portal corners in Stage world
 * coordinates (meters, Y-up).
 *
 * When closed (`open <= 0.005f`), [showBoundaries] and [showSeamLine] are both `false` so the
 * real ceiling stays 100% clean passthrough. As `open` advances `> 0.005f .. 1.0f`, the open sky
 * grows from `-halfW` rightward to `leadingEdgeLocalX = -halfW + fullWidthMeters * open`, framed
 * on all 4 edges through `100%` fully open (`[-halfW, +halfW] × [-halfD, +halfD]`).
 *
 * Used identically by [com.merrychristmas.spatial.scene.ChristmasSceneController] and JVM unit tests.
 */
data class CeilingPortalLayout(
    val portalCenter: Vec3,
    val yawDegrees: Float,
    val fullWidthMeters: Float,
    val fullDepthMeters: Float,
    val openWidthMeters: Float,
    val openCenterLocalX: Float,
    val leftEdgeLocalX: Float,
    val leadingEdgeLocalX: Float,
    val halfOpenOffsetMeters: Float,
    val rightAxisXZ: Vec3,
    val depthAxisXZ: Vec3,
    val openPortalCenterWorldPos: Vec3,
    val showBoundaries: Boolean,
    val showSeamLine: Boolean,
    val leftBoundary: CeilingBoundaryRailLayout,
    val rightBoundary: CeilingBoundaryRailLayout,
    val frontBoundary: CeilingBoundaryRailLayout,
    val backBoundary: CeilingBoundaryRailLayout,
    val leftTrimWorldPos: Vec3,
    val rightTrimWorldPos: Vec3,
    val frontTrimWorldPos: Vec3,
    val backTrimWorldPos: Vec3,
    val openCornersWorld: List<Vec3>
)

/**
 * Computes exact local-space and Stage-space transforms for the left-to-right ceiling portal,
 * all 4 boundary trim rails (Left, Right/Leading, Front, Back), and open portal corners from a
 * [CeilingPlacement] and [openProgress].
 */
fun computeCeilingPortalLayout(
    ceiling: CeilingPlacement,
    openProgress: Float,
    trimDropMeters: Float = 0.008f,
    boundaryHalfThicknessMeters: Float = CEILING_BOUNDARY_HALF_THICKNESS_METERS
): CeilingPortalLayout {
    val open = openProgress.coerceIn(0f, 1f)
    val rad = (ceiling.yawDegrees * PI / 180.0).toFloat()
    val right = Vec3(cos(rad), 0f, -sin(rad))
    val depth = Vec3(sin(rad), 0f, cos(rad))

    val fullW = ceiling.widthMeters.coerceAtLeast(0.1f)
    val fullD = ceiling.depthMeters.coerceAtLeast(0.1f)
    val halfW = fullW * 0.5f
    val halfD = fullD * 0.5f

    val rawOpenW = open * fullW
    val openW = rawOpenW.coerceAtLeast(0.001f)
    val halfOpen = rawOpenW * 0.5f
    val leftEdgeLocalX = -halfW
    val leadingEdgeLocalX = -halfW + rawOpenW
    val openCenterLocalX = -halfW + halfOpen

    val showBoundaries = open > CEILING_OPEN_VISIBILITY_THRESHOLD
    val showSeamLine = false

    val center = Vec3(ceiling.centerXMeters, ceiling.heightMeters, ceiling.centerZMeters)
    val openPortalCenterWorld = center + right * openCenterLocalX

    fun toWorld(local: Vec3): Vec3 = Vec3(
        x = center.x + right.x * local.x + depth.x * local.z,
        y = center.y + local.y,
        z = center.z + right.z * local.x + depth.z * local.z
    )

    val leftLocalPos = Vec3(leftEdgeLocalX + boundaryHalfThicknessMeters, -trimDropMeters, 0f)
    val rightLocalPos = Vec3(leadingEdgeLocalX - boundaryHalfThicknessMeters, -trimDropMeters, 0f)
    val frontLocalPos = Vec3(openCenterLocalX, -trimDropMeters, -halfD + boundaryHalfThicknessMeters)
    val backLocalPos = Vec3(openCenterLocalX, -trimDropMeters, halfD - boundaryHalfThicknessMeters)

    val leftBoundary = CeilingBoundaryRailLayout(
        localPosition = leftLocalPos,
        localYawDegrees = 90f,
        scaleX = fullD,
        worldPosition = toWorld(leftLocalPos)
    )
    val rightBoundary = CeilingBoundaryRailLayout(
        localPosition = rightLocalPos,
        localYawDegrees = 90f,
        scaleX = fullD,
        worldPosition = toWorld(rightLocalPos)
    )
    val frontBoundary = CeilingBoundaryRailLayout(
        localPosition = frontLocalPos,
        localYawDegrees = 0f,
        scaleX = openW,
        worldPosition = toWorld(frontLocalPos)
    )
    val backBoundary = CeilingBoundaryRailLayout(
        localPosition = backLocalPos,
        localYawDegrees = 0f,
        scaleX = openW,
        worldPosition = toWorld(backLocalPos)
    )

    val openEndLocalX = leftEdgeLocalX + openW
    val corners = listOf(
        center + right * leftEdgeLocalX - depth * halfD,
        center + right * openEndLocalX - depth * halfD,
        center + right * openEndLocalX + depth * halfD,
        center + right * leftEdgeLocalX + depth * halfD
    )

    return CeilingPortalLayout(
        portalCenter = center,
        yawDegrees = ceiling.yawDegrees,
        fullWidthMeters = fullW,
        fullDepthMeters = fullD,
        openWidthMeters = openW,
        openCenterLocalX = openCenterLocalX,
        leftEdgeLocalX = leftEdgeLocalX,
        leadingEdgeLocalX = leadingEdgeLocalX,
        halfOpenOffsetMeters = halfOpen,
        rightAxisXZ = right,
        depthAxisXZ = depth,
        openPortalCenterWorldPos = openPortalCenterWorld,
        showBoundaries = showBoundaries,
        showSeamLine = showSeamLine,
        leftBoundary = leftBoundary,
        rightBoundary = rightBoundary,
        frontBoundary = frontBoundary,
        backBoundary = backBoundary,
        leftTrimWorldPos = leftBoundary.worldPosition,
        rightTrimWorldPos = rightBoundary.worldPosition,
        frontTrimWorldPos = frontBoundary.worldPosition,
        backTrimWorldPos = backBoundary.worldPosition,
        openCornersWorld = corners
    )
}

/**
 * Re-orients a rectangular [CeilingPlacement] in 90° steps (keeping 0.0° flush alignment with all
 * 4 real room walls) so its local `+X` opening axis points as closely as possible to the user's
 * horizontal right vector `(-userForwardZ, userForwardX)`.
 *
 * Guarantees `dot(ceilingRightAxis, userRight) >= cos(45°) > 0`, so `-halfW` is genuinely on the
 * user's LEFT and `+halfW` is on the user's RIGHT when swiping left -> right.
 */
fun orientCeilingLeftToRight(
    ceiling: CeilingPlacement,
    userForwardX: Float,
    userForwardZ: Float
): CeilingPlacement {
    val fwdLen = hypot(userForwardX, userForwardZ)
    if (!fwdLen.isFinite() || fwdLen < 1e-4f) return ceiling
    val userRightX = -userForwardZ / fwdLen
    val userRightZ = userForwardX / fwdLen

    val baseYaw = ceiling.yawDegrees
    val candidates = arrayOf(
        Triple(wrapYaw180(baseYaw), ceiling.widthMeters, ceiling.depthMeters),
        Triple(wrapYaw180(baseYaw + 180f), ceiling.widthMeters, ceiling.depthMeters),
        Triple(wrapYaw180(baseYaw + 90f), ceiling.depthMeters, ceiling.widthMeters),
        Triple(wrapYaw180(baseYaw - 90f), ceiling.depthMeters, ceiling.widthMeters)
    )

    var best = candidates[0]
    var bestDot = Float.NEGATIVE_INFINITY
    for (candidate in candidates) {
        val rad = (candidate.first * PI / 180.0).toFloat()
        val ux = cos(rad)
        val uz = -sin(rad)
        val dot = ux * userRightX + uz * userRightZ
        if (dot > bestDot + 1e-4f) {
            bestDot = dot
            best = candidate
        }
    }

    return ceiling.copy(
        yawDegrees = best.first,
        widthMeters = best.second,
        depthMeters = best.third
    )
}

/**
 * Projects a horizontal drag delta `(dragX, dragZ)` onto the ceiling's left-to-right `+U` axis
 * `(axisX, axisZ)` so dragging left -> right returns a positive opening delta and right -> left
 * returns a negative closing delta.
 */
fun projectHorizontalDragAlongAxis(
    dragX: Float,
    dragZ: Float,
    axisX: Float,
    axisZ: Float
): Float {
    if (!dragX.isFinite() || !dragZ.isFinite()) return 0f
    val (ux, uz) = normalizeHorizontal(axisX, axisZ)
    return dragX * ux + dragZ * uz
}

/** Default inward wall margin for the glowing Tree Placement Reticle (`0.85 m`). */
const val TREE_RETICLE_WALL_MARGIN_METERS: Float = 0.85f

/** Minimum horizontal distance from the HMD for the Tree Placement Reticle (`1.15 m`). */
const val TREE_RETICLE_MIN_DISTANCE_METERS: Float = 1.15f

/** Maximum horizontal distance from the HMD for the Tree Placement Reticle (`3.40 m`). */
const val TREE_RETICLE_MAX_DISTANCE_METERS: Float = 3.40f

/** Fallback horizontal distance when looking above or parallel to the horizon (`2.05 m`). */
const val TREE_RETICLE_FALLBACK_DISTANCE_METERS: Float = 2.05f

/** Nominal real-world height of `hero_santa.glb` / assembled Santa in meters (`1.75 m`). */
const val SANTA_NOMINAL_HEIGHT_METERS: Float = 1.75f

/** Vertical room clearance reserve used to scale Santa's height safely below the ceiling. */
const val SANTA_CEILING_CLEARANCE_RESERVE_METERS: Float = 0.85f

/** Maximum plausible absolute Stage-space tracking coordinate (meters) to reject driver spikes. */
const val MAX_VALID_TRACKING_COORD_METERS: Float = 50f

/** Maximum plausible distance from HMD for a tracked hand or controller used in direct grabbing. */
const val MAX_HAND_REACH_FROM_HEAD_METERS: Float = 1.25f

/**
 * Exact glTF Y-up snap anchor (meters, at `1.0x` scale) of `santa_hat.glb`'s lower fur-brim pivot
 * relative to `hero_santa_hatless.glb`'s `(0, 0, 0)` grounded origin (verified round-trip height
 * `1.75000 m` exact from `@santa-hat-split` #128).
 */
const val SANTA_HAT_SNAP_X_METERS: Float = 0.026308f
const val SANTA_HAT_SNAP_Y_METERS: Float = 1.565982f
const val SANTA_HAT_SNAP_Z_METERS: Float = -0.105502f

/** Miniature Santa uniform scale during the opening hat ritual (`0.36 * 1.75 m = 0.63 m` tall). */
const val MINI_SANTA_SCALE: Float = 0.36f
/** Distance ahead of the user's locked launch horizontal facing for miniature Santa (`0.90 m`). */
const val MINI_SANTA_DISTANCE_AHEAD_METERS: Float = 0.90f
/** Vertical drop below the user's locked launch head height for miniature Santa's base (`0.34 m`). */
const val MINI_SANTA_BELOW_HEAD_METERS: Float = 0.34f
/** Floating Santa hat offset to the user's right of miniature Santa (`0.30 m`). */
const val SANTA_HAT_REST_RIGHT_OFFSET_METERS: Float = 0.30f
/** Floating Santa hat offset closer toward the user relative to miniature Santa (`0.10 m`). */
const val SANTA_HAT_REST_CLOSER_OFFSET_METERS: Float = 0.10f
/** Vertical drop below the user's locked launch head height for the floating hat rest spot (`0.14 m`). */
const val SANTA_HAT_REST_BELOW_HEAD_METERS: Float = 0.14f

/**
 * Returns [sample] only when non-null and its capture [timestampMs] is within [maxAgeMs] of
 * [nowMs], preventing stale poses after tracking callbacks stop.
 */
fun <T> freshTrackingSampleOrNull(sample: T?, timestampMs: Long, nowMs: Long, maxAgeMs: Long): T? {
    if (sample == null || timestampMs <= 0L) return null
    val ageMs = nowMs - timestampMs
    return if (ageMs in 0L..maxAgeMs) sample else null
}

/**
 * Returns true when [samplePos] is finite, within [MAX_VALID_TRACKING_COORD_METERS], and within
 * [maxReachMeters] of [headPos].
 */
fun isWithinArmReach(
    samplePos: Vec3,
    headPos: Vec3,
    maxReachMeters: Float = MAX_HAND_REACH_FROM_HEAD_METERS
): Boolean {
    if (!samplePos.isFinite() || !headPos.isFinite()) return false
    if (abs(samplePos.x) > MAX_VALID_TRACKING_COORD_METERS ||
        abs(samplePos.y) > MAX_VALID_TRACKING_COORD_METERS ||
        abs(samplePos.z) > MAX_VALID_TRACKING_COORD_METERS
    ) return false
    val dx = samplePos.x - headPos.x
    val dy = samplePos.y - headPos.y
    val dz = samplePos.z - headPos.z
    val dist = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist.isFinite() && dist <= maxReachMeters
}

/**
 * Computes miniature Santa's locked anchor base position in Stage meters (`~0.90 m` ahead of
 * [launchHeadPos] along [launchForwardXZ], at `headY - 0.34 m`), clamped cleanly inside the
 * captured [ceiling] footprint and vertical floor/ceiling clearance.
 */
fun computeMiniSantaAnchorPosition(
    launchHeadPos: Vec3,
    launchForwardXZ: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    distanceAheadMeters: Float = MINI_SANTA_DISTANCE_AHEAD_METERS,
    belowHeadMeters: Float = MINI_SANTA_BELOW_HEAD_METERS,
    wallMarginMeters: Float = 0.40f,
    miniScale: Float = MINI_SANTA_SCALE,
    nominalHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS
): Vec3 {
    val (fx, fz) = if (hypot(launchForwardXZ.x, launchForwardXZ.z) > 0.10f) {
        normalizeHorizontal(launchForwardXZ.x, launchForwardXZ.z)
    } else {
        0f to -1f
    }
    val rawX = launchHeadPos.x + fx * distanceAheadMeters
    val rawZ = launchHeadPos.z + fz * distanceAheadMeters
    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = rawX,
        z = rawZ,
        ceiling = ceiling,
        wallMarginMeters = wallMarginMeters
    )
    val minY = floorY + 0.12f
    val maxY = maxOf(minY, ceiling.heightMeters - miniScale * nominalHeightMeters - 0.16f)
    val y = (launchHeadPos.y - belowHeadMeters).coerceIn(minY, maxY)
    return Vec3(clampedX, y, clampedZ)
}

/**
 * Computes the floating Santa hat's inviting rest position (`~0.30 m` to the user's right of
 * [miniSantaPos], `+0.10 m` closer toward the user, at `headY - 0.14 m`), clamped cleanly inside
 * the room bounds.
 */
fun computeSantaHatRestPosition(
    miniSantaPos: Vec3,
    launchHeadPos: Vec3,
    launchForwardXZ: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    rightOffsetMeters: Float = SANTA_HAT_REST_RIGHT_OFFSET_METERS,
    closerOffsetMeters: Float = SANTA_HAT_REST_CLOSER_OFFSET_METERS,
    belowHeadMeters: Float = SANTA_HAT_REST_BELOW_HEAD_METERS,
    wallMarginMeters: Float = 0.25f
): Vec3 {
    val (fx, fz) = if (hypot(launchForwardXZ.x, launchForwardXZ.z) > 0.10f) {
        normalizeHorizontal(launchForwardXZ.x, launchForwardXZ.z)
    } else {
        0f to -1f
    }
    // Right-handed Y-up: userRight = cross(forward, up) = (-fz, fx)
    val rx = -fz
    val rz = fx
    val rawX = miniSantaPos.x + rx * rightOffsetMeters - fx * closerOffsetMeters
    val rawZ = miniSantaPos.z + rz * rightOffsetMeters - fz * closerOffsetMeters
    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = rawX,
        z = rawZ,
        ceiling = ceiling,
        wallMarginMeters = wallMarginMeters
    )
    val minY = floorY + 0.35f
    val maxY = maxOf(minY, ceiling.heightMeters - 0.30f)
    val y = (launchHeadPos.y - belowHeadMeters).coerceIn(minY, maxY)
    return Vec3(clampedX, y, clampedZ)
}

/**
 * Transforms Santa's local hat-snap anchor [snapLocal] (in glTF Y-up meters at `1.0x` scale) into
 * Stage world meters given Santa's current [santaPos], [santaYawDegrees], and [santaScale].
 */
fun computeSantaHeadSnapWorldPos(
    santaPos: Vec3,
    santaYawDegrees: Float,
    santaScale: Float,
    snapLocal: Vec3 = Vec3(SANTA_HAT_SNAP_X_METERS, SANTA_HAT_SNAP_Y_METERS, SANTA_HAT_SNAP_Z_METERS)
): Vec3 {
    val qYaw = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), santaYawDegrees)
    return santaPos + qYaw.rotate(snapLocal * santaScale)
}

/**
 * Computes miniature Santa's elevated waiting-hover position near the open starry sky while the
 * user chooses where to plant the Christmas tree.
 */
fun computeSantaWaitingHoverPosition(
    miniSantaAnchorPos: Vec3,
    launchForwardXZ: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    miniScale: Float = MINI_SANTA_SCALE,
    nominalHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS
): Vec3 {
    val (fx, fz) = if (hypot(launchForwardXZ.x, launchForwardXZ.z) > 0.10f) {
        normalizeHorizontal(launchForwardXZ.x, launchForwardXZ.z)
    } else {
        0f to -1f
    }
    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = miniSantaAnchorPos.x + fx * 0.40f,
        z = miniSantaAnchorPos.z + fz * 0.40f,
        ceiling = ceiling,
        wallMarginMeters = 0.45f
    )
    val minY = floorY + 0.55f
    val maxY = maxOf(minY, ceiling.heightMeters - miniScale * nominalHeightMeters - 0.22f)
    val desiredY = maxOf(miniSantaAnchorPos.y + 0.44f, ceiling.heightMeters - 1.00f)
    return Vec3(clampedX, desiredY.coerceIn(minY, maxY), clampedZ)
}

/**
 * Pure-Kotlin 3D ray `(origin, direction)` in Stage world meters (right-handed Y-up).
 */
data class SpatialRay(
    val origin: Vec3,
    val direction: Vec3
) {
    fun isValid(): Boolean = origin.isFinite() && direction.isFinite() &&
        (direction.x * direction.x + direction.y * direction.y + direction.z * direction.z) > 1e-6f
}

/**
 * Evaluated Stage-space hover pose and ceiling-safe uniform scale for Santa Claus.
 */
data class SantaHoverPose(
    val position: Vec3,
    val yawDegrees: Float,
    val scale: Float
)

/**
 * Evaluated Stage-space hover pose for the floating mysterious gift box.
 */
data class GiftHoverPose(
    val position: Vec3,
    val yawDegrees: Float
)

/**
 * Intersects a 3D Stage-space ray `(rayOrigin, rayDirection)` with the horizontal plane
 * `y = planeY`, returning the forward hit point or `null` when parallel, behind the ray,
 * non-finite, or farther than [maxDistanceMeters].
 */
fun intersectRayWithHorizontalPlane(
    rayOrigin: Vec3,
    rayDirection: Vec3,
    planeY: Float,
    maxDistanceMeters: Float = 25f
): Vec3? {
    if (!rayOrigin.isFinite() || !rayDirection.isFinite() || !planeY.isFinite()) return null
    val dirY = rayDirection.y
    if (abs(dirY) < 1e-4f) return null
    val t = (planeY - rayOrigin.y) / dirY
    if (!t.isFinite() || t <= 0.02f || t > maxDistanceMeters) return null
    val hx = rayOrigin.x + rayDirection.x * t
    val hz = rayOrigin.z + rayDirection.z * t
    if (!hx.isFinite() || !hz.isFinite()) return null
    return Vec3(hx, planeY, hz)
}

/**
 * Computes the clamped Stage-space floor position for the glowing Tree Placement Reticle by
 * intersecting the user's gaze or right-hand pointing ray with `y = floorY`, clamping horizontal
 * distance from the HMD to `[minDistanceMeters .. maxDistanceMeters]`, and clamping cleanly inside
 * the captured [ceiling] room footprint with [wallMarginMeters] clearance.
 */
fun computeTreeReticleTarget(
    rayOrigin: Vec3,
    rayDirection: Vec3,
    headPos: Vec3,
    headForwardXZ: Vec3,
    floorY: Float,
    ceiling: CeilingPlacement,
    minDistanceMeters: Float = TREE_RETICLE_MIN_DISTANCE_METERS,
    maxDistanceMeters: Float = TREE_RETICLE_MAX_DISTANCE_METERS,
    fallbackDistanceMeters: Float = TREE_RETICLE_FALLBACK_DISTANCE_METERS,
    wallMarginMeters: Float = TREE_RETICLE_WALL_MARGIN_METERS
): Vec3 {
    val safeMin = minDistanceMeters.coerceAtLeast(0.40f)
    val safeMax = maxDistanceMeters.coerceAtLeast(safeMin)
    val safeFallback = fallbackDistanceMeters.coerceIn(safeMin, safeMax)
    val safeHeadX = if (headPos.x.isFinite()) headPos.x else 0f
    val safeHeadZ = if (headPos.z.isFinite()) headPos.z else 0f

    val hit = intersectRayWithHorizontalPlane(rayOrigin, rayDirection, floorY)
    val (rawX, rawZ) = if (hit != null) {
        val dx = hit.x - safeHeadX
        val dz = hit.z - safeHeadZ
        val dist = hypot(dx, dz)
        if (dist > 1e-4f) {
            val clampedDist = dist.coerceIn(safeMin, safeMax)
            (safeHeadX + (dx / dist) * clampedDist) to (safeHeadZ + (dz / dist) * clampedDist)
        } else {
            val (fx, fz) = resolveFallbackForwardXZ(rayDirection, headForwardXZ)
            (safeHeadX + fx * safeFallback) to (safeHeadZ + fz * safeFallback)
        }
    } else {
        val (fx, fz) = resolveFallbackForwardXZ(rayDirection, headForwardXZ)
        (safeHeadX + fx * safeFallback) to (safeHeadZ + fz * safeFallback)
    }

    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = rawX,
        z = rawZ,
        ceiling = ceiling,
        wallMarginMeters = wallMarginMeters
    )
    return Vec3(clampedX, floorY, clampedZ)
}

/**
 * Computes the right-handed `+Y` yaw (in degrees) so an entity at [fromPos] whose authored front
 * points along local `+Z` (shifted by [forwardAxisYawOffsetDegrees]) faces horizontally toward
 * [userPos].
 */
fun computeYawFacingUserDegrees(
    fromPos: Vec3,
    userPos: Vec3,
    forwardAxisYawOffsetDegrees: Float = 0f
): Float {
    val dx = userPos.x - fromPos.x
    val dz = userPos.z - fromPos.z
    if (!dx.isFinite() || !dz.isFinite() || hypot(dx, dz) < 1e-4f) {
        return wrapYaw180(forwardAxisYawOffsetDegrees)
    }
    val baseYaw = Math.toDegrees(atan2(dx.toDouble(), dz.toDouble())).toFloat()
    return wrapYaw180(baseYaw + forwardAxisYawOffsetDegrees)
}

/**
 * Computes an upright, gently pitch-clamped billboard quaternion whose local `+Z` front normal
 * faces [userPos] from [fromPos] (ideal for floating Cloud Crystal `AttachmentPanel` cards).
 */
fun computeBillboardFacingUser(
    fromPos: Vec3,
    userPos: Vec3,
    maxPitchDegrees: Float = 18f
): Quat4 {
    val dx = userPos.x - fromPos.x
    val dy = userPos.y - fromPos.y
    val dz = userPos.z - fromPos.z
    val horiz = hypot(dx, dz)
    if (!horiz.isFinite() || horiz < 1e-4f) return Quat4.IDENTITY
    val yawDeg = Math.toDegrees(atan2(dx.toDouble(), dz.toDouble())).toFloat()
    val rawPitchDeg = -Math.toDegrees(atan2(dy.toDouble(), horiz.toDouble())).toFloat()
    val pitchDeg = rawPitchDeg.coerceIn(-maxPitchDegrees, maxPitchDegrees)
    val qYaw = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), yawDeg)
    val qPitch = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), pitchDeg)
    return Quat4.multiply(qYaw, qPitch)
}

/**
 * Computes Santa's ceiling-safe uniform scale, tastefully centered in `0.72..0.85` and dynamically
 * clamped to `(ceilingY - floorY - 0.85f) / 1.75f` so his hat always clears the ceiling cleanly.
 */
fun computeSantaCeilingSafeScale(
    ceilingY: Float,
    floorY: Float,
    preferredScale: Float = 0.80f,
    maxScale: Float = 0.85f,
    nominalHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS
): Float {
    val roomHeight = (ceilingY - floorY).coerceAtLeast(1.40f)
    val ceilingLimited = ((roomHeight - SANTA_CEILING_CLEARANCE_RESERVE_METERS) /
        nominalHeightMeters.coerceAtLeast(0.5f)).coerceAtLeast(0.35f)
    return preferredScale.coerceIn(0.72f, maxScale).coerceAtMost(ceilingLimited)
}

/**
 * Computes a ceiling-safe uniform scale for the hero botanical Christmas tree (`~2.25 m` tall) so
 * its star topper never clips into an unusually low ceiling while staying `1.0x` in normal rooms.
 */
fun computeHeroTreeScale(
    ceilingY: Float,
    floorY: Float,
    nominalTreeHeightMeters: Float,
    topClearanceMeters: Float = 0.14f
): Float {
    val roomHeight = (ceilingY - floorY).coerceAtLeast(1.50f)
    val safeNominal = nominalTreeHeightMeters.coerceAtLeast(0.50f)
    return ((roomHeight - topClearanceMeters) / safeNominal).coerceIn(0.62f, 1.0f)
}

/**
 * Computes Santa Claus's Stage-space hovering pose: gliding smoothly down from above the open tree
 * area along a gentle curved arc over [arrivalProgress] (`0..1`), then hovering ~[sideOffsetMeters]
 * to the user-right of [treePos] (falling back to user-left if clamped too close to a wall) with
 * gentle bobbing and continuous yaw facing [headPos].
 *
 * Pass a captured [sideReferenceHeadPos] (e.g. from when the tree was placed) so Santa stays
 * anchored beside the tree when the user walks around while still turning to face [headPos].
 */
fun computeSantaHoverPose(
    treePos: Vec3,
    headPos: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    arrivalProgress: Float,
    elapsedSeconds: Float,
    sideReferenceHeadPos: Vec3 = headPos,
    sideOffsetMeters: Float = 0.95f,
    baseHoverHeightAboveFloor: Float = 0.78f,
    bobAmplitudeMeters: Float = 0.08f,
    nominalSantaHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS,
    preferredScale: Float = 0.80f,
    wallMarginMeters: Float = 0.50f,
    forwardAxisYawOffsetDegrees: Float = 0f,
    startPos: Vec3? = null,
    startScale: Float? = null
): SantaHoverPose {
    val baseScale = computeSantaCeilingSafeScale(
        ceilingY = ceiling.heightMeters,
        floorY = floorY,
        preferredScale = preferredScale,
        nominalHeightMeters = nominalSantaHeightMeters
    )

    val toTreeX = treePos.x - sideReferenceHeadPos.x
    val toTreeZ = treePos.z - sideReferenceHeadPos.z
    val (fx, fz) = if (hypot(toTreeX, toTreeZ) > 0.10f) {
        normalizeHorizontal(toTreeX, toTreeZ)
    } else {
        0f to -1f
    }
    // Right-handed Y-up: userRight = cross(forward, up) = (-fz, fx)
    val rx = -fz
    val rz = fx

    val rightCand = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = treePos.x + rx * sideOffsetMeters,
        z = treePos.z + rz * sideOffsetMeters,
        ceiling = ceiling,
        wallMarginMeters = wallMarginMeters
    )
    val rightClearance = hypot(rightCand.first - treePos.x, rightCand.second - treePos.z)
    val (endX, endZ) = if (rightClearance >= sideOffsetMeters * 0.65f) {
        rightCand
    } else {
        val leftCand = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = treePos.x - rx * sideOffsetMeters,
            z = treePos.z - rz * sideOffsetMeters,
            ceiling = ceiling,
            wallMarginMeters = wallMarginMeters
        )
        val leftClearance = hypot(leftCand.first - treePos.x, leftCand.second - treePos.z)
        if (leftClearance > rightClearance) leftCand else rightCand
    }

    val scaledHeight = baseScale * nominalSantaHeightMeters
    val maxSafeHoverY = ceiling.heightMeters - scaledHeight - bobAmplitudeMeters - 0.08f
    val minHoverY = floorY + 0.15f
    val desiredHoverY = floorY + baseHoverHeightAboveFloor.coerceIn(0.65f, 0.95f)
    val endY = desiredHoverY.coerceAtMost(maxSafeHoverY).coerceAtLeast(minHoverY)

    val t = arrivalProgress.coerceIn(0f, 1f)
    val inv = 1f - t
    val eased = 1f - inv * inv * inv
    val rawX: Float
    val rawZ: Float
    val baseY: Float
    val resolvedScale: Float
    if (startPos != null) {
        val smoothT = if (t < 0.5f) 4f * t * t * t else 1f - (-2f * t + 2f) * (-2f * t + 2f) * (-2f * t + 2f) / 2f
        val arcLift = sin(t * PI.toFloat()) * 0.14f
        rawX = startPos.x + (endX - startPos.x) * smoothT
        rawZ = startPos.z + (endZ - startPos.z) * smoothT
        val maxArcY = ceiling.heightMeters - baseScale * nominalSantaHeightMeters * 0.65f - 0.10f
        baseY = (startPos.y + (endY - startPos.y) * smoothT + arcLift).coerceAtMost(maxOf(endY, maxArcY))
        val fromScale = (startScale ?: MINI_SANTA_SCALE).coerceIn(0.15f, baseScale)
        resolvedScale = fromScale + (baseScale - fromScale) * smoothT
    } else {
        val orbitEnv = sin(t * PI.toFloat()) * (1f - 0.45f * t)
        val orbitAngle = t * 1.15f * PI.toFloat()
        val arcRadius = 0.42f * orbitEnv
        val defaultStartX = treePos.x
        val defaultStartZ = treePos.z
        val defaultStartY = maxOf(ceiling.heightMeters - 0.15f, endY + 0.90f)
        rawX = defaultStartX + (endX - defaultStartX) * eased + cos(orbitAngle) * arcRadius
        rawZ = defaultStartZ + (endZ - defaultStartZ) * eased + sin(orbitAngle) * arcRadius
        baseY = defaultStartY + (endY - defaultStartY) * eased
        val arrivalScaleFactor = if (t < 0.22f) {
            0.28f + 0.72f * (t / 0.22f)
        } else {
            1f
        }
        resolvedScale = baseScale * arrivalScaleFactor
    }
    val (x, z) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = rawX,
        z = rawZ,
        ceiling = ceiling,
        wallMarginMeters = minOf(wallMarginMeters, 0.35f)
    )
    val bob = sin(elapsedSeconds * 1.85f) * bobAmplitudeMeters * eased
    val y = baseY + bob

    val pos = Vec3(x, y, z)
    val yaw = computeYawFacingUserDegrees(pos, headPos, forwardAxisYawOffsetDegrees)
    return SantaHoverPose(position = pos, yawDegrees = yaw, scale = resolvedScale)
}

/**
 * Computes the comfortable reachable Stage-space hover anchor for the mysterious gift box
 * (`~1.05 m` ahead of HMD horizontal gaze at `headY - 0.16 m`, clamped inside the room bounds).
 */
fun computeGiftAnchorPosition(
    headPos: Vec3,
    headForwardXZ: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    distanceAheadMeters: Float = 1.05f,
    heightBelowHeadMeters: Float = 0.16f,
    wallMarginMeters: Float = 0.35f
): Vec3 {
    val (fx, fz) = if (hypot(headForwardXZ.x, headForwardXZ.z) > 0.10f) {
        normalizeHorizontal(headForwardXZ.x, headForwardXZ.z)
    } else {
        0f to -1f
    }
    val rawX = headPos.x + fx * distanceAheadMeters
    val rawZ = headPos.z + fz * distanceAheadMeters
    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
        x = rawX,
        z = rawZ,
        ceiling = ceiling,
        wallMarginMeters = wallMarginMeters
    )
    val minY = floorY + 0.55f
    val maxY = maxOf(minY, ceiling.heightMeters - 0.65f)
    val y = (headPos.y - heightBelowHeadMeters).coerceIn(minY, maxY)
    return Vec3(clampedX, y, clampedZ)
}

/**
 * Evaluates the mysterious gift box's smooth drift from [santaOriginPos] to [anchorPos], including
 * a gentle graceful float arc, steady hover bob, and slow ambient spin while sealed.
 */
fun computeGiftHoverPose(
    santaOriginPos: Vec3,
    anchorPos: Vec3,
    driftProgress: Float,
    elapsedSeconds: Float,
    bobAmplitudeMeters: Float = 0.024f,
    spinDegreesPerSecond: Float = 16f,
    isOpened: Boolean = false
): GiftHoverPose {
    val t = driftProgress.coerceIn(0f, 1f)
    val eased = if (t < 0.5f) {
        4f * t * t * t
    } else {
        val u = -2f * t + 2f
        1f - (u * u * u) / 2f
    }
    val arcLift = sin(t * PI.toFloat()) * 0.14f
    val bob = sin(elapsedSeconds * 2.05f) * bobAmplitudeMeters * eased
    val pos = Vec3(
        x = santaOriginPos.x + (anchorPos.x - santaOriginPos.x) * eased,
        y = santaOriginPos.y + (anchorPos.y - santaOriginPos.y) * eased + arcLift + bob,
        z = santaOriginPos.z + (anchorPos.z - santaOriginPos.z) * eased
    )
    val yaw = if (isOpened) 0f else (elapsedSeconds * spinDegreesPerSecond) % 360f
    return GiftHoverPose(position = pos, yawDegrees = yaw)
}

/**
 * Convenience overload computing the gift hover pose directly from the user's current head pose
 * and room bounds.
 */
fun computeGiftHoverPose(
    santaPos: Vec3,
    headPos: Vec3,
    headForwardXZ: Vec3,
    ceiling: CeilingPlacement,
    floorY: Float,
    driftProgress: Float,
    elapsedSeconds: Float,
    distanceAheadMeters: Float = 1.05f,
    heightBelowHeadMeters: Float = 0.16f,
    wallMarginMeters: Float = 0.35f,
    spinDegreesPerSecond: Float = 16f,
    isOpened: Boolean = false
): GiftHoverPose {
    val anchor = computeGiftAnchorPosition(
        headPos = headPos,
        headForwardXZ = headForwardXZ,
        ceiling = ceiling,
        floorY = floorY,
        distanceAheadMeters = distanceAheadMeters,
        heightBelowHeadMeters = heightBelowHeadMeters,
        wallMarginMeters = wallMarginMeters
    )
    val origin = Vec3(santaPos.x, santaPos.y + 0.62f, santaPos.z)
    return computeGiftHoverPose(
        santaOriginPos = origin,
        anchorPos = anchor,
        driftProgress = driftProgress,
        elapsedSeconds = elapsedSeconds,
        spinDegreesPerSecond = spinDegreesPerSecond,
        isOpened = isOpened
    )
}

private fun resolveFallbackForwardXZ(rayDirection: Vec3, headForwardXZ: Vec3): Pair<Float, Float> {
    if (hypot(rayDirection.x, rayDirection.z) > 0.25f) {
        return normalizeHorizontal(rayDirection.x, rayDirection.z)
    }
    if (hypot(headForwardXZ.x, headForwardXZ.z) > 0.10f) {
        return normalizeHorizontal(headForwardXZ.x, headForwardXZ.z)
    }
    return 0f to -1f
}

private fun wrapYaw180(deg: Float): Float {
    if (!deg.isFinite()) return 0f
    val wrapped = ((deg % 360f) + 540f) % 360f - 180f
    return if (abs(wrapped) < 1e-4f) 0f else wrapped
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
