package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.SurfaceSource
import com.merrychristmas.spatial.scene.ChristmasSceneController
import com.merrychristmas.spatial.spatial.CEILING_BOUNDARY_HALF_THICKNESS_METERS
import com.merrychristmas.spatial.spatial.CEILING_EDGE_FADE_IN_END
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_DEPTH_METERS
import com.merrychristmas.spatial.spatial.CEILING_OPEN_VISIBILITY_THRESHOLD
import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.ObservedPlane
import com.merrychristmas.spatial.spatial.PlaneKind
import com.merrychristmas.spatial.spatial.Quat4
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.WALL_BLEND_HEIGHT_METERS
import com.merrychristmas.spatial.spatial.computeCeilingEdgeBlendLayout
import com.merrychristmas.spatial.spatial.computeCeilingEdgeBlendOpacity
import com.merrychristmas.spatial.spatial.computeCeilingPortalLayout
import com.merrychristmas.spatial.spatial.computeGiftAnchorPosition
import com.merrychristmas.spatial.spatial.computeGiftHoverPose
import com.merrychristmas.spatial.spatial.computeHeroTreeScale
import com.merrychristmas.spatial.spatial.computeSantaCeilingSafeScale
import com.merrychristmas.spatial.spatial.computeSantaHoverPose
import com.merrychristmas.spatial.spatial.computeTreeReticleTarget
import com.merrychristmas.spatial.spatial.computeYawFacingUserDegrees
import com.merrychristmas.spatial.spatial.intersectRayWithHorizontalPlane
import com.merrychristmas.spatial.spatial.normalizeRoomYawDegrees
import com.merrychristmas.spatial.spatial.orientCeilingLeftToRight
import com.merrychristmas.spatial.spatial.projectHorizontalDragAlongAxis
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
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
    fun selectBestCeilingPlanePrefersRoomContainingUserHeadInMultiRoomCapture() {
        val livingRoom = ObservedPlane(
            id = "living_room_ceiling",
            yMeters = 2.80f,
            widthMeters = 6.0f,
            depthMeters = 5.0f,
            kind = PlaneKind.CEILING,
            centerX = 5.0f,
            centerZ = 0.0f
        )
        val studyRoom = ObservedPlane(
            id = "study_ceiling",
            yMeters = 2.65f,
            widthMeters = 3.2f,
            depthMeters = 2.8f,
            kind = PlaneKind.CEILING,
            centerX = -0.4f,
            centerZ = -0.3f
        )

        // User stands in the smaller study room near (-0.1, 1.55, -0.2)
        val chosen = DefaultRoomSurfaceProvider.selectBestCeilingPlane(
            planes = listOf(livingRoom, studyRoom),
            headY = 1.55f,
            headX = -0.1f,
            headZ = -0.2f
        )
        assertEquals("study_ceiling", chosen?.id)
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
    fun rotatedOpenXrLocalXYCeilingAnchorExtractsExactCenterYawAndDimensions() {
        // OpenXR/PICO plane-local XY ceiling: local +X = width (4.2m), local +Y = depth (3.0m),
        // local +Z = normal rotated +90 deg X (pointing -Y downward), then rotated +28 deg around +Y.
        val yawDeg = 28f
        val qPitchDown = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), 90f)
        val qYaw = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), yawDeg)
        val anchorRot = Quat4.multiply(qYaw, qPitchDown)
        val anchorPos = Vec3(1.35f, 2.78f, -0.95f)

        // Include off-origin polygon shift (+0.20m along local X, -0.15m along local Y) to verify
        // vertex-derived center corrects non-centered anchor origins.
        val localVerts = listOf(
            Vec3(-2.10f + 0.20f, -1.50f - 0.15f, 0f),
            Vec3(2.10f + 0.20f, -1.50f - 0.15f, 0f),
            Vec3(2.10f + 0.20f, 1.50f - 0.15f, 0f),
            Vec3(-2.10f + 0.20f, 1.50f - 0.15f, 0f)
        )

        val plane = ObservedPlane.fromAnchorData(
            id = "rc_ceiling_xy",
            position = anchorPos,
            rotation = anchorRot,
            boundingBoxX = 4.20f,
            boundingBoxY = 3.00f,
            localVertices = localVerts,
            kind = PlaneKind.CEILING
        )

        val expectedWorldCenter = anchorPos + anchorRot.rotate(Vec3(0.20f, -0.15f, 0f))
        assertEquals(expectedWorldCenter.x, plane.centerX, 0.005f)
        assertEquals(2.78f, plane.yMeters, 0.005f)
        assertEquals(expectedWorldCenter.z, plane.centerZ, 0.005f)
        assertEquals(yawDeg, plane.yawDegrees, 0.1f)
        assertEquals(4.20f, plane.widthMeters, 0.005f)
        assertEquals(3.00f, plane.depthMeters, 0.005f)
    }

    @Test
    fun planeLocalXZAnchorConventionAnd90DegreeBasisSwapNormalizeCorrectly() {
        // Plane-local XZ ceiling (normal along local -Y via 180 deg X flip), rotated +115 deg Y.
        // Normalizing +115 deg modulo 90 deg -> +25 deg with width & depth swapped.
        val qFlip = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), 180f)
        val qYaw = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), 115f)
        val anchorRot = Quat4.multiply(qYaw, qFlip)
        val anchorPos = Vec3(-0.60f, 2.92f, -1.10f)

        val localVerts = listOf(
            Vec3(-2.40f, 0f, -1.60f),
            Vec3(2.40f, 0f, -1.60f),
            Vec3(2.40f, 0f, 1.60f),
            Vec3(-2.40f, 0f, 1.60f)
        )

        val plane = ObservedPlane.fromAnchorData(
            id = "rc_ceiling_xz",
            position = anchorPos,
            rotation = anchorRot,
            boundingBoxX = 4.80f,
            boundingBoxY = 3.20f,
            localVertices = localVerts,
            kind = PlaneKind.CEILING
        )

        assertEquals(-0.60f, plane.centerX, 0.005f)
        assertEquals(2.92f, plane.yMeters, 0.005f)
        assertEquals(-1.10f, plane.centerZ, 0.005f)
        assertEquals(25f, plane.yawDegrees, 0.1f)
        // Because 115 deg folded by -90 deg to 25 deg, original 3.20m axis becomes width and 4.80m becomes depth
        assertEquals(3.20f, plane.widthMeters, 0.01f)
        assertEquals(4.80f, plane.depthMeters, 0.01f)
    }

    @Test
    fun boundingBoxOnlyAnchorWithoutVerticesUsesSwappedExtentsWhenFolded90Degrees() {
        val qPitchDown = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), 90f)
        val qYaw = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), -80f) // folds +90 -> +10 deg, swapped
        val anchorRot = Quat4.multiply(qYaw, qPitchDown)

        val plane = ObservedPlane.fromAnchorData(
            id = "bbox_only",
            position = Vec3(0.4f, 2.70f, -0.5f),
            rotation = anchorRot,
            boundingBoxX = 5.0f,
            boundingBoxY = 3.4f,
            localVertices = emptyList(),
            kind = PlaneKind.CEILING
        )

        assertEquals(10f, plane.yawDegrees, 0.1f)
        assertEquals(3.4f, plane.widthMeters, 0.01f)
        assertEquals(5.0f, plane.depthMeters, 0.01f)
    }

    @Test
    fun wallDerivedBoundsFallbackSynthesizesExactRotatedRoomWhenCeilingMissing() {
        // Build 4 walls of a 4.4m x 3.6m room centered at (0.8, 0..2.75, -1.2), rotated -22 deg Y
        val roomYaw = -22f
        val rad = (roomYaw * PI / 180.0).toFloat()
        val u = Vec3(cos(rad), 0f, -sin(rad))
        val w = Vec3(sin(rad), 0f, cos(rad))
        val center = Vec3(0.8f, 0f, -1.2f)
        val halfW = 2.2f
        val halfD = 1.8f
        val floorY = 0.02f
        val ceilY = 2.76f

        fun corner(su: Float, sw: Float, y: Float): Vec3 =
            Vec3(
                center.x + u.x * (su * halfW) + w.x * (sw * halfD),
                y,
                center.z + u.z * (su * halfW) + w.z * (sw * halfD)
            )

        fun wallPlane(id: String, a: Vec3, b: Vec3): ObservedPlane {
            val verts = listOf(
                Vec3(a.x, floorY, a.z),
                Vec3(b.x, floorY, b.z),
                Vec3(b.x, ceilY, b.z),
                Vec3(a.x, ceilY, a.z)
            )
            val dx = b.x - a.x
            val dz = b.z - a.z
            val yaw = Math.toDegrees(kotlin.math.atan2(-dz.toDouble(), dx.toDouble())).toFloat()
            val (normYaw, _) = normalizeRoomYawDegrees(yaw)
            return ObservedPlane(
                id = id,
                yMeters = 0.5f * (floorY + ceilY),
                widthMeters = hypot(dx, dz),
                depthMeters = ceilY - floorY,
                kind = PlaneKind.WALL,
                centerX = 0.5f * (a.x + b.x),
                centerZ = 0.5f * (a.z + b.z),
                yawDegrees = normYaw,
                minY = floorY,
                maxY = ceilY,
                worldVertices = verts
            )
        }

        val c0 = corner(-1f, -1f, 0f)
        val c1 = corner(1f, -1f, 0f)
        val c2 = corner(1f, 1f, 0f)
        val c3 = corner(-1f, 1f, 0f)
        val walls = listOf(
            wallPlane("wall_north", c0, c1),
            wallPlane("wall_east", c1, c2),
            wallPlane("wall_south", c2, c3),
            wallPlane("wall_west", c3, c0)
        )

        val snapshot = DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = walls,
            headY = 1.55f,
            headX = 0.5f,
            headZ = -1.0f
        )

        val ceiling = snapshot.ceiling
        assertNotNull(ceiling)
        assertEquals(SurfaceSource.ROOM_CAPTURE_WALLS, ceiling!!.source)
        assertEquals(0.8f, ceiling.centerXMeters, 0.02f)
        assertEquals(ceilY, ceiling.heightMeters, 0.02f)
        assertEquals(-1.2f, ceiling.centerZMeters, 0.02f)
        assertEquals(roomYaw, ceiling.yawDegrees, 0.2f)
        assertEquals(4.4f, ceiling.widthMeters, 0.02f)
        assertEquals(3.6f, ceiling.depthMeters, 0.02f)

        // Floor height is also inferred from wall bottom edges
        assertNotNull(snapshot.floor)
        assertEquals(floorY, snapshot.floor!!.yMeters, 0.02f)
        assertEquals(SurfaceSource.ROOM_CAPTURE_WALLS, snapshot.floor!!.source)
    }

    @Test
    fun meshCeilingPointsFallbackResolvesWhenNoPlaneOrWallExists() {
        val pts = listOf(
            Vec3(-1.2f, 2.84f, -2.0f),
            Vec3(1.8f, 2.86f, -2.0f),
            Vec3(1.8f, 2.85f, 1.0f),
            Vec3(-1.2f, 2.85f, 1.0f),
            Vec3(0.3f, 2.85f, -0.5f),
            Vec3(0.1f, 2.85f, -0.7f)
        )

        val snapshot = DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = emptyList(),
            headY = 1.55f,
            ceilingMeshPoints = pts
        )

        val ceiling = snapshot.ceiling
        assertNotNull(ceiling)
        assertEquals(SurfaceSource.ROOM_CAPTURE_MESH, ceiling!!.source)
        assertEquals(0.3f, ceiling.centerXMeters, 0.01f)
        assertEquals(2.85f, ceiling.heightMeters, 0.01f)
        assertEquals(-0.5f, ceiling.centerZMeters, 0.01f)
        assertEquals(3.0f, ceiling.widthMeters, 0.01f)
        assertEquals(3.0f, ceiling.depthMeters, 0.01f)
    }

    @Test
    fun ceilingPortalLayoutHidesClosedBoundariesAndFramesAllFourEdgesWhenOpen() {
        val ceiling = CeilingPlacement(
            centerXMeters = 1.40f,
            heightMeters = 2.79f,
            centerZMeters = -0.80f,
            yawDegrees = 30f,
            widthMeters = 4.20f,
            depthMeters = 3.40f,
            source = SurfaceSource.ROOM_CAPTURE_CEILING
        )
        val cos30 = cos(30.0 * PI / 180.0).toFloat()
        val sin30 = sin(30.0 * PI / 180.0).toFloat()
        val right = Vec3(cos30, 0f, -sin30)
        val depth = Vec3(sin30, 0f, cos30)
        val center = Vec3(1.40f, 2.79f, -0.80f)
        val halfW = 2.10f
        val halfD = 1.70f
        val inset = CEILING_BOUNDARY_HALF_THICKNESS_METERS
        val dropY = 2.79f - 0.008f

        fun expectedWorld(lx: Float, lz: Float): Vec3 = Vec3(
            x = center.x + right.x * lx + depth.x * lz,
            y = dropY,
            z = center.z + right.z * lx + depth.z * lz
        )

        // At 0% open (and at threshold 0.005f): all 4 boundaries hidden and ZERO seam line
        val closed = computeCeilingPortalLayout(ceiling, openProgress = 0f)
        assertFalse(closed.showBoundaries)
        assertFalse(closed.showSeamLine)
        assertEquals(-halfW, closed.leftEdgeLocalX, 0.001f)
        assertEquals(-halfW, closed.leadingEdgeLocalX, 0.001f)
        assertEquals(-halfW, closed.openCenterLocalX, 0.001f)

        val atThreshold = computeCeilingPortalLayout(ceiling, openProgress = CEILING_OPEN_VISIBILITY_THRESHOLD)
        assertFalse(atThreshold.showBoundaries)
        assertFalse(atThreshold.showSeamLine)

        // At 50% open: opens [-halfW, 0] with center at -halfW / 2; all 4 boundaries visible & exact
        val half = computeCeilingPortalLayout(ceiling, openProgress = 0.5f)
        assertTrue(half.showBoundaries)
        assertFalse(half.showSeamLine)
        assertEquals(halfW, half.openWidthMeters, 0.001f)
        assertEquals(-halfW, half.leftEdgeLocalX, 0.001f)
        assertEquals(0f, half.leadingEdgeLocalX, 0.001f)
        assertEquals(-halfW * 0.5f, half.openCenterLocalX, 0.001f)
        assertEquals(center.x - right.x * (halfW * 0.5f), half.openPortalCenterWorldPos.x, 0.002f)
        assertEquals(center.z - right.z * (halfW * 0.5f), half.openPortalCenterWorldPos.z, 0.002f)

        // Left boundary: x = -halfW + 0.03, yaw = 90°, scaleX = depthMeters
        assertEquals(-halfW + inset, half.leftBoundary.localPosition.x, 0.0005f)
        assertEquals(-0.008f, half.leftBoundary.localPosition.y, 0.0005f)
        assertEquals(0f, half.leftBoundary.localPosition.z, 0.0005f)
        assertEquals(90f, half.leftBoundary.localYawDegrees, 0.001f)
        assertEquals(3.40f, half.leftBoundary.scaleX, 0.001f)
        val halfLeftWorld = expectedWorld(-halfW + inset, 0f)
        assertEquals(halfLeftWorld.x, half.leftTrimWorldPos.x, 0.002f)
        assertEquals(halfLeftWorld.y, half.leftTrimWorldPos.y, 0.001f)
        assertEquals(halfLeftWorld.z, half.leftTrimWorldPos.z, 0.002f)

        // Right / Leading boundary: x = leadingEdgeLocalX - 0.03 = -0.03, yaw = 90°, scaleX = depthMeters
        assertEquals(0f - inset, half.rightBoundary.localPosition.x, 0.0005f)
        assertEquals(0f, half.rightBoundary.localPosition.z, 0.0005f)
        assertEquals(90f, half.rightBoundary.localYawDegrees, 0.001f)
        assertEquals(3.40f, half.rightBoundary.scaleX, 0.001f)
        val halfRightWorld = expectedWorld(-inset, 0f)
        assertEquals(halfRightWorld.x, half.rightTrimWorldPos.x, 0.002f)
        assertEquals(halfRightWorld.z, half.rightTrimWorldPos.z, 0.002f)

        // Front boundary: z = -halfD + 0.03, x = openCenterLocalX, yaw = 0°, scaleX = openWidth
        assertEquals(-halfW * 0.5f, half.frontBoundary.localPosition.x, 0.0005f)
        assertEquals(-halfD + inset, half.frontBoundary.localPosition.z, 0.0005f)
        assertEquals(0f, half.frontBoundary.localYawDegrees, 0.001f)
        assertEquals(halfW, half.frontBoundary.scaleX, 0.001f)
        val halfFrontWorld = expectedWorld(-halfW * 0.5f, -halfD + inset)
        assertEquals(halfFrontWorld.x, half.frontTrimWorldPos.x, 0.002f)
        assertEquals(halfFrontWorld.z, half.frontTrimWorldPos.z, 0.002f)

        // Back boundary: z = +halfD - 0.03, x = openCenterLocalX, yaw = 0°, scaleX = openWidth
        assertEquals(-halfW * 0.5f, half.backBoundary.localPosition.x, 0.0005f)
        assertEquals(halfD - inset, half.backBoundary.localPosition.z, 0.0005f)
        assertEquals(0f, half.backBoundary.localYawDegrees, 0.001f)
        assertEquals(halfW, half.backBoundary.scaleX, 0.001f)
        val halfBackWorld = expectedWorld(-halfW * 0.5f, halfD - inset)
        assertEquals(halfBackWorld.x, half.backTrimWorldPos.x, 0.002f)
        assertEquals(halfBackWorld.z, half.backTrimWorldPos.z, 0.002f)

        val expectedHalfCorners = listOf(
            center - right * halfW - depth * halfD,
            center - depth * halfD,
            center + depth * halfD,
            center - right * halfW + depth * halfD
        )
        expectedHalfCorners.forEachIndexed { idx, expected ->
            val actual = half.openCornersWorld[idx]
            assertEquals("halfCorner[$idx].x", expected.x, actual.x, 0.002f)
            assertEquals("halfCorner[$idx].z", expected.z, actual.z, 0.002f)
        }

        // At 100% open: opens [-halfW, +halfW] centered at 0; ALL 4 boundaries remain visible
        val full = computeCeilingPortalLayout(ceiling, openProgress = 1.0f)
        assertTrue(full.showBoundaries)
        assertFalse(full.showSeamLine)
        assertEquals(4.20f, full.openWidthMeters, 0.001f)
        assertEquals(0f, full.openCenterLocalX, 0.001f)
        assertEquals(halfW, full.leadingEdgeLocalX, 0.001f)

        assertEquals(-halfW + inset, full.leftBoundary.localPosition.x, 0.0005f)
        assertEquals(3.40f, full.leftBoundary.scaleX, 0.001f)
        assertEquals(halfW - inset, full.rightBoundary.localPosition.x, 0.0005f)
        assertEquals(3.40f, full.rightBoundary.scaleX, 0.001f)
        assertEquals(0f, full.frontBoundary.localPosition.x, 0.0005f)
        assertEquals(-halfD + inset, full.frontBoundary.localPosition.z, 0.0005f)
        assertEquals(4.20f, full.frontBoundary.scaleX, 0.001f)
        assertEquals(0f, full.backBoundary.localPosition.x, 0.0005f)
        assertEquals(halfD - inset, full.backBoundary.localPosition.z, 0.0005f)
        assertEquals(4.20f, full.backBoundary.scaleX, 0.001f)

        val fullRightWorld = expectedWorld(halfW - inset, 0f)
        assertEquals(fullRightWorld.x, full.rightTrimWorldPos.x, 0.002f)
        assertEquals(fullRightWorld.z, full.rightTrimWorldPos.z, 0.002f)

        assertEquals(4, full.openCornersWorld.size)
        val expectedCorners = listOf(
            center - right * halfW - depth * halfD,
            center + right * halfW - depth * halfD,
            center + right * halfW + depth * halfD,
            center - right * halfW + depth * halfD
        )
        expectedCorners.forEachIndexed { idx, expected ->
            val actual = full.openCornersWorld[idx]
            assertEquals("corner[$idx].x", expected.x, actual.x, 0.002f)
            assertEquals("corner[$idx].y", expected.y, actual.y, 0.002f)
            assertEquals("corner[$idx].z", expected.z, actual.z, 0.002f)
        }
    }

    @Test
    fun orientCeilingLeftToRightAlignsOpeningAxisWithUserRightAcrossAllHeadings() {
        val base = CeilingPlacement(
            centerXMeters = 0f,
            heightMeters = 2.80f,
            centerZMeters = 0f,
            yawDegrees = 0f,
            widthMeters = 4.60f,
            depthMeters = 3.40f,
            source = SurfaceSource.ROOM_CAPTURE_CEILING
        )

        // User facing -Z -> userRight is +X -> yaw stays 0°
        val facingNorth = orientCeilingLeftToRight(base, userForwardX = 0f, userForwardZ = -1f)
        assertEquals(0f, facingNorth.yawDegrees, 0.01f)
        assertEquals(4.60f, facingNorth.widthMeters, 0.01f)

        // User facing +Z (turned 180°) -> userRight is -X -> yaw flips by 180° so -halfW is on user's LEFT
        val facingSouth = orientCeilingLeftToRight(base, userForwardX = 0f, userForwardZ = 1f)
        assertEquals(180f, abs(facingSouth.yawDegrees), 0.01f)
        assertEquals(4.60f, facingSouth.widthMeters, 0.01f)
        assertEquals(-1f, computeCeilingPortalLayout(facingSouth, 0.5f).rightAxisXZ.x, 0.001f)

        // User facing +X -> userRight is +Z -> yaw rotates to -90° with width/depth swapped cleanly
        val facingEast = orientCeilingLeftToRight(base, userForwardX = 1f, userForwardZ = 0f)
        assertEquals(-90f, facingEast.yawDegrees, 0.01f)
        assertEquals(3.40f, facingEast.widthMeters, 0.01f)
        assertEquals(4.60f, facingEast.depthMeters, 0.01f)
        assertEquals(1f, computeCeilingPortalLayout(facingEast, 0.5f).rightAxisXZ.z, 0.001f)

        // Horizontal drag projection along +U: left -> right opens (+), right -> left closes (-)
        val openDrag = projectHorizontalDragAlongAxis(dragX = 120f, dragZ = 0f, axisX = 1f, axisZ = 0f)
        val closeDrag = projectHorizontalDragAlongAxis(dragX = -120f, dragZ = 0f, axisX = 1f, axisZ = 0f)
        assertTrue(openDrag > 0f)
        assertTrue(closeDrag < 0f)

        // When room is flipped 180° (+U = -X), dragging along -X opens and +X closes
        val flippedOpen = projectHorizontalDragAlongAxis(dragX = -120f, dragZ = 0f, axisX = -1f, axisZ = 0f)
        val flippedClose = projectHorizontalDragAlongAxis(dragX = 120f, dragZ = 0f, axisX = -1f, axisZ = 0f)
        assertTrue(flippedOpen > 0f)
        assertTrue(flippedClose < 0f)
    }

    @Test
    fun engineManualCeilingOverridePreservesRoomCenterAndYawWhileAdjustingHeight() {
        val engine = RitualEngine()
        engine.updateDetectedPlanes(
            ceilingY = 2.95f,
            ceilingSpanX = 6.2f,
            ceilingSpanZ = 5.4f,
            floorY = 0.05f,
            planeCount = 5,
            ceilingCenterX = 1.15f,
            ceilingCenterZ = -0.65f,
            ceilingYawDegrees = -18f
        )
        assertEquals(2.95f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(1.15f, engine.ceilingPlacement.centerXMeters, 0.001f)
        assertEquals(-0.65f, engine.ceilingPlacement.centerZMeters, 0.001f)
        assertEquals(-18f, engine.ceilingPlacement.yawDegrees, 0.001f)
        assertEquals(6.2f, engine.ceilingPlacement.widthMeters, 0.001f)
        assertEquals(5.4f, engine.ceilingPlacement.depthMeters, 0.001f)
        assertEquals(SurfaceSource.ROOM_CAPTURE_CEILING, engine.ceilingPlacement.source)
        assertEquals(0.05f, engine.floorPlacement.yMeters, 0.001f)
        assertTrue(engine.floorPlacement.source.isRealWorldLocked)

        // Manual height fine-tune changes height and marks MANUAL_FALLBACK,
        // while preserving real room center/yaw/span
        engine.setManualCeilingHeightOverride(2.50f)
        assertEquals(2.50f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(1.15f, engine.ceilingPlacement.centerXMeters, 0.001f)
        assertEquals(-0.65f, engine.ceilingPlacement.centerZMeters, 0.001f)
        assertEquals(-18f, engine.ceilingPlacement.yawDegrees, 0.001f)
        assertEquals(SurfaceSource.MANUAL_FALLBACK, engine.ceilingPlacement.source)

        // Tree distance slider updates negative Z cleanly inside bounds
        engine.setManualTreeDistance(2.40f)
        assertEquals(-2.40f, engine.floorPlacement.zMeters, 0.001f)

        engine.setManualTreeDistance(0.20f)
        assertEquals(-FloorPlacement.MIN_TREE_DISTANCE_METERS, engine.floorPlacement.zMeters, 0.001f)

        // Clearing override returns cleanly to Room Capture ceiling lock
        engine.setManualCeilingHeightOverride(null)
        assertEquals(2.95f, engine.ceilingPlacement.heightMeters, 0.001f)
        assertEquals(SurfaceSource.ROOM_CAPTURE_CEILING, engine.ceilingPlacement.source)
        assertEquals(5, engine.detectedPlaneCount)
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

    @Test
    fun realHardwareRoomCaptureCeilingAnchorAndAdjacentRoomSelectsAndAlignsCornersExactly() {
        // Real PICO Space Pro (PICO OS 6) Room Capture anchors observed in multi-room capture
        val currentRoomCeiling = ObservedPlane.fromAnchorData(
            id = "ab05e13e",
            position = Vec3(-1.13f, 2.78f, 1.03f),
            rotation = Quat4(0.007f, 0.710f, -0.704f, 0.009f),
            boundingBoxX = 4.63f,
            boundingBoxY = 3.83f,
            localVertices = listOf(
                Vec3(-2.315f, -1.915f, 0f),
                Vec3(2.315f, -1.915f, 0f),
                Vec3(2.315f, 1.915f, 0f),
                Vec3(-2.315f, 1.915f, 0f)
            ),
            kind = PlaneKind.CEILING
        )
        val adjacentRoomCeiling = ObservedPlane.fromAnchorData(
            id = "1914d182",
            position = Vec3(-5.75f, 2.76f, 0.91f),
            rotation = Quat4(0.007f, 0.710f, -0.704f, 0.008f),
            boundingBoxX = 4.62f,
            boundingBoxY = 3.81f,
            localVertices = listOf(
                Vec3(-2.31f, -1.905f, 0f),
                Vec3(2.31f, -1.905f, 0f),
                Vec3(2.31f, 1.905f, 0f),
                Vec3(-2.31f, 1.905f, 0f)
            ),
            kind = PlaneKind.CEILING
        )

        val snapshot = DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = listOf(adjacentRoomCeiling, currentRoomCeiling),
            headY = 1.55f,
            headX = 0f,
            headZ = 0f
        )

        val ceiling = snapshot.ceiling
        assertNotNull(ceiling)
        assertEquals(SurfaceSource.ROOM_CAPTURE_CEILING, ceiling!!.source)
        assertEquals(-1.13f, ceiling.centerXMeters, 0.02f)
        assertEquals(2.78f, ceiling.heightMeters, 0.02f)
        assertEquals(1.03f, ceiling.centerZMeters, 0.02f)
        assertEquals(4.63f, ceiling.widthMeters, 0.02f)
        assertEquals(3.83f, ceiling.depthMeters, 0.02f)
        assertEquals(-1.3f, ceiling.yawDegrees, 0.25f)

        val placement = DefaultRoomSurfaceProvider().resolveCeilingPlacement(
            headY = 1.55f,
            detectedCeiling = ceiling
        )
        val layout = computeCeilingPortalLayout(placement, openProgress = 1.0f)

        // Verify all 4 portal corners match the 4 transformed ceiling anchor vertices to < 2cm
        val expectedWorldVerts = currentRoomCeiling.worldVertices
        for (expected in expectedWorldVerts) {
            val minDist = layout.openCornersWorld.minOf { actual ->
                hypot(actual.x - expected.x, actual.z - expected.z)
            }
            assertTrue("Expected corner $expected to match portal corner within 2cm (dist=$minDist)", minDist < 0.02f)
        }
    }

    @Test
    fun multiStoryNonZeroFloorCoordinatesResolveBothUpstairsAndDownstairsWithoutClipping() {
        // Real 2-story house coordinates observed on PICO Space Pro:
        // Downstairs: floor=0.59m, walls 0.56..3.93m, user headY=2.20m at (-3.55, 6.05)
        // Upstairs:   floor=4.07m, ceiling=6.90m, user headY=5.65m at (-1.40, 0.40)
        val downstairsFloor = ObservedPlane(
            id = "36d13e7b",
            yMeters = 0.59f,
            widthMeters = 5.2f,
            depthMeters = 4.6f,
            kind = PlaneKind.FLOOR,
            centerX = -3.50f,
            centerZ = 6.00f
        )
        val upstairsFloor = ObservedPlane(
            id = "2dfb2c6a",
            yMeters = 4.07f,
            widthMeters = 9.2f,
            depthMeters = 7.6f,
            kind = PlaneKind.FLOOR,
            centerX = -3.40f,
            centerZ = 2.90f
        )
        val upstairsCeiling = ObservedPlane(
            id = "ab05e13e",
            yMeters = 6.90f,
            widthMeters = 4.69f,
            depthMeters = 3.83f,
            kind = PlaneKind.CEILING,
            centerX = -1.44f,
            centerZ = 0.40f,
            yawDegrees = -24.9f
        )

        fun boxWalls(cx: Float, cz: Float, w: Float, d: Float, minY: Float, maxY: Float, prefix: String): List<ObservedPlane> {
            val hw = w * 0.5f
            val hd = d * 0.5f
            return listOf(
                ObservedPlane(
                    "${prefix}_n", 0.5f * (minY + maxY), w, maxY - minY, PlaneKind.WALL,
                    centerX = cx, centerZ = cz - hd, minY = minY, maxY = maxY,
                    worldVertices = listOf(Vec3(cx - hw, minY, cz - hd), Vec3(cx + hw, minY, cz - hd), Vec3(cx + hw, maxY, cz - hd), Vec3(cx - hw, maxY, cz - hd))
                ),
                ObservedPlane(
                    "${prefix}_s", 0.5f * (minY + maxY), w, maxY - minY, PlaneKind.WALL,
                    centerX = cx, centerZ = cz + hd, minY = minY, maxY = maxY,
                    worldVertices = listOf(Vec3(cx - hw, minY, cz + hd), Vec3(cx + hw, minY, cz + hd), Vec3(cx + hw, maxY, cz + hd), Vec3(cx - hw, maxY, cz + hd))
                ),
                ObservedPlane(
                    "${prefix}_w", 0.5f * (minY + maxY), d, maxY - minY, PlaneKind.WALL,
                    centerX = cx - hw, centerZ = cz, minY = minY, maxY = maxY,
                    worldVertices = listOf(Vec3(cx - hw, minY, cz - hd), Vec3(cx - hw, minY, cz + hd), Vec3(cx - hw, maxY, cz + hd), Vec3(cx - hw, maxY, cz - hd))
                ),
                ObservedPlane(
                    "${prefix}_e", 0.5f * (minY + maxY), d, maxY - minY, PlaneKind.WALL,
                    centerX = cx + hw, centerZ = cz, minY = minY, maxY = maxY,
                    worldVertices = listOf(Vec3(cx + hw, minY, cz - hd), Vec3(cx + hw, minY, cz + hd), Vec3(cx + hw, maxY, cz + hd), Vec3(cx + hw, maxY, cz - hd))
                )
            )
        }

        val downstairsWalls = boxWalls(cx = -3.50f, cz = 6.00f, w = 4.4f, d = 3.8f, minY = 0.56f, maxY = 3.93f, prefix = "down")
        val allPlanes = listOf(downstairsFloor, upstairsFloor, upstairsCeiling) + downstairsWalls

        // Case A: User is UPSTAIRS at (-1.40, 5.65, 0.40) -> locks to upstairs ceiling 6.90m & floor 4.07m
        val engine = RitualEngine()
        engine.updateHeadPose(newHeadX = -1.40f, newHeadY = 5.65f, newHeadZ = 0.40f, forwardX = 0f, forwardZ = -1f)
        val upstairsSnap = DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = allPlanes,
            headY = 5.65f,
            headX = -1.40f,
            headZ = 0.40f
        )
        engine.updateRoomSurfaceSnapshot(upstairsSnap)
        assertEquals(SurfaceSource.ROOM_CAPTURE_CEILING, engine.ceilingPlacement.source)
        assertEquals(6.90f, engine.ceilingPlacement.heightMeters, 0.02f)
        assertEquals(-1.44f, engine.ceilingPlacement.centerXMeters, 0.02f)
        assertEquals(4.07f, engine.floorPlacement.yMeters, 0.02f)

        // Manual override upstairs (e.g. 6.75m) is NOT clipped by old 4.50m ceiling limit
        engine.setManualCeilingHeightOverride(6.75f)
        assertEquals(6.75f, engine.ceilingPlacement.heightMeters, 0.01f)
        engine.setManualCeilingHeightOverride(null)

        // Case B: User walks DOWNSTAIRS to (-3.55, 2.20, 6.05) -> locks to downstairs walls & floor 0.59m
        engine.updateHeadPose(newHeadX = -3.55f, newHeadY = 2.20f, newHeadZ = 6.05f, forwardX = 1f, forwardZ = 0f)
        val downstairsSnap = DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = allPlanes,
            headY = 2.20f,
            headX = -3.55f,
            headZ = 6.05f
        )
        engine.updateRoomSurfaceSnapshot(downstairsSnap)
        assertEquals(SurfaceSource.ROOM_CAPTURE_WALLS, engine.ceilingPlacement.source)
        assertEquals(3.93f, engine.ceilingPlacement.heightMeters, 0.02f)
        assertEquals(-3.50f, engine.ceilingPlacement.centerXMeters, 0.05f)
        assertEquals(6.00f, engine.ceilingPlacement.centerZMeters, 0.05f)
        // Launch forward locked once at (0, -1) upstairs, so downstairs keeps yaw=0° (width 4.40m, depth 3.80m)
        assertEquals(0f, engine.ceilingPlacement.yawDegrees, 0.05f)
        assertEquals(4.40f, engine.ceilingPlacement.widthMeters, 0.05f)
        assertEquals(3.80f, engine.ceilingPlacement.depthMeters, 0.05f)
        assertEquals(0.59f, engine.floorPlacement.yMeters, 0.02f)
    }

    @Test
    fun wallSynthesisIsolatesCurrentRoomFromAdjacentRoomsAndStairwellWalls() {
        // Current room around (-3.55, 2.20, 6.05): 4.0m x 3.6m centered at (-3.50, 6.00), y=[0.56..3.90]
        fun wall(id: String, x0: Float, z0: Float, x1: Float, z1: Float, minY: Float, maxY: Float): ObservedPlane {
            val dx = x1 - x0
            val dz = z1 - z0
            val yaw = Math.toDegrees(kotlin.math.atan2(-dz.toDouble(), dx.toDouble())).toFloat()
            val (normYaw, _) = normalizeRoomYawDegrees(yaw)
            return ObservedPlane(
                id = id,
                yMeters = 0.5f * (minY + maxY),
                widthMeters = hypot(dx, dz),
                depthMeters = maxY - minY,
                kind = PlaneKind.WALL,
                centerX = 0.5f * (x0 + x1),
                centerZ = 0.5f * (z0 + z1),
                yawDegrees = normYaw,
                minY = minY,
                maxY = maxY,
                worldVertices = listOf(
                    Vec3(x0, minY, z0),
                    Vec3(x1, minY, z1),
                    Vec3(x1, maxY, z1),
                    Vec3(x0, maxY, z0)
                )
            )
        }

        val planes = listOf(
            // Current room 4 walls: X in [-5.50, -1.50], Z in [4.20, 7.80], maxY = 3.90
            wall("room_north", -5.50f, 4.20f, -1.50f, 4.20f, 0.56f, 3.90f),
            wall("room_south", -5.50f, 7.80f, -1.50f, 7.80f, 0.56f, 3.90f),
            wall("room_west", -5.50f, 4.20f, -5.50f, 7.80f, 0.56f, 3.90f),
            wall("room_east", -1.50f, 4.20f, -1.50f, 7.80f, 0.56f, 3.90f),
            // Adjacent room further west (X = -9.50) and distant hallway south (Z = 12.0)
            wall("other_room_west", -9.50f, 4.20f, -9.50f, 7.80f, 0.56f, 3.90f),
            wall("hallway_far_south", -5.50f, 12.00f, -1.50f, 12.00f, 0.56f, 3.90f),
            // Upstairs stairwell wall starting at minY = 2.40m (above user's head) going up to 5.01m
            wall("stairwell_up", -5.50f, 4.20f, -5.50f, 7.80f, 2.40f, 5.01f)
        )

        val ceiling = DefaultRoomSurfaceProvider.synthesizeCeilingFromWalls(
            planes = planes,
            headY = 2.20f,
            headX = -3.55f,
            headZ = 6.05f
        )

        assertNotNull(ceiling)
        assertEquals(SurfaceSource.ROOM_CAPTURE_WALLS, ceiling!!.source)
        assertEquals(-3.50f, ceiling.centerXMeters, 0.05f)
        assertEquals(6.00f, ceiling.centerZMeters, 0.05f)
        assertEquals(4.00f, ceiling.widthMeters, 0.05f)
        assertEquals(3.60f, ceiling.depthMeters, 0.05f)
        assertEquals(3.90f, ceiling.heightMeters, 0.02f)
    }

    @Test
    fun treePlacementAnchorsInFrontOfUserAndClampsInsideCapturedRoom() {
        val engine = RitualEngine(skyOnlyMode = false)
        // User stands downstairs at (-3.55, 2.20, 6.05) facing +X (1, 0) in a room centered at (-3.50, 6.00)
        // with width = 4.40m (X in [-5.70, -1.30]) and depth = 3.80m (Z in [4.10, 7.90])
        engine.updateHeadPose(
            newHeadX = -3.55f,
            newHeadY = 2.20f,
            newHeadZ = 6.05f,
            forwardX = 1f,
            forwardZ = 0f
        )
        engine.updateDetectedPlanes(
            ceilingY = 3.93f,
            ceilingSpanX = 4.40f,
            ceilingSpanZ = 3.80f,
            floorY = 0.59f,
            planeCount = 6,
            ceilingCenterX = -3.50f,
            ceilingCenterZ = 6.00f,
            ceilingYawDegrees = 0f,
            ceilingSource = SurfaceSource.ROOM_CAPTURE_WALLS
        )

        // Default tree distance (1.85m) along +X from -3.55 -> -1.70, clamped inside wall (-1.30 - 0.55 = -1.85)
        assertEquals(-1.85f, engine.floorPlacement.xMeters, 0.02f)
        assertEquals(6.05f, engine.floorPlacement.zMeters, 0.02f)
        assertEquals(0.59f, engine.floorPlacement.yMeters, 0.01f)

        // Shortening tree distance to 1.20m places it cleanly at -3.55 + 1.20 = -2.35 (well inside room)
        engine.setManualTreeDistance(1.20f)
        assertEquals(-2.35f, engine.floorPlacement.xMeters, 0.02f)
        assertEquals(6.05f, engine.floorPlacement.zMeters, 0.02f)
        assertEquals(1.20f, engine.snapshotUiState().treeDistanceMeters, 0.01f)

        // Once tree begins growing in Act 3, walking around nearby does NOT drag the planted tree
        engine.replayTreeGrowth()
        val plantedX = engine.floorPlacement.xMeters
        val plantedZ = engine.floorPlacement.zMeters
        engine.updateHeadPose(-4.20f, 2.20f, 5.60f, forwardX = 0f, forwardZ = -1f)
        assertEquals(plantedX, engine.floorPlacement.xMeters, 0.02f)
        assertEquals(plantedZ, engine.floorPlacement.zMeters, 0.02f)
    }

    @Test
    fun normalizeRoomYawAlwaysFoldsIntoHalfOpenMinus45ToPlus45Range() {
        val cases = listOf(
            0f to (0f to false),
            30f to (30f to false),
            90f to (0f to true),
            120f to (30f to true),
            -90f to (0f to true),
            -115f to (-25f to true),
            180f to (0f to false),
            -45f to (45f to true)
        )
        for ((input, expected) in cases) {
            val (yaw, swapped) = normalizeRoomYawDegrees(input)
            assertEquals("yaw($input)", expected.first, yaw, 0.001f)
            assertEquals("swapped($input)", expected.second, swapped)
            assertTrue("range($input): $yaw", yaw > -45f - 1e-4f && yaw <= 45f + 1e-4f)
            assertTrue(abs(yaw) <= 45f + 1e-4f)
        }
    }

    @Test
    fun ceilingEdgeBlendLayoutHidesWhenClosedFadesInSmoothlyAndFramesAllFourWalls() {
        val ceiling = CeilingPlacement(
            centerXMeters = 0f,
            heightMeters = 2.80f,
            centerZMeters = 0f,
            yawDegrees = 0f,
            widthMeters = 4.40f,
            depthMeters = 3.60f,
            source = SurfaceSource.ROOM_CAPTURE_CEILING
        )

        // Closed & at visibility threshold: 100% hidden with exact 0 opacity
        assertEquals(0f, computeCeilingEdgeBlendOpacity(0f), 1e-6f)
        assertEquals(0f, computeCeilingEdgeBlendOpacity(CEILING_OPEN_VISIBILITY_THRESHOLD), 1e-6f)
        val closedPortal = computeCeilingPortalLayout(ceiling, openProgress = CEILING_OPEN_VISIBILITY_THRESHOLD)
        val closedBlend = computeCeilingEdgeBlendLayout(closedPortal, openProgress = CEILING_OPEN_VISIBILITY_THRESHOLD)
        assertFalse(closedBlend.visible)
        assertEquals(0f, closedBlend.fadeAlpha, 1e-6f)

        // Mid fade-in (open = 0.0625, halfway between 0.005 and 0.12): smoothstep = 0.5, and narrow feather stays inside opening
        val midFadeOpen = 0.5f * (CEILING_OPEN_VISIBILITY_THRESHOLD + CEILING_EDGE_FADE_IN_END)
        val midFadePortal = computeCeilingPortalLayout(ceiling, openProgress = midFadeOpen)
        val midFadeBlend = computeCeilingEdgeBlendLayout(midFadePortal, openProgress = midFadeOpen)
        assertTrue(midFadeBlend.visible)
        assertEquals(0.5f, midFadeBlend.fadeAlpha, 0.01f)
        assertTrue(
            "Narrow opening ceiling feather must never overhang past half open width",
            midFadeBlend.leftCeilingFeather.scaleY <= midFadePortal.openWidthMeters * 0.5f + 1e-4f
        )

        // Full open (100%): full fadeAlpha = 1.0, all 4 wall curtains face inward, all 4 ceiling feathers face downward
        val fullPortal = computeCeilingPortalLayout(ceiling, openProgress = 1.0f)
        val fullBlend = computeCeilingEdgeBlendLayout(fullPortal, openProgress = 1.0f)
        assertTrue(fullBlend.visible)
        assertEquals(1f, fullBlend.fadeAlpha, 1e-6f)

        // Verify vertical wall-wash blur veils span y = [0 .. -0.42m] and face strictly inward
        assertEquals(0.42f, WALL_BLEND_HEIGHT_METERS, 1e-5f)
        assertEquals(0.38f, CEILING_FEATHER_DEPTH_METERS, 1e-5f)
        assertEquals(0.14f, CEILING_EDGE_FADE_IN_END, 1e-5f)
        val wallChecks = listOf(
            fullBlend.leftWallCurtain to Vec3(1f, 0f, 0f),
            fullBlend.rightWallCurtain to Vec3(-1f, 0f, 0f),
            fullBlend.frontWallCurtain to Vec3(0f, 0f, 1f),
            fullBlend.backWallCurtain to Vec3(0f, 0f, -1f)
        )
        for ((strip, expectedInward) in wallChecks) {
            assertEquals(-WALL_BLEND_HEIGHT_METERS * 0.5f, strip.localPosition.y, 0.0005f)
            assertEquals(WALL_BLEND_HEIGHT_METERS, strip.scaleY, 0.0005f)
            val up = strip.localRotation.rotate(Vec3(0f, 1f, 0f))
            val normal = strip.localRotation.rotate(Vec3(0f, 0f, 1f))
            assertEquals(1f, up.y, 0.001f)
            assertEquals(expectedInward.x, normal.x, 0.001f)
            assertEquals(expectedInward.y, normal.y, 0.001f)
            assertEquals(expectedInward.z, normal.z, 0.001f)
        }

        // Verify horizontal ceiling feathers face downward (-Y) with local +Y pointing to each wall
        val featherChecks = listOf(
            fullBlend.leftCeilingFeather to Vec3(-1f, 0f, 0f),
            fullBlend.rightCeilingFeather to Vec3(1f, 0f, 0f),
            fullBlend.frontCeilingFeather to Vec3(0f, 0f, -1f),
            fullBlend.backCeilingFeather to Vec3(0f, 0f, 1f)
        )
        for ((strip, expectedWallDir) in featherChecks) {
            assertEquals(CEILING_FEATHER_DEPTH_METERS, strip.scaleY, 0.0005f)
            val wallDir = strip.localRotation.rotate(Vec3(0f, 1f, 0f))
            val normal = strip.localRotation.rotate(Vec3(0f, 0f, 1f))
            assertEquals(expectedWallDir.x, wallDir.x, 0.001f)
            assertEquals(expectedWallDir.y, wallDir.y, 0.001f)
            assertEquals(expectedWallDir.z, wallDir.z, 0.001f)
            assertEquals(-1f, normal.y, 0.001f)
        }
    }

    @Test
    fun rayFloorIntersectionAndReticleClampingRespectDistanceAndRoomWallMargin() {
        // Downward ray hits floor plane exactly
        val hit = intersectRayWithHorizontalPlane(
            rayOrigin = Vec3(0f, 1.50f, 0f),
            rayDirection = Vec3(0f, -0.75f, -1.0f),
            planeY = 0.0f
        )
        assertNotNull(hit)
        assertEquals(0f, hit!!.x, 0.001f)
        assertEquals(0f, hit.y, 0.001f)
        assertEquals(-2.0f, hit.z, 0.001f)

        // Parallel or upward rays return null
        assertNull(intersectRayWithHorizontalPlane(Vec3(0f, 1.5f, 0f), Vec3(0f, 0f, -1f), 0f))
        assertNull(intersectRayWithHorizontalPlane(Vec3(0f, 1.5f, 0f), Vec3(0f, 0.5f, -1f), 0f))
        assertNull(intersectRayWithHorizontalPlane(Vec3(Float.NaN, 1.5f, 0f), Vec3(0f, -1f, 0f), 0f))

        val ceiling = CeilingPlacement(
            centerXMeters = 0f,
            heightMeters = 2.80f,
            centerZMeters = 0f,
            yawDegrees = 0f,
            widthMeters = 4.60f, // X in [-2.30, +2.30] -> with 0.85 m margin: [-1.45, +1.45]
            depthMeters = 5.00f, // Z in [-2.50, +2.50] -> with 0.85 m margin: [-1.65, +1.65]
            source = SurfaceSource.ROOM_CAPTURE_CEILING
        )
        val head = Vec3(0f, 1.55f, 1.0f)

        // Steep downward ray clamps outward to min 1.15 m from HMD (1.0 - 1.15 = -0.15)
        val tooClose = computeTreeReticleTarget(
            rayOrigin = head,
            rayDirection = Vec3(0f, -1.0f, -0.10f),
            headPos = head,
            headForwardXZ = Vec3(0f, 0f, -1f),
            floorY = 0f,
            ceiling = ceiling
        )
        assertEquals(0f, tooClose.y, 0.001f)
        assertEquals(1.15f, hypot(tooClose.x - head.x, tooClose.z - head.z), 0.02f)

        // Shallow ray hitting far past wall clamps cleanly inside 0.85 m wall margin (-1.65)
        val tooFar = computeTreeReticleTarget(
            rayOrigin = head,
            rayDirection = Vec3(0f, -0.15f, -1.0f),
            headPos = head,
            headForwardXZ = Vec3(0f, 0f, -1f),
            floorY = 0f,
            ceiling = ceiling
        )
        assertEquals(-1.65f, tooFar.z, 0.01f)
        assertTrue(abs(tooFar.x) <= 1.451f)

        // In a huge room, shallow ray clamps to max 3.40 m from HMD
        val hugeRoom = ceiling.copy(widthMeters = 14f, depthMeters = 14f)
        val clampedMax = computeTreeReticleTarget(
            rayOrigin = head,
            rayDirection = Vec3(0f, -0.15f, -1.0f),
            headPos = head,
            headForwardXZ = Vec3(0f, 0f, -1f),
            floorY = 0f,
            ceiling = hugeRoom
        )
        assertEquals(3.40f, hypot(clampedMax.x - head.x, clampedMax.z - head.z), 0.02f)
    }

    @Test
    fun santaHoverPoseRespectsCeilingClearanceScaleWallFlipAndUserFacingYaw() {
        // Standard 2.80 m room: scale stays in 0.72..0.85 and hover sits cleanly in 0.65..0.95 above floor
        val stdScale = computeSantaCeilingSafeScale(ceilingY = 2.80f, floorY = 0f)
        assertTrue(stdScale in 0.72f..0.85f)

        // Low 2.05 m room: scale dynamically clamps to <= (2.05 - 0 - 0.85) / 1.75
        val lowScale = computeSantaCeilingSafeScale(ceilingY = 2.05f, floorY = 0f)
        val expectedCap = (2.05f - 0.85f) / 1.75f
        assertTrue("Expected $lowScale <= $expectedCap", lowScale <= expectedCap + 0.001f)

        val ceiling = CeilingPlacement(0f, 2.80f, 0f, 0f, 5.0f, 5.0f, source = SurfaceSource.ROOM_CAPTURE_CEILING)
        val head = Vec3(0f, 1.55f, 0f)
        val tree = Vec3(0f, 0f, -1.80f)
        val pose = computeSantaHoverPose(
            treePos = tree,
            headPos = head,
            ceiling = ceiling,
            floorY = 0f,
            arrivalProgress = 1f,
            elapsedSeconds = 0f
        )
        assertTrue("Santa hovers to user-right (+X) when unobstructed", pose.position.x > tree.x + 0.80f)
        assertTrue("Santa hover height in 0.65..0.95 m", pose.position.y in 0.65f..0.95f)
        assertTrue("Santa hat clears ceiling", pose.position.y + pose.scale * 1.75f <= ceiling.heightMeters - 0.05f)

        // Verify local +Z points directly toward the user
        val rot = Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), pose.yawDegrees)
        val facing = rot.rotate(Vec3(0f, 0f, 1f))
        val toUserX = head.x - pose.position.x
        val toUserZ = head.z - pose.position.z
        val toUserLen = hypot(toUserX, toUserZ)
        val dot = facing.x * (toUserX / toUserLen) + facing.z * (toUserZ / toUserLen)
        assertTrue("Santa must face user (dot=$dot)", dot > 0.99f)

        // Forward-axis offset 180 deg maps local -Z toward user
        val yawFlipped = computeYawFacingUserDegrees(Vec3(0f, 0f, -2f), Vec3(0f, 0f, 0f), 180f)
        assertEquals(180f, abs(yawFlipped), 0.1f)

        // When tree is placed right beside the +X wall with user facing straight -Z, Santa flips to user-left
        val rightWallTree = Vec3(1.65f, 0f, -1.50f)
        val rightWallHead = Vec3(1.65f, 1.55f, 0.50f)
        val flippedPose = computeSantaHoverPose(
            treePos = rightWallTree,
            headPos = rightWallHead,
            ceiling = ceiling,
            floorY = 0f,
            arrivalProgress = 1f,
            elapsedSeconds = 0f
        )
        assertTrue("Santa flips to user-left near right wall", flippedPose.position.x < rightWallTree.x - 0.80f)

        // Hero tree stays 1.0x in tall room and scales down cleanly under low ceiling
        assertEquals(1f, computeHeroTreeScale(2.80f, 0f, ChristmasSceneController.HERO_TREE_NOMINAL_HEIGHT_METERS), 0.001f)
        assertTrue(
            computeHeroTreeScale(2.05f, 0f, ChristmasSceneController.HERO_TREE_NOMINAL_HEIGHT_METERS) *
                ChristmasSceneController.HERO_TREE_NOMINAL_HEIGHT_METERS <= 2.05f - 0.10f
        )

        // Exporter-verified GLB calibration constants match Phase 2 handoffs
        assertEquals(2.148f, ChristmasSceneController.HERO_TREE_NOMINAL_HEIGHT_METERS, 0.0005f)
        assertEquals(2.020f, ChristmasSceneController.HERO_TREE_STAR_PIVOT_Y_METERS, 0.0005f)
        assertEquals(1.750f, ChristmasSceneController.HERO_SANTA_NOMINAL_HEIGHT_METERS, 0.0005f)
        assertEquals(0f, ChristmasSceneController.HERO_SANTA_FORWARD_YAW_OFFSET_DEG, 0.001f)
        assertEquals(0f, ChristmasSceneController.PICO_HEADSET_FORWARD_YAW_OFFSET_DEG, 0.001f)
        assertEquals(0.1905f, ChristmasSceneController.GIFT_BASE_RIM_Y_METERS, 0.0005f)
        assertEquals(0.195f, ChristmasSceneController.GIFT_LID_PIVOT_Y_METERS, 0.0005f)
    }

    @Test
    fun giftAnchorAndHoverPoseDriftSmoothlyAndStayInsideRoom() {
        val ceiling = CeilingPlacement(0f, 2.80f, 0f, 0f, 4.0f, 4.0f, source = SurfaceSource.ROOM_CAPTURE_CEILING)
        val head = Vec3(0f, 1.55f, 0f)
        val anchor = computeGiftAnchorPosition(head, Vec3(0f, 0f, -1f), ceiling, floorY = 0f)
        assertEquals(0f, anchor.x, 0.001f)
        assertEquals(1.39f, anchor.y, 0.001f)
        assertEquals(-1.05f, anchor.z, 0.001f)

        val santa = Vec3(0.95f, 0.78f, -1.80f)
        val start = computeGiftHoverPose(santa, head, Vec3(0f, 0f, -1f), ceiling, 0f, driftProgress = 0f, elapsedSeconds = 0f)
        val mid = computeGiftHoverPose(santa, head, Vec3(0f, 0f, -1f), ceiling, 0f, driftProgress = 0.5f, elapsedSeconds = 1f)
        val end = computeGiftHoverPose(santa, head, Vec3(0f, 0f, -1f), ceiling, 0f, driftProgress = 1f, elapsedSeconds = 0f)
        assertEquals(santa.x, start.position.x, 0.01f)
        assertEquals(anchor.x, end.position.x, 0.01f)
        assertEquals(anchor.z, end.position.z, 0.01f)
        assertTrue("Mid-drift includes gentle upward arc", mid.position.y > 0.5f * (start.position.y + end.position.y))

        // Near wall: gift anchor clamps cleanly inside room (0.35 m margin)
        val nearWallHead = Vec3(0f, 1.55f, -1.50f)
        val clampedAnchor = computeGiftAnchorPosition(nearWallHead, Vec3(0f, 0f, -1f), ceiling, floorY = 0f)
        assertEquals(-1.65f, clampedAnchor.z, 0.01f)
    }
}
