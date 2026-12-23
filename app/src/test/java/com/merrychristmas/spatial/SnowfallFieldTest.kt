package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.BalloonGuideStage
import com.merrychristmas.spatial.model.BalloonSkyOpenScheduler
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.merrychristmas.spatial.scene.SkySnowfallField
import com.merrychristmas.spatial.scene.SnowTier
import com.merrychristmas.spatial.scene.SnowfallField
import com.merrychristmas.spatial.spatial.Quat4
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.computeBillboardFacingUser
import com.merrychristmas.spatial.ui.ControlPanelStateHolder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SnowfallFieldTest {

    @Test
    fun tierCountsMatchExact27_81_72Distribution() {
        val field = SnowfallField()
        assertEquals(180, field.flakeCount)

        var near = 0
        var mid = 0
        var far = 0
        for (i in 0 until field.flakeCount) {
            when (field.tierOf(i)) {
                SnowTier.NEAR_BOKEH -> near++
                SnowTier.MID_CRYSTAL -> mid++
                SnowTier.FAR_VEIL -> far++
            }
        }
        assertEquals("Near bokeh (15% of 180)", 27, near)
        assertEquals("Mid crystal (45% of 180)", 81, mid)
        assertEquals("Far veil (40% of 180)", 72, far)
        assertEquals(180, near + mid + far)
    }

    @Test
    fun fallSpeedsAndDiametersStayWithinTierRanges() {
        val field = SnowfallField()
        for (i in 0 until field.flakeCount) {
            val tier = field.tierOf(i)
            val speed = field.fallSpeedMps[i]
            val diam = field.baseDiameterMeters[i]
            assertTrue(
                "Flake $i speed=$speed must be in [0.10, 0.20]",
                speed in 0.10f..0.20f
            )
            assertTrue(
                "Flake $i ($tier) speed=$speed must be in [${tier.minFallSpeedMps}, ${tier.maxFallSpeedMps}]",
                speed in tier.minFallSpeedMps..tier.maxFallSpeedMps
            )
            assertTrue(
                "Flake $i ($tier) diam=$diam must be in [${tier.minDiameterMeters}, ${tier.maxDiameterMeters}]",
                diam in tier.minDiameterMeters..tier.maxDiameterMeters
            )
        }
        assertTrue(
            "Near bokeh alpha (${SnowTier.NEAR_BOKEH.materialAlpha}) must stay soft and translucent (0.52..0.65)",
            SnowTier.NEAR_BOKEH.materialAlpha in 0.52f..0.65f
        )
        assertEquals(128, SnowTier.NEAR_BOKEH.textureSizePx)
        assertEquals(128, SnowTier.MID_CRYSTAL.textureSizePx)
        assertEquals(64, SnowTier.FAR_VEIL.textureSizePx)
    }

    @Test
    fun zeroScaleAndHiddenWhenSnowSwellIsZeroOrDisabled() {
        val field = SnowfallField()
        // First activate so we also verify clean transition back to zero
        val activeCount = field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            openRightLocalX = 2.3f,
            snowEnabled = true,
            snowSwell = 1f,
            flurryIntensity = 0.5f,
            dt = 0.016f,
            timeSeconds = 1.0f
        )
        assertTrue("Expected visible flakes at snowSwell=1", activeCount > 100)

        val zeroCount = field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            openRightLocalX = 2.3f,
            snowEnabled = true,
            snowSwell = 0f,
            flurryIntensity = 0.5f,
            dt = 0.016f,
            timeSeconds = 1.016f
        )
        assertEquals(0, zeroCount)
        assertEquals(0, field.activeVisibleCount)
        for (i in 0 until field.flakeCount) {
            assertFalse("Flake $i must be hidden when snowSwell=0", field.visible[i])
            assertEquals("Flake $i scale must be 0 when snowSwell=0", 0f, field.scaleMeters[i], 0f)
        }

        // Disabled flag with snowSwell=1 also stays strictly zero
        val disabledCount = field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            openRightLocalX = 2.3f,
            snowEnabled = false,
            snowSwell = 1f,
            flurryIntensity = 0f,
            dt = 0.016f,
            timeSeconds = 2.0f
        )
        assertEquals(0, disabledCount)
    }

    @Test
    fun ceilingFadeInAndFloorMeltFadeAreSmoothAndZeroAtBoundaries() {
        val topY = 2.71f
        val bottomY = 0.04f
        val spanY = topY - bottomY

        // Ceiling fade-in: 0 at topY, strictly increasing downward, 1 below band
        assertEquals(0f, SnowfallField.computeCeilingFade(topY, topY, spanY), 1e-6f)
        assertEquals(0f, SnowfallField.computeCeilingFade(topY + 0.1f, topY, spanY), 1e-6f)
        val cMid = SnowfallField.computeCeilingFade(topY - SnowfallField.CEILING_FADE_BAND_METERS * 0.5f, topY, spanY)
        assertEquals(0.5f, cMid, 1e-4f)
        val cQuarter = SnowfallField.computeCeilingFade(topY - SnowfallField.CEILING_FADE_BAND_METERS * 0.25f, topY, spanY)
        assertTrue("Ceiling fade must increase smoothly below top ($cQuarter < $cMid)", cQuarter in 0.01f..<cMid)
        assertEquals(1f, SnowfallField.computeCeilingFade(topY - SnowfallField.CEILING_FADE_BAND_METERS - 0.05f, topY, spanY), 1e-6f)

        // Floor melt-fade: 0 at bottomY, strictly increasing upward, 1 above band
        assertEquals(0f, SnowfallField.computeFloorFade(bottomY, bottomY, spanY), 1e-6f)
        assertEquals(0f, SnowfallField.computeFloorFade(bottomY - 0.1f, bottomY, spanY), 1e-6f)
        val fMid = SnowfallField.computeFloorFade(bottomY + SnowfallField.FLOOR_FADE_BAND_METERS * 0.5f, bottomY, spanY)
        assertEquals(0.5f, fMid, 1e-4f)
        val fQuarter = SnowfallField.computeFloorFade(bottomY + SnowfallField.FLOOR_FADE_BAND_METERS * 0.25f, bottomY, spanY)
        assertTrue("Floor fade must increase smoothly above bottom ($fQuarter < $fMid)", fQuarter in 0.01f..<fMid)
        assertEquals(1f, SnowfallField.computeFloorFade(bottomY + SnowfallField.FLOOR_FADE_BAND_METERS + 0.05f, bottomY, spanY), 1e-6f)
    }

    @Test
    fun slidingEdgeRevealMasksClosedRightAndSmoothlyRevealsOpenLeft() {
        val fullWidth = 4.6f
        val openRightX = 0.0f // half-open ceiling [-2.3, 0.0]

        // Closed right side -> strictly 0
        assertEquals(0f, SnowfallField.computeEdgeReveal(0.0f, openRightX, fullWidth), 1e-6f)
        assertEquals(0f, SnowfallField.computeEdgeReveal(0.5f, openRightX, fullWidth), 1e-6f)
        assertEquals(0f, SnowfallField.computeEdgeReveal(2.3f, openRightX, fullWidth), 1e-6f)

        // Smooth transition inside feather zone
        val eNear = SnowfallField.computeEdgeReveal(-SnowfallField.EDGE_REVEAL_FEATHER_METERS * 0.25f, openRightX, fullWidth)
        val eMid = SnowfallField.computeEdgeReveal(-SnowfallField.EDGE_REVEAL_FEATHER_METERS * 0.50f, openRightX, fullWidth)
        val eFar = SnowfallField.computeEdgeReveal(-SnowfallField.EDGE_REVEAL_FEATHER_METERS * 0.75f, openRightX, fullWidth)
        assertTrue("Edge reveal near edge ($eNear) must be in (0, 0.5)", eNear in 0.01f..0.49f)
        assertEquals(0.5f, eMid, 1e-4f)
        assertTrue("Edge reveal further left ($eFar) must be in (0.5, 1)", eFar in 0.51f..0.99f)

        // Open left side -> strictly 1
        assertEquals(1f, SnowfallField.computeEdgeReveal(-SnowfallField.EDGE_REVEAL_FEATHER_METERS, openRightX, fullWidth), 1e-6f)
        assertEquals(1f, SnowfallField.computeEdgeReveal(-1.8f, openRightX, fullWidth), 1e-6f)

        // End-to-end field check at half-open ceiling: zero visible flakes on closed right side (x >= 0)
        val field = SnowfallField()
        val countHalf = field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = fullWidth,
            fullDepthMeters = 4.6f,
            openRightLocalX = 0f,
            snowEnabled = true,
            snowSwell = 1f,
            flurryIntensity = 0f,
            dt = 0.016f,
            timeSeconds = 3.0f
        )
        assertTrue("Expected flakes on open left half", countHalf in 20..120)
        for (i in 0 until field.flakeCount) {
            if (field.posX[i] >= 0f) {
                assertFalse("Flake $i at closed x=${field.posX[i]} must be hidden", field.visible[i])
                assertEquals(0f, field.scaleMeters[i], 0f)
            }
        }
    }

    @Test
    fun wrappingAndNonFiniteInputsProduceZeroNaNs() {
        val field = SnowfallField()
        // Long run across many full ceiling-to-floor wraps
        var t = 0f
        repeat(600) {
            t += 0.25f
            field.step(
                ceilingY = 2.75f,
                floorY = 0f,
                fullWidthMeters = 4.6f,
                fullDepthMeters = 4.6f,
                openRightLocalX = 2.3f,
                snowEnabled = true,
                snowSwell = 1f,
                flurryIntensity = 0.2f,
                dt = 0.25f,
                timeSeconds = t
            )
        }
        for (i in 0 until field.flakeCount) {
            assertTrue("yNormalized[$i] must remain in [0, 1)", field.yNormalized[i] in 0f..<1f)
            assertTrue("posX[$i] finite", field.posX[i].isFinite())
            assertTrue("posY[$i] finite", field.posY[i].isFinite())
            assertTrue("posZ[$i] finite", field.posZ[i].isFinite())
            assertTrue("scaleMeters[$i] finite and >= 0", field.scaleMeters[i].isFinite() && field.scaleMeters[i] >= 0f)
            assertTrue("rollDegrees[$i] finite", field.rollDegrees[i].isFinite())
        }

        // Single huge dt + NaN resilience
        field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            openRightLocalX = 2.3f,
            snowEnabled = true,
            snowSwell = 1f,
            flurryIntensity = 0f,
            dt = 500f,
            timeSeconds = 999f
        )
        field.step(
            ceilingY = Float.NaN,
            floorY = Float.POSITIVE_INFINITY,
            fullWidthMeters = Float.NaN,
            fullDepthMeters = -5f,
            openRightLocalX = Float.NaN,
            snowEnabled = true,
            snowSwell = 0.8f,
            flurryIntensity = Float.NaN,
            dt = Float.NaN,
            timeSeconds = Float.NaN
        )
        for (i in 0 until field.flakeCount) {
            assertTrue(field.yNormalized[i].isFinite() && field.yNormalized[i] in 0f..<1f)
            assertTrue(field.posX[i].isFinite())
            assertTrue(field.posY[i].isFinite())
            assertTrue(field.posZ[i].isFinite())
            assertTrue(field.scaleMeters[i].isFinite())
        }
    }

    @Test
    fun flurrySoftlyBoostsFallSpeedSwirlAndScale() {
        val calm = SnowfallField(seed = 42)
        val flurry = SnowfallField(seed = 42)
        val initialY = calm.yNormalized.copyOf()

        var t = 0f
        repeat(25) {
            t += 0.02f
            calm.step(
                ceilingY = 2.75f,
                floorY = 0f,
                fullWidthMeters = 4.6f,
                fullDepthMeters = 4.6f,
                openRightLocalX = 2.3f,
                snowEnabled = true,
                snowSwell = 1f,
                flurryIntensity = 0f,
                dt = 0.02f,
                timeSeconds = t
            )
            flurry.step(
                ceilingY = 2.75f,
                floorY = 0f,
                fullWidthMeters = 4.6f,
                fullDepthMeters = 4.6f,
                openRightLocalX = 2.3f,
                snowEnabled = true,
                snowSwell = 1f,
                flurryIntensity = 1f,
                dt = 0.02f,
                timeSeconds = t
            )
        }

        var calmDropSum = 0f
        var flurryDropSum = 0f
        var calmScaleSum = 0f
        var flurryScaleSum = 0f
        var calmSwirlSum = 0f
        var flurrySwirlSum = 0f
        val halfSpan = 4.6f * 0.5f * 0.92f
        for (i in 0 until calm.flakeCount) {
            var cd = initialY[i] - calm.yNormalized[i]
            if (cd < 0f) cd += 1f
            var fd = initialY[i] - flurry.yNormalized[i]
            if (fd < 0f) fd += 1f
            calmDropSum += cd
            flurryDropSum += fd
            calmScaleSum += calm.scaleMeters[i]
            flurryScaleSum += flurry.scaleMeters[i]
            val bx = calm.baseNormX[i] * halfSpan
            calmSwirlSum += abs(calm.posX[i] - bx)
            flurrySwirlSum += abs(flurry.posX[i] - bx)
        }

        assertTrue("Flurry drop ($flurryDropSum) must exceed calm ($calmDropSum)", flurryDropSum > calmDropSum * 1.12f)
        assertTrue("Flurry drop must remain gentle", flurryDropSum < calmDropSum * 1.35f)
        assertTrue("Flurry swirl ($flurrySwirlSum) must exceed calm ($calmSwirlSum)", flurrySwirlSum > calmSwirlSum * 1.20f)
        assertTrue("Flurry scale ($flurryScaleSum) must exceed calm ($calmScaleSum)", flurryScaleSum > calmScaleSum * 1.05f)
    }

    @Test
    fun billboardWithRollMatchesReferenceAndFacesOverheadUser() {
        val from = Vec3(0.45f, 1.95f, -1.60f)
        val user = Vec3(-0.10f, 1.55f, 0.25f)
        val rollDeg = 37f
        val ref = Quat4.multiply(
            computeBillboardFacingUser(from, user, maxPitchDegrees = 88.5f),
            Quat4.fromAxisAngleDegrees(Vec3(0f, 0f, 1f), rollDeg)
        )
        val out = FloatArray(4)
        SnowfallField.computeBillboardWithRollInto(
            from.x, from.y, from.z,
            user.x, user.y, user.z,
            rollDeg, out,
            maxPitchRad = (88.5 * PI / 180.0).toFloat()
        )
        val dot = abs(ref.x * out[0] + ref.y * out[1] + ref.z * out[2] + ref.w * out[3])
        assertEquals("Billboard quaternion must match computeBillboardFacingUser * roll", 1f, dot, 1e-4f)

        // Overhead flake directly above user: local +Z normal should point nearly straight down (-Y)
        SnowfallField.computeBillboardWithRollInto(0f, 2.5f, 0f, 0f, 1.5f, 0f, 15f, out)
        val qOverhead = Quat4(out[0], out[1], out[2], out[3])
        val normal = qOverhead.rotate(Vec3(0f, 0f, 1f))
        assertTrue("Overhead quad +Z normal must point down (y=${normal.y})", normal.y < -0.99f)
        val normLen = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z)
        assertEquals(1f, normLen, 1e-4f)

        // Inverse ceiling yaw transform round-trip at 90 deg yaw:
        // local +X = (0, 0, -1), local +Z = (1, 0, 0)
        val local = FloatArray(3)
        SnowfallField.worldToCeilingLocalInto(
            worldX = 2.0f, worldY = 1.6f, worldZ = -1.0f,
            ceilingCenterX = 1.0f, ceilingCenterZ = 0.0f, ceilingYawDeg = 90f,
            outXyz = local
        )
        assertEquals(1.0f, local[0], 1e-4f)
        assertEquals(1.6f, local[1], 1e-4f)
        assertEquals(1.0f, local[2], 1e-4f)

        // Near-eye comfort fade: 0 within 0.20 m, 0.5 at 0.30 m, 1 at/beyond 0.40 m
        assertEquals(0f, SnowfallField.computeNearEyeFade(0f, 0f, 0.15f), 1e-6f)
        assertEquals(0.5f, SnowfallField.computeNearEyeFade(0f, 0.30f, 0f), 1e-4f)
        assertEquals(1f, SnowfallField.computeNearEyeFade(0.50f, 0f, 0f), 1e-6f)
    }

    @Test
    fun controlPanelStateHolderIgnoresHighFrequencyContinuousFloats() {
        val base = RitualUiState(phase = RitualPhase.CEILING_OPENING, ceilingOpenProgress = 0.5f)
        val continuousOnly = base.copy(
            ceilingOpenProgress = 0.88f,
            snowSwell = 0.76f,
            reticleRevealAlpha = 0.42f,
            treeGrowthProgress = 0.12f,
            snowFlurryIntensity = 0.65f
        )
        assertFalse(
            "Continuous snowSwell/reticleRevealAlpha updates must not trigger panel recomposition",
            ControlPanelStateHolder.hasDiscretePanelChange(base, continuousOnly)
        )
        assertTrue(
            "Discrete phase change must still publish",
            ControlPanelStateHolder.hasDiscretePanelChange(
                base,
                base.copy(phase = RitualPhase.CHOOSE_TREE_LOCATION)
            )
        )
    }

    @Test
    fun skySnowfallFieldOriginatesHighInOpenSkyAndSpreadsConically() {
        val skyField = SkySnowfallField()
        assertEquals(SkySnowfallField.DEFAULT_SKY_FLAKE_COUNT, skyField.flakeCount)

        val visibleCount = skyField.step(
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            snowEnabled = true,
            skySnowVisibility = 1f,
            flurryIntensity = 0f,
            dt = 0.016f,
            timeSeconds = 2.0f
        )
        assertTrue("Expected abundant visible sky snowflakes (got $visibleCount)", visibleCount > 100)

        var highFlakes = 0
        var lowFlakes = 0
        var highScaleSum = 0f
        var lowScaleSum = 0f
        for (i in 0 until skyField.flakeCount) {
            assertTrue("posY[$i] must stay in [0, SKY_TOP_HEIGHT_METERS]", skyField.posY[i] in 0f..SkySnowfallField.SKY_TOP_HEIGHT_METERS)
            assertTrue("posX[$i] finite", skyField.posX[i].isFinite())
            assertTrue("posZ[$i] finite", skyField.posZ[i].isFinite())
            if (skyField.visible[i]) {
                if (skyField.posY[i] >= 6.0f && skyField.posY[i] <= 11.5f) {
                    highFlakes++
                    highScaleSum += skyField.scaleMeters[i]
                } else if (skyField.posY[i] in 0.4f..2.5f) {
                    lowFlakes++
                    lowScaleSum += skyField.scaleMeters[i]
                }
            }
        }
        assertTrue("Expected flakes high in the sky ($highFlakes)", highFlakes > 20)
        assertTrue("Expected flakes near ceiling entry ($lowFlakes)", lowFlakes > 10)
        assertTrue(
            "High-altitude sky flakes must scale up for perspective readability",
            (highScaleSum / highFlakes) > (lowScaleSum / lowFlakes) * 1.5f
        )

        // Disabled / zero visibility hides all sky flakes cleanly
        val hiddenCount = skyField.step(
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            snowEnabled = false,
            skySnowVisibility = 1f,
            flurryIntensity = 0f,
            dt = 0.016f,
            timeSeconds = 2.1f
        )
        assertEquals(0, hiddenCount)
        assertEquals(0, skyField.activeVisibleCount)
    }

    @Test
    fun roomSnowArrivalFrontMasksLowerRoomUntilFrontDescends() {
        val field = SnowfallField()
        val frontY = 2.10f
        field.step(
            ceilingY = 2.75f,
            floorY = 0f,
            fullWidthMeters = 4.6f,
            fullDepthMeters = 4.6f,
            openRightLocalX = 2.3f,
            snowEnabled = true,
            snowSwell = 1f,
            flurryIntensity = 0f,
            dt = 0.016f,
            timeSeconds = 1.0f,
            minVisibleY = frontY
        )
        for (i in 0 until field.flakeCount) {
            if (field.posY[i] <= frontY) {
                assertFalse("Flake $i below descending front ($frontY) must stay hidden", field.visible[i])
            }
        }
    }

    @Test
    fun balloonSkyOpenSchedulerTriggersExactlyOnceAfterFiveSecondsAndSupportsCancel() {
        val scheduler = BalloonSkyOpenScheduler()
        assertEquals(5.0f, scheduler.delaySeconds, 1e-6f)
        assertFalse(scheduler.isPending)
        assertFalse(scheduler.step(1.0f))

        scheduler.schedule()
        assertTrue(scheduler.isPending)
        assertEquals(5.0f, scheduler.remainingSeconds, 1e-6f)

        // Advance 4.9 seconds in 0.1 s steps -> must NOT fire yet
        repeat(49) {
            assertFalse("Must not open sky before 5 seconds", scheduler.step(0.1f))
        }
        assertTrue(scheduler.isPending)
        assertEquals(0.1f, scheduler.remainingSeconds, 0.005f)

        // Final 0.15 s step crosses 5.0 s -> fires once!
        assertTrue("Must open sky once 5 seconds elapse", scheduler.step(0.15f))
        assertFalse(scheduler.isPending)
        assertFalse("Must not fire a second time", scheduler.step(1.0f))

        // Cancel stops pending trigger
        scheduler.schedule()
        assertFalse(scheduler.step(2.0f))
        scheduler.cancel()
        assertFalse(scheduler.isPending)
        assertFalse(scheduler.step(10.0f))
    }

    @Test
    fun roomBalloonAnchorsScatterAcrossWholeRoomSafelyInsideWallsAndClearOfHead() {
        val ceiling = CeilingPlacement(
            centerXMeters = 0.4f,
            heightMeters = 2.85f,
            centerZMeters = -0.3f,
            yawDegrees = 25f,
            widthMeters = 4.8f,
            depthMeters = 4.2f
        )
        val floor = FloorPlacement(yMeters = 0.0f)
        val head = Vec3(0.4f, 1.55f, -0.3f)

        val positions = BalloonSkyOpenScheduler.generateRoomBalloonAnchors(
            count = 5,
            ceiling = ceiling,
            floor = floor,
            headPos = head,
            seed = 20261225
        )
        assertEquals(5, positions.size)

        var minX = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY

        for (i in positions.indices) {
            val p = positions[i]
            assertTrue(p.x.isFinite() && p.y.isFinite() && p.z.isFinite())
            assertTrue("Balloon $i must float comfortably above floor & below ceiling", p.y in 1.0f..2.45f)
            val distToHead = kotlin.math.hypot(p.x - head.x, p.z - head.z)
            assertTrue("Balloon $i must stay clear of user head (dist=$distToHead)", distToHead >= 0.78f)
            for (j in i + 1 until positions.size) {
                val pairDist = kotlin.math.hypot(p.x - positions[j].x, p.z - positions[j].z)
                assertTrue("Balloons $i and $j must be spread apart (dist=$pairDist)", pairDist >= 0.65f)
            }
            minX = minOf(minX, p.x)
            maxX = maxOf(maxX, p.x)
            minZ = minOf(minZ, p.z)
            maxZ = maxOf(maxZ, p.z)
        }

        // Verify balloons genuinely span across the room in both X and Z (not a tight 0.9m line)
        assertTrue("Expected wide X room spread (span=${maxX - minX})", (maxX - minX) >= 1.4f)
        assertTrue("Expected wide Z room spread (span=${maxZ - minZ})", (maxZ - minZ) >= 1.2f)
    }

    @Test
    fun finalBatchBalloonsClusterHighNearRoofOpeningSide() {
        val ceiling = CeilingPlacement(
            centerXMeters = 0.0f,
            heightMeters = 2.80f,
            centerZMeters = 0.0f,
            yawDegrees = 0f,
            widthMeters = 4.6f,
            depthMeters = 4.2f
        )
        val floor = FloorPlacement(yMeters = 0.0f)
        val head = Vec3(0.0f, 1.55f, 0.0f)

        val finalBatch = BalloonSkyOpenScheduler.generateRoofOpeningSideBalloonAnchors(
            count = 5,
            ceiling = ceiling,
            floor = floor,
            headPos = head,
            seed = 20261225 + 3571
        )
        assertEquals(5, finalBatch.size)
        val halfW = ceiling.widthMeters * 0.5f
        for (i in finalBatch.indices) {
            val p = finalBatch[i]
            assertTrue("Final balloon $i must sit on the roof opening left side (x=${p.x})", p.x in (-halfW + 0.40f)..(-halfW + 1.70f))
            assertTrue("Final balloon $i must float high near the roof (y=${p.y})", p.y in 1.90f..2.46f)
        }

        // Verify the directional roof-opening sign sits right beneath the starting opening side
        val sign = BalloonSkyOpenScheduler.computeRoofOpeningSignAnchor(
            ceiling = ceiling,
            floor = floor,
            headPos = head
        )
        assertTrue("Sign X (${sign.x}) must sit near starting opening left side", sign.x in (-halfW + 0.40f)..(-halfW + 0.80f))
        assertEquals(2.34f, sign.y, 0.02f)
        assertEquals(0.0f, sign.z, 0.02f)

        ControlPanelStateHolder.publishGuide(BalloonGuideStage.LOOK_UP_ROOF_OPENING, 0)
        assertEquals(BalloonGuideStage.LOOK_UP_ROOF_OPENING, ControlPanelStateHolder.guideState.value.stage)
        assertEquals(0, ControlPanelStateHolder.guideState.value.remainingInBatch)
    }
}
