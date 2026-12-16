package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualAudioCue
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeGrowthBeat
import com.merrychristmas.spatial.model.TreeTheme
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RitualEngineTest {

    @Test
    fun ceilingSwipeClampsAndConvergesWithSpringPhysics() {
        val engine = RitualEngine()
        assertEquals(0f, engine.ceilingOpen, 0.0001f)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)

        // NaN / Infinity inputs are safely ignored
        engine.applyCeilingSwipeDelta(Float.NaN)
        engine.applyCeilingSwipeDelta(Float.POSITIVE_INFINITY)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)

        // Over-swipe clamps to [0, 1]
        engine.applyCeilingSwipeDelta(2.5f)
        assertEquals(1f, engine.targetCeilingOpen, 0.0001f)

        // Spring advances smoothly and emits SEAL_BREAK cue
        val cues = mutableListOf<RitualAudioCue>()
        repeat(180) {
            cues.addAll(engine.step(1f / 60f))
        }
        assertEquals(1f, engine.ceilingOpen, 0.005f)
        assertTrue(cues.contains(RitualAudioCue.SEAL_BREAK))

        // Over-close clamps to 0
        engine.applyCeilingSwipeDelta(-5.0f)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
    }

    @Test
    fun gestureReleaseAppliesMagneticSnapAssist() {
        val engine = RitualEngine()

        // Outward swipe past 28% snaps fully open
        engine.setTargetCeilingOpen(0.35f)
        engine.onCeilingGestureReleased(openingOutward = true)
        assertEquals(1f, engine.targetCeilingOpen, 0.0001f)

        // Inward swipe below 20% snaps fully closed
        engine.setTargetCeilingOpen(0.16f)
        engine.onCeilingGestureReleased(openingOutward = false)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)

        // Mid-range peek stays parked when not pushing hard outward
        engine.setTargetCeilingOpen(0.50f)
        engine.onCeilingGestureReleased(openingOutward = false)
        assertEquals(0.50f, engine.targetCeilingOpen, 0.0001f)
    }

    @Test
    fun fullThreeActLoopTransitionsAndEmitsAllStagedCues() {
        val engine = RitualEngine()
        val emittedCues = mutableListOf<RitualAudioCue>()

        // Act 1: Slide ceiling open
        engine.setTargetCeilingOpen(1f)
        repeat(120) {
            emittedCues.addAll(engine.step(1f / 60f))
            if (engine.act == RitualAct.ACT2_STAR_DESCENT) return@repeat
        }
        assertEquals(RitualAct.ACT2_STAR_DESCENT, engine.act)
        assertTrue(emittedCues.contains(RitualAudioCue.SEAL_BREAK))
        assertTrue(emittedCues.contains(RitualAudioCue.STAR_DESCENT_START))

        // Act 2: Star-seed descends gracefully from near ceiling toward floor
        val startPose = engine.evaluateStarDescentPose()
        assertTrue(startPose.visible)
        assertTrue(startPose.yMeters > engine.floorPlacement.yMeters + 1.0f)

        repeat(240) {
            emittedCues.addAll(engine.step(1f / 60f))
            if (engine.act == RitualAct.ACT3_TREE_BLOOM) return@repeat
        }
        assertEquals(RitualAct.ACT3_TREE_BLOOM, engine.act)
        assertTrue(emittedCues.contains(RitualAudioCue.STAR_LANDED))
        assertFalse(engine.evaluateStarDescentPose().visible)

        // Act 3: Full staged Christmas tree growth completes with all beat cues
        repeat(400) {
            emittedCues.addAll(engine.step(1f / 60f))
        }
        assertEquals(1f, engine.treeGrowthProgress, 0.0001f)
        assertTrue(emittedCues.contains(RitualAudioCue.TRUNK_SPROUT))
        assertEquals(4, emittedCues.count { it == RitualAudioCue.TIER_UNFOLD })
        assertTrue(emittedCues.contains(RitualAudioCue.ORNAMENTS_SPARKLE))
        assertTrue(emittedCues.contains(RitualAudioCue.TOPPER_FINALE))

        val finalSnapshot = engine.evaluateTreeGrowth()
        assertEquals(TreeGrowthBeat.TOPPER_STAR_ILLUMINATE, finalSnapshot.activeBeat)
        assertEquals(1f, finalSnapshot.trunkScale, 0.001f)
        assertEquals(1f, finalSnapshot.tier1Scale, 0.001f)
        assertEquals(1f, finalSnapshot.tier4Scale, 0.001f)
        assertEquals(1f, finalSnapshot.ornamentsScale, 0.001f)
        assertEquals(1f, finalSnapshot.topperScale, 0.001f)
    }

    @Test
    fun stagedGrowthTimelineUnfoldsStrictlyBottomToTop() {
        val impact = RitualEngine.evaluateTreeGrowthAt(0.03f)
        assertEquals(TreeGrowthBeat.SEED_IMPACT, impact.activeBeat)
        assertTrue(impact.seedImpactRingProgress > 0f)
        assertEquals(0f, impact.trunkScale, 0.0001f)

        val trunkOnly = RitualEngine.evaluateTreeGrowthAt(0.16f)
        assertEquals(TreeGrowthBeat.TRUNK_RISE, trunkOnly.activeBeat)
        assertTrue(trunkOnly.trunkScale > 0.2f)
        assertEquals(0f, trunkOnly.tier1Scale, 0.0001f)

        val midFoliage = RitualEngine.evaluateTreeGrowthAt(0.46f)
        assertEquals(TreeGrowthBeat.FOLIAGE_TIERS_UNFOLD, midFoliage.activeBeat)
        assertTrue(midFoliage.tier1Scale >= 0.99f)
        assertTrue(midFoliage.tier2Scale > midFoliage.tier3Scale)
        assertEquals(0f, midFoliage.tier4Scale, 0.0001f)
        assertEquals(0f, midFoliage.ornamentsScale, 0.0001f)

        val ornamentsStage = RitualEngine.evaluateTreeGrowthAt(0.78f)
        assertEquals(TreeGrowthBeat.ORNAMENTS_AND_LIGHTS, ornamentsStage.activeBeat)
        assertTrue(ornamentsStage.ornamentsScale > 0.3f)
        assertEquals(0f, ornamentsStage.topperScale, 0.0001f)

        val topperStage = RitualEngine.evaluateTreeGrowthAt(0.95f)
        assertEquals(TreeGrowthBeat.TOPPER_STAR_ILLUMINATE, topperStage.activeBeat)
        assertTrue(topperStage.topperScale > 0.5f)
        assertTrue(topperStage.lightsIntensity > 0.6f)
    }

    @Test
    fun replayableInteractionsCycleThemesTriggerFlurryAndAllowCeilingToggleInAct3() {
        val engine = RitualEngine()

        // Fast-forward to Act 3
        engine.replayTreeGrowth()
        repeat(600) { engine.step(1f / 60f) }
        assertEquals(RitualAct.ACT3_TREE_BLOOM, engine.act)

        // Tap sky cycles all 3 moods
        assertEquals(SkyTheme.CHRISTMAS_STARLIGHT_VEIL, engine.cycleSkyTheme())
        assertEquals(SkyTheme.SILENT_MIDNIGHT_CLEAR, engine.cycleSkyTheme())
        assertEquals(SkyTheme.NORDIC_EMERALD_AURORA, engine.cycleSkyTheme())

        // Tap tree cycles lighting theme and launches snow flurry burst
        val nextTreeTheme = engine.onTreeTapped()
        assertEquals(TreeTheme.NORDIC_AURORA_GLOW, nextTreeTheme)
        assertTrue(engine.snowFlurryIntensity >= 0.8f)

        // Snow flurry decays smoothly over time
        repeat(360) { engine.step(1f / 60f) }
        assertEquals(0f, engine.snowFlurryIntensity, 0.001f)

        // Closing the ceiling during Act 3 keeps the grown tree alive
        engine.setTargetCeilingOpen(0f)
        repeat(180) { engine.step(1f / 60f) }
        assertEquals(0f, engine.ceilingOpen, 0.01f)
        assertEquals(RitualAct.ACT3_TREE_BLOOM, engine.act)
        assertEquals(1f, engine.treeGrowthProgress, 0.001f)

        // Full ritual replay returns cleanly to Act 1
        engine.replayFullRitual()
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.treeGrowthProgress, 0.001f)
        assertEquals(0f, engine.starDescentProgress, 0.001f)
    }

    @Test
    fun twoHandSpreadDeltaMapsPhysicalMetersToNormalizedOpenProgress() {
        val engine = RitualEngine()
        engine.applyTwoHandSpreadDelta(RitualEngine.TWO_HAND_FULL_OPEN_SPAN_METERS * 0.5f)
        assertEquals(0.5f, engine.targetCeilingOpen, 0.001f)

        // Manual ceiling height override clamps inside valid room bounds
        engine.setManualCeilingHeightOverride(1.0f)
        assertEquals(CeilingPlacement.MIN_CEILING_HEIGHT_METERS, engine.ceilingPlacement.heightMeters, 0.001f)

        engine.setManualCeilingHeightOverride(9.0f)
        assertEquals(CeilingPlacement.MAX_CEILING_HEIGHT_METERS, engine.ceilingPlacement.heightMeters, 0.001f)
    }

    @Test
    fun toggleFlagsAndPermissionReflectImmediatelyInUiSnapshot() {
        val engine = RitualEngine()
        engine.setSnowEnabled(false)
        engine.setStarlightShaftsEnabled(false)
        engine.setSeamGuideVisible(false)
        engine.setAudioEnabled(false)
        engine.setHudHidden(true)
        engine.setSpatialDataPermissionGranted(true)

        val snap = engine.snapshotUiState()
        assertFalse(snap.snowEnabled)
        assertFalse(snap.starlightShaftsEnabled)
        assertFalse(snap.seamGuideVisible)
        assertFalse(snap.audioEnabled)
        assertTrue(snap.hudHidden)
        assertTrue(snap.spatialDataPermissionGranted)
    }

    @Test
    fun concurrentTrackingAndFrameStepsRemainThreadSafe() {
        val engine = RitualEngine()
        val detector = com.merrychristmas.spatial.spatial.TwoHandGestureDetector()
        val failure = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)

        val threads = listOf(
            Thread {
                runCatching {
                    repeat(500) {
                        engine.step(1f / 60f)
                        engine.snapshotUiState()
                        engine.evaluateStarDescentPose()
                        engine.evaluateTreeGrowth()
                    }
                }.onFailure { failure.compareAndSet(null, it) }
            },
            Thread {
                runCatching {
                    repeat(500) { i ->
                        val sep = 0.10f + (i % 40) * 0.01f
                        val out = detector.update(1.55f, -sep, 1.50f, -0.4f, sep, 1.50f, -0.4f)
                        if (out.separationDeltaMeters != 0f) {
                            engine.applyTwoHandSpreadDelta(out.separationDeltaMeters)
                        }
                    }
                }.onFailure { failure.compareAndSet(null, it) }
            },
            Thread {
                runCatching {
                    repeat(500) { i ->
                        engine.updateHeadHeight(1.50f + (i % 10) * 0.01f)
                        engine.updateDetectedPlanes(2.80f, 5.5f, 5.2f, 0.02f, i % 4)
                        engine.setSnowEnabled(i % 2 == 0)
                        engine.cycleSkyTheme()
                    }
                }.onFailure { failure.compareAndSet(null, it) }
            }
        )

        threads.forEach { it.start() }
        threads.forEach { it.join(5000L) }
        assertEquals(null, failure.get())
        assertTrue(engine.ceilingOpen in 0f..1f)
    }
}
