package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualAudioCue
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeGrowthBeat
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.ui.ControlPanelStateHolder
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RitualEngineTest {

    @Test
    fun startsInClosedCeilingOpeningWithNoAutoOpenAndIntroPromptVisible() {
        val engine = RitualEngine()
        assertFalse("Default engine enables full sky & tree ritual", engine.skyOnlyMode)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.ceilingOpen, 0.0001f)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(0f, engine.reticleRevealAlpha, 0.0001f)

        val initialSnap = engine.snapshotUiState()
        assertTrue(initialSnap.introPromptVisible)
        assertFalse(initialSnap.treeShowcaseReady)

        // Idling for 2 full seconds must NOT auto-open the ceiling
        repeat(120) { engine.step(1f / 60f) }
        assertEquals(0f, engine.ceilingOpen, 0.0001f)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertTrue(engine.snapshotUiState().introPromptVisible)

        // Opening past 0.02f hides the closed-ceiling intro pill
        engine.setTargetCeilingOpen(1f)
        repeat(90) { engine.step(1f / 60f) }
        assertTrue(engine.ceilingOpen > RitualEngine.INTRO_PROMPT_MAX_OPEN)
        assertFalse(engine.snapshotUiState().introPromptVisible)
    }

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
        repeat(570) {
            cues.addAll(engine.step(1f / 60f))
        }
        assertEquals(1f, engine.ceilingOpen, 0.005f)
        assertTrue(cues.contains(RitualAudioCue.SEAL_BREAK))

        // Over-close clamps to 0
        engine.applyCeilingSwipeDelta(-5.0f)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
    }

    @Test
    fun ceilingOpeningGlidesSlowlyAndSmoothlyWithoutOvershoot() {
        val engine = RitualEngine()
        engine.setTargetCeilingOpen(1f)

        var prevOpen = 0f
        var maxVelocity = 0f
        // Simulate 4.0 seconds (240 frames at 60 Hz)
        repeat(240) {
            engine.step(1f / 60f)
            assertTrue("Opening must be monotonically non-decreasing", engine.ceilingOpen >= prevOpen - 1e-6f)
            assertTrue("Opening must never overshoot 1.0", engine.ceilingOpen <= 1f)
            maxVelocity = maxOf(maxVelocity, kotlin.math.abs(engine.ceilingOpenVelocity))
            prevOpen = engine.ceilingOpen
        }
        // Slow ceremonial glide (~8.5s): at 4.0s we are gracefully mid-glide (not already snapped open)
        assertTrue(
            "0 -> 1 glide must take > 4.0s (was ${engine.ceilingOpen} at 4.0s)",
            engine.ceilingOpen in 0.30f..0.65f
        )
        assertTrue(
            "Peak glide speed must stay within cap (${RitualEngine.MAX_CEILING_GLIDE_SPEED})",
            maxVelocity <= RitualEngine.MAX_CEILING_GLIDE_SPEED + 1e-4f
        )

        // Continue to 9.5 seconds total (330 more frames) -> converges smoothly to ~1.0
        repeat(330) {
            engine.step(1f / 60f)
            assertTrue(engine.ceilingOpen >= prevOpen - 1e-6f)
            assertTrue(engine.ceilingOpen <= 1f)
            prevOpen = engine.ceilingOpen
        }
        assertEquals(1f, engine.ceilingOpen, 0.005f)

        // Mirror check when closing 1 -> 0
        engine.setTargetCeilingOpen(0f)
        repeat(240) { engine.step(1f / 60f) }
        assertTrue(
            "1 -> 0 close glide must also take > 4.0s (was ${engine.ceilingOpen} at 4.0s)",
            engine.ceilingOpen in 0.35f..0.70f
        )
        repeat(330) { engine.step(1f / 60f) }
        assertEquals(0f, engine.ceilingOpen, 0.005f)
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
    fun skyOnlyModeNeverEntersTreePlacementOrSpawnsTree() {
        val engine = RitualEngine(skyOnlyMode = true)
        assertTrue(engine.skyOnlyMode)
        assertFalse(engine.constellationsEnabled)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertTrue(engine.snapshotUiState().introPromptVisible)

        val emittedCues = mutableListOf<RitualAudioCue>()
        engine.setTargetCeilingOpen(1f)
        repeat(600) {
            emittedCues.addAll(engine.step(1f / 60f))
        }

        assertEquals(1f, engine.ceilingOpen, 0.005f)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        assertEquals(0f, engine.evaluateHeroTreeGrowth().baseScale, 0.0001f)
        assertTrue(emittedCues.contains(RitualAudioCue.SEAL_BREAK))
        assertFalse(emittedCues.contains(RitualAudioCue.RETICLE_READY))
        assertFalse(emittedCues.contains(RitualAudioCue.TREE_PLACED))
        assertFalse(emittedCues.contains(RitualAudioCue.TRUNK_SPROUT))

        // Replay tree growth and move tree stay safe no-ops in sky-only mode
        engine.replayTreeGrowth()
        engine.beginMoveTree()
        assertFalse(engine.confirmTreePlacement())
        repeat(60) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(0f, engine.treeGrowthProgress, 0.0001f)

        val snap = engine.snapshotUiState()
        assertTrue(snap.skyOnlyMode)
        assertFalse(snap.constellationsEnabled)
        assertFalse(snap.introPromptVisible)
        assertFalse(snap.treeShowcaseReady)
        assertEquals(RitualPhase.CEILING_OPENING, snap.phase)
    }

    @Test
    fun noLeftoverWatchReferencesMaterialImportsOrSantaRuntimeLoadingInMainSources() {
        val candidates = listOf(File("src/main/java"), File("app/src/main/java"))
        val mainJava = candidates.firstOrNull { it.isDirectory }
            ?: error("Could not locate app/src/main/java")
        val forbiddenWatchFiles = listOf(
            "ui/HandWatchDialView.kt",
            "ui/HandWatchSettingsView.kt",
            "spatial/WristWatchTracker.kt"
        )
        for (rel in forbiddenWatchFiles) {
            assertFalse(
                "Watch file must be deleted: $rel",
                File(mainJava, "com/merrychristmas/spatial/$rel").exists()
            )
        }
        val watchRegex = Regex("\\b\\w*watch\\w*\\b", RegexOption.IGNORE_CASE)
        val materialImportRegex = Regex("^\\s*import\\s+(androidx\\.compose\\.material|com\\.google\\.android\\.material|android\\.material)\\b")
        val retiredGlbRegex = Regex("santa|mystery_gift|pico_space_pro", RegexOption.IGNORE_CASE)
        mainJava.walkTopDown().filter { it.isFile && it.extension == "kt" }.forEach { file ->
            file.readLines().forEachIndexed { idx, line ->
                assertFalse(
                    "Forbidden watch reference in ${file.name}:${idx + 1}: $line",
                    watchRegex.containsMatchIn(line)
                )
                assertFalse(
                    "Forbidden Material/Material3 import in ${file.name}:${idx + 1}: $line",
                    materialImportRegex.containsMatchIn(line)
                )
                assertFalse(
                    "Retired Santa/gift/headset reference in ${file.name}:${idx + 1}: $line",
                    retiredGlbRegex.containsMatchIn(line)
                )
            }
        }
        val modelsDir = listOf(File("src/main/assets/models"), File("app/src/main/assets/models"))
            .firstOrNull { it.isDirectory }
            ?: error("Could not locate app/src/main/assets/models")
        listOf(
            "hero_santa.glb",
            "hero_santa_hatless.glb",
            "santa_hat.glb",
            "mystery_gift_base.glb",
            "mystery_gift_lid.glb",
            "pico_space_pro.glb"
        ).forEach { retired ->
            assertFalse(
                "Retired GLB asset must be removed from APK assets: $retired",
                File(modelsDir, retired).exists()
            )
        }
        val sceneCtrl = File(mainJava, "com/merrychristmas/spatial/scene/ChristmasSceneController.kt").readText()
        assertFalse(
            "ChristmasSceneController must never load SNOWFLAKE_CRYSTAL GLB",
            sceneCtrl.contains("SpatialAssetId.SNOWFLAKE_CRYSTAL")
        )
    }

    @Test
    fun fullThreePhaseSkyAndTreeLoopTransitionsCleanlyAndSupportsReplayWithoutBounceBack() {
        val engine = RitualEngine()
        val emittedCues = mutableListOf<RitualAudioCue>()

        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(
            ceilingY = 2.80f,
            ceilingSpanX = 5.0f,
            ceilingSpanZ = 5.0f,
            floorY = 0.0f,
            planeCount = 4
        )

        // Phase 1: User opens sky -> ceiling glides open over 3.5 s, reticle fades in 0.82..0.96,
        // enters CHOOSE_TREE_LOCATION at >= 0.96 with 0.0 s dead hold while gliding to 1.0f
        engine.setTargetCeilingOpen(1f)
        var framesAtHighOpen = 0
        var sawReticleOverlap = false
        for (i in 0 until 720) {
            if (engine.ceilingOpen >= RitualEngine.CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD &&
                engine.phase == RitualPhase.CEILING_OPENING
            ) {
                framesAtHighOpen++
            }
            emittedCues.addAll(engine.step(1f / 60f))
            if (engine.phase == RitualPhase.CEILING_OPENING &&
                engine.ceilingOpen in 0.83f..0.955f &&
                engine.snapshotUiState().reticleRevealAlpha in 0.001f..0.999f
            ) {
                sawReticleOverlap = true
            }
            if (engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) break
        }
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)
        assertEquals(1f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(
            "Should transition with 0.0 s dead hold once reaching 0.96 open (observed ${framesAtHighOpen / 60f}s)",
            0,
            framesAtHighOpen
        )
        assertTrue("Reticle should fade in during 0.82..0.96 ceiling overlap", sawReticleOverlap)
        assertTrue("Ceiling should still smoothly glide the final 0.96..1.0 tail", engine.ceilingOpen < 1f)
        assertEquals(1f, engine.snapshotUiState().reticleRevealAlpha, 0.0001f)
        assertTrue(emittedCues.contains(RitualAudioCue.SEAL_BREAK))
        assertTrue(emittedCues.contains(RitualAudioCue.RETICLE_READY))

        // Let the ceiling finish gliding smoothly to 1.0f while reticle stays 1.0f
        repeat(150) { engine.step(1f / 60f) }
        assertEquals(1f, engine.ceilingOpen, 0.001f)
        assertEquals(1f, engine.snapshotUiState().reticleRevealAlpha, 0.0001f)
        assertEquals(1f, engine.snapshotUiState().snowSwell, 0.0001f)

        // Phase 2: Aim reticle & confirm spot via confirmTreeLocation() (clamped 0.85 m from +2.5 m wall)
        engine.updateReticleTarget(4.5f, -1.6f)
        assertTrue("Reticle must stay >= 0.85 m from +2.5 m wall", engine.reticleTargetX <= 1.651f)
        assertTrue(engine.confirmTreeLocation())
        assertEquals(RitualPhase.TREE_BLOOM, engine.phase)
        assertEquals(RitualAct.ACT3_TREE_BLOOM, engine.act)
        assertTrue(engine.treePlaced)
        assertFalse(engine.snapshotUiState().treeShowcaseReady)
        assertEquals(1.65f, engine.floorPlacement.xMeters, 0.01f)
        assertEquals(-1.60f, engine.floorPlacement.zMeters, 0.01f)
        emittedCues.addAll(engine.step(1f / 60f))
        assertTrue(emittedCues.contains(RitualAudioCue.TREE_PLACED))

        // Phase 3: Hero tree blooms smoothly over ~5.5 s, showcase dock flips on at >= 0.98f,
        // and phase rests serenely in TREE_BLOOM (never transitions to any gift phase)
        var showcaseReadyAt = -1f
        for (i in 1..420) {
            emittedCues.addAll(engine.step(1f / 60f))
            if (showcaseReadyAt < 0f && engine.snapshotUiState().treeShowcaseReady) {
                showcaseReadyAt = engine.heroTreeGrowthProgress
            }
        }
        assertEquals(RitualPhase.TREE_BLOOM, engine.phase)
        assertEquals(1f, engine.heroTreeGrowthProgress, 0.0001f)
        assertTrue("Showcase dock should become ready at >= 0.98f (was $showcaseReadyAt)", showcaseReadyAt in 0.98f..0.995f)
        assertTrue(engine.snapshotUiState().treeShowcaseReady)
        assertTrue(emittedCues.contains(RitualAudioCue.TRUNK_SPROUT))
        assertTrue(emittedCues.contains(RitualAudioCue.TIER_UNFOLD))
        assertTrue(emittedCues.contains(RitualAudioCue.ORNAMENTS_SPARKLE))
        assertTrue(emittedCues.contains(RitualAudioCue.TOPPER_FINALE))

        // Move Tree cleanly re-enters CHOOSE_TREE_LOCATION
        engine.beginMoveTree()
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)
        assertFalse(engine.treePlaced)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        assertFalse(engine.snapshotUiState().treeShowcaseReady)

        // Replay while ceiling is at 1.0f glides closed smoothly WITHOUT bouncing back into CHOOSE_TREE_LOCATION
        engine.replayFullRitual()
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        repeat(570) {
            engine.step(1f / 60f)
            assertEquals("Closing after replay must never bounce back to CHOOSE_TREE_LOCATION", RitualPhase.CEILING_OPENING, engine.phase)
            assertEquals("Reticle must stay hidden while closing after replay", 0f, engine.snapshotUiState().reticleRevealAlpha, 1e-6f)
        }
        assertEquals(0f, engine.ceilingOpen, 0.005f)
        assertTrue("Intro pill should reappear once ceiling closes <= 0.02f", engine.snapshotUiState().introPromptVisible)
    }

    @Test
    fun heroTreeGrowthFollowsExactFourPartStagedWindows() {
        val zero = RitualEngine.evaluateHeroTreeGrowthAt(0f)
        assertEquals(0f, zero.baseScale, 0.0001f)
        assertEquals(0f, zero.foliageScale, 0.0001f)
        assertEquals(0f, zero.decorScale, 0.0001f)
        assertEquals(0f, zero.starScale, 0.0001f)

        // 0.00–0.28: base starts scaling 0.01 -> 1.0 before foliage begins at 0.14
        val earlyBase = RitualEngine.evaluateHeroTreeGrowthAt(0.08f)
        assertTrue(earlyBase.baseScale > 0.01f && earlyBase.baseScale < 1f)
        assertEquals(0f, earlyBase.foliageScale, 0.0001f)
        assertEquals(0f, earlyBase.decorScale, 0.0001f)
        assertEquals(0f, earlyBase.starScale, 0.0001f)

        // 0.14–0.74: foliage grows while decor starts at 0.54
        val midFoliage = RitualEngine.evaluateHeroTreeGrowthAt(0.40f)
        assertEquals(1f, midFoliage.baseScale, 0.001f)
        assertTrue(midFoliage.foliageScale > 0.1f && midFoliage.foliageScale < 1f)
        assertEquals(0f, midFoliage.decorScale, 0.0001f)
        assertEquals(0f, midFoliage.starScale, 0.0001f)

        // 0.54–0.90: decor blooms while star starts at 0.80
        val decorStage = RitualEngine.evaluateHeroTreeGrowthAt(0.70f)
        assertTrue(decorStage.decorScale > 0.1f)
        assertEquals(0f, decorStage.starScale, 0.0001f)

        // 0.80–1.00: star scales & illuminates around the crown
        val starStage = RitualEngine.evaluateHeroTreeGrowthAt(0.92f)
        assertEquals(1f, starStage.decorScale, 0.001f)
        assertTrue(starStage.starScale > 0.2f)
        assertTrue(starStage.lightsIntensity > 0.6f)

        val done = RitualEngine.evaluateHeroTreeGrowthAt(1.0f)
        assertEquals(1f, done.baseScale, 0.001f)
        assertEquals(1f, done.foliageScale, 0.001f)
        assertEquals(1f, done.decorScale, 0.001f)
        assertEquals(1f, done.starScale, 0.001f)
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
    fun replayableInteractionsCycleThemesTriggerFlurryShimmerAndAllowCeilingToggleInAct3() {
        val engine = RitualEngine(skyOnlyMode = false)

        // Fast-forward to TREE_BLOOM
        engine.replayTreeGrowth()
        repeat(600) { engine.step(1f / 60f) }
        assertEquals(RitualPhase.TREE_BLOOM, engine.phase)
        assertEquals(RitualAct.ACT3_TREE_BLOOM, engine.act)

        // Tap sky cycles all 3 moods
        assertEquals(SkyTheme.CHRISTMAS_STARLIGHT_VEIL, engine.cycleSkyTheme())
        assertEquals(SkyTheme.SILENT_MIDNIGHT_CLEAR, engine.cycleSkyTheme())
        assertEquals(SkyTheme.NORDIC_EMERALD_AURORA, engine.cycleSkyTheme())

        // Tap tree cycles lighting theme, launches snow flurry burst & sparkle shimmer
        val nextTreeTheme = engine.onTreeTapped()
        assertEquals(TreeTheme.NORDIC_AURORA_GLOW, nextTreeTheme)
        assertTrue(engine.snowFlurryIntensity >= 0.8f)
        assertEquals(1f, engine.treeShimmerIntensity, 0.0001f)

        // Snow flurry and shimmer decay smoothly over time
        repeat(360) { engine.step(1f / 60f) }
        assertEquals(0f, engine.snowFlurryIntensity, 0.001f)
        assertEquals(0f, engine.treeShimmerIntensity, 0.001f)

        // Closing the ceiling during TREE_BLOOM keeps the grown tree alive
        engine.setTargetCeilingOpen(0f)
        repeat(570) { engine.step(1f / 60f) }
        assertEquals(0f, engine.ceilingOpen, 0.01f)
        assertEquals(RitualPhase.TREE_BLOOM, engine.phase)
        assertEquals(1f, engine.treeGrowthProgress, 0.001f)
        assertFalse("Intro pill stays hidden when closing ceiling during TREE_BLOOM", engine.snapshotUiState().introPromptVisible)

        // Full ritual replay returns cleanly to CEILING_OPENING
        engine.replayFullRitual()
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.treeGrowthProgress, 0.001f)
        assertEquals(0f, engine.starDescentProgress, 0.001f)
    }

    @Test
    fun twoHandSpreadDeltaMapsPhysicalMetersToNormalizedOpenProgress() {
        val engine = RitualEngine()
        // Left-to-right swipe (+) opens; right-to-left swipe (-) closes
        engine.applyCeilingSwipeMeters(RitualEngine.TWO_HAND_FULL_OPEN_SPAN_METERS * 0.5f)
        assertEquals(0.5f, engine.targetCeilingOpen, 0.001f)

        engine.applyCeilingSwipeMeters(-RitualEngine.TWO_HAND_FULL_OPEN_SPAN_METERS * 0.25f)
        assertEquals(0.25f, engine.targetCeilingOpen, 0.001f)

        // Manual ceiling height override clamps inside valid room bounds
        engine.setManualCeilingHeightOverride(1.0f)
        assertEquals(CeilingPlacement.MIN_CEILING_HEIGHT_METERS, engine.ceilingPlacement.heightMeters, 0.001f)

        engine.setManualCeilingHeightOverride(9.0f)
        assertEquals(CeilingPlacement.MAX_CEILING_HEIGHT_METERS, engine.ceilingPlacement.heightMeters, 0.001f)
    }

    @Test
    fun launchForwardLocksOnceOnFirstValidHmdPoseAndNeverChangesOnHeadTurns() {
        val engine = RitualEngine()
        assertFalse(engine.launchForwardLocked)

        // Pose without a valid horizontal forward (e.g. looking straight up) does NOT lock prematurely
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = 0f)
        assertFalse(engine.launchForwardLocked)

        // First valid HMD pose: user enters facing +Z -> launch forward locks ONCE
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = 1f)
        assertTrue(engine.launchForwardLocked)
        engine.updateDetectedPlanes(
            ceilingY = 2.80f,
            ceilingSpanX = 4.60f,
            ceilingSpanZ = 3.80f,
            floorY = 0.0f,
            planeCount = 4,
            ceilingYawDegrees = 0f
        )
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
        assertEquals(4.60f, engine.ceilingPlacement.widthMeters, 0.01f)
        assertEquals(3.80f, engine.ceilingPlacement.depthMeters, 0.01f)

        // While CLOSED, turning head never shifts the swipe start side
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = -1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        // Re-anchoring or replaying also keeps the launch swipe direction locked
        engine.reanchorTreeToUser()
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        engine.setTargetCeilingOpen(0.6f)
        repeat(60) { engine.step(1f / 60f) }
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        engine.replayFullRitual()
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
    }

    @Test
    fun toggleFlagsAndDiscretePanelFilterBehaveCleanly() {
        val engine = RitualEngine()
        assertFalse(engine.snapshotUiState().constellationsEnabled)

        engine.setConstellationsEnabled(true)
        assertTrue(engine.snapshotUiState().constellationsEnabled)

        engine.setConstellationsEnabled(false)
        engine.setSnowEnabled(false)
        engine.setAudioEnabled(false)
        engine.setHudHidden(true)
        engine.setSpatialDataPermissionGranted(true)

        val snap = engine.snapshotUiState()
        assertFalse(snap.constellationsEnabled)
        assertFalse(snap.snowEnabled)
        assertFalse(snap.audioEnabled)
        assertTrue(snap.hudHidden)
        assertTrue(snap.spatialDataPermissionGranted)

        val base = RitualUiState(phase = RitualPhase.CEILING_OPENING, ceilingOpenProgress = 0.0f)
        assertTrue(ControlPanelStateHolder.hasDiscretePanelChange(base, base.copy(introPromptVisible = false)))
        assertTrue(ControlPanelStateHolder.hasDiscretePanelChange(base, base.copy(treeShowcaseReady = true)))
        assertFalse(
            ControlPanelStateHolder.hasDiscretePanelChange(
                base,
                base.copy(ceilingOpenProgress = 0.015f, snowSwell = 0.25f, reticleRevealAlpha = 0.5f, treeGrowthProgress = 0.7f)
            )
        )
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

    @Test
    fun smootherstepIsC2SmoothMonotonicBoundedAndHandlesNonFiniteInputs() {
        assertEquals(0f, RitualEngine.smootherstep(-1f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstep(0f), 1e-6f)
        assertEquals(0.5f, RitualEngine.smootherstep(0.5f), 1e-6f)
        assertEquals(1f, RitualEngine.smootherstep(1f), 1e-6f)
        assertEquals(1f, RitualEngine.smootherstep(2f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstep(Float.NaN), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstep(Float.NEGATIVE_INFINITY), 1e-6f)
        assertEquals(1f, RitualEngine.smootherstep(Float.POSITIVE_INFINITY), 1e-6f)

        // Exact quintic 6t^5 - 15t^4 + 10t^3 at t = 0.25 and t = 0.75
        assertEquals(0.103515625f, RitualEngine.smootherstep(0.25f), 1e-6f)
        assertEquals(0.896484375f, RitualEngine.smootherstep(0.75f), 1e-6f)

        // Zero first and second derivatives at endpoints (C2 continuity)
        assertEquals(0f, RitualEngine.smootherstepDerivative(0f), 1e-6f)
        assertEquals(1.875f, RitualEngine.smootherstepDerivative(0.5f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstepDerivative(1f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstepSecondDerivative(0f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstepSecondDerivative(0.5f), 1e-6f)
        assertEquals(0f, RitualEngine.smootherstepSecondDerivative(1f), 1e-6f)

        var prev = -1f
        var prevSlope = 0f
        val samples = 200
        for (i in 0..samples) {
            val t = i.toFloat() / samples
            val y = RitualEngine.smootherstep(t)
            val sym = RitualEngine.smootherstep(1f - t)
            assertTrue("smootherstep must be in [0, 1] at t=$t", y in 0f..1f)
            assertTrue("smootherstep must be monotonic non-decreasing at t=$t", y >= prev - 1e-6f)
            assertEquals("smootherstep must be symmetric at t=$t", 1f, y + sym, 1e-5f)
            val slope = RitualEngine.smootherstepDerivative(t)
            assertTrue("Derivative must vary continuously", kotlin.math.abs(slope - prevSlope) < 0.04f)
            prev = y
            prevSlope = slope
        }
    }

    @Test
    fun noDeadAirPauseBetweenCeilingGlideAndTreeBloom() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(2.80f, 5.0f, 5.0f, 0.0f, 4)

        val dt = 1f / 60f
        engine.setTargetCeilingOpen(1f)
        var prevVel = 0f
        var maxVelJump = 0f
        var chooseTreeTime = -1f
        var fullOpenTime = -1f
        for (frame in 1..600) {
            engine.step(dt)
            val t = frame * dt
            val vel = engine.ceilingOpenVelocity
            maxVelJump = maxOf(maxVelJump, kotlin.math.abs(vel - prevVel))
            prevVel = vel
            if (chooseTreeTime < 0f && engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) {
                chooseTreeTime = t
                assertTrue(
                    "Ceiling should still be finishing 0.96..1.0 glide on entry (was ${engine.ceilingOpen})",
                    engine.ceilingOpen in 0.96f..0.995f
                )
            }
            if (fullOpenTime < 0f && engine.ceilingOpen >= 0.9995f) {
                fullOpenTime = t
                break
            }
        }
        assertTrue("Total glide should stay in slow 8.0..8.8 s range (was $fullOpenTime)", fullOpenTime in 8.0f..8.8f)
        assertTrue(
            "CHOOSE_TREE_LOCATION should enter before full open with overlap (tail=${fullOpenTime - chooseTreeTime})",
            fullOpenTime - chooseTreeTime in 0.70f..2.20f
        )
        assertTrue("Ceiling glide velocity must remain smooth with no kink (maxJump=$maxVelJump)", maxVelJump < 0.025f)

        // Confirm tree -> ~5.5 s bloom finishes cleanly in TREE_BLOOM
        assertTrue(engine.confirmTreeLocation(0f, -1.8f))
        var bloomDoneTime = -1f
        for (frame in 1..420) {
            engine.step(dt)
            val t = frame * dt
            if (bloomDoneTime < 0f && engine.heroTreeGrowthProgress >= 0.9995f) {
                bloomDoneTime = t
                break
            }
        }
        assertTrue("Tree bloom should finish around 5.5 s (was $bloomDoneTime)", bloomDoneTime in 5.35f..5.65f)
        assertEquals(RitualPhase.TREE_BLOOM, engine.phase)
        assertEquals(1f, engine.heroTreeGrowthProgress, 0.0001f)
    }

    @Test
    fun snowSwellFollowsSmootherstepFrom012To100AndZeroesWhenDisabled() {
        assertEquals(0f, RitualEngine.computeSnowSwell(0f), 1e-6f)
        assertEquals(0f, RitualEngine.computeSnowSwell(0.119f), 1e-6f)
        assertEquals(0f, RitualEngine.computeSnowSwell(0.12f), 1e-6f)
        assertEquals(0.5f, RitualEngine.computeSnowSwell(0.56f), 1e-5f)
        assertEquals(1f, RitualEngine.computeSnowSwell(1.0f), 1e-6f)
        assertEquals(0f, RitualEngine.computeSnowSwell(0.75f, snowEnabled = false), 1e-6f)
        assertEquals(0f, RitualEngine.computeSnowSwell(Float.NaN, snowEnabled = true), 1e-6f)

        val engine = RitualEngine()
        assertEquals(0f, engine.snapshotUiState().snowSwell, 1e-6f)
        engine.setTargetCeilingOpen(1f)
        var prevSwell = 0f
        repeat(540) {
            engine.step(1f / 60f)
            val snap = engine.snapshotUiState()
            val expected = RitualEngine.computeSnowSwell(snap.ceilingOpenProgress, snap.snowEnabled)
            assertEquals(expected, snap.snowSwell, 1e-5f)
            assertEquals(expected, engine.snowSwell, 1e-5f)
            assertTrue("snowSwell must be monotonic non-decreasing while opening", snap.snowSwell >= prevSwell - 1e-6f)
            if (snap.ceilingOpenProgress <= 0.12f) {
                assertEquals(0f, snap.snowSwell, 1e-6f)
            }
            prevSwell = snap.snowSwell
        }
        assertEquals(1f, engine.snapshotUiState().snowSwell, 1e-5f)

        // Disabling snow zeroes snowSwell immediately on next snapshot
        engine.setSnowEnabled(false)
        assertEquals(0f, engine.snapshotUiState().snowSwell, 1e-6f)
        assertEquals(0f, engine.snowSwell, 1e-6f)
        engine.setSnowEnabled(true)
        assertEquals(1f, engine.snapshotUiState().snowSwell, 1e-5f)
    }

    @Test
    fun reticleRevealAlphaOverlapsCeilingOpeningStaysOneWhileChoosingAndFadesAfterPlanting() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(2.80f, 5.0f, 5.0f, 0.0f, 4)
        assertEquals(0f, engine.snapshotUiState().reticleRevealAlpha, 1e-6f)

        engine.setTargetCeilingOpen(1f)
        val dt = 1f / 60f
        var prevAlpha = 0f
        var overlapFrames = 0
        var sessionAtReveal = -1
        for (i in 0 until 600) {
            engine.step(dt)
            val snap = engine.snapshotUiState()
            if (snap.phase == RitualPhase.CEILING_OPENING) {
                if (snap.ceilingOpenProgress < RitualEngine.RETICLE_REVEAL_START_OPEN) {
                    assertEquals(0f, snap.reticleRevealAlpha, 1e-6f)
                } else {
                    if (sessionAtReveal < 0) sessionAtReveal = engine.reticleSessionId
                    assertEquals("Reticle session must stay stable during fade-in", sessionAtReveal, engine.reticleSessionId)
                    assertTrue(
                        "reticleRevealAlpha must increase smoothly during 0.82..0.96",
                        snap.reticleRevealAlpha >= prevAlpha - 1e-6f
                    )
                    if (snap.reticleRevealAlpha in 0.001f..0.999f) overlapFrames++
                    prevAlpha = snap.reticleRevealAlpha
                }
            } else if (snap.phase == RitualPhase.CHOOSE_TREE_LOCATION) {
                assertEquals("Reticle session must not re-seed/jump at 0.96 transition", sessionAtReveal, engine.reticleSessionId)
                assertEquals(1f, snap.reticleRevealAlpha, 1e-6f)
                break
            }
        }
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)
        assertTrue("Overlap ramp should span ~1.0 s (frames=$overlapFrames)", overlapFrames in 40..90)

        // Remains 1.0f while choosing tree location as ceiling finishes gliding to 1.0f
        repeat(150) {
            engine.step(dt)
            assertEquals(1f, engine.snapshotUiState().reticleRevealAlpha, 1e-6f)
        }
        assertEquals(1f, engine.ceilingOpen, 0.001f)

        // After planting, fades smoothly 1 -> 0 over ~0.50 s without abrupt pop
        assertTrue(engine.confirmTreeLocation(0f, -1.8f))
        assertEquals(1f, engine.snapshotUiState().reticleRevealAlpha, 1e-6f)
        var prevFade = 1f
        repeat(15) { // 0.25 s
            engine.step(dt)
            val a = engine.snapshotUiState().reticleRevealAlpha
            assertTrue("reticleRevealAlpha must decrease monotonically after planting", a <= prevFade + 1e-6f)
            prevFade = a
        }
        assertEquals(0.5f, engine.snapshotUiState().reticleRevealAlpha, 0.03f)
        repeat(20) { engine.step(dt) } // >= 0.50 s total
        assertEquals(0f, engine.snapshotUiState().reticleRevealAlpha, 1e-6f)

        // Sky-only mode always keeps reticleRevealAlpha == 0f
        val skyOnly = RitualEngine(skyOnlyMode = true)
        skyOnly.setTargetCeilingOpen(1f)
        repeat(240) {
            skyOnly.step(dt)
            assertEquals(0f, skyOnly.snapshotUiState().reticleRevealAlpha, 1e-6f)
        }
    }

    @Test
    fun reticleAimAndMidGlideReversalAreSmoothlyDampedWithoutPops() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(2.80f, 5.0f, 5.0f, 0.0f, 4)

        engine.setTargetCeilingOpen(1f)
        for (i in 0 until 600) {
            engine.step(1f / 60f)
            if (engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) break
        }
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)

        // 1. Reticle aim exponential damping
        val startX = engine.reticleTargetX
        engine.updateReticleTarget(startX + 1.20f, -1.6f)
        assertEquals("Reticle must not teleport before step()", startX, engine.reticleTargetX, 1e-5f)
        var prevRetX = startX
        repeat(40) {
            engine.step(1f / 60f)
            assertTrue("Reticle must move monotonically toward desired X", engine.reticleTargetX >= prevRetX - 1e-5f)
            assertTrue("Reticle must not overshoot desired X", engine.reticleTargetX <= startX + 1.201f)
            prevRetX = engine.reticleTargetX
        }
        assertEquals(startX + 1.20f, engine.reticleTargetX, 0.01f)

        // 2. Ceiling mid-glide reversal preserves smooth velocity without overshooting [0, 1]
        val rev = RitualEngine(skyOnlyMode = true)
        rev.setTargetCeilingOpen(1f)
        repeat(240) { rev.step(1f / 60f) } // mid-glide
        val velBeforeReverse = rev.ceilingOpenVelocity
        assertTrue(velBeforeReverse > 0.15f)
        rev.setTargetCeilingOpen(0f)
        rev.step(1f / 60f)
        assertTrue(
            "Reversal must not cause an instant velocity jump (before=$velBeforeReverse, after=${rev.ceilingOpenVelocity})",
            kotlin.math.abs(rev.ceilingOpenVelocity - velBeforeReverse) < 0.05f
        )
        repeat(540) {
            rev.step(1f / 60f)
            assertTrue(rev.ceilingOpen in 0f..1f)
        }
        assertEquals(0f, rev.ceilingOpen, 0.005f)
    }

    @Test
    fun dtSpikesAndNonFiniteInputsNeverPoisonEngineState() {
        val engine = RitualEngine()
        engine.setTargetCeilingOpen(Float.NaN)
        engine.setTargetCeilingOpen(Float.POSITIVE_INFINITY)
        assertEquals(0f, engine.targetCeilingOpen, 1e-6f)

        engine.setTargetCeilingOpen(1f)
        engine.step(Float.NaN)
        engine.step(Float.POSITIVE_INFINITY)
        engine.step(Float.NEGATIVE_INFINITY)
        engine.step(-0.5f)
        engine.step(0f)
        assertEquals(0f, engine.elapsedSeconds, 1e-6f)
        assertEquals(0f, engine.ceilingOpen, 1e-6f)

        // Huge dt spike must clamp to MAX_DT_SECONDS
        engine.step(10.0f)
        assertEquals(RitualEngine.MAX_DT_SECONDS, engine.elapsedSeconds, 1e-6f)
        assertTrue(engine.ceilingOpen.isFinite() && engine.ceilingOpen in 0f..0.05f)
        assertTrue(engine.ceilingOpenVelocity.isFinite())

        engine.triggerSnowFlurry(Float.NaN)
        engine.setManualCeilingHeightOverride(Float.NaN)
        engine.setManualTreeDistance(Float.NaN)
        engine.updateDetectedPlanes(Float.NaN, Float.NaN, Float.NaN, Float.NaN, 1)
        val snap = engine.snapshotUiState()
        assertTrue(snap.snowFlurryIntensity.isFinite())
        assertTrue(snap.snowSwell.isFinite())
        assertTrue(snap.reticleRevealAlpha.isFinite())
        assertTrue(snap.ceilingPlacement.heightMeters.isFinite())
        assertTrue(snap.treeDistanceMeters.isFinite())

        val badTree = RitualEngine.evaluateHeroTreeGrowthAt(Float.NaN, Float.NaN)
        assertEquals(0f, badTree.baseScale, 1e-6f)
    }
}
