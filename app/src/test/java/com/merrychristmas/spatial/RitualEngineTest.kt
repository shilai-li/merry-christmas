package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualAudioCue
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.SantaHatState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeGrowthBeat
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.spatial.MINI_SANTA_BELOW_HEAD_METERS
import com.merrychristmas.spatial.spatial.MINI_SANTA_DISTANCE_AHEAD_METERS
import com.merrychristmas.spatial.spatial.MINI_SANTA_SCALE
import com.merrychristmas.spatial.spatial.SANTA_HAT_REST_BELOW_HEAD_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_REST_CLOSER_OFFSET_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_REST_RIGHT_OFFSET_METERS
import com.merrychristmas.spatial.spatial.Vec3
import java.io.File
import kotlin.math.sqrt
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
        repeat(270) {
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
        // Simulate 1.5 seconds (90 frames at 60 Hz)
        repeat(90) {
            engine.step(1f / 60f)
            assertTrue("Opening must be monotonically non-decreasing", engine.ceilingOpen >= prevOpen - 1e-6f)
            assertTrue("Opening must never overshoot 1.0", engine.ceilingOpen <= 1f)
            maxVelocity = maxOf(maxVelocity, kotlin.math.abs(engine.ceilingOpenVelocity))
            prevOpen = engine.ceilingOpen
        }
        // Slower ceremonial glide: at 1.5s we are gracefully mid-glide (not already snapped open)
        assertTrue(
            "0 -> 1 glide must take > 1.5s (was ${engine.ceilingOpen} at 1.5s)",
            engine.ceilingOpen in 0.35f..0.80f
        )
        assertTrue(
            "Peak glide speed must stay within cap (${RitualEngine.MAX_CEILING_GLIDE_SPEED})",
            maxVelocity <= RitualEngine.MAX_CEILING_GLIDE_SPEED + 1e-4f
        )

        // Continue to 4.5 seconds total (180 more frames) -> converges smoothly to ~1.0
        repeat(180) {
            engine.step(1f / 60f)
            assertTrue(engine.ceilingOpen >= prevOpen - 1e-6f)
            assertTrue(engine.ceilingOpen <= 1f)
            prevOpen = engine.ceilingOpen
        }
        assertEquals(1f, engine.ceilingOpen, 0.005f)

        // Mirror check when closing 1 -> 0
        engine.setTargetCeilingOpen(0f)
        repeat(90) { engine.step(1f / 60f) }
        assertTrue(
            "1 -> 0 close glide must also take > 1.5s (was ${engine.ceilingOpen} at 1.5s)",
            engine.ceilingOpen in 0.20f..0.65f
        )
        repeat(180) { engine.step(1f / 60f) }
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
    fun skyOnlyModeNeverEntersTreePlacementOrSpawnsFinale() {
        val engine = RitualEngine(skyOnlyMode = true)
        assertTrue(engine.skyOnlyMode)
        assertTrue(engine.constellationsEnabled)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)

        val emittedCues = mutableListOf<RitualAudioCue>()
        engine.setTargetCeilingOpen(1f)
        repeat(600) {
            emittedCues.addAll(engine.step(1f / 60f))
        }

        assertEquals(1f, engine.ceilingOpen, 0.005f)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        assertFalse(engine.evaluateSantaAnimation().visible)
        assertFalse(engine.evaluateGiftReveal().giftVisible)
        assertEquals(0f, engine.evaluateHeroTreeGrowth().baseScale, 0.0001f)
        assertTrue(emittedCues.contains(RitualAudioCue.SEAL_BREAK))
        assertFalse(emittedCues.contains(RitualAudioCue.RETICLE_READY))
        assertFalse(emittedCues.contains(RitualAudioCue.TREE_PLACED))
        assertFalse(emittedCues.contains(RitualAudioCue.TRUNK_SPROUT))

        // Replay tree growth and move tree stay safe no-ops in sky-only mode
        engine.replayTreeGrowth()
        engine.beginMoveTree()
        assertFalse(engine.confirmTreePlacement())
        assertFalse(engine.openMysteryGift())
        repeat(60) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(0f, engine.treeGrowthProgress, 0.0001f)

        val snap = engine.snapshotUiState()
        assertTrue(snap.skyOnlyMode)
        assertTrue(snap.constellationsEnabled)
        assertEquals(RitualPhase.CEILING_OPENING, snap.phase)
    }

    @Test
    fun startsInPutOnSantaHatWithClosedCeilingLockedMiniSantaAndRestHat() {
        val engine = RitualEngine()
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)
        assertEquals(RitualAct.ACT1_CEILING_SKY, engine.act)
        assertEquals(0f, engine.ceilingOpen, 0.0001f)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(SantaHatState.FLOATING_REST, engine.hatState)
        assertTrue(engine.evaluateSantaAnimation().visible)
        assertFalse(engine.evaluateSantaAnimation().blessingVisible)

        // First valid HMD pose locks mini Santa once at ~0.90 m ahead, headY - 0.34 m
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        assertTrue(engine.miniSantaAnchorLocked)
        val anchor = engine.getMiniSantaAnchorPosition()
        assertEquals(0f, anchor.x, 0.001f)
        assertEquals(1.55f - MINI_SANTA_BELOW_HEAD_METERS, anchor.y, 0.001f)
        assertEquals(-MINI_SANTA_DISTANCE_AHEAD_METERS, anchor.z, 0.001f)

        val hatRest = engine.getHatRestPosition()
        assertEquals(SANTA_HAT_REST_RIGHT_OFFSET_METERS, hatRest.x, 0.001f)
        assertEquals(1.55f - SANTA_HAT_REST_BELOW_HEAD_METERS, hatRest.y, 0.001f)
        assertEquals(
            -(MINI_SANTA_DISTANCE_AHEAD_METERS - SANTA_HAT_REST_CLOSER_OFFSET_METERS),
            hatRest.z,
            0.001f
        )

        val hatSnap = engine.evaluateSantaHat()
        assertTrue(hatSnap.visible)
        assertTrue(hatSnap.showTargetHalo)
        assertTrue(hatSnap.showHatHalo)
        assertEquals(MINI_SANTA_SCALE, hatSnap.scale, 0.0001f)

        // Turning head around must NOT slide mini Santa away while user reaches for the hat
        engine.updateHeadPose(0.15f, 1.55f, 0.10f, forwardX = 1f, forwardZ = 0f)
        assertEquals(anchor, engine.getMiniSantaAnchorPosition())
        assertEquals(hatRest, engine.getHatRestPosition())
    }

    @Test
    fun draggingHatFarAwayAndReleasingSpringsBackToRestInPutOnSantaHat() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        val rest = engine.getHatRestPosition()

        assertTrue(engine.beginHatDrag())
        assertEquals(SantaHatState.DRAGGING, engine.hatState)

        // Drag far to the right, well outside the 0.28 m release snap radius
        assertFalse(engine.applyHatDragDeltaMeters(Vec3(0.45f, -0.10f, 0.05f)))
        assertFalse(engine.applyHatDragDeltaMeters(Vec3(0.40f, 0.0f, 0.0f)))
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)

        // Release -> RETURNING, never transitions out of PUT_ON_SANTA_HAT
        assertFalse(engine.endHatDrag())
        assertEquals(SantaHatState.RETURNING, engine.hatState)
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)

        // Step simulation -> springs cleanly back to FLOATING_REST at rest spot
        repeat(180) { engine.step(1f / 60f) }
        assertEquals(SantaHatState.FLOATING_REST, engine.hatState)
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        val pos = engine.evaluateSantaHat().worldPosition
        val dist = sqrt(
            (pos.x - rest.x) * (pos.x - rest.x) +
                (pos.y - rest.y) * (pos.y - rest.y) +
                (pos.z - rest.z) * (pos.z - rest.z)
        )
        assertTrue("Hat should return to rest offset (dist=$dist)", dist <= 0.03f)
    }

    @Test
    fun draggingHatWithinSnapThresholdAndTapFallbackTransitionToCeilingOpening() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        val target = engine.evaluateSantaHat().targetHeadWorldPos
        val rest = engine.getHatRestPosition()

        assertTrue(engine.beginHatDrag())
        // Move straight within < 0.18 m snap threshold in two smooth steps
        val delta = target - rest
        assertFalse(engine.applyHatDragDeltaMeters(delta * 0.45f))
        assertTrue(engine.evaluateSantaHat().proximityToHead > 0.2f)
        assertTrue(engine.applyHatDragDeltaMeters(delta * 0.45f))

        assertEquals(SantaHatState.SNAPPED, engine.hatState)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        val snapCues = engine.step(1f / 60f)
        assertTrue(snapCues.contains(RitualAudioCue.HAT_SNAP_CHIME))
        assertFalse(engine.evaluateSantaHat().showTargetHalo)

        // After ~0.8 s celebration hop, targetCeilingOpen flips to 1f automatically
        repeat(55) { engine.step(1f / 60f) }
        assertEquals(1f, engine.targetCeilingOpen, 0.0001f)
        assertTrue(engine.ceilingOpen > 0f)

        // Tap fallback flies the hat in an arc onto mini Santa's head over ~0.65 s
        val tapEngine = RitualEngine()
        tapEngine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        assertTrue(tapEngine.onSantaHatTapped())
        assertEquals(SantaHatState.FLYING_TO_HEAD, tapEngine.hatState)
        repeat(45) { tapEngine.step(1f / 60f) }
        assertEquals(SantaHatState.SNAPPED, tapEngine.hatState)
        assertEquals(RitualPhase.CEILING_OPENING, tapEngine.phase)
        repeat(55) { tapEngine.step(1f / 60f) }
        assertEquals(1f, tapEngine.targetCeilingOpen, 0.0001f)

        // Release-snap test: releasing at ~0.22 m (between 0.18 m and 0.28 m) snaps on release
        val relEngine = RitualEngine()
        relEngine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        val relTarget = relEngine.evaluateSantaHat().targetHeadWorldPos
        assertTrue(relEngine.beginHatDrag())
        assertFalse(relEngine.updateHatDirectPinchPosition(Vec3(relTarget.x + 0.22f, relTarget.y, relTarget.z)))
        assertEquals(SantaHatState.DRAGGING, relEngine.hatState)
        assertTrue(relEngine.endHatDrag())
        assertEquals(SantaHatState.SNAPPED, relEngine.hatState)
        assertEquals(RitualPhase.CEILING_OPENING, relEngine.phase)
    }

    @Test
    fun noLeftoverWatchReferencesOrMaterialImportsInMainSources() {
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
        val materialImportRegex = Regex("^\\s*import\\s+(androidx\\.compose\\.material|com\\.google\\.android\\.material)\\b")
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
            }
        }
    }

    @Test
    fun fullDiegeticRitualLoopTransitionsEmitsCuesAndSupportsMoveAndReplay() {
        val engine = RitualEngine()
        assertFalse("Default engine enables full diegetic ritual", engine.skyOnlyMode)
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)
        val emittedCues = mutableListOf<RitualAudioCue>()

        // Beat 0: Snap floating hat onto mini Santa's head -> CEILING_OPENING
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(
            ceilingY = 2.80f,
            ceilingSpanX = 5.0f,
            ceilingSpanZ = 5.0f,
            floorY = 0.0f,
            planeCount = 4
        )
        assertTrue(engine.beginHatDrag())
        assertTrue(engine.updateHatDirectPinchPosition(engine.evaluateSantaHat().targetHeadWorldPos))
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)
        assertEquals(SantaHatState.SNAPPED, engine.hatState)

        // Beat 1: Celebration hop (~0.8 s) -> ceiling opens >= 0.96f + 1.5 s pause -> CHOOSE_TREE_LOCATION
        var framesAtHighOpen = 0
        for (i in 0 until 720) {
            if (engine.ceilingOpen >= RitualEngine.CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD &&
                engine.phase == RitualPhase.CEILING_OPENING
            ) {
                framesAtHighOpen++
            }
            emittedCues.addAll(engine.step(1f / 60f))
            if (engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) break
        }
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)
        assertEquals(1f, engine.targetCeilingOpen, 0.0001f)
        assertTrue(
            "Should pause ~1.5 s after reaching 0.96 open (observed ${framesAtHighOpen / 60f}s)",
            framesAtHighOpen >= 85
        )
        assertTrue(emittedCues.contains(RitualAudioCue.HAT_SNAP_CHIME))
        assertTrue(emittedCues.contains(RitualAudioCue.SEAL_BREAK))
        assertTrue(emittedCues.contains(RitualAudioCue.RETICLE_READY))

        // Beat 2: Aim reticle & confirm spot via confirmTreeLocation() (clamped 0.85 m from +2.5 m wall)
        engine.updateReticleTarget(4.5f, -1.6f)
        assertTrue("Reticle must stay >= 0.85 m from +2.5 m wall", engine.reticleTargetX <= 1.651f)
        assertFalse(engine.openMysteryGift())
        assertTrue(engine.confirmTreeLocation())
        assertEquals(RitualPhase.SANTA_HOVER_TREE_GROW, engine.phase)
        assertTrue(engine.treePlaced)
        assertEquals(1.65f, engine.floorPlacement.xMeters, 0.01f)
        assertEquals(-1.60f, engine.floorPlacement.zMeters, 0.01f)
        emittedCues.addAll(engine.step(1f / 60f))
        assertTrue(emittedCues.contains(RitualAudioCue.TREE_PLACED))

        // Beat 3: Santa descends over ~3.2s, hero tree grows over ~6.5s, waits ~2.5s -> MYSTERY_GIFT_READY
        repeat(220) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertTrue("Santa arrives after ~3.2s", engine.santaArrivalProgress >= 0.99f)
        assertTrue(engine.evaluateSantaAnimation().blessingVisible)
        assertTrue(emittedCues.contains(RitualAudioCue.SANTA_BLESSING))
        assertEquals(RitualPhase.SANTA_HOVER_TREE_GROW, engine.phase)

        for (i in 0 until 420) {
            emittedCues.addAll(engine.step(1f / 60f))
            if (engine.phase == RitualPhase.MYSTERY_GIFT_READY) break
        }
        assertEquals(RitualPhase.MYSTERY_GIFT_READY, engine.phase)
        assertEquals(1f, engine.heroTreeGrowthProgress, 0.001f)
        assertTrue(emittedCues.contains(RitualAudioCue.TRUNK_SPROUT))
        assertTrue(emittedCues.contains(RitualAudioCue.TIER_UNFOLD))
        assertTrue(emittedCues.contains(RitualAudioCue.ORNAMENTS_SPARKLE))
        assertTrue(emittedCues.contains(RitualAudioCue.TOPPER_FINALE))

        // Beat 4a: Gift drifts from Santa to user over ~2.0s
        repeat(140) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertEquals(1f, engine.giftDriftProgress, 0.001f)
        assertTrue(engine.snapshotUiState().isGiftReadyToOpen)
        assertTrue(emittedCues.contains(RitualAudioCue.GIFT_APPEARED))
        val sealedGift = engine.evaluateGiftReveal()
        assertTrue(sealedGift.giftVisible)
        assertTrue(sealedGift.lidVisible)
        assertFalse(sealedGift.headsetVisible)

        // Beat 4b: Open Mystery Gift -> lid lifts/tilts/fades & PICO Space Pro rises + spins
        assertTrue(engine.openMysteryGift())
        assertEquals(RitualPhase.GIFT_OPENED_PICO, engine.phase)
        repeat(100) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertTrue(emittedCues.contains(RitualAudioCue.GIFT_OPENED))
        val openedGift = engine.evaluateGiftReveal(baseRimYMeters = 0.1905f)
        assertEquals(1f, openedGift.openProgress, 0.001f)
        assertEquals(0.32f, openedGift.lidLiftMeters, 0.002f)
        assertEquals(32f, openedGift.lidTiltDegrees, 0.2f)
        assertEquals(0f, openedGift.lidOpacity, 0.01f)
        assertFalse(openedGift.lidVisible)
        assertTrue(openedGift.headsetVisible)
        assertEquals(0.1905f + 0.28f, openedGift.headsetRiseMeters, 0.005f)
        assertEquals(1.25f, openedGift.headsetScale, 0.01f)

        // Tapping headset applies joyful spin impulse & chime
        val yawBeforeTap = engine.headsetSpinAngleDegrees
        assertTrue(engine.onHeadsetTapped())
        repeat(10) { emittedCues.addAll(engine.step(1f / 60f)) }
        assertTrue(emittedCues.contains(RitualAudioCue.HEADSET_SPIN_CHIME))
        val yawDelta = (engine.headsetSpinAngleDegrees - yawBeforeTap + 360f) % 360f
        assertTrue("Tap spin impulse must noticeably rotate headset (delta=$yawDelta)", yawDelta > 18f)

        // Move Tree cleanly re-enters CHOOSE_TREE_LOCATION
        engine.beginMoveTree()
        assertEquals(RitualPhase.CHOOSE_TREE_LOCATION, engine.phase)
        assertFalse(engine.treePlaced)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        assertFalse(engine.evaluateGiftReveal().giftVisible)

        // Replay Story resets back to closed PUT_ON_SANTA_HAT with mini Santa hatless & floating hat
        engine.replayFullRitual()
        assertEquals(RitualPhase.PUT_ON_SANTA_HAT, engine.phase)
        assertEquals(SantaHatState.FLOATING_REST, engine.hatState)
        assertEquals(0f, engine.targetCeilingOpen, 0.0001f)
        assertEquals(0f, engine.heroTreeGrowthProgress, 0.0001f)
        assertTrue(engine.evaluateSantaAnimation().visible)
        assertFalse(engine.evaluateSantaAnimation().blessingVisible)
        assertTrue(engine.evaluateSantaHat().showTargetHalo)
    }

    @Test
    fun santaSmoothlyScalesUpFromMiniToFullHoverAndIndirectDragAssistsDepth() {
        val engine = RitualEngine()
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        engine.updateDetectedPlanes(
            ceilingY = 2.80f,
            ceilingSpanX = 5.0f,
            ceilingSpanZ = 5.0f,
            floorY = 0.0f,
            planeCount = 4
        )
        // Pure 2D indirect drag (dz = 0) straight over Santa's head assists depth & snaps cleanly
        val target = engine.evaluateSantaHat().targetHeadWorldPos
        val rest = engine.getHatRestPosition()
        assertTrue(engine.beginHatDrag())
        val dx = (target.x - rest.x) / 6f
        val dy = (target.y - rest.y) / 6f
        var snapped = false
        for (i in 0 until 6) {
            if (engine.applyHatDragDeltaMeters(Vec3(dx, dy, 0f), isIndirect = true)) {
                snapped = true
                break
            }
        }
        assertTrue("Indirect 2D drag across head should snap into 0.18 m sphere", snapped)
        assertEquals(RitualPhase.CEILING_OPENING, engine.phase)

        // Advance to CHOOSE_TREE_LOCATION -> mini Santa still 0.36x hovering up near open sky
        val miniStartY = engine.getMiniSantaAnchorPosition().y
        for (i in 0 until 720) {
            engine.step(1f / 60f)
            if (engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) break
        }
        val waitPose = engine.evaluateSantaHoverPose()
        assertEquals(MINI_SANTA_SCALE, waitPose.scale, 0.001f)
        assertTrue("Waiting mini Santa should rise above initial height", waitPose.position.y > miniStartY + 0.25f)

        // Confirm tree location -> Santa starts at exact wait pose (0.36x) and scales smoothly to 0.72..0.85x
        assertTrue(engine.confirmTreeLocation(0f, -1.8f))
        val plantStartPose = engine.evaluateSantaHoverPose()
        assertEquals(MINI_SANTA_SCALE, plantStartPose.scale, 0.001f)
        assertEquals(waitPose.position.x, plantStartPose.position.x, 0.01f)
        assertEquals(waitPose.position.y, plantStartPose.position.y, 0.02f)

        repeat(210) { engine.step(1f / 60f) }
        val grownPose = engine.evaluateSantaHoverPose()
        assertTrue("Final Santa scale should be in 0.72..0.85 (was ${grownPose.scale})", grownPose.scale in 0.72f..0.85f)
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
    fun giftRevealStartsOnVelvetCradleRisesMonotonicallyAndFinishesMidFlightDriftSmoothly() {
        val rimY = 0.1905f
        val start = RitualEngine.evaluateGiftRevealAt(
            giftVisible = true,
            isOpened = true,
            driftProgress = 1f,
            openProgress = 0f,
            baseRimYMeters = rimY
        )
        assertTrue("Headset rests above velvet pillow (0.118 m)", start.headsetRiseMeters >= 0.118f)
        assertTrue("Headset starts tucked below box rim (0.1905 m)", start.headsetRiseMeters < rimY)
        assertEquals(1f, start.lidOpacity, 0.001f)
        assertTrue(start.lidVisible)

        val mid = RitualEngine.evaluateGiftRevealAt(
            giftVisible = true,
            isOpened = true,
            driftProgress = 1f,
            openProgress = 0.55f,
            baseRimYMeters = rimY
        )
        val end = RitualEngine.evaluateGiftRevealAt(
            giftVisible = true,
            isOpened = true,
            driftProgress = 1f,
            openProgress = 1.0f,
            baseRimYMeters = rimY
        )
        assertTrue(mid.headsetRiseMeters > start.headsetRiseMeters && mid.headsetRiseMeters < end.headsetRiseMeters)
        assertTrue(mid.lidLiftMeters > 0f && mid.lidLiftMeters < end.lidLiftMeters)
        assertTrue(mid.lidTiltDegrees > 0f && mid.lidTiltDegrees < end.lidTiltDegrees)
        assertTrue(mid.lidOpacity in 0f..1f && end.lidOpacity == 0f)
        assertEquals(rimY + 0.28f, end.headsetRiseMeters, 0.002f)
        assertEquals(1.25f, end.headsetScale, 0.005f)

        // Opening mid-flight preserves driftProgress without snapping and finishes smoothly to 1f
        val engine = RitualEngine()
        engine.replayTreeGrowth()
        for (i in 0 until 600) {
            engine.step(1f / 60f)
            if (engine.phase == RitualPhase.MYSTERY_GIFT_READY) break
        }
        assertEquals(RitualPhase.MYSTERY_GIFT_READY, engine.phase)
        repeat(40) { engine.step(1f / 60f) } // ~0.33 driftProgress
        val driftBeforeOpen = engine.giftDriftProgress
        assertTrue(driftBeforeOpen in 0.20f..0.55f)
        assertTrue(engine.openMysteryGift())
        assertEquals(driftBeforeOpen, engine.giftDriftProgress, 0.001f)
        repeat(120) { engine.step(1f / 60f) }
        assertEquals(1f, engine.giftDriftProgress, 0.001f)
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
        val engine = RitualEngine(skyOnlyMode = false)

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
        repeat(270) { engine.step(1f / 60f) }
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

        // While CLOSED, turning head 90° (+X), -90° (-X), or 180° (-Z) NEVER shifts the swipe start side
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
        assertEquals(4.60f, engine.ceilingPlacement.widthMeters, 0.01f)
        assertEquals(3.80f, engine.ceilingPlacement.depthMeters, 0.01f)

        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = -1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 0f, forwardZ = -1f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        // Re-anchoring or replaying also keeps the launch swipe direction locked
        engine.reanchorTreeToUser()
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        // While OPEN, turning head around also never flips the room
        engine.setTargetCeilingOpen(0.6f)
        repeat(60) { engine.step(1f / 60f) }
        engine.updateHeadPose(0f, 1.55f, 0f, forwardX = 1f, forwardZ = 0f)
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)

        engine.replayFullRitual()
        assertEquals(180f, kotlin.math.abs(engine.ceilingPlacement.yawDegrees), 0.01f)
    }

    @Test
    fun toggleFlagsAndPermissionReflectImmediatelyInUiSnapshot() {
        val engine = RitualEngine()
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

        engine.setConstellationsEnabled(true)
        assertTrue(engine.snapshotUiState().constellationsEnabled)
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
