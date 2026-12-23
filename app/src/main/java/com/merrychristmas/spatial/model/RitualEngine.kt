package com.merrychristmas.spatial.model

import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.DetectedCeilingEstimate
import com.merrychristmas.spatial.spatial.DetectedFloorEstimate
import com.merrychristmas.spatial.spatial.RoomSurfaceProvider
import com.merrychristmas.spatial.spatial.RoomSurfaceSnapshot
import com.merrychristmas.spatial.spatial.TREE_RETICLE_FALLBACK_DISTANCE_METERS
import com.merrychristmas.spatial.spatial.TREE_RETICLE_WALL_MARGIN_METERS
import com.merrychristmas.spatial.spatial.orientCeilingLeftToRight
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Thread-safe, pure-Kotlin deterministic state machine and animation physics engine for the
 * streamlined 3-phase Mixed Reality Christmas ritual:
 * `CEILING_OPENING -> CHOOSE_TREE_LOCATION -> TREE_BLOOM`.
 *
 * All state mutations, simulation ticks, and snapshot reads are synchronized via an internal lock
 * so background tracking/plane-detection coroutines, UI control callbacks, and the 60/90 Hz ECS
 * loop can safely interact without data races.
 */
class RitualEngine(
    private val surfaceProvider: RoomSurfaceProvider = DefaultRoomSurfaceProvider(),
    skyOnlyMode: Boolean = false
) {
    private val lock = Any()

    /**
     * When true, opening the ceiling stays purely in the overhead winter sky & constellations
     * experience and never enters tree placement or tree bloom.
     */
    @Volatile
    var skyOnlyMode: Boolean = skyOnlyMode
        private set

    /** Active phase of the interactive Christmas ritual. */
    @Volatile
    var phase: RitualPhase = RitualPhase.CEILING_OPENING
        private set

    /** Legacy 3-Act projection synchronized with [phase]. */
    @Volatile
    var act: RitualAct = RitualAct.ACT1_CEILING_SKY
        private set

    /** Spring-animated ceiling opening progress in [0f, 1f]. */
    @Volatile
    var ceilingOpen: Float = 0f
        private set

    /** Spring target ceiling opening in [0f, 1f]. */
    @Volatile
    var targetCeilingOpen: Float = 0f
        private set

    /** Current spring velocity (normalized units/second). */
    @Volatile
    var ceilingOpenVelocity: Float = 0f
        private set

    @Volatile
    var skyTheme: SkyTheme = SkyTheme.NORDIC_EMERALD_AURORA
        private set

    @Volatile
    var treeTheme: TreeTheme = TreeTheme.WARM_CLASSIC_GOLD
        private set

    /** Act 2 star-seed descent progress in [0f, 1f]. */
    @Volatile
    var starDescentProgress: Float = 0f
        private set

    /** Staged tree growth progress in [0f, 1f] (mirrors [heroTreeGrowthProgress]). */
    @Volatile
    var treeGrowthProgress: Float = 0f
        private set

    /** Hero 4-part Christmas tree growth progress in [0f, 1f] over ~5.5 s. */
    @Volatile
    var heroTreeGrowthProgress: Float = 0f
        private set

    /** Transient sparkle shimmer envelope [0f, 1f] triggered when tapping the tree. */
    @Volatile
    var treeShimmerIntensity: Float = 0f
        private set

    /** True once the user has confirmed a floor spot for the Christmas tree. */
    @Volatile
    var treePlaced: Boolean = false
        private set

    /** Latest damped & clamped Stage-space X coordinate of the floor tree placement reticle. */
    @Volatile
    var reticleTargetX: Float = 0f
        private set

    /** Latest damped & clamped Stage-space Z coordinate of the floor tree placement reticle. */
    @Volatile
    var reticleTargetZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
        private set

    /** Incremented each time a new floor reticle reveal starts so callers snap cleanly. */
    @Volatile
    var reticleSessionId: Int = 0
        private set

    /** Smooth `0..1` floor reticle reveal opacity (fades in from `0.82` ceiling open, stays `1` while choosing, fades out after planting). */
    @Volatile
    var reticleRevealAlpha: Float = 0f
        private set

    /** Smooth `0..1` snowfall reveal envelope starting at [SNOW_SWELL_START_OPEN] (`0f` when snow disabled). */
    val snowSwell: Float
        get() = synchronized(lock) { computeSnowSwell(ceilingOpen, snowEnabled) }

    /** Extra celebratory snowfall burst [0f, 1f], decays smoothly over time. */
    @Volatile
    var snowFlurryIntensity: Float = 0f
        private set

    /** Elapsed simulation clock in seconds (for aurora drift, fairy light pulse, star shimmer). */
    @Volatile
    var elapsedSeconds: Float = 0f
        private set

    @Volatile
    var ceilingPlacement: CeilingPlacement = surfaceProvider.resolveCeilingPlacement()
        private set

    @Volatile
    var floorPlacement: FloorPlacement = surfaceProvider.resolveFloorPlacement()
        private set

    @Volatile
    var constellationsEnabled: Boolean = false
        private set

    @Volatile
    var snowEnabled: Boolean = true
        private set

    @Volatile
    var audioEnabled: Boolean = true
        private set

    @Volatile
    var launchForwardLocked: Boolean = false
        private set

    @Volatile
    var hudHidden: Boolean = false
        private set

    @Volatile
    var spatialDataPermissionGranted: Boolean = false
        private set

    @Volatile
    var detectedPlaneCount: Int = 0
        private set

    private var headX: Float = 0f
    private var headY: Float = CeilingPlacement.DEFAULT_HEAD_Y_METERS
    private var headZ: Float = 0f
    private var headForwardX: Float = 0f
    private var headForwardZ: Float = -1f
    private var launchForwardX: Float = 0f
    private var launchForwardZ: Float = -1f
    private var hasReceivedHeadPose: Boolean = false
    private var detectedCeiling: DetectedCeilingEstimate? = null
    private var manualCeilingHeightOverride: Float? = null

    private var detectedFloor: DetectedFloorEstimate? = null
    private var manualFloorOffsetY: Float? = null
    private var treeAnchorOriginX: Float = 0f
    private var treeAnchorOriginZ: Float = 0f
    private var treeAnchorForwardX: Float = 0f
    private var treeAnchorForwardZ: Float = -1f
    private var treeDistanceMeters: Float = abs(FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS)
    private var manualTreePositionOverride: Pair<Float, Float>? = null

    private var sealBrokenEmitted: Boolean = false
    private var trunkCueEmitted: Boolean = false
    private var emittedTierCues: Int = 0
    private var ornamentsCueEmitted: Boolean = false
    private var topperCueEmitted: Boolean = false

    private var stargazePauseSeconds: Float = 0f
    private var ceilingGlideActive: Boolean = false
    private var ceilingGlideStart: Float = 0f
    private var ceilingGlideElapsed: Float = 0f
    private var ceilingGlideDuration: Float = CEILING_GLIDE_DURATION_SECONDS
    private var ceilingOpenAccel: Float = 0f
    private var reticleDesiredX: Float = 0f
    private var reticleDesiredZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
    private var reticlePreSeeded: Boolean = false
    private var reticleFadeStartAlpha: Float = 0f
    private var reticleFadeOutElapsed: Float = RETICLE_FADE_OUT_DURATION_SECONDS

    private val pendingCues = ArrayDeque<RitualAudioCue>()

    /**
     * Advances smooth easing/spring physics, overlapping ritual transitions, and celebratory pulses
     * by [deltaSeconds]. Returns any discrete audio cues triggered during this tick.
     */
    fun step(deltaSeconds: Float): List<RitualAudioCue> = synchronized(lock) {
        if (!deltaSeconds.isFinite()) return@synchronized drainCuesLocked()
        val dt = deltaSeconds.coerceIn(0f, MAX_DT_SECONDS)
        if (dt <= 0f) return@synchronized drainCuesLocked()

        elapsedSeconds += dt

        // 1. C2-smooth ceiling glide: exact smootherstep from rest, jerk-filtered critically-damped
        //    spring during live swipes or mid-glide target interruptions (zero velocity kink/overshoot).
        if (ceilingGlideActive) {
            ceilingGlideElapsed = (ceilingGlideElapsed + dt).coerceAtMost(ceilingGlideDuration)
            val u = if (ceilingGlideDuration > 1e-5f) {
                (ceilingGlideElapsed / ceilingGlideDuration).coerceIn(0f, 1f)
            } else {
                1f
            }
            val span = targetCeilingOpen - ceilingGlideStart
            ceilingOpen = (ceilingGlideStart + span * smootherstep(u)).coerceIn(0f, 1f)
            if (u >= 1f) {
                ceilingOpen = targetCeilingOpen
                ceilingOpenVelocity = 0f
                ceilingOpenAccel = 0f
                ceilingGlideActive = false
            } else {
                val invDur = 1f / ceilingGlideDuration
                ceilingOpenVelocity = (smootherstepDerivative(u) * span * invDur)
                    .coerceIn(-MAX_CEILING_GLIDE_SPEED, MAX_CEILING_GLIDE_SPEED)
                ceilingOpenAccel = smootherstepSecondDerivative(u) * span * invDur * invDur
            }
        } else {
            val rawAccel = ((targetCeilingOpen - ceilingOpen) * SPRING_STIFFNESS -
                ceilingOpenVelocity * SPRING_DAMPING)
                .coerceIn(-MAX_CEILING_GLIDE_ACCEL, MAX_CEILING_GLIDE_ACCEL)
            ceilingOpenAccel += (rawAccel - ceilingOpenAccel) * expDampAlpha(dt, CEILING_JERK_SMOOTH_RATE)
            ceilingOpenVelocity = (ceilingOpenVelocity + ceilingOpenAccel * dt)
                .coerceIn(-MAX_CEILING_GLIDE_SPEED, MAX_CEILING_GLIDE_SPEED)
            ceilingOpen += ceilingOpenVelocity * dt

            if (ceilingOpen < 0f) {
                ceilingOpen = 0f
                ceilingOpenVelocity = 0f
                ceilingOpenAccel = 0f
            } else if (ceilingOpen > 1f) {
                ceilingOpen = 1f
                ceilingOpenVelocity = 0f
                ceilingOpenAccel = 0f
            } else if (abs(targetCeilingOpen - ceilingOpen) < 0.0005f &&
                abs(ceilingOpenVelocity) < 0.001f &&
                abs(ceilingOpenAccel) < 0.01f
            ) {
                ceilingOpen = targetCeilingOpen
                ceilingOpenVelocity = 0f
                ceilingOpenAccel = 0f
            }
        }

        if (!sealBrokenEmitted && ceilingOpen >= SEAL_BREAK_THRESHOLD) {
            sealBrokenEmitted = true
            pendingCues.addLast(RitualAudioCue.SEAL_BREAK)
        } else if (sealBrokenEmitted && ceilingOpen <= 0.02f && targetCeilingOpen <= 0.02f) {
            sealBrokenEmitted = false
        }

        // 2. Decay snow flurry burst & tree sparkle shimmer smoothly
        if (snowFlurryIntensity > 0f) {
            snowFlurryIntensity = (snowFlurryIntensity - dt * FLURRY_DECAY_PER_SECOND).coerceAtLeast(0f)
        }
        if (treeShimmerIntensity > 0f) {
            treeShimmerIntensity = (treeShimmerIntensity - dt * TREE_SHIMMER_DECAY_PER_SECOND).coerceAtLeast(0f)
        }

        // 3. Streamlined 3-phase ritual state machine progression (silky overlapping beats)
        when (phase) {
            RitualPhase.CEILING_OPENING -> {
                if (!skyOnlyMode) {
                    val openingTowardReveal = targetCeilingOpen >= RETICLE_REVEAL_START_OPEN
                    if (openingTowardReveal && ceilingOpen >= RETICLE_REVEAL_START_OPEN) {
                        if (!reticlePreSeeded) {
                            seedReticleTargetLocked()
                            reticlePreSeeded = true
                        }
                        reticleRevealAlpha = smootherstep(
                            segmentProgress(
                                ceilingOpen,
                                RETICLE_REVEAL_START_OPEN,
                                CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD
                            )
                        )
                        stepReticleAimDampingLocked(dt)
                    } else {
                        reticleRevealAlpha = 0f
                        if (!openingTowardReveal || ceilingOpen < RETICLE_REVEAL_START_OPEN - 0.04f) {
                            reticlePreSeeded = false
                        }
                    }
                    if (targetCeilingOpen >= CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD &&
                        ceilingOpen >= CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD
                    ) {
                        stargazePauseSeconds += dt
                        if (stargazePauseSeconds >= STARGAZE_PAUSE_SECONDS) {
                            enterChooseTreeLocationLocked()
                        }
                    } else if (!openingTowardReveal || ceilingOpen < CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD - 0.04f) {
                        stargazePauseSeconds = 0f
                    }
                } else {
                    reticleRevealAlpha = 0f
                }
            }

            RitualPhase.CHOOSE_TREE_LOCATION -> {
                reticleRevealAlpha = 1f
                stepReticleAimDampingLocked(dt)
            }

            RitualPhase.TREE_BLOOM -> {
                stepReticleFadeOutLocked(dt)
                if (heroTreeGrowthProgress < 1f) {
                    heroTreeGrowthProgress = (heroTreeGrowthProgress + dt / HERO_TREE_GROWTH_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                    treeGrowthProgress = heroTreeGrowthProgress
                    emitHeroGrowthBeatCuesLocked(heroTreeGrowthProgress)
                }
            }
        }

        drainCuesLocked()
    }

    /**
     * Sets the target ceiling opening directly (from sliders, quick buttons, or snap actions).
     */
    fun setTargetCeilingOpen(progress: Float) = synchronized(lock) {
        setTargetCeilingOpenLocked(progress, allowSmootherstepGlide = true)
    }

    /**
     * Applies an incremental horizontal swipe delta in normalized progress units (e.g. from
     * single-hand pinch drag or two-hand push-apart gesture).
     */
    fun applyCeilingSwipeDelta(normalizedDelta: Float) = synchronized(lock) {
        if (!normalizedDelta.isFinite()) return@synchronized
        ceilingGlideActive = false
        targetCeilingOpen = (targetCeilingOpen + normalizedDelta).coerceIn(0f, 1f)
    }

    /**
     * Applies a physical left-to-right hand swipe distance in meters, scaled into `[0f, 1f]`
     * ceiling opening progress (`+` opens left -> right, `-` closes right -> left).
     */
    fun applyCeilingSwipeMeters(swipeDeltaMeters: Float) = synchronized(lock) {
        if (!swipeDeltaMeters.isFinite()) return@synchronized
        ceilingGlideActive = false
        val normalizedDelta = swipeDeltaMeters / TWO_HAND_FULL_OPEN_SPAN_METERS
        targetCeilingOpen = (targetCeilingOpen + normalizedDelta).coerceIn(0f, 1f)
    }

    /**
     * Backward-compatible alias for [applyCeilingSwipeMeters].
     */
    fun applyTwoHandSpreadDelta(separationDeltaMeters: Float) =
        applyCeilingSwipeMeters(separationDeltaMeters)

    /**
     * Called when the user releases a ceiling drag or two-hand push gesture. Provides gentle
     * magnetic snap-assist so partial intentional swipes glide cleanly to open or closed.
     */
    fun onCeilingGestureReleased(openingOutward: Boolean) = synchronized(lock) {
        val snapped = when {
            openingOutward && targetCeilingOpen >= 0.28f -> 1f
            !openingOutward && targetCeilingOpen <= 0.20f -> 0f
            targetCeilingOpen >= 0.86f -> 1f
            targetCeilingOpen <= 0.10f -> 0f
            else -> targetCeilingOpen
        }
        setTargetCeilingOpenLocked(snapped, allowSmootherstepGlide = true)
    }

    fun selectSkyTheme(theme: SkyTheme) = synchronized(lock) {
        if (skyTheme != theme) {
            skyTheme = theme
            pendingCues.addLast(RitualAudioCue.SKY_THEME_CHIME)
        }
    }

    fun cycleSkyTheme(): SkyTheme = synchronized(lock) {
        val next = skyTheme.next()
        if (skyTheme != next) {
            skyTheme = next
            pendingCues.addLast(RitualAudioCue.SKY_THEME_CHIME)
        }
        next
    }

    fun selectTreeTheme(theme: TreeTheme) = synchronized(lock) {
        if (treeTheme != theme) {
            treeTheme = theme
            pendingCues.addLast(RitualAudioCue.TREE_THEME_CHIME)
        }
    }

    /**
     * Replayable tree tap interaction: cycles lighting theme, triggers a festive snow flurry,
     * and fires a warm sparkle shimmer across the fairy-light glow halos.
     */
    fun onTreeTapped(): TreeTheme = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.TREE_BLOOM) {
            return@synchronized treeTheme
        }
        val next = treeTheme.next()
        treeTheme = next
        snowEnabled = true
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.85f)
        treeShimmerIntensity = 1f
        pendingCues.addLast(RitualAudioCue.SNOW_FLURRY_WHOOSH)
        pendingCues.addLast(RitualAudioCue.TREE_THEME_CHIME)
        next
    }

    /**
     * Updates the glowing floor placement reticle's desired XZ coordinate (clamped cleanly inside
     * the captured room footprint with `0.85 m` wall margin). [reticleTargetX] and
     * [reticleTargetZ] converge smoothly via exponential damping inside [step].
     */
    fun updateReticleTarget(xMeters: Float, zMeters: Float) = synchronized(lock) {
        val canAim = phase == RitualPhase.CHOOSE_TREE_LOCATION ||
            (!skyOnlyMode &&
                phase == RitualPhase.CEILING_OPENING &&
                targetCeilingOpen >= RETICLE_REVEAL_START_OPEN &&
                ceilingOpen >= RETICLE_REVEAL_START_OPEN)
        if (!canAim) return@synchronized
        if (!xMeters.isFinite() || !zMeters.isFinite()) return@synchronized
        val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = xMeters,
            z = zMeters,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleDesiredX = clampedX
        reticleDesiredZ = clampedZ
        if (phase == RitualPhase.CEILING_OPENING && !reticlePreSeeded) {
            reticleTargetX = clampedX
            reticleTargetZ = clampedZ
            reticleSessionId++
            reticlePreSeeded = true
        }
    }

    /** Alias for [confirmTreePlacement] matching the plant-tree interaction vocabulary. */
    fun confirmTreeLocation(xMeters: Float? = null, zMeters: Float? = null): Boolean =
        confirmTreePlacement(xMeters, zMeters)

    /**
     * Confirms the chosen tree spot (from tapping the reticle or pressing `Plant Tree` on
     * the Cloud Crystal prompt), locks the floor anchor, and transitions into
     * [RitualPhase.TREE_BLOOM].
     */
    fun confirmTreePlacement(xMeters: Float? = null, zMeters: Float? = null): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.CHOOSE_TREE_LOCATION) return@synchronized false
        val rawX = xMeters?.takeIf { it.isFinite() } ?: reticleDesiredX
        val rawZ = zMeters?.takeIf { it.isFinite() } ?: reticleDesiredZ
        val (chosenX, chosenZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = rawX,
            z = rawZ,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleDesiredX = chosenX
        reticleDesiredZ = chosenZ
        reticleTargetX = chosenX
        reticleTargetZ = chosenZ
        manualTreePositionOverride = chosenX to chosenZ
        treePlaced = true
        recomputePlacementsLocked()
        startTreeBloomLocked()
        true
    }

    /**
     * Re-enters [RitualPhase.CHOOSE_TREE_LOCATION] so the user can pick a new floor spot for the
     * tree (opening the ceiling automatically if still closed).
     */
    fun beginMoveTree() = synchronized(lock) {
        if (skyOnlyMode) return@synchronized
        if (targetCeilingOpen < 1f) {
            setTargetCeilingOpenLocked(1f, allowSmootherstepGlide = true)
        }
        treePlaced = false
        manualTreePositionOverride = null
        reticlePreSeeded = false
        resetTreeProgressLocked()
        recomputePlacementsLocked()
        enterChooseTreeLocationLocked()
    }

    fun triggerSnowFlurry(intensity: Float = 1f) = synchronized(lock) {
        if (!intensity.isFinite()) return@synchronized
        snowEnabled = true
        snowFlurryIntensity = maxOf(snowFlurryIntensity, intensity.coerceIn(0f, 1f))
        pendingCues.addLast(RitualAudioCue.SNOW_FLURRY_WHOOSH)
    }

    fun setConstellationsEnabled(enabled: Boolean) = synchronized(lock) {
        constellationsEnabled = enabled
    }

    fun setSnowEnabled(enabled: Boolean) = synchronized(lock) {
        snowEnabled = enabled
    }

    fun setAudioEnabled(enabled: Boolean) = synchronized(lock) {
        audioEnabled = enabled
    }

    fun setHudHidden(hidden: Boolean) = synchronized(lock) {
        hudHidden = hidden
    }

    fun setSpatialDataPermissionGranted(granted: Boolean) = synchronized(lock) {
        spatialDataPermissionGranted = granted
    }

    fun updateHeadHeight(newHeadY: Float) = synchronized(lock) {
        if (!newHeadY.isFinite() || abs(newHeadY) > MAX_VALID_STAGE_COORD_METERS) return@synchronized
        headY = newHeadY
        recomputePlacementsLocked()
    }

    /**
     * Updates the user's Stage-space HMD position (any floor/story height) and optional horizontal
     * forward direction `(forwardX, forwardZ)`.
     *
     * Anchors the default tree landing spot in front of the user inside the current room before
     * the Act 2 star descent begins (or whenever the user walks into a new room/story in Act 1).
     */
    fun updateHeadPose(
        newHeadX: Float,
        newHeadY: Float,
        newHeadZ: Float,
        forwardX: Float? = null,
        forwardZ: Float? = null
    ) = synchronized(lock) {
        if (!newHeadX.isFinite() || !newHeadY.isFinite() || !newHeadZ.isFinite()) return@synchronized
        if (abs(newHeadY) > MAX_VALID_STAGE_COORD_METERS) return@synchronized

        val prevHeadY = headY
        headX = newHeadX
        headY = newHeadY
        headZ = newHeadZ

        if (forwardX != null && forwardZ != null && forwardX.isFinite() && forwardZ.isFinite()) {
            val len = hypot(forwardX, forwardZ)
            if (len > 0.15f) {
                val normX = forwardX / len
                val normZ = forwardZ / len
                headForwardX = normX
                headForwardZ = normZ
                if (!launchForwardLocked) {
                    launchForwardX = normX
                    launchForwardZ = normZ
                    launchForwardLocked = true
                }
            }
        }

        val movedToDifferentRoom = hypot(headX - treeAnchorOriginX, headZ - treeAnchorOriginZ) > 2.20f ||
            abs(headY - prevHeadY) > 1.20f
        val shouldSyncTreeAnchor = manualTreePositionOverride == null && (
            !hasReceivedHeadPose ||
                (act == RitualAct.ACT1_CEILING_SKY && (ceilingOpen < 0.08f || movedToDifferentRoom))
            )

        hasReceivedHeadPose = true
        if (shouldSyncTreeAnchor) {
            treeAnchorOriginX = headX
            treeAnchorOriginZ = headZ
            treeAnchorForwardX = headForwardX
            treeAnchorForwardZ = headForwardZ
        }
        recomputePlacementsLocked()
    }

    /** Re-anchors the floor target to the user's current HMD facing while keeping the launch ceiling swipe axis locked. */
    fun reanchorTreeToUser() = synchronized(lock) {
        manualTreePositionOverride = null
        treeAnchorOriginX = headX
        treeAnchorOriginZ = headZ
        treeAnchorForwardX = headForwardX
        treeAnchorForwardZ = headForwardZ
        recomputePlacementsLocked()
    }

    /**
     * Updates engine placements from a full PICO OS 6 Room Capture snapshot (exact 3D ceiling
     * center, height, yaw, room span, and floor/table elevation).
     */
    fun updateRoomSurfaceSnapshot(snapshot: RoomSurfaceSnapshot) = synchronized(lock) {
        detectedCeiling = snapshot.ceiling
        detectedFloor = snapshot.floor
        detectedPlaneCount = snapshot.planeCount.coerceAtLeast(0)
        recomputePlacementsLocked()
    }

    /**
     * Convenience overload preserved for backward compatibility and focused unit tests.
     */
    fun updateDetectedPlanes(
        ceilingY: Float?,
        ceilingSpanX: Float?,
        ceilingSpanZ: Float?,
        floorY: Float?,
        planeCount: Int,
        ceilingCenterX: Float = 0f,
        ceilingCenterZ: Float = 0f,
        ceilingYawDegrees: Float = 0f,
        ceilingSource: SurfaceSource = SurfaceSource.ROOM_CAPTURE_CEILING,
        floorSource: SurfaceSource = SurfaceSource.ROOM_CAPTURE_CEILING
    ) = synchronized(lock) {
        val safeCenterX = if (ceilingCenterX.isFinite()) ceilingCenterX else 0f
        val safeCenterZ = if (ceilingCenterZ.isFinite()) ceilingCenterZ else 0f
        val safeYaw = if (ceilingYawDegrees.isFinite()) ceilingYawDegrees else 0f
        detectedCeiling = ceilingY?.takeIf { it.isFinite() }?.let { y ->
            DetectedCeilingEstimate(
                centerXMeters = safeCenterX,
                heightMeters = y,
                centerZMeters = safeCenterZ,
                yawDegrees = safeYaw,
                widthMeters = ceilingSpanX?.takeIf { it.isFinite() } ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS,
                depthMeters = ceilingSpanZ?.takeIf { it.isFinite() } ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS,
                source = ceilingSource
            )
        }
        detectedFloor = floorY?.takeIf { it.isFinite() }?.let { y ->
            DetectedFloorEstimate(yMeters = y, source = floorSource)
        }
        detectedPlaneCount = planeCount.coerceAtLeast(0)
        recomputePlacementsLocked()
    }

    fun setManualCeilingHeightOverride(heightMeters: Float?) = synchronized(lock) {
        if (heightMeters != null && !heightMeters.isFinite()) return@synchronized
        manualCeilingHeightOverride = heightMeters?.coerceIn(
            CeilingPlacement.minHeightForHead(headY),
            CeilingPlacement.maxHeightForHead(headY)
        )
        recomputePlacementsLocked()
    }

    fun setManualTreeDistance(distanceMeters: Float) = synchronized(lock) {
        if (!distanceMeters.isFinite()) return@synchronized
        manualTreePositionOverride = null
        treeDistanceMeters = distanceMeters.coerceIn(
            FloorPlacement.MIN_TREE_DISTANCE_METERS,
            FloorPlacement.MAX_TREE_DISTANCE_METERS
        )
        recomputePlacementsLocked()
    }

    fun setManualTreePosition(xMeters: Float, yMeters: Float?, zMeters: Float) = synchronized(lock) {
        if (!xMeters.isFinite() || !zMeters.isFinite()) return@synchronized
        manualTreePositionOverride = xMeters to zMeters
        if (yMeters != null && yMeters.isFinite()) {
            manualFloorOffsetY = yMeters.coerceIn(
                FloorPlacement.minFloorYForHead(headY),
                FloorPlacement.maxFloorYForHead(headY)
            )
        }
        recomputePlacementsLocked()
    }

    /**
     * Replays the full ritual cleanly from [RitualPhase.CEILING_OPENING] (gliding the ceiling
     * closed while keeping the launch-locked ceiling swipe axis intact).
     */
    fun replayFullRitual() = synchronized(lock) {
        setPhaseLocked(RitualPhase.CEILING_OPENING)
        setTargetCeilingOpenLocked(0f, allowSmootherstepGlide = true)
        stargazePauseSeconds = 0f
        reticlePreSeeded = false
        reticleRevealAlpha = 0f
        reticleFadeStartAlpha = 0f
        reticleFadeOutElapsed = RETICLE_FADE_OUT_DURATION_SECONDS
        reticleDesiredX = 0f
        reticleDesiredZ = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
        reticleTargetX = 0f
        reticleTargetZ = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
        starDescentProgress = 0f
        treePlaced = false
        manualTreePositionOverride = null
        resetTreeProgressLocked()
        snowFlurryIntensity = 0f
        sealBrokenEmitted = false
        if (hasReceivedHeadPose) {
            treeAnchorOriginX = headX
            treeAnchorOriginZ = headZ
            treeAnchorForwardX = headForwardX
            treeAnchorForwardZ = headForwardZ
        }
        recomputePlacementsLocked()
    }

    /**
     * Replays the hero Christmas tree bloom at the currently anchored floor spot while keeping
     * the sky open. No-op while [skyOnlyMode] is enabled.
     */
    fun replayTreeGrowth() = synchronized(lock) {
        if (skyOnlyMode) return@synchronized
        if (targetCeilingOpen < CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD) {
            setTargetCeilingOpenLocked(1f, allowSmootherstepGlide = true)
        }
        if (manualTreePositionOverride == null) {
            manualTreePositionOverride = floorPlacement.xMeters to floorPlacement.zMeters
        }
        treePlaced = true
        recomputePlacementsLocked()
        startTreeBloomLocked()
    }

    /**
     * Evaluates the Act 2 star-seed world pose along a graceful helical curve from the open ceiling
     * down to the target floor/table landing point.
     */
    fun evaluateStarDescentPose(): StarDescentPose = synchronized(lock) {
        if (skyOnlyMode || act != RitualAct.ACT2_STAR_DESCENT) {
            return@synchronized StarDescentPose(
                visible = false,
                xMeters = floorPlacement.xMeters,
                yMeters = floorPlacement.yMeters,
                zMeters = floorPlacement.zMeters,
                scale = 0f,
                yawDegrees = 0f,
                glowIntensity = 0f
            )
        }
        val t = starDescentProgress.coerceIn(0f, 1f)
        val easedY = smootherstep(t)
        val startY = (ceilingPlacement.heightMeters - 0.15f).coerceAtLeast(floorPlacement.yMeters + 1.2f)
        val endY = floorPlacement.yMeters + 0.16f
        val y = lerp(startY, endY, easedY)

        // Gentle inward spiral that converges tightly to the landing center
        val spiralEnvelope = sin(easedY * PI.toFloat()) * (1f - 0.45f * t)
        val spiralRadius = 0.24f * spiralEnvelope
        val spiralAngle = t * 2.25f * 2f * PI.toFloat()
        val x = floorPlacement.xMeters + cos(spiralAngle) * spiralRadius
        val z = floorPlacement.zMeters + sin(spiralAngle) * spiralRadius

        val scale = lerp(0.55f, 1.15f, easedY)
        val yaw = (t * 540f) % 360f
        val glow = 0.75f + 0.25f * sin(t * PI.toFloat())

        StarDescentPose(
            visible = true,
            xMeters = x,
            yMeters = y,
            zMeters = z,
            scale = scale,
            yawDegrees = yaw,
            glowIntensity = glow
        )
    }

    /**
     * Evaluates the 4-part real botanical hero Christmas tree growth snapshot (`base`, `foliage`,
     * `decor`, `star`) with smooth staged ease-out beats.
     */
    fun evaluateHeroTreeGrowth(): HeroTreeGrowthSnapshot = synchronized(lock) {
        val visible = !skyOnlyMode && phase == RitualPhase.TREE_BLOOM
        evaluateHeroTreeGrowthAt(
            progress = if (visible) heroTreeGrowthProgress else 0f,
            timeSeconds = elapsedSeconds
        )
    }

    /**
     * Evaluates the Act 3 staged tree growth beat weights with spring easing (legacy 4-tier tree).
     */
    fun evaluateTreeGrowth(): TreeGrowthSnapshot = synchronized(lock) {
        evaluateTreeGrowthAt(
            progress = if (!skyOnlyMode && act == RitualAct.ACT3_TREE_BLOOM) treeGrowthProgress else 0f,
            timeSeconds = elapsedSeconds
        )
    }

    fun snapshotUiState(): RitualUiState = synchronized(lock) {
        val introVisible = phase == RitualPhase.CEILING_OPENING && ceilingOpen <= INTRO_PROMPT_MAX_OPEN
        val showcaseReady = !skyOnlyMode &&
            phase == RitualPhase.TREE_BLOOM &&
            heroTreeGrowthProgress >= TREE_SHOWCASE_READY_PROGRESS
        RitualUiState(
            skyOnlyMode = skyOnlyMode,
            phase = phase,
            act = act,
            introPromptVisible = introVisible,
            ceilingOpenProgress = ceilingOpen,
            skyTheme = skyTheme,
            treeTheme = treeTheme,
            treeGrowthProgress = treeGrowthProgress,
            starDescentProgress = starDescentProgress,
            activeBeat = resolveHeroActiveBeat(heroTreeGrowthProgress),
            ceilingPlacement = ceilingPlacement,
            floorPlacement = floorPlacement,
            treeDistanceMeters = treeDistanceMeters,
            treePlaced = treePlaced,
            treeShowcaseReady = showcaseReady,
            constellationsEnabled = constellationsEnabled,
            snowEnabled = snowEnabled,
            audioEnabled = audioEnabled,
            hudHidden = hudHidden,
            snowFlurryIntensity = snowFlurryIntensity,
            spatialDataPermissionGranted = spatialDataPermissionGranted,
            detectedPlaneCount = detectedPlaneCount,
            snowSwell = computeSnowSwell(ceilingOpen, snowEnabled),
            reticleRevealAlpha = reticleRevealAlpha
        )
    }

    private fun setTargetCeilingOpenLocked(progress: Float, allowSmootherstepGlide: Boolean) {
        if (!progress.isFinite()) return
        val clamped = progress.coerceIn(0f, 1f)
        if (abs(clamped - targetCeilingOpen) < 1e-6f &&
            (ceilingGlideActive || abs(clamped - ceilingOpen) < 1e-6f)
        ) {
            targetCeilingOpen = clamped
            return
        }
        targetCeilingOpen = clamped
        val dist = abs(clamped - ceilingOpen)
        if (allowSmootherstepGlide && abs(ceilingOpenVelocity) < 0.002f && dist >= 0.0005f) {
            ceilingGlideActive = true
            ceilingGlideStart = ceilingOpen
            ceilingGlideElapsed = 0f
            ceilingGlideDuration = (CEILING_GLIDE_DURATION_SECONDS * sqrt(dist))
                .coerceIn(MIN_CEILING_GLIDE_DURATION_SECONDS, CEILING_GLIDE_DURATION_SECONDS)
            ceilingOpenVelocity = 0f
            ceilingOpenAccel = 0f
        } else {
            ceilingGlideActive = false
        }
    }

    private fun recomputePlacementsLocked() {
        val rawCeiling = surfaceProvider.resolveCeilingPlacement(
            headY = headY,
            detectedCeiling = detectedCeiling,
            manualOverrideHeight = manualCeilingHeightOverride,
            headX = headX,
            headZ = headZ
        )
        val resolvedCeiling = orientCeilingLeftToRight(
            ceiling = rawCeiling,
            userForwardX = launchForwardX,
            userForwardZ = launchForwardZ
        )
        ceilingPlacement = resolvedCeiling

        val floorOverrideY = manualFloorOffsetY
        val effectiveFloor = if (floorOverrideY != null) {
            DetectedFloorEstimate(
                yMeters = floorOverrideY,
                source = SurfaceSource.MANUAL_FALLBACK
            )
        } else {
            detectedFloor
        }

        val treeOverrideXZ = manualTreePositionOverride
        val (resolvedTreeX, resolvedTreeZ) = if (treeOverrideXZ != null) {
            treeOverrideXZ
        } else {
            val rawX = treeAnchorOriginX + treeAnchorForwardX * treeDistanceMeters
            val rawZ = treeAnchorOriginZ + treeAnchorForwardZ * treeDistanceMeters
            if (detectedCeiling != null && hasReceivedHeadPose) {
                DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                    x = rawX,
                    z = rawZ,
                    ceiling = resolvedCeiling,
                    wallMarginMeters = 0.55f
                )
            } else {
                rawX to rawZ
            }
        }

        floorPlacement = surfaceProvider.resolveFloorPlacement(
            headY = headY,
            detectedFloor = effectiveFloor,
            manualTargetX = resolvedTreeX,
            manualTargetZ = resolvedTreeZ
        )

        if (phase == RitualPhase.CHOOSE_TREE_LOCATION ||
            (!skyOnlyMode && phase == RitualPhase.CEILING_OPENING && reticlePreSeeded)
        ) {
            val (clampedDesiredX, clampedDesiredZ) =
                DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                    x = reticleDesiredX,
                    z = reticleDesiredZ,
                    ceiling = resolvedCeiling,
                    wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
                )
            reticleDesiredX = clampedDesiredX
            reticleDesiredZ = clampedDesiredZ
            val (clampedReticleX, clampedReticleZ) =
                DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                    x = reticleTargetX,
                    z = reticleTargetZ,
                    ceiling = resolvedCeiling,
                    wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
                )
            reticleTargetX = clampedReticleX
            reticleTargetZ = clampedReticleZ
        }
    }

    private fun seedReticleTargetLocked() {
        val rawX = headX + headForwardX * TREE_RETICLE_FALLBACK_DISTANCE_METERS
        val rawZ = headZ + headForwardZ * TREE_RETICLE_FALLBACK_DISTANCE_METERS
        val (seedX, seedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = rawX,
            z = rawZ,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleDesiredX = seedX
        reticleDesiredZ = seedZ
        reticleTargetX = seedX
        reticleTargetZ = seedZ
        reticleSessionId++
    }

    private fun stepReticleAimDampingLocked(dt: Float) {
        val dx = reticleDesiredX - reticleTargetX
        val dz = reticleDesiredZ - reticleTargetZ
        if (dx * dx + dz * dz > 1e-8f) {
            val alpha = expDampAlpha(dt, RETICLE_AIM_DAMP_RATE)
            reticleTargetX += dx * alpha
            reticleTargetZ += dz * alpha
        } else {
            reticleTargetX = reticleDesiredX
            reticleTargetZ = reticleDesiredZ
        }
    }

    private fun stepReticleFadeOutLocked(dt: Float) {
        if (reticleRevealAlpha <= 0f) return
        reticleFadeOutElapsed = (reticleFadeOutElapsed + dt).coerceAtMost(RETICLE_FADE_OUT_DURATION_SECONDS)
        val t = segmentProgress(reticleFadeOutElapsed, 0f, RETICLE_FADE_OUT_DURATION_SECONDS)
        if (t >= 1f) {
            reticleRevealAlpha = 0f
            reticleFadeStartAlpha = 0f
        } else {
            reticleRevealAlpha = (reticleFadeStartAlpha * (1f - smootherstep(t))).coerceIn(0f, 1f)
        }
    }

    private fun setPhaseLocked(newPhase: RitualPhase) {
        phase = newPhase
        act = when (newPhase) {
            RitualPhase.CEILING_OPENING -> RitualAct.ACT1_CEILING_SKY
            RitualPhase.CHOOSE_TREE_LOCATION -> RitualAct.ACT2_STAR_DESCENT
            RitualPhase.TREE_BLOOM -> RitualAct.ACT3_TREE_BLOOM
        }
    }

    private fun enterChooseTreeLocationLocked() {
        setPhaseLocked(RitualPhase.CHOOSE_TREE_LOCATION)
        reticleRevealAlpha = 1f
        reticleFadeStartAlpha = 0f
        reticleFadeOutElapsed = RETICLE_FADE_OUT_DURATION_SECONDS
        if (!reticlePreSeeded) {
            seedReticleTargetLocked()
        }
        reticlePreSeeded = false
        pendingCues.addLast(RitualAudioCue.RETICLE_READY)
    }

    private fun startTreeBloomLocked() {
        reticleFadeStartAlpha = reticleRevealAlpha
        reticleFadeOutElapsed = 0f
        reticlePreSeeded = false
        resetTreeProgressLocked()
        setPhaseLocked(RitualPhase.TREE_BLOOM)
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.55f)
        pendingCues.addLast(RitualAudioCue.TREE_PLACED)
    }

    private fun resetTreeProgressLocked() {
        heroTreeGrowthProgress = 0f
        treeGrowthProgress = 0f
        treeShimmerIntensity = 0f
        resetBeatCuesLocked()
    }

    private fun emitHeroGrowthBeatCuesLocked(progress: Float) {
        if (!trunkCueEmitted && progress >= 0.02f) {
            trunkCueEmitted = true
            pendingCues.addLast(RitualAudioCue.TRUNK_SPROUT)
        }
        val foliageStarts = floatArrayOf(HERO_BEAT_FOLIAGE_START, 0.40f)
        while (emittedTierCues < foliageStarts.size && progress >= foliageStarts[emittedTierCues]) {
            emittedTierCues++
            pendingCues.addLast(RitualAudioCue.TIER_UNFOLD)
        }
        if (!ornamentsCueEmitted && progress >= HERO_BEAT_DECOR_START) {
            ornamentsCueEmitted = true
            pendingCues.addLast(RitualAudioCue.ORNAMENTS_SPARKLE)
        }
        if (!topperCueEmitted && progress >= HERO_BEAT_STAR_START) {
            topperCueEmitted = true
            snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.85f)
            pendingCues.addLast(RitualAudioCue.TOPPER_FINALE)
        }
    }

    private fun resetBeatCuesLocked() {
        trunkCueEmitted = false
        emittedTierCues = 0
        ornamentsCueEmitted = false
        topperCueEmitted = false
    }

    private fun drainCuesLocked(): List<RitualAudioCue> {
        if (pendingCues.isEmpty()) return emptyList()
        val result = ArrayList<RitualAudioCue>(pendingCues.size)
        while (pendingCues.isNotEmpty()) {
            result.add(pendingCues.removeFirst())
        }
        return result
    }

    companion object {
        const val MAX_DT_SECONDS: Float = 0.05f
        const val MAX_VALID_STAGE_COORD_METERS: Float = 50f
        const val SPRING_STIFFNESS: Float = 11.0f
        const val SPRING_DAMPING: Float = 7.0f
        const val MAX_CEILING_GLIDE_SPEED: Float = 0.16f
        const val MAX_CEILING_GLIDE_ACCEL: Float = 1.50f
        const val CEILING_GLIDE_DURATION_SECONDS: Float = 14.0f
        const val MIN_CEILING_GLIDE_DURATION_SECONDS: Float = 1.20f
        const val CEILING_JERK_SMOOTH_RATE: Float = 10.0f

        const val SNOW_SWELL_START_OPEN: Float = 0.12f
        const val SNOW_SWELL_END_OPEN: Float = 1.00f
        const val RETICLE_REVEAL_START_OPEN: Float = 0.82f
        const val RETICLE_FADE_OUT_DURATION_SECONDS: Float = 0.50f
        const val RETICLE_AIM_DAMP_RATE: Float = 18.0f

        const val INTRO_PROMPT_MAX_OPEN: Float = 0.02f
        const val SEAL_BREAK_THRESHOLD: Float = 0.06f
        const val CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD: Float = 0.96f
        const val STARGAZE_PAUSE_SECONDS: Float = 0.0f
        const val HERO_TREE_GROWTH_DURATION_SECONDS: Float = 5.5f
        const val TREE_SHOWCASE_READY_PROGRESS: Float = 0.98f
        const val TREE_SHIMMER_DECAY_PER_SECOND: Float = 0.65f

        const val HERO_BEAT_BASE_START: Float = 0.00f
        const val HERO_BEAT_BASE_END: Float = 0.28f
        const val HERO_BEAT_FOLIAGE_START: Float = 0.14f
        const val HERO_BEAT_FOLIAGE_END: Float = 0.74f
        const val HERO_BEAT_DECOR_START: Float = 0.54f
        const val HERO_BEAT_DECOR_END: Float = 0.90f
        const val HERO_BEAT_STAR_START: Float = 0.80f
        const val HERO_BEAT_STAR_END: Float = 1.00f
        const val HERO_PART_MIN_SCALE: Float = 0.01f

        const val ACT2_TRIGGER_OPEN_THRESHOLD: Float = 0.65f
        const val ACT2_DESCENT_DURATION_SECONDS: Float = 3.2f
        const val ACT3_GROWTH_DURATION_SECONDS: Float = 5.6f
        const val TWO_HAND_FULL_OPEN_SPAN_METERS: Float = 0.96f
        const val FLURRY_DECAY_PER_SECOND: Float = 0.22f

        const val BEAT_IMPACT_END: Float = 0.14f
        const val BEAT_TRUNK_START: Float = 0.06f
        const val BEAT_TRUNK_END: Float = 0.28f
        const val BEAT_TIER1_START: Float = 0.22f
        const val BEAT_TIER1_END: Float = 0.44f
        const val BEAT_TIER2_START: Float = 0.33f
        const val BEAT_TIER2_END: Float = 0.55f
        const val BEAT_TIER3_START: Float = 0.44f
        const val BEAT_TIER3_END: Float = 0.66f
        const val BEAT_TIER4_START: Float = 0.55f
        const val BEAT_TIER4_END: Float = 0.76f
        const val BEAT_ORNAMENTS_START: Float = 0.68f
        const val BEAT_ORNAMENTS_END: Float = 0.90f
        const val BEAT_TOPPER_START: Float = 0.84f
        const val BEAT_TOPPER_END: Float = 1.00f

        fun resolveHeroActiveBeat(progress: Float): TreeGrowthBeat {
            if (progress.isNaN()) return TreeGrowthBeat.SEED_IMPACT
            val p = progress.coerceIn(0f, 1f)
            return when {
                p <= 0f -> TreeGrowthBeat.SEED_IMPACT
                p < HERO_BEAT_FOLIAGE_START -> TreeGrowthBeat.TRUNK_RISE
                p < HERO_BEAT_DECOR_START -> TreeGrowthBeat.FOLIAGE_TIERS_UNFOLD
                p < HERO_BEAT_STAR_START -> TreeGrowthBeat.ORNAMENTS_AND_LIGHTS
                else -> TreeGrowthBeat.TOPPER_STAR_ILLUMINATE
            }
        }

        /**
         * Pure evaluation of the 4-part real botanical Christmas tree staged growth beats:
         * - `0.00–0.28`: base (`hero_tree_base.glb`) `0.01 -> 1.0`
         * - `0.14–0.74`: foliage (`hero_tree_foliage.glb`) `0.01 -> 1.0`
         * - `0.54–0.90`: decor (`hero_tree_decor.glb`) `0.01 -> 1.0`
         * - `0.80–1.00`: star (`hero_tree_star.glb`) `0.01 -> 1.0`
         */
        fun evaluateHeroTreeGrowthAt(progress: Float, timeSeconds: Float = 0f): HeroTreeGrowthSnapshot {
            val p = if (progress.isNaN()) 0f else progress.coerceIn(0f, 1f)
            val safeTime = if (timeSeconds.isFinite()) timeSeconds else 0f
            if (p <= 0f) {
                return HeroTreeGrowthSnapshot(
                    activeBeat = TreeGrowthBeat.SEED_IMPACT,
                    baseScale = 0f,
                    foliageScale = 0f,
                    decorScale = 0f,
                    starScale = 0f,
                    lightsIntensity = 0f,
                    seedImpactRingProgress = 0f
                )
            }
            val baseT = segmentProgress(p, HERO_BEAT_BASE_START, HERO_BEAT_BASE_END)
            val foliageT = segmentProgress(p, HERO_BEAT_FOLIAGE_START, HERO_BEAT_FOLIAGE_END)
            val decorT = segmentProgress(p, HERO_BEAT_DECOR_START, HERO_BEAT_DECOR_END)
            val starT = segmentProgress(p, HERO_BEAT_STAR_START, HERO_BEAT_STAR_END)

            val baseEase = smootherstep(baseT)
            val foliageEase = smootherstep(foliageT)
            val decorEase = smootherstep(decorT)
            val starEase = smootherstep(starT)

            val baseScale = lerp(HERO_PART_MIN_SCALE, 1f, baseEase)
            val foliageScale = if (foliageT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(foliageEase, 0.22f))
            val decorScale = if (decorT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(decorEase, 0.40f))
            val starScale = if (starT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(starEase, 0.60f))

            val pulse = 0.88f + 0.12f * sin(safeTime * 2.4f)
            val lightsBase = decorEase * 0.65f + starEase * 0.35f

            return HeroTreeGrowthSnapshot(
                activeBeat = resolveHeroActiveBeat(p),
                baseScale = baseScale,
                foliageScale = foliageScale,
                decorScale = decorScale,
                starScale = starScale,
                lightsIntensity = (lightsBase * pulse).coerceIn(0f, 1.15f),
                seedImpactRingProgress = smootherstep(segmentProgress(p, 0f, 0.18f))
            )
        }

        fun resolveActiveBeat(progress: Float): TreeGrowthBeat {
            if (progress.isNaN()) return TreeGrowthBeat.SEED_IMPACT
            val p = progress.coerceIn(0f, 1f)
            return when {
                p < BEAT_TRUNK_START -> TreeGrowthBeat.SEED_IMPACT
                p < BEAT_TIER1_START -> TreeGrowthBeat.TRUNK_RISE
                p < BEAT_ORNAMENTS_START -> TreeGrowthBeat.FOLIAGE_TIERS_UNFOLD
                p < BEAT_TOPPER_START -> TreeGrowthBeat.ORNAMENTS_AND_LIGHTS
                else -> TreeGrowthBeat.TOPPER_STAR_ILLUMINATE
            }
        }

        fun evaluateTreeGrowthAt(progress: Float, timeSeconds: Float = 0f): TreeGrowthSnapshot {
            val p = if (progress.isNaN()) 0f else progress.coerceIn(0f, 1f)
            val safeTime = if (timeSeconds.isFinite()) timeSeconds else 0f
            if (p <= 0f) {
                return TreeGrowthSnapshot(
                    activeBeat = TreeGrowthBeat.SEED_IMPACT,
                    seedImpactRingProgress = 0f,
                    trunkScale = 0f,
                    tier1Scale = 0f,
                    tier2Scale = 0f,
                    tier3Scale = 0f,
                    tier4Scale = 0f,
                    tier1TwistDegrees = 0f,
                    tier2TwistDegrees = 0f,
                    tier3TwistDegrees = 0f,
                    tier4TwistDegrees = 0f,
                    ornamentsScale = 0f,
                    topperScale = 0f,
                    lightsIntensity = 0f
                )
            }

            val impactT = segmentProgress(p, 0f, BEAT_IMPACT_END)
            val trunkT = segmentProgress(p, BEAT_TRUNK_START, BEAT_TRUNK_END)
            val tier1T = segmentProgress(p, BEAT_TIER1_START, BEAT_TIER1_END)
            val tier2T = segmentProgress(p, BEAT_TIER2_START, BEAT_TIER2_END)
            val tier3T = segmentProgress(p, BEAT_TIER3_START, BEAT_TIER3_END)
            val tier4T = segmentProgress(p, BEAT_TIER4_START, BEAT_TIER4_END)
            val ornamentsT = segmentProgress(p, BEAT_ORNAMENTS_START, BEAT_ORNAMENTS_END)
            val topperT = segmentProgress(p, BEAT_TOPPER_START, BEAT_TOPPER_END)

            val pulse = 0.88f + 0.12f * sin(safeTime * 2.6f)
            val lightsBase = easeOutCubic(ornamentsT) * 0.65f + easeOutCubic(topperT) * 0.35f

            return TreeGrowthSnapshot(
                activeBeat = resolveActiveBeat(p),
                seedImpactRingProgress = impactT,
                trunkScale = easeOutBack(trunkT, overshoot = 1.15f),
                tier1Scale = easeOutBack(tier1T, overshoot = 1.35f),
                tier2Scale = easeOutBack(tier2T, overshoot = 1.40f),
                tier3Scale = easeOutBack(tier3T, overshoot = 1.45f),
                tier4Scale = easeOutBack(tier4T, overshoot = 1.50f),
                tier1TwistDegrees = (1f - easeOutCubic(tier1T)) * -28f,
                tier2TwistDegrees = (1f - easeOutCubic(tier2T)) * 24f,
                tier3TwistDegrees = (1f - easeOutCubic(tier3T)) * -20f,
                tier4TwistDegrees = (1f - easeOutCubic(tier4T)) * 16f,
                ornamentsScale = easeOutBack(ornamentsT, overshoot = 1.60f),
                topperScale = easeOutBack(topperT, overshoot = 1.85f),
                lightsIntensity = (lightsBase * pulse).coerceIn(0f, 1.15f)
            )
        }

        fun segmentProgress(value: Float, start: Float, end: Float): Float {
            if (value.isNaN()) return 0f
            if (end <= start) return if (value >= end) 1f else 0f
            return ((value - start) / (end - start)).coerceIn(0f, 1f)
        }

        /** Ken Perlin C2-continuous quintic smootherstep (`6t^5 - 15t^4 + 10t^3`), zero slope & curvature at 0 and 1. */
        fun smootherstep(t: Float): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f).toDouble()
            return (c * c * c * (c * (c * 6.0 - 15.0) + 10.0)).toFloat().coerceIn(0f, 1f)
        }

        /** Analytic first derivative of [smootherstep]: `30 t^2 (1 - t)^2` (peaks at `1.875` when `t = 0.5`). */
        fun smootherstepDerivative(t: Float): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f).toDouble()
            val inv = 1.0 - c
            return (30.0 * c * c * inv * inv).toFloat().coerceAtLeast(0f)
        }

        /** Analytic second derivative of [smootherstep]: `60 t (1 - t) (1 - 2t)`. */
        fun smootherstepSecondDerivative(t: Float): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f).toDouble()
            return (60.0 * c * (1.0 - c) * (1.0 - 2.0 * c)).toFloat()
        }

        /** Smooth `0..1` snowfall reveal envelope starting at [SNOW_SWELL_START_OPEN] (`0.12f`) to `1.0f` (`0f` when disabled). */
        fun computeSnowSwell(ceilingOpenProgress: Float, snowEnabled: Boolean = true): Float {
            if (!snowEnabled || ceilingOpenProgress.isNaN()) return 0f
            return smootherstep(
                segmentProgress(
                    ceilingOpenProgress.coerceIn(0f, 1f),
                    SNOW_SWELL_START_OPEN,
                    SNOW_SWELL_END_OPEN
                )
            )
        }

        fun easeOutCubic(t: Float): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f)
            return 1f - (1f - c).pow(3)
        }

        fun easeInOutCubic(t: Float): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f)
            return if (c < 0.5f) {
                4f * c * c * c
            } else {
                1f - (-2f * c + 2f).pow(3) / 2f
            }
        }

        fun easeOutBack(t: Float, overshoot: Float = 1.5f): Float {
            if (t.isNaN()) return 0f
            val c = t.coerceIn(0f, 1f)
            if (c <= 0f) return 0f
            if (c >= 1f) return 1f
            val c3 = overshoot + 1f
            val u = c - 1f
            return (1f + c3 * u * u * u + overshoot * u * u).coerceAtLeast(0f)
        }

        private fun expDampAlpha(dt: Float, rate: Float): Float {
            if (!dt.isFinite() || dt <= 0f || rate <= 0f) return 0f
            return (1f - exp(-dt * rate)).coerceIn(0f, 1f)
        }

        private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t
    }
}
