package com.merrychristmas.spatial.model

import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.DetectedCeilingEstimate
import com.merrychristmas.spatial.spatial.DetectedFloorEstimate
import com.merrychristmas.spatial.spatial.GiftHoverPose
import com.merrychristmas.spatial.spatial.MINI_SANTA_SCALE
import com.merrychristmas.spatial.spatial.RoomSurfaceProvider
import com.merrychristmas.spatial.spatial.RoomSurfaceSnapshot
import com.merrychristmas.spatial.spatial.SANTA_NOMINAL_HEIGHT_METERS
import com.merrychristmas.spatial.spatial.SantaHoverPose
import com.merrychristmas.spatial.spatial.TREE_RETICLE_FALLBACK_DISTANCE_METERS
import com.merrychristmas.spatial.spatial.TREE_RETICLE_WALL_MARGIN_METERS
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.computeGiftAnchorPosition
import com.merrychristmas.spatial.spatial.computeGiftHoverPose
import com.merrychristmas.spatial.spatial.computeMiniSantaAnchorPosition
import com.merrychristmas.spatial.spatial.computeSantaHatRestPosition
import com.merrychristmas.spatial.spatial.computeSantaHeadSnapWorldPos
import com.merrychristmas.spatial.spatial.computeSantaHoverPose
import com.merrychristmas.spatial.spatial.computeSantaWaitingHoverPosition
import com.merrychristmas.spatial.spatial.computeYawFacingUserDegrees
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
 * tactile 3D Mixed Reality Christmas ritual:
 * `PUT_ON_SANTA_HAT -> CEILING_OPENING -> CHOOSE_TREE_LOCATION -> SANTA_HOVER_TREE_GROW -> MYSTERY_GIFT_READY -> GIFT_OPENED_PICO`.
 *
 * All state mutations, simulation ticks, and snapshot reads are synchronized via an internal lock
 * so background tracking/plane-detection coroutines, UI control callbacks, and the 60 Hz ECS loop
 * can safely interact without data races.
 */
class RitualEngine(
    private val surfaceProvider: RoomSurfaceProvider = DefaultRoomSurfaceProvider(),
    skyOnlyMode: Boolean = false
) {
    private val lock = Any()

    /**
     * When true, opening the ceiling stays purely in the overhead winter sky & constellations
     * experience and never enters tree placement, Santa arrival, or the mystery gift finale.
     */
    @Volatile
    var skyOnlyMode: Boolean = skyOnlyMode
        private set

    /** Active phase of the interactive Christmas ritual. */
    @Volatile
    var phase: RitualPhase = if (skyOnlyMode) RitualPhase.CEILING_OPENING else RitualPhase.PUT_ON_SANTA_HAT
        private set

    /** Interactive drag/snap state of the floating Santa hat. */
    @Volatile
    var hatState: SantaHatState = SantaHatState.FLOATING_REST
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

    /** Hero 4-part Christmas tree growth progress in [0f, 1f] over ~6.5 s. */
    @Volatile
    var heroTreeGrowthProgress: Float = 0f
        private set

    /** Santa descent/arrival progress in [0f, 1f] over ~3.2 s. */
    @Volatile
    var santaArrivalProgress: Float = 0f
        private set

    /** Mystery gift drift progress in [0f, 1f] over ~2.0 s from Santa to the user. */
    @Volatile
    var giftDriftProgress: Float = 0f
        private set

    /** Mystery gift opening progress in [0f, 1f] over ~1.4 s. */
    @Volatile
    var giftOpenProgress: Float = 0f
        private set

    /** Celebratory golden sparkle burst progress in [0f, 1f]. */
    @Volatile
    var sparkleBurstProgress: Float = 0f
        private set

    /** Continuous showcase spin angle of the PICO Space Pro headset (degrees). */
    @Volatile
    var headsetSpinAngleDegrees: Float = 0f
        private set

    /** Base yaw (degrees) captured when the gift opens so the headset visor initially faces the user. */
    @Volatile
    var headsetRevealBaseYawDegrees: Float = 0f
        private set

    /** True once the user has confirmed a floor spot for the Christmas tree. */
    @Volatile
    var treePlaced: Boolean = false
        private set

    /** Latest clamped Stage-space X coordinate of the floor tree placement reticle. */
    @Volatile
    var reticleTargetX: Float = 0f
        private set

    /** Latest clamped Stage-space Z coordinate of the floor tree placement reticle. */
    @Volatile
    var reticleTargetZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
        private set

    /** Incremented each time [RitualPhase.CHOOSE_TREE_LOCATION] starts so the reticle snaps cleanly. */
    @Volatile
    var reticleSessionId: Int = 0
        private set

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
    var constellationsEnabled: Boolean = true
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
    var miniSantaAnchorLocked: Boolean = false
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
    private var santaBlessingCueEmitted: Boolean = false
    private var giftArrivedCueEmitted: Boolean = false

    private var stargazePauseSeconds: Float = 0f
    private var santaCelebrationElapsed: Float = 0f
    private var ceilingAutoOpenTriggered: Boolean = false
    private var postTreePauseSeconds: Float = 0f
    private var headsetRevealElapsedSeconds: Float = 0f
    private var headsetSpinVelocityBonus: Float = 0f
    private var santaSideReferenceHeadPos: Vec3 = Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f)
    private var santaPlantStartPos: Vec3? = null
    private var santaPlantStartScale: Float? = null
    private var giftOriginPos: Vec3 = Vec3(0.95f, 1.40f, FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS)
    private var giftAnchorPos: Vec3 = Vec3(0f, 1.39f, -1.05f)

    // Mini Santa & floating hat opening ritual state (locked once on first valid HMD pose)
    private var miniSantaAnchorOrigin: Vec3 = Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f)
    private var miniSantaAnchorForwardXZ: Vec3 = Vec3(0f, 0f, -1f)
    private var miniSantaAnchorPos: Vec3 = Vec3(
        0f,
        CeilingPlacement.DEFAULT_HEAD_Y_METERS - com.merrychristmas.spatial.spatial.MINI_SANTA_BELOW_HEAD_METERS,
        -com.merrychristmas.spatial.spatial.MINI_SANTA_DISTANCE_AHEAD_METERS
    )
    private var miniSantaLockedYawDegrees: Float = 0f
    private var hatRestWorldPos: Vec3 = Vec3(
        com.merrychristmas.spatial.spatial.SANTA_HAT_REST_RIGHT_OFFSET_METERS,
        CeilingPlacement.DEFAULT_HEAD_Y_METERS - com.merrychristmas.spatial.spatial.SANTA_HAT_REST_BELOW_HEAD_METERS,
        -(com.merrychristmas.spatial.spatial.MINI_SANTA_DISTANCE_AHEAD_METERS -
            com.merrychristmas.spatial.spatial.SANTA_HAT_REST_CLOSER_OFFSET_METERS)
    )
    private var hatWorldPos: Vec3 = hatRestWorldPos
    private var hatVelocity: Vec3 = Vec3()
    private var hatDragGrabOffset: Vec3 = Vec3()
    private var hatFlyStartPos: Vec3 = hatRestWorldPos
    private var hatFlyProgress: Float = 0f
    private var hatSnapBounceElapsed: Float = HAT_SNAP_BOUNCE_DURATION_SECONDS
    private var hatSnapSparkleProgress: Float = 0f
    private var hatSnapSparkleOrigin: Vec3 = Vec3()

    private val pendingCues = ArrayDeque<RitualAudioCue>()

    init {
        synchronized(lock) {
            recomputeMiniSantaAndHatAnchorsLocked()
            hatWorldPos = hatRestWorldPos
        }
    }

    /**
     * Advances spring physics, Act 1 -> Act 2 -> Act 3 transitions, and celebratory pulses by
     * [deltaSeconds]. Returns any discrete audio cues triggered during this tick.
     */
    fun step(deltaSeconds: Float): List<RitualAudioCue> = synchronized(lock) {
        val dt = deltaSeconds.coerceIn(0f, MAX_DT_SECONDS)
        if (dt <= 0f) return@synchronized drainCuesLocked()

        elapsedSeconds += dt

        // 1. Ceremonial critically-damped spring with gentle ease-in acceleration & speed cap
        val rawAccel = (targetCeilingOpen - ceilingOpen) * SPRING_STIFFNESS -
            ceilingOpenVelocity * SPRING_DAMPING
        val accel = rawAccel.coerceIn(-MAX_CEILING_GLIDE_ACCEL, MAX_CEILING_GLIDE_ACCEL)
        ceilingOpenVelocity = (ceilingOpenVelocity + accel * dt)
            .coerceIn(-MAX_CEILING_GLIDE_SPEED, MAX_CEILING_GLIDE_SPEED)
        ceilingOpen += ceilingOpenVelocity * dt

        if (ceilingOpen < 0f) {
            ceilingOpen = 0f
            ceilingOpenVelocity = 0f
        } else if (ceilingOpen > 1f) {
            ceilingOpen = 1f
            ceilingOpenVelocity = 0f
        } else if (abs(targetCeilingOpen - ceilingOpen) < 0.0005f && abs(ceilingOpenVelocity) < 0.001f) {
            ceilingOpen = targetCeilingOpen
            ceilingOpenVelocity = 0f
        }

        if (!sealBrokenEmitted && ceilingOpen >= SEAL_BREAK_THRESHOLD) {
            sealBrokenEmitted = true
            pendingCues.addLast(RitualAudioCue.SEAL_BREAK)
        } else if (sealBrokenEmitted && ceilingOpen <= 0.02f && targetCeilingOpen <= 0.02f) {
            sealBrokenEmitted = false
        }

        // 2. Decay snow flurry burst smoothly
        if (snowFlurryIntensity > 0f) {
            snowFlurryIntensity = (snowFlurryIntensity - dt * FLURRY_DECAY_PER_SECOND).coerceAtLeast(0f)
        }

        // 2b. Advance hat-snap bounce & golden sparkle burst feedback
        if (hatSnapBounceElapsed < HAT_SNAP_BOUNCE_DURATION_SECONDS) {
            hatSnapBounceElapsed = (hatSnapBounceElapsed + dt).coerceAtMost(HAT_SNAP_BOUNCE_DURATION_SECONDS)
        }
        if (hatSnapSparkleProgress > 0f && hatSnapSparkleProgress < 1f) {
            hatSnapSparkleProgress = (hatSnapSparkleProgress + dt / HAT_SNAP_SPARKLE_DURATION_SECONDS)
                .coerceIn(0f, 1f)
        }

        // 3. Interactive ritual state machine progression
        when (phase) {
            RitualPhase.PUT_ON_SANTA_HAT -> {
                stepSantaHatLocked(dt)
            }

            RitualPhase.CEILING_OPENING -> {
                if (!skyOnlyMode) {
                    santaCelebrationElapsed += dt
                    if (!ceilingAutoOpenTriggered && santaCelebrationElapsed >= SANTA_CELEBRATION_DURATION_SECONDS) {
                        ceilingAutoOpenTriggered = true
                        if (targetCeilingOpen < 1f) {
                            targetCeilingOpen = 1f
                        }
                    }
                    if (ceilingOpen >= CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD) {
                        stargazePauseSeconds += dt
                        if (stargazePauseSeconds >= STARGAZE_PAUSE_SECONDS) {
                            enterChooseTreeLocationLocked()
                        }
                    } else if (ceilingOpen < CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD - 0.04f) {
                        stargazePauseSeconds = 0f
                    }
                }
            }

            RitualPhase.CHOOSE_TREE_LOCATION -> {
                // Waits for explicit user confirmation (tap floor reticle or `Plant Here` pill)
            }

            RitualPhase.SANTA_HOVER_TREE_GROW -> {
                if (santaArrivalProgress < 1f) {
                    santaArrivalProgress = (santaArrivalProgress + dt / SANTA_ARRIVAL_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                }
                if (!santaBlessingCueEmitted && santaArrivalProgress >= SANTA_BLESSING_SHOW_THRESHOLD) {
                    santaBlessingCueEmitted = true
                    pendingCues.addLast(RitualAudioCue.SANTA_BLESSING)
                }

                if (heroTreeGrowthProgress < 1f) {
                    heroTreeGrowthProgress = (heroTreeGrowthProgress + dt / HERO_TREE_GROWTH_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                    treeGrowthProgress = heroTreeGrowthProgress
                    emitHeroGrowthBeatCuesLocked(heroTreeGrowthProgress)
                } else {
                    postTreePauseSeconds += dt
                    if (postTreePauseSeconds >= POST_TREE_GIFT_DELAY_SECONDS) {
                        enterMysteryGiftReadyLocked()
                    }
                }
            }

            RitualPhase.MYSTERY_GIFT_READY -> {
                santaArrivalProgress = 1f
                if (giftDriftProgress < 1f) {
                    giftDriftProgress = (giftDriftProgress + dt / GIFT_DRIFT_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                }
                if (!giftArrivedCueEmitted && giftDriftProgress >= 0.90f) {
                    giftArrivedCueEmitted = true
                    pendingCues.addLast(RitualAudioCue.GIFT_APPEARED)
                }
            }

            RitualPhase.GIFT_OPENED_PICO -> {
                santaArrivalProgress = 1f
                if (giftDriftProgress < 1f) {
                    giftDriftProgress = (giftDriftProgress + dt / GIFT_DRIFT_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                }
                if (giftOpenProgress < 1f) {
                    giftOpenProgress = (giftOpenProgress + dt / GIFT_OPEN_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                }
                if (sparkleBurstProgress < 1f) {
                    sparkleBurstProgress = (sparkleBurstProgress + dt / SPARKLE_BURST_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                }
                headsetRevealElapsedSeconds += dt
                val baseSpin = if (headsetRevealElapsedSeconds >= HEADSET_SPIN_DELAY_SECONDS) {
                    HEADSET_BASE_SPIN_DEG_PER_SEC
                } else {
                    0f
                }
                val totalSpinSpeed = baseSpin + headsetSpinVelocityBonus
                if (totalSpinSpeed > 0.01f) {
                    headsetSpinAngleDegrees = (headsetSpinAngleDegrees + totalSpinSpeed * dt) % 360f
                }
                if (headsetSpinVelocityBonus > 0f) {
                    headsetSpinVelocityBonus *= exp(-dt * HEADSET_SPIN_IMPULSE_DECAY_RATE)
                    if (headsetSpinVelocityBonus < 0.25f) {
                        headsetSpinVelocityBonus = 0f
                    }
                }
            }
        }

        drainCuesLocked()
    }

    /**
     * Sets the target ceiling opening directly (from sliders, quick buttons, or snap actions).
     */
    fun setTargetCeilingOpen(progress: Float) = synchronized(lock) {
        targetCeilingOpen = progress.coerceIn(0f, 1f)
    }

    /**
     * Applies an incremental horizontal swipe delta in normalized progress units (e.g. from
     * single-hand pinch drag or two-hand push-apart gesture).
     */
    fun applyCeilingSwipeDelta(normalizedDelta: Float) = synchronized(lock) {
        if (!normalizedDelta.isFinite()) return@synchronized
        targetCeilingOpen = (targetCeilingOpen + normalizedDelta).coerceIn(0f, 1f)
    }

    /**
     * Applies a physical left-to-right hand swipe distance in meters, scaled into `[0f, 1f]`
     * ceiling opening progress (`+` opens left -> right, `-` closes right -> left).
     */
    fun applyCeilingSwipeMeters(swipeDeltaMeters: Float) = synchronized(lock) {
        if (!swipeDeltaMeters.isFinite()) return@synchronized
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
        targetCeilingOpen = when {
            openingOutward && targetCeilingOpen >= 0.28f -> 1f
            !openingOutward && targetCeilingOpen <= 0.20f -> 0f
            targetCeilingOpen >= 0.86f -> 1f
            targetCeilingOpen <= 0.10f -> 0f
            else -> targetCeilingOpen
        }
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
     * Replayable tree tap interaction: cycles lighting theme and triggers a festive snow flurry.
     */
    fun onTreeTapped(): TreeTheme = synchronized(lock) {
        if (skyOnlyMode) return@synchronized treeTheme
        if (phase != RitualPhase.SANTA_HOVER_TREE_GROW &&
            phase != RitualPhase.MYSTERY_GIFT_READY &&
            phase != RitualPhase.GIFT_OPENED_PICO
        ) {
            return@synchronized treeTheme
        }
        val next = treeTheme.next()
        treeTheme = next
        snowEnabled = true
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.85f)
        pendingCues.addLast(RitualAudioCue.SNOW_FLURRY_WHOOSH)
        pendingCues.addLast(RitualAudioCue.TREE_THEME_CHIME)
        next
    }

    /**
     * Updates the glowing floor placement reticle's target XZ coordinate (clamped cleanly inside
     * the captured room footprint with `0.85 m` wall margin).
     */
    fun updateReticleTarget(xMeters: Float, zMeters: Float) = synchronized(lock) {
        if (phase != RitualPhase.CHOOSE_TREE_LOCATION) return@synchronized
        if (!xMeters.isFinite() || !zMeters.isFinite()) return@synchronized
        val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = xMeters,
            z = zMeters,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleTargetX = clampedX
        reticleTargetZ = clampedZ
    }

    /**
     * Begins dragging the floating Santa hat during [RitualPhase.PUT_ON_SANTA_HAT].
     * Returns true when a grab starts cleanly.
     */
    fun beginHatDrag(grabberWorldPos: Vec3? = null): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.PUT_ON_SANTA_HAT) return@synchronized false
        if (hatState != SantaHatState.FLOATING_REST && hatState != SantaHatState.RETURNING) {
            return@synchronized false
        }
        val currentVisual = currentHatVisualPositionLocked()
        hatWorldPos = currentVisual
        hatVelocity = Vec3()
        hatDragGrabOffset = if (grabberWorldPos != null && grabberWorldPos.isFinite()) {
            val raw = currentVisual - grabberWorldPos
            val len = vecLength(raw)
            if (len > HAT_MAX_DIRECT_GRAB_OFFSET_METERS && len > 1e-4f) {
                raw * (HAT_MAX_DIRECT_GRAB_OFFSET_METERS / len)
            } else {
                raw
            }
        } else {
            Vec3()
        }
        hatState = SantaHatState.DRAGGING
        true
    }

    /**
     * Applies an incremental Stage-space translation [delta] (meters) while the floating Santa hat
     * is being dragged. When [isIndirect] is true (eye-pinch / ray / controller drag), gently
     * aligns depth toward mini Santa's head depth as the hat approaches so 2D drags snap cleanly
     * from any standing angle.
     *
     * Returns true when the hat magnetically snapped onto mini Santa's head during this call.
     */
    fun applyHatDragDeltaMeters(delta: Vec3, isIndirect: Boolean = false): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.PUT_ON_SANTA_HAT || hatState != SantaHatState.DRAGGING) {
            return@synchronized false
        }
        if (!delta.isFinite() || vecLength(delta) > HAT_MAX_FRAME_DRAG_DELTA_METERS) {
            return@synchronized false
        }
        val targetHead = computeCurrentMiniSantaHeadTargetLocked()
        var nextPos = hatWorldPos + delta
        if (isIndirect) {
            val toTargetX = targetHead.x - headX
            val toTargetZ = targetHead.z - headZ
            val toTargetLen = hypot(toTargetX, toTargetZ)
            if (toTargetLen > 0.15f) {
                val dirX = toTargetX / toTargetLen
                val dirZ = toTargetZ / toTargetLen
                val hatRelX = nextPos.x - headX
                val hatRelZ = nextPos.z - headZ
                val hatDepth = hatRelX * dirX + hatRelZ * dirZ
                val lateralDist = hypot(hatRelX - dirX * hatDepth, hatRelZ - dirZ * hatDepth)
                val verticalDist = abs(nextPos.y - targetHead.y)
                if (hypot(lateralDist, verticalDist) < 0.42f) {
                    val depthAdjust = (toTargetLen - hatDepth) * 0.14f
                    nextPos = Vec3(nextPos.x + dirX * depthAdjust, nextPos.y, nextPos.z + dirZ * depthAdjust)
                }
            }
        }
        hatWorldPos = clampHatInsideRoomLocked(nextPos)
        if (vecDistance(hatWorldPos, targetHead) < HAT_DRAG_SNAP_DISTANCE_METERS) {
            snapHatOntoSantaLocked()
            return@synchronized true
        }
        false
    }

    /**
     * Moves the grabbed Santa hat directly to follow a near-hand pinch point in Stage meters.
     * Returns true when the hat magnetically snapped onto mini Santa's head during this call.
     */
    fun updateHatDirectPinchPosition(pinchWorldPos: Vec3): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.PUT_ON_SANTA_HAT || hatState != SantaHatState.DRAGGING) {
            return@synchronized false
        }
        if (!pinchWorldPos.isFinite()) return@synchronized false
        hatWorldPos = clampHatInsideRoomLocked(pinchWorldPos + hatDragGrabOffset)
        val targetHead = computeCurrentMiniSantaHeadTargetLocked()
        if (vecDistance(hatWorldPos, targetHead) < HAT_DRAG_SNAP_DISTANCE_METERS) {
            snapHatOntoSantaLocked()
            return@synchronized true
        }
        false
    }

    /**
     * Ends an active hat drag. Snaps onto mini Santa's head if released within
     * [HAT_RELEASE_SNAP_DISTANCE_METERS]; otherwise springs smoothly back to [hatRestWorldPos].
     *
     * Returns true if released within snap range and snapped onto mini Santa's head.
     */
    fun endHatDrag(): Boolean = synchronized(lock) {
        if (phase != RitualPhase.PUT_ON_SANTA_HAT || hatState != SantaHatState.DRAGGING) {
            return@synchronized false
        }
        val targetHead = computeCurrentMiniSantaHeadTargetLocked()
        if (vecDistance(hatWorldPos, targetHead) <= HAT_RELEASE_SNAP_DISTANCE_METERS) {
            snapHatOntoSantaLocked()
            return@synchronized true
        }
        hatState = SantaHatState.RETURNING
        hatVelocity = Vec3()
        hatDragGrabOffset = Vec3()
        false
    }

    /**
     * Accessibility fallback: tapping the floating Santa hat flies it in a playful arc onto mini
     * Santa's head over [HAT_TAP_FLY_DURATION_SECONDS] and snaps it on cleanly.
     */
    fun onSantaHatTapped(): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.PUT_ON_SANTA_HAT) return@synchronized false
        if (hatState != SantaHatState.FLOATING_REST && hatState != SantaHatState.RETURNING) {
            return@synchronized false
        }
        hatFlyStartPos = currentHatVisualPositionLocked()
        hatWorldPos = hatFlyStartPos
        hatFlyProgress = 0f
        hatVelocity = Vec3()
        hatState = SantaHatState.FLYING_TO_HEAD
        true
    }

    /** Current locked miniature Santa anchor base position in Stage meters. */
    fun getMiniSantaAnchorPosition(): Vec3 = synchronized(lock) { miniSantaAnchorPos }

    /** Current floating Santa hat rest position in Stage meters. */
    fun getHatRestPosition(): Vec3 = synchronized(lock) { hatRestWorldPos }

    /** Alias for [confirmTreePlacement] matching the plant-tree interaction vocabulary. */
    fun confirmTreeLocation(xMeters: Float? = null, zMeters: Float? = null): Boolean =
        confirmTreePlacement(xMeters, zMeters)

    /**
     * Confirms the chosen tree spot (from tapping the reticle or pressing `Plant Here` on
     * the Cloud Crystal prompt), locks the floor anchor, and transitions into
     * [RitualPhase.SANTA_HOVER_TREE_GROW].
     */
    fun confirmTreePlacement(xMeters: Float? = null, zMeters: Float? = null): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.CHOOSE_TREE_LOCATION) return@synchronized false
        val rawX = xMeters?.takeIf { it.isFinite() } ?: reticleTargetX
        val rawZ = zMeters?.takeIf { it.isFinite() } ?: reticleTargetZ
        val (chosenX, chosenZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = rawX,
            z = rawZ,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleTargetX = chosenX
        reticleTargetZ = chosenZ
        manualTreePositionOverride = chosenX to chosenZ
        treePlaced = true
        recomputePlacementsLocked()
        startSantaAndTreeGrowthLocked()
        true
    }

    /**
     * Opens the floating mysterious gift box, lifting & tilting its lid, launching a sparkle burst,
     * and raising the PICO Space Pro headset facing the user.
     */
    fun openMysteryGift(): Boolean = synchronized(lock) {
        if (skyOnlyMode || phase != RitualPhase.MYSTERY_GIFT_READY) return@synchronized false
        val currentGiftPose = computeGiftHoverPose(
            santaOriginPos = giftOriginPos,
            anchorPos = giftAnchorPos,
            driftProgress = giftDriftProgress,
            elapsedSeconds = elapsedSeconds,
            isOpened = false
        )
        headsetRevealBaseYawDegrees = computeYawFacingUserDegrees(
            fromPos = currentGiftPose.position,
            userPos = Vec3(headX, headY, headZ),
            forwardAxisYawOffsetDegrees = 0f
        )
        setPhaseLocked(RitualPhase.GIFT_OPENED_PICO)
        giftOpenProgress = 0f
        sparkleBurstProgress = 0f
        headsetRevealElapsedSeconds = 0f
        headsetSpinAngleDegrees = 0f
        headsetSpinVelocityBonus = 0f
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.70f)
        pendingCues.addLast(RitualAudioCue.GIFT_OPENED)
        true
    }

    /**
     * Applies a joyful spin impulse and mini sparkle burst when the user taps the revealed
     * PICO Space Pro headset.
     */
    fun onHeadsetTapped(): Boolean = synchronized(lock) {
        if (phase != RitualPhase.GIFT_OPENED_PICO) return@synchronized false
        headsetSpinVelocityBonus = (headsetSpinVelocityBonus + HEADSET_TAP_SPIN_IMPULSE_DEG_PER_SEC)
            .coerceAtMost(HEADSET_MAX_SPIN_BONUS_DEG_PER_SEC)
        sparkleBurstProgress = 0f
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.35f)
        pendingCues.addLast(RitualAudioCue.HEADSET_SPIN_CHIME)
        true
    }

    /**
     * Re-enters [RitualPhase.CHOOSE_TREE_LOCATION] so the user can pick a new floor spot for the
     * tree (opening the ceiling automatically if still closed).
     */
    fun beginMoveTree() = synchronized(lock) {
        if (skyOnlyMode) return@synchronized
        hatState = SantaHatState.SNAPPED
        ceilingAutoOpenTriggered = true
        if (targetCeilingOpen < 1f) {
            targetCeilingOpen = 1f
        }
        treePlaced = false
        manualTreePositionOverride = null
        resetFinaleProgressLocked()
        recomputePlacementsLocked()
        enterChooseTreeLocationLocked()
    }

    fun triggerSnowFlurry(intensity: Float = 1f) = synchronized(lock) {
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
                if (!miniSantaAnchorLocked) {
                    miniSantaAnchorOrigin = Vec3(headX, headY, headZ)
                    miniSantaAnchorForwardXZ = Vec3(normX, 0f, normZ)
                    miniSantaAnchorLocked = true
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
        detectedCeiling = ceilingY?.let { y ->
            DetectedCeilingEstimate(
                centerXMeters = ceilingCenterX,
                heightMeters = y,
                centerZMeters = ceilingCenterZ,
                yawDegrees = ceilingYawDegrees,
                widthMeters = ceilingSpanX ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS,
                depthMeters = ceilingSpanZ ?: CeilingPlacement.DEFAULT_ROOM_SPAN_METERS,
                source = ceilingSource
            )
        }
        detectedFloor = floorY?.let { y ->
            DetectedFloorEstimate(yMeters = y, source = floorSource)
        }
        detectedPlaneCount = planeCount.coerceAtLeast(0)
        recomputePlacementsLocked()
    }

    fun setManualCeilingHeightOverride(heightMeters: Float?) = synchronized(lock) {
        manualCeilingHeightOverride = heightMeters?.coerceIn(
            CeilingPlacement.minHeightForHead(headY),
            CeilingPlacement.maxHeightForHead(headY)
        )
        recomputePlacementsLocked()
    }

    fun setManualTreeDistance(distanceMeters: Float) = synchronized(lock) {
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
     * Replays the full ritual story cleanly from [RitualPhase.PUT_ON_SANTA_HAT] (gliding the
     * ceiling closed and respawning mini Santa hatless with the floating hat beside him while
     * keeping the launch-locked ceiling swipe axis intact).
     */
    fun replayFullRitual() = synchronized(lock) {
        setPhaseLocked(if (skyOnlyMode) RitualPhase.CEILING_OPENING else RitualPhase.PUT_ON_SANTA_HAT)
        targetCeilingOpen = 0f
        stargazePauseSeconds = 0f
        santaCelebrationElapsed = 0f
        ceilingAutoOpenTriggered = false
        starDescentProgress = 0f
        treePlaced = false
        manualTreePositionOverride = null
        resetFinaleProgressLocked()
        snowFlurryIntensity = 0f
        sealBrokenEmitted = false
        hatState = SantaHatState.FLOATING_REST
        hatVelocity = Vec3()
        hatDragGrabOffset = Vec3()
        hatFlyProgress = 0f
        hatSnapBounceElapsed = HAT_SNAP_BOUNCE_DURATION_SECONDS
        hatSnapSparkleProgress = 0f
        santaPlantStartPos = null
        santaPlantStartScale = null
        if (hasReceivedHeadPose) {
            treeAnchorOriginX = headX
            treeAnchorOriginZ = headZ
            treeAnchorForwardX = headForwardX
            treeAnchorForwardZ = headForwardZ
            miniSantaAnchorOrigin = Vec3(headX, headY, headZ)
            miniSantaAnchorForwardXZ = Vec3(headForwardX, 0f, headForwardZ)
            miniSantaAnchorLocked = true
        }
        recomputePlacementsLocked()
        hatWorldPos = hatRestWorldPos
    }

    /**
     * Replays Santa's hover arrival and the hero Christmas tree growth at the currently anchored
     * floor spot while keeping the sky open. No-op while [skyOnlyMode] is enabled.
     */
    fun replayTreeGrowth() = synchronized(lock) {
        if (skyOnlyMode) return@synchronized
        hatState = SantaHatState.SNAPPED
        ceilingAutoOpenTriggered = true
        if (targetCeilingOpen < CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD) {
            targetCeilingOpen = 1f
        }
        if (manualTreePositionOverride == null) {
            manualTreePositionOverride = floorPlacement.xMeters to floorPlacement.zMeters
        }
        treePlaced = true
        recomputePlacementsLocked()
        startSantaAndTreeGrowthLocked()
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
        val easedY = easeInOutCubic(t)
        val startY = (ceilingPlacement.heightMeters - 0.15f).coerceAtLeast(floorPlacement.yMeters + 1.2f)
        val endY = floorPlacement.yMeters + 0.16f
        val y = lerp(startY, endY, easedY)

        // Gentle inward spiral that converges tightly to the landing center
        val spiralEnvelope = sin(t * PI.toFloat()) * (1f - 0.45f * t)
        val spiralRadius = 0.24f * spiralEnvelope
        val spiralAngle = t * 2.25f * 2f * PI.toFloat()
        val x = floorPlacement.xMeters + cos(spiralAngle) * spiralRadius
        val z = floorPlacement.zMeters + sin(spiralAngle) * spiralRadius

        val scale = lerp(0.55f, 1.15f, easeOutCubic(t))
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
        val visible = !skyOnlyMode && (
            phase == RitualPhase.SANTA_HOVER_TREE_GROW ||
                phase == RitualPhase.MYSTERY_GIFT_READY ||
                phase == RitualPhase.GIFT_OPENED_PICO
            )
        evaluateHeroTreeGrowthAt(
            progress = if (visible) heroTreeGrowthProgress else 0f,
            timeSeconds = elapsedSeconds
        )
    }

    /**
     * Evaluates Santa's current visibility, arrival progress, lighting/halo weight, and blessing
     * card fade opacity across all ritual phases.
     */
    fun evaluateSantaAnimation(): SantaAnimationSnapshot = synchronized(lock) {
        if (skyOnlyMode) {
            return@synchronized SantaAnimationSnapshot(
                visible = false,
                arrivalProgress = 0f,
                blessingVisible = false,
                blessingOpacity = 0f,
                keyLightFactor = 0f,
                haloIntensity = 0f
            )
        }
        return@synchronized when (phase) {
            RitualPhase.PUT_ON_SANTA_HAT -> SantaAnimationSnapshot(
                visible = true,
                arrivalProgress = 0f,
                blessingVisible = false,
                blessingOpacity = 0f,
                keyLightFactor = 0.68f,
                haloIntensity = 0.90f
            )

            RitualPhase.CEILING_OPENING,
            RitualPhase.CHOOSE_TREE_LOCATION -> SantaAnimationSnapshot(
                visible = true,
                arrivalProgress = 0f,
                blessingVisible = false,
                blessingOpacity = 0f,
                keyLightFactor = 0.72f,
                haloIntensity = 0.85f
            )

            RitualPhase.SANTA_HOVER_TREE_GROW,
            RitualPhase.MYSTERY_GIFT_READY,
            RitualPhase.GIFT_OPENED_PICO -> {
                val arrival = santaArrivalProgress.coerceIn(0f, 1f)
                val blessingOpacity = easeOutCubic(
                    segmentProgress(arrival, SANTA_BLESSING_SHOW_THRESHOLD, SANTA_BLESSING_FULL_THRESHOLD)
                )
                SantaAnimationSnapshot(
                    visible = true,
                    arrivalProgress = arrival,
                    blessingVisible = blessingOpacity > 0.01f,
                    blessingOpacity = blessingOpacity,
                    keyLightFactor = lerp(0.72f, 1.0f, arrival),
                    haloIntensity = lerp(0.85f, 1.0f, arrival)
                )
            }
        }
    }

    /**
     * Evaluates Santa Claus's current Stage-space pose across the full ritual (miniature Santa in
     * front of the user -> celebration hop & rise -> elevated waiting hover -> smooth scale-up and
     * glide beside the planted Christmas tree).
     */
    fun evaluateSantaHoverPose(
        forwardAxisYawOffsetDegrees: Float = 0f,
        nominalSantaHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS
    ): SantaHoverPose = synchronized(lock) {
        evaluateSantaHoverPoseLocked(forwardAxisYawOffsetDegrees, nominalSantaHeightMeters)
    }

    /**
     * Evaluates the floating/docked Santa hat pose, proximity glow on mini Santa's head halo, snap
     * spring bounce scale, and golden sparkle burst state.
     */
    fun evaluateSantaHat(
        forwardAxisYawOffsetDegrees: Float = 0f
    ): SantaHatSnapshot = synchronized(lock) {
        val visible = !skyOnlyMode
        val headTarget = computeCurrentMiniSantaHeadTargetLocked()
        val currentPos = if (hatState == SantaHatState.SNAPPED) headTarget else currentHatVisualPositionLocked()
        val restYaw = computeYawFacingUserDegrees(hatRestWorldPos, miniSantaAnchorOrigin, forwardAxisYawOffsetDegrees)
        val yaw = when (hatState) {
            SantaHatState.FLOATING_REST,
            SantaHatState.RETURNING -> restYaw

            SantaHatState.DRAGGING -> computeYawFacingUserDegrees(
                currentPos,
                Vec3(headX, headY, headZ),
                forwardAxisYawOffsetDegrees
            )

            SantaHatState.FLYING_TO_HEAD -> {
                val t = easeInOutCubic(hatFlyProgress)
                restYaw + shortestAngleDeltaDegrees(restYaw, miniSantaLockedYawDegrees + forwardAxisYawOffsetDegrees) * t
            }

            SantaHatState.SNAPPED -> miniSantaLockedYawDegrees + forwardAxisYawOffsetDegrees
        }
        val dist = vecDistance(currentPos, headTarget)
        val proximity = if (phase == RitualPhase.PUT_ON_SANTA_HAT && hatState != SantaHatState.SNAPPED) {
            1f - ((dist - HAT_DRAG_SNAP_DISTANCE_METERS) /
                (HAT_PROXIMITY_GLOW_START_METERS - HAT_DRAG_SNAP_DISTANCE_METERS)).coerceIn(0f, 1f)
        } else {
            0f
        }
        val tiltZ = when (hatState) {
            SantaHatState.FLOATING_REST -> 10f + sin(elapsedSeconds * 1.9f + 0.6f) * 6f
            SantaHatState.DRAGGING -> (1f - proximity) * 5f * sin(elapsedSeconds * 3.0f)
            SantaHatState.RETURNING -> 8f
            SantaHatState.FLYING_TO_HEAD -> 12f * (1f - easeInOutCubic(hatFlyProgress))
            SantaHatState.SNAPPED -> 0f
        }
        val scale = when (hatState) {
            SantaHatState.DRAGGING -> MINI_SANTA_SCALE * 1.07f
            else -> MINI_SANTA_SCALE
        }
        val bounceScale = if (hatState == SantaHatState.SNAPPED &&
            hatSnapBounceElapsed < HAT_SNAP_BOUNCE_DURATION_SECONDS
        ) {
            val bt = (hatSnapBounceElapsed / HAT_SNAP_BOUNCE_DURATION_SECONDS).coerceIn(0f, 1f)
            1f + 0.16f * sin(bt * PI.toFloat()) * exp(-bt * 2.8f)
        } else {
            1f
        }
        val showTarget = visible && phase == RitualPhase.PUT_ON_SANTA_HAT && hatState != SantaHatState.SNAPPED
        val showHalo = visible && phase == RitualPhase.PUT_ON_SANTA_HAT &&
            hatState != SantaHatState.SNAPPED && hatState != SantaHatState.FLYING_TO_HEAD
        SantaHatSnapshot(
            visible = visible,
            state = hatState,
            worldPosition = currentPos,
            yawDegrees = yaw,
            tiltZDegrees = tiltZ,
            scale = scale,
            targetHeadWorldPos = headTarget,
            proximityToHead = proximity,
            showTargetHalo = showTarget,
            showHatHalo = showHalo,
            dockBounceScale = bounceScale,
            snapSparkleProgress = hatSnapSparkleProgress,
            snapSparkleOrigin = hatSnapSparkleOrigin
        )
    }

    /**
     * Evaluates the floating mysterious gift box's Stage-space drift/hover pose.
     */
    fun evaluateGiftHoverPose(): GiftHoverPose = synchronized(lock) {
        computeGiftHoverPose(
            santaOriginPos = giftOriginPos,
            anchorPos = giftAnchorPos,
            driftProgress = giftDriftProgress,
            elapsedSeconds = elapsedSeconds,
            isOpened = phase == RitualPhase.GIFT_OPENED_PICO
        )
    }

    /**
     * Evaluates the mysterious gift lid lift/tilt/fade, sparkle burst, and rising PICO Space Pro
     * showcase animation snapshot.
     */
    fun evaluateGiftReveal(baseRimYMeters: Float = 0.1905f): GiftRevealSnapshot = synchronized(lock) {
        val giftVisible = !skyOnlyMode && (
            phase == RitualPhase.MYSTERY_GIFT_READY || phase == RitualPhase.GIFT_OPENED_PICO
            )
        evaluateGiftRevealAt(
            giftVisible = giftVisible,
            isOpened = phase == RitualPhase.GIFT_OPENED_PICO,
            driftProgress = giftDriftProgress,
            openProgress = giftOpenProgress,
            sparkleBurstProgress = sparkleBurstProgress,
            headsetSpinAngleDegrees = headsetSpinAngleDegrees,
            baseRimYMeters = baseRimYMeters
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
        val santaBlessing = !skyOnlyMode && (
            phase == RitualPhase.SANTA_HOVER_TREE_GROW ||
                phase == RitualPhase.MYSTERY_GIFT_READY ||
                phase == RitualPhase.GIFT_OPENED_PICO
            ) && santaArrivalProgress >= SANTA_BLESSING_SHOW_THRESHOLD
        val giftReady = !skyOnlyMode && phase == RitualPhase.MYSTERY_GIFT_READY && giftDriftProgress >= 0.45f
        RitualUiState(
            skyOnlyMode = skyOnlyMode,
            phase = phase,
            act = act,
            santaHatSnapped = hatState == SantaHatState.SNAPPED,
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
            santaBlessingVisible = santaBlessing,
            isGiftReadyToOpen = giftReady,
            constellationsEnabled = constellationsEnabled,
            snowEnabled = snowEnabled,
            audioEnabled = audioEnabled,
            hudHidden = hudHidden,
            snowFlurryIntensity = snowFlurryIntensity,
            spatialDataPermissionGranted = spatialDataPermissionGranted,
            detectedPlaneCount = detectedPlaneCount
        )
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

        val effectiveFloor = if (manualFloorOffsetY != null) {
            DetectedFloorEstimate(
                yMeters = manualFloorOffsetY!!,
                source = SurfaceSource.MANUAL_FALLBACK
            )
        } else {
            detectedFloor
        }

        val (resolvedTreeX, resolvedTreeZ) = if (manualTreePositionOverride != null) {
            manualTreePositionOverride!!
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

        if (phase == RitualPhase.CHOOSE_TREE_LOCATION) {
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
        recomputeMiniSantaAndHatAnchorsLocked()
    }

    private fun recomputeMiniSantaAndHatAnchorsLocked() {
        miniSantaAnchorPos = computeMiniSantaAnchorPosition(
            launchHeadPos = miniSantaAnchorOrigin,
            launchForwardXZ = miniSantaAnchorForwardXZ,
            ceiling = ceilingPlacement,
            floorY = floorPlacement.yMeters
        )
        miniSantaLockedYawDegrees = computeYawFacingUserDegrees(
            fromPos = miniSantaAnchorPos,
            userPos = miniSantaAnchorOrigin,
            forwardAxisYawOffsetDegrees = 0f
        )
        hatRestWorldPos = computeSantaHatRestPosition(
            miniSantaPos = miniSantaAnchorPos,
            launchHeadPos = miniSantaAnchorOrigin,
            launchForwardXZ = miniSantaAnchorForwardXZ,
            ceiling = ceilingPlacement,
            floorY = floorPlacement.yMeters
        )
        if (hatState == SantaHatState.FLOATING_REST) {
            hatWorldPos = hatRestWorldPos
        }
    }

    private fun currentHatVisualPositionLocked(): Vec3 {
        return if (hatState == SantaHatState.FLOATING_REST) {
            val bobY = sin(elapsedSeconds * 2.6f) * HAT_REST_BOB_AMPLITUDE_METERS
            Vec3(hatRestWorldPos.x, hatRestWorldPos.y + bobY, hatRestWorldPos.z)
        } else {
            hatWorldPos
        }
    }

    private fun computeCurrentMiniSantaHeadTargetLocked(): Vec3 {
        val bobY = sin(elapsedSeconds * 2.1f) * MINI_SANTA_BOB_AMPLITUDE_METERS
        val santaPos = Vec3(miniSantaAnchorPos.x, miniSantaAnchorPos.y + bobY, miniSantaAnchorPos.z)
        return computeSantaHeadSnapWorldPos(
            santaPos = santaPos,
            santaYawDegrees = miniSantaLockedYawDegrees,
            santaScale = MINI_SANTA_SCALE
        )
    }

    private fun clampHatInsideRoomLocked(pos: Vec3): Vec3 {
        val (cx, cz) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = pos.x,
            z = pos.z,
            ceiling = ceilingPlacement,
            wallMarginMeters = 0.15f
        )
        val minY = floorPlacement.yMeters + 0.12f
        val maxY = maxOf(minY, ceilingPlacement.heightMeters - 0.10f)
        return Vec3(cx, pos.y.coerceIn(minY, maxY), cz)
    }

    private fun stepSantaHatLocked(dt: Float) {
        if (skyOnlyMode) return
        when (hatState) {
            SantaHatState.FLOATING_REST -> {
                hatWorldPos = hatRestWorldPos
            }

            SantaHatState.DRAGGING -> {
                val target = computeCurrentMiniSantaHeadTargetLocked()
                if (vecDistance(hatWorldPos, target) < HAT_DRAG_SNAP_DISTANCE_METERS) {
                    snapHatOntoSantaLocked()
                }
            }

            SantaHatState.RETURNING -> {
                val dx = hatRestWorldPos.x - hatWorldPos.x
                val dy = hatRestWorldPos.y - hatWorldPos.y
                val dz = hatRestWorldPos.z - hatWorldPos.z
                var vx = hatVelocity.x + (dx * HAT_RETURN_SPRING_STIFFNESS - hatVelocity.x * HAT_RETURN_SPRING_DAMPING) * dt
                var vy = hatVelocity.y + (dy * HAT_RETURN_SPRING_STIFFNESS - hatVelocity.y * HAT_RETURN_SPRING_DAMPING) * dt
                var vz = hatVelocity.z + (dz * HAT_RETURN_SPRING_STIFFNESS - hatVelocity.z * HAT_RETURN_SPRING_DAMPING) * dt
                val speed = sqrt(vx * vx + vy * vy + vz * vz)
                if (speed > HAT_RETURN_MAX_SPEED && speed > 1e-4f) {
                    val scale = HAT_RETURN_MAX_SPEED / speed
                    vx *= scale
                    vy *= scale
                    vz *= scale
                }
                hatVelocity = Vec3(vx, vy, vz)
                hatWorldPos = Vec3(hatWorldPos.x + vx * dt, hatWorldPos.y + vy * dt, hatWorldPos.z + vz * dt)
                if (vecDistance(hatWorldPos, hatRestWorldPos) < 0.004f && speed < 0.02f) {
                    hatWorldPos = hatRestWorldPos
                    hatVelocity = Vec3()
                    hatState = SantaHatState.FLOATING_REST
                }
            }

            SantaHatState.FLYING_TO_HEAD -> {
                hatFlyProgress = (hatFlyProgress + dt / HAT_TAP_FLY_DURATION_SECONDS).coerceIn(0f, 1f)
                val target = computeCurrentMiniSantaHeadTargetLocked()
                val eased = easeInOutCubic(hatFlyProgress)
                val arcLift = sin(hatFlyProgress * PI.toFloat()) * HAT_TAP_FLY_ARC_HEIGHT_METERS
                hatWorldPos = Vec3(
                    x = lerp(hatFlyStartPos.x, target.x, eased),
                    y = lerp(hatFlyStartPos.y, target.y, eased) + arcLift,
                    z = lerp(hatFlyStartPos.z, target.z, eased)
                )
                if (hatFlyProgress >= 1f) {
                    snapHatOntoSantaLocked()
                }
            }

            SantaHatState.SNAPPED -> Unit
        }
    }

    private fun snapHatOntoSantaLocked() {
        val headTarget = computeCurrentMiniSantaHeadTargetLocked()
        hatState = SantaHatState.SNAPPED
        hatWorldPos = headTarget
        hatVelocity = Vec3()
        hatDragGrabOffset = Vec3()
        hatSnapBounceElapsed = 0f
        hatSnapSparkleOrigin = headTarget
        hatSnapSparkleProgress = 0.001f
        santaCelebrationElapsed = 0f
        ceilingAutoOpenTriggered = false
        stargazePauseSeconds = 0f
        pendingCues.addLast(RitualAudioCue.HAT_SNAP_CHIME)
        setPhaseLocked(RitualPhase.CEILING_OPENING)
    }

    private fun evaluateSantaHoverPoseLocked(
        forwardAxisYawOffsetDegrees: Float = 0f,
        nominalSantaHeightMeters: Float = SANTA_NOMINAL_HEIGHT_METERS
    ): SantaHoverPose {
        val headPos = Vec3(headX, headY, headZ)
        return when (phase) {
            RitualPhase.PUT_ON_SANTA_HAT -> {
                val bobY = sin(elapsedSeconds * 2.1f) * MINI_SANTA_BOB_AMPLITUDE_METERS
                SantaHoverPose(
                    position = Vec3(miniSantaAnchorPos.x, miniSantaAnchorPos.y + bobY, miniSantaAnchorPos.z),
                    yawDegrees = miniSantaLockedYawDegrees + forwardAxisYawOffsetDegrees,
                    scale = MINI_SANTA_SCALE
                )
            }

            RitualPhase.CEILING_OPENING -> {
                val celebT = (santaCelebrationElapsed / SANTA_CELEBRATION_DURATION_SECONDS).coerceIn(0f, 1f)
                val hopY = sin(celebT * PI.toFloat()) * 0.14f * (1f - 0.15f * celebT)
                val wiggleYaw = sin(celebT * 2f * PI.toFloat()) * 10f * (1f - celebT)
                val postCelebT = ((santaCelebrationElapsed - SANTA_CELEBRATION_DURATION_SECONDS) / 2.6f)
                    .coerceIn(0f, 1f)
                val riseT = easeInOutCubic(maxOf(ceilingOpen, postCelebT))
                val waitPos = computeSantaWaitingHoverPosition(
                    miniSantaAnchorPos = miniSantaAnchorPos,
                    launchForwardXZ = miniSantaAnchorForwardXZ,
                    ceiling = ceilingPlacement,
                    floorY = floorPlacement.yMeters,
                    miniScale = MINI_SANTA_SCALE,
                    nominalHeightMeters = nominalSantaHeightMeters
                )
                val pos = Vec3(
                    x = lerp(miniSantaAnchorPos.x, waitPos.x, riseT),
                    y = lerp(miniSantaAnchorPos.y, waitPos.y, riseT) + hopY + sin(elapsedSeconds * 2.0f) * 0.024f * riseT,
                    z = lerp(miniSantaAnchorPos.z, waitPos.z, riseT)
                )
                val lockedYaw = miniSantaLockedYawDegrees + forwardAxisYawOffsetDegrees
                val faceYaw = computeYawFacingUserDegrees(pos, headPos, forwardAxisYawOffsetDegrees)
                val yaw = lockedYaw + shortestAngleDeltaDegrees(lockedYaw, faceYaw) * celebT + wiggleYaw
                SantaHoverPose(position = pos, yawDegrees = yaw, scale = MINI_SANTA_SCALE)
            }

            RitualPhase.CHOOSE_TREE_LOCATION -> {
                val waitPos = computeSantaWaitingHoverPosition(
                    miniSantaAnchorPos = miniSantaAnchorPos,
                    launchForwardXZ = miniSantaAnchorForwardXZ,
                    ceiling = ceilingPlacement,
                    floorY = floorPlacement.yMeters,
                    miniScale = MINI_SANTA_SCALE,
                    nominalHeightMeters = nominalSantaHeightMeters
                )
                val pos = Vec3(waitPos.x, waitPos.y + sin(elapsedSeconds * 1.85f) * 0.045f, waitPos.z)
                SantaHoverPose(
                    position = pos,
                    yawDegrees = computeYawFacingUserDegrees(pos, headPos, forwardAxisYawOffsetDegrees),
                    scale = MINI_SANTA_SCALE
                )
            }

            RitualPhase.SANTA_HOVER_TREE_GROW,
            RitualPhase.MYSTERY_GIFT_READY,
            RitualPhase.GIFT_OPENED_PICO -> computeSantaHoverPose(
                treePos = Vec3(floorPlacement.xMeters, floorPlacement.yMeters, floorPlacement.zMeters),
                headPos = headPos,
                ceiling = ceilingPlacement,
                floorY = floorPlacement.yMeters,
                arrivalProgress = santaArrivalProgress,
                elapsedSeconds = elapsedSeconds,
                sideReferenceHeadPos = santaSideReferenceHeadPos,
                nominalSantaHeightMeters = nominalSantaHeightMeters,
                forwardAxisYawOffsetDegrees = forwardAxisYawOffsetDegrees,
                startPos = santaPlantStartPos,
                startScale = santaPlantStartScale
            )
        }
    }

    private fun setPhaseLocked(newPhase: RitualPhase) {
        phase = newPhase
        act = when (newPhase) {
            RitualPhase.PUT_ON_SANTA_HAT,
            RitualPhase.CEILING_OPENING -> RitualAct.ACT1_CEILING_SKY
            RitualPhase.CHOOSE_TREE_LOCATION -> RitualAct.ACT2_STAR_DESCENT
            RitualPhase.SANTA_HOVER_TREE_GROW,
            RitualPhase.MYSTERY_GIFT_READY,
            RitualPhase.GIFT_OPENED_PICO -> RitualAct.ACT3_TREE_BLOOM
        }
    }

    private fun enterChooseTreeLocationLocked() {
        setPhaseLocked(RitualPhase.CHOOSE_TREE_LOCATION)
        val rawX = headX + headForwardX * TREE_RETICLE_FALLBACK_DISTANCE_METERS
        val rawZ = headZ + headForwardZ * TREE_RETICLE_FALLBACK_DISTANCE_METERS
        val (seedX, seedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = rawX,
            z = rawZ,
            ceiling = ceilingPlacement,
            wallMarginMeters = TREE_RETICLE_WALL_MARGIN_METERS
        )
        reticleTargetX = seedX
        reticleTargetZ = seedZ
        reticleSessionId++
        pendingCues.addLast(RitualAudioCue.RETICLE_READY)
    }

    private fun startSantaAndTreeGrowthLocked() {
        val currentPose = evaluateSantaHoverPoseLocked()
        santaPlantStartPos = currentPose.position
        santaPlantStartScale = currentPose.scale
        hatState = SantaHatState.SNAPPED
        santaSideReferenceHeadPos = Vec3(headX, headY, headZ)
        resetFinaleProgressLocked()
        setPhaseLocked(RitualPhase.SANTA_HOVER_TREE_GROW)
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.55f)
        pendingCues.addLast(RitualAudioCue.TREE_PLACED)
    }

    private fun enterMysteryGiftReadyLocked() {
        val santaPose = computeSantaHoverPose(
            treePos = Vec3(floorPlacement.xMeters, floorPlacement.yMeters, floorPlacement.zMeters),
            headPos = Vec3(headX, headY, headZ),
            ceiling = ceilingPlacement,
            floorY = floorPlacement.yMeters,
            arrivalProgress = 1f,
            elapsedSeconds = elapsedSeconds,
            sideReferenceHeadPos = santaSideReferenceHeadPos
        )
        giftOriginPos = Vec3(santaPose.position.x, santaPose.position.y + 0.62f, santaPose.position.z)
        giftAnchorPos = computeGiftAnchorPosition(
            headPos = Vec3(headX, headY, headZ),
            headForwardXZ = Vec3(headForwardX, 0f, headForwardZ),
            ceiling = ceilingPlacement,
            floorY = floorPlacement.yMeters
        )
        giftDriftProgress = 0f
        giftOpenProgress = 0f
        sparkleBurstProgress = 0f
        giftArrivedCueEmitted = false
        setPhaseLocked(RitualPhase.MYSTERY_GIFT_READY)
    }

    private fun resetFinaleProgressLocked() {
        santaArrivalProgress = 0f
        heroTreeGrowthProgress = 0f
        treeGrowthProgress = 0f
        postTreePauseSeconds = 0f
        giftDriftProgress = 0f
        giftOpenProgress = 0f
        sparkleBurstProgress = 0f
        headsetRevealElapsedSeconds = 0f
        headsetSpinAngleDegrees = 0f
        headsetSpinVelocityBonus = 0f
        santaBlessingCueEmitted = false
        giftArrivedCueEmitted = false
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
        const val SPRING_DAMPING: Float = 6.8f
        const val MAX_CEILING_GLIDE_SPEED: Float = 0.42f
        const val MAX_CEILING_GLIDE_ACCEL: Float = 1.50f

        const val SEAL_BREAK_THRESHOLD: Float = 0.06f
        const val CHOOSE_TREE_TRIGGER_OPEN_THRESHOLD: Float = 0.96f
        const val STARGAZE_PAUSE_SECONDS: Float = 1.5f
        const val SANTA_CELEBRATION_DURATION_SECONDS: Float = 0.8f
        const val HAT_DRAG_SNAP_DISTANCE_METERS: Float = 0.18f
        const val HAT_RELEASE_SNAP_DISTANCE_METERS: Float = 0.28f
        const val HAT_PROXIMITY_GLOW_START_METERS: Float = 0.55f
        const val HAT_DIRECT_PINCH_GRAB_RADIUS_METERS: Float = 0.18f
        const val HAT_MAX_DIRECT_GRAB_OFFSET_METERS: Float = 0.08f
        const val HAT_MAX_FRAME_DRAG_DELTA_METERS: Float = 0.60f
        const val HAT_TAP_FLY_DURATION_SECONDS: Float = 0.65f
        const val HAT_TAP_FLY_ARC_HEIGHT_METERS: Float = 0.22f
        const val HAT_SNAP_BOUNCE_DURATION_SECONDS: Float = 0.42f
        const val HAT_SNAP_SPARKLE_DURATION_SECONDS: Float = 1.35f
        const val HAT_REST_BOB_AMPLITUDE_METERS: Float = 0.022f
        const val MINI_SANTA_BOB_AMPLITUDE_METERS: Float = 0.016f
        const val HAT_RETURN_SPRING_STIFFNESS: Float = 48.0f
        const val HAT_RETURN_SPRING_DAMPING: Float = 13.8f
        const val HAT_RETURN_MAX_SPEED: Float = 4.5f
        const val SANTA_ARRIVAL_DURATION_SECONDS: Float = 3.2f
        const val SANTA_BLESSING_SHOW_THRESHOLD: Float = 0.42f
        const val SANTA_BLESSING_FULL_THRESHOLD: Float = 0.78f
        const val HERO_TREE_GROWTH_DURATION_SECONDS: Float = 6.5f
        const val POST_TREE_GIFT_DELAY_SECONDS: Float = 2.5f
        const val GIFT_DRIFT_DURATION_SECONDS: Float = 2.0f
        const val GIFT_OPEN_DURATION_SECONDS: Float = 1.4f
        const val SPARKLE_BURST_DURATION_SECONDS: Float = 1.85f
        const val HEADSET_SPIN_DELAY_SECONDS: Float = 0.55f
        const val HEADSET_BASE_SPIN_DEG_PER_SEC: Float = 22f
        const val HEADSET_TAP_SPIN_IMPULSE_DEG_PER_SEC: Float = 260f
        const val HEADSET_MAX_SPIN_BONUS_DEG_PER_SEC: Float = 520f
        const val HEADSET_SPIN_IMPULSE_DECAY_RATE: Float = 2.2f

        const val HERO_BEAT_BASE_START: Float = 0.00f
        const val HERO_BEAT_BASE_END: Float = 0.28f
        const val HERO_BEAT_FOLIAGE_START: Float = 0.14f
        const val HERO_BEAT_FOLIAGE_END: Float = 0.74f
        const val HERO_BEAT_DECOR_START: Float = 0.54f
        const val HERO_BEAT_DECOR_END: Float = 0.90f
        const val HERO_BEAT_STAR_START: Float = 0.80f
        const val HERO_BEAT_STAR_END: Float = 1.00f
        const val HERO_PART_MIN_SCALE: Float = 0.01f

        const val GIFT_LID_LIFT_METERS: Float = 0.32f
        const val GIFT_LID_TILT_DEGREES: Float = 32f
        const val GIFT_LID_SIDE_OFFSET_METERS: Float = 0.09f
        const val HEADSET_RISE_ABOVE_RIM_METERS: Float = 0.28f
        const val HEADSET_START_SCALE: Float = 0.40f
        const val HEADSET_END_SCALE: Float = 1.25f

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
            val p = progress.coerceIn(0f, 1f)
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

            val baseScale = lerp(HERO_PART_MIN_SCALE, 1f, easeOutCubic(baseT))
            val foliageScale = if (foliageT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(foliageT, 0.25f))
            val decorScale = if (decorT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(decorT, 0.50f))
            val starScale = if (starT <= 0f) 0f else lerp(HERO_PART_MIN_SCALE, 1f, easeOutBack(starT, 0.78f))

            val pulse = 0.88f + 0.12f * sin(timeSeconds * 2.4f)
            val lightsBase = easeOutCubic(decorT) * 0.65f + easeOutCubic(starT) * 0.35f

            return HeroTreeGrowthSnapshot(
                activeBeat = resolveHeroActiveBeat(p),
                baseScale = baseScale,
                foliageScale = foliageScale,
                decorScale = decorScale,
                starScale = starScale,
                lightsIntensity = (lightsBase * pulse).coerceIn(0f, 1.15f),
                seedImpactRingProgress = segmentProgress(p, 0f, 0.18f)
            )
        }

        /**
         * Pure evaluation of the mystery gift lid opening, fade-out, and rising PICO Space Pro
         * reveal transform values.
         */
        fun evaluateGiftRevealAt(
            giftVisible: Boolean,
            isOpened: Boolean,
            driftProgress: Float,
            openProgress: Float,
            sparkleBurstProgress: Float = 0f,
            headsetSpinAngleDegrees: Float = 0f,
            baseRimYMeters: Float = 0.1905f
        ): GiftRevealSnapshot {
            val safeDrift = driftProgress.coerceIn(0f, 1f)
            val safeOpen = if (isOpened) openProgress.coerceIn(0f, 1f) else 0f
            val safeSparkle = if (isOpened) sparkleBurstProgress.coerceIn(0f, 1f) else 0f
            val startY = (baseRimYMeters - 0.065f).coerceAtLeast(0.06f)
            if (!giftVisible) {
                return GiftRevealSnapshot(
                    giftVisible = false,
                    driftProgress = 0f,
                    openProgress = 0f,
                    lidLiftMeters = 0f,
                    lidTiltDegrees = 0f,
                    lidSideOffsetMeters = 0f,
                    lidOpacity = 1f,
                    lidVisible = false,
                    headsetVisible = false,
                    headsetRiseMeters = startY,
                    headsetScale = HEADSET_START_SCALE,
                    headsetSpinAngleDegrees = 0f,
                    sparkleBurstProgress = 0f,
                    showcaseLightIntensity = 0f
                )
            }
            val lidEase = easeOutCubic(safeOpen)
            val lidLift = GIFT_LID_LIFT_METERS * lidEase
            val lidTilt = GIFT_LID_TILT_DEGREES * lidEase
            val lidSide = GIFT_LID_SIDE_OFFSET_METERS * lidEase
            val lidOpacity = if (isOpened) {
                (1f - easeOutCubic(segmentProgress(safeOpen, 0.20f, 1.0f))).coerceIn(0f, 1f)
            } else {
                1f
            }
            val lidVisible = !isOpened || lidOpacity > 0.02f

            val headsetT = easeOutCubic(segmentProgress(safeOpen, 0.12f, 1.0f))
            val endY = baseRimYMeters + HEADSET_RISE_ABOVE_RIM_METERS
            val headsetRise = lerp(startY, endY, headsetT)
            val headsetScale = if (isOpened) {
                lerp(HEADSET_START_SCALE, HEADSET_END_SCALE, easeOutBack(headsetT, overshoot = 0.28f))
            } else {
                HEADSET_START_SCALE
            }
            val showcaseLight = if (isOpened) {
                easeOutCubic(segmentProgress(safeOpen, 0.08f, 0.85f))
            } else {
                0f
            }
            return GiftRevealSnapshot(
                giftVisible = true,
                driftProgress = safeDrift,
                openProgress = safeOpen,
                lidLiftMeters = lidLift,
                lidTiltDegrees = lidTilt,
                lidSideOffsetMeters = lidSide,
                lidOpacity = lidOpacity,
                lidVisible = lidVisible,
                headsetVisible = isOpened && safeOpen >= 0.05f,
                headsetRiseMeters = headsetRise,
                headsetScale = headsetScale,
                headsetSpinAngleDegrees = if (isOpened) headsetSpinAngleDegrees else 0f,
                sparkleBurstProgress = safeSparkle,
                showcaseLightIntensity = showcaseLight
            )
        }

        fun resolveActiveBeat(progress: Float): TreeGrowthBeat {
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
            val p = progress.coerceIn(0f, 1f)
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

            val pulse = 0.88f + 0.12f * sin(timeSeconds * 2.6f)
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
            if (end <= start) return if (value >= end) 1f else 0f
            return ((value - start) / (end - start)).coerceIn(0f, 1f)
        }

        fun easeOutCubic(t: Float): Float {
            val c = t.coerceIn(0f, 1f)
            return 1f - (1f - c).pow(3)
        }

        fun easeInOutCubic(t: Float): Float {
            val c = t.coerceIn(0f, 1f)
            return if (c < 0.5f) {
                4f * c * c * c
            } else {
                1f - (-2f * c + 2f).pow(3) / 2f
            }
        }

        fun easeOutBack(t: Float, overshoot: Float = 1.5f): Float {
            val c = t.coerceIn(0f, 1f)
            if (c <= 0f) return 0f
            if (c >= 1f) return 1f
            val c3 = overshoot + 1f
            val u = c - 1f
            return (1f + c3 * u * u * u + overshoot * u * u).coerceAtLeast(0f)
        }

        private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

        private fun vecLength(v: Vec3): Float = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

        private fun vecDistance(a: Vec3, b: Vec3): Float = vecLength(a - b)

        private fun shortestAngleDeltaDegrees(fromDeg: Float, toDeg: Float): Float {
            return ((toDeg - fromDeg) % 360f + 540f) % 360f - 180f
        }
    }
}
