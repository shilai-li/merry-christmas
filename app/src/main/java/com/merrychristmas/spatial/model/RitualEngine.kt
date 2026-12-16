package com.merrychristmas.spatial.model

import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.DetectedCeilingEstimate
import com.merrychristmas.spatial.spatial.DetectedFloorEstimate
import com.merrychristmas.spatial.spatial.RoomSurfaceProvider
import com.merrychristmas.spatial.spatial.RoomSurfaceSnapshot
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin

/**
 * Thread-safe, pure-Kotlin deterministic state machine and animation physics engine for the 3-Act
 * Mixed Reality Christmas ritual loop.
 *
 * All state mutations, simulation ticks, and snapshot reads are synchronized via an internal lock
 * so background tracking/plane-detection coroutines, UI control callbacks, and the 60 Hz ECS loop
 * can safely interact without data races.
 */
class RitualEngine(
    private val surfaceProvider: RoomSurfaceProvider = DefaultRoomSurfaceProvider()
) {
    private val lock = Any()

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

    /** Act 3 staged tree growth progress in [0f, 1f]. */
    @Volatile
    var treeGrowthProgress: Float = 0f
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
    var snowEnabled: Boolean = true
        private set

    @Volatile
    var starlightShaftsEnabled: Boolean = true
        private set

    @Volatile
    var seamGuideVisible: Boolean = true
        private set

    @Volatile
    var audioEnabled: Boolean = true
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

    private val pendingCues = ArrayDeque<RitualAudioCue>()

    /**
     * Advances spring physics, Act 1 -> Act 2 -> Act 3 transitions, and celebratory pulses by
     * [deltaSeconds]. Returns any discrete audio cues triggered during this tick.
     */
    fun step(deltaSeconds: Float): List<RitualAudioCue> = synchronized(lock) {
        val dt = deltaSeconds.coerceIn(0f, MAX_DT_SECONDS)
        if (dt <= 0f) return@synchronized drainCuesLocked()

        elapsedSeconds += dt

        // 1. Critically-smooth spring for wall-to-wall ceiling panels
        val force = (targetCeilingOpen - ceilingOpen) * SPRING_STIFFNESS
        ceilingOpenVelocity = (ceilingOpenVelocity + force * dt) * (1f - (SPRING_DAMPING * dt).coerceAtMost(0.95f))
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

        // 3. Act state machine progression
        when (act) {
            RitualAct.ACT1_CEILING_SKY -> {
                if (ceilingOpen >= ACT2_TRIGGER_OPEN_THRESHOLD) {
                    act = RitualAct.ACT2_STAR_DESCENT
                    starDescentProgress = 0f
                    pendingCues.addLast(RitualAudioCue.STAR_DESCENT_START)
                }
            }

            RitualAct.ACT2_STAR_DESCENT -> {
                starDescentProgress = (starDescentProgress + dt / ACT2_DESCENT_DURATION_SECONDS)
                    .coerceIn(0f, 1f)
                if (starDescentProgress >= 1f) {
                    act = RitualAct.ACT3_TREE_BLOOM
                    treeGrowthProgress = 0f
                    resetBeatCuesLocked()
                    snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.65f)
                    pendingCues.addLast(RitualAudioCue.STAR_LANDED)
                }
            }

            RitualAct.ACT3_TREE_BLOOM -> {
                if (treeGrowthProgress < 1f) {
                    treeGrowthProgress = (treeGrowthProgress + dt / ACT3_GROWTH_DURATION_SECONDS)
                        .coerceIn(0f, 1f)
                    emitGrowthBeatCuesLocked(treeGrowthProgress)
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
     * Applies a physical hand-separation change in meters, scaled into [0f, 1f] ceiling open progress.
     */
    fun applyTwoHandSpreadDelta(separationDeltaMeters: Float) = synchronized(lock) {
        if (!separationDeltaMeters.isFinite()) return@synchronized
        val normalizedDelta = separationDeltaMeters / TWO_HAND_FULL_OPEN_SPAN_METERS
        targetCeilingOpen = (targetCeilingOpen + normalizedDelta).coerceIn(0f, 1f)
    }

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
        val next = treeTheme.next()
        treeTheme = next
        snowEnabled = true
        snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.85f)
        pendingCues.addLast(RitualAudioCue.SNOW_FLURRY_WHOOSH)
        pendingCues.addLast(RitualAudioCue.TREE_THEME_CHIME)
        next
    }

    fun triggerSnowFlurry(intensity: Float = 1f) = synchronized(lock) {
        snowEnabled = true
        snowFlurryIntensity = maxOf(snowFlurryIntensity, intensity.coerceIn(0f, 1f))
        pendingCues.addLast(RitualAudioCue.SNOW_FLURRY_WHOOSH)
    }

    fun setSnowEnabled(enabled: Boolean) = synchronized(lock) {
        snowEnabled = enabled
    }

    fun setStarlightShaftsEnabled(enabled: Boolean) = synchronized(lock) {
        starlightShaftsEnabled = enabled
    }

    fun setSeamGuideVisible(visible: Boolean) = synchronized(lock) {
        seamGuideVisible = visible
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
                headForwardX = forwardX / len
                headForwardZ = forwardZ / len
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

    /** Re-anchors the tree landing spot in front of the user's current HMD position & facing. */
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
     * Replays the full 3-Act ritual cleanly from Act 1 (sliding the ceiling closed first).
     */
    fun replayFullRitual() = synchronized(lock) {
        act = RitualAct.ACT1_CEILING_SKY
        targetCeilingOpen = 0f
        starDescentProgress = 0f
        treeGrowthProgress = 0f
        snowFlurryIntensity = 0f
        sealBrokenEmitted = false
        resetBeatCuesLocked()
        if (manualTreePositionOverride == null && hasReceivedHeadPose) {
            treeAnchorOriginX = headX
            treeAnchorOriginZ = headZ
            treeAnchorForwardX = headForwardX
            treeAnchorForwardZ = headForwardZ
            recomputePlacementsLocked()
        }
    }

    /**
     * Replays Acts 2 -> 3 (star descent & tree growth) while keeping the sky open.
     */
    fun replayTreeGrowth() = synchronized(lock) {
        if (targetCeilingOpen < ACT2_TRIGGER_OPEN_THRESHOLD) {
            targetCeilingOpen = 1f
        }
        act = RitualAct.ACT2_STAR_DESCENT
        starDescentProgress = 0f
        treeGrowthProgress = 0f
        resetBeatCuesLocked()
        pendingCues.addLast(RitualAudioCue.STAR_DESCENT_START)
    }

    /**
     * Evaluates the Act 2 star-seed world pose along a graceful helical curve from the open ceiling
     * down to the target floor/table landing point.
     */
    fun evaluateStarDescentPose(): StarDescentPose = synchronized(lock) {
        if (act != RitualAct.ACT2_STAR_DESCENT) {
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
     * Evaluates the Act 3 staged tree growth beat weights with spring easing.
     */
    fun evaluateTreeGrowth(): TreeGrowthSnapshot = synchronized(lock) {
        evaluateTreeGrowthAt(
            progress = if (act == RitualAct.ACT3_TREE_BLOOM) treeGrowthProgress else 0f,
            timeSeconds = elapsedSeconds
        )
    }

    fun snapshotUiState(): RitualUiState = synchronized(lock) {
        RitualUiState(
            act = act,
            ceilingOpenProgress = ceilingOpen,
            skyTheme = skyTheme,
            treeTheme = treeTheme,
            treeGrowthProgress = treeGrowthProgress,
            starDescentProgress = starDescentProgress,
            activeBeat = resolveActiveBeat(treeGrowthProgress),
            ceilingPlacement = ceilingPlacement,
            floorPlacement = floorPlacement,
            treeDistanceMeters = treeDistanceMeters,
            snowEnabled = snowEnabled,
            starlightShaftsEnabled = starlightShaftsEnabled,
            seamGuideVisible = seamGuideVisible,
            audioEnabled = audioEnabled,
            hudHidden = hudHidden,
            snowFlurryIntensity = snowFlurryIntensity,
            spatialDataPermissionGranted = spatialDataPermissionGranted,
            detectedPlaneCount = detectedPlaneCount
        )
    }

    private fun recomputePlacementsLocked() {
        val resolvedCeiling = surfaceProvider.resolveCeilingPlacement(
            headY = headY,
            detectedCeiling = detectedCeiling,
            manualOverrideHeight = manualCeilingHeightOverride,
            headX = headX,
            headZ = headZ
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
    }

    private fun resetBeatCuesLocked() {
        trunkCueEmitted = false
        emittedTierCues = 0
        ornamentsCueEmitted = false
        topperCueEmitted = false
    }

    private fun emitGrowthBeatCuesLocked(progress: Float) {
        if (!trunkCueEmitted && progress >= BEAT_TRUNK_START) {
            trunkCueEmitted = true
            pendingCues.addLast(RitualAudioCue.TRUNK_SPROUT)
        }
        val tierStarts = floatArrayOf(BEAT_TIER1_START, BEAT_TIER2_START, BEAT_TIER3_START, BEAT_TIER4_START)
        while (emittedTierCues < tierStarts.size && progress >= tierStarts[emittedTierCues]) {
            emittedTierCues++
            pendingCues.addLast(RitualAudioCue.TIER_UNFOLD)
        }
        if (!ornamentsCueEmitted && progress >= BEAT_ORNAMENTS_START) {
            ornamentsCueEmitted = true
            pendingCues.addLast(RitualAudioCue.ORNAMENTS_SPARKLE)
        }
        if (!topperCueEmitted && progress >= BEAT_TOPPER_START) {
            topperCueEmitted = true
            snowFlurryIntensity = maxOf(snowFlurryIntensity, 0.90f)
            pendingCues.addLast(RitualAudioCue.TOPPER_FINALE)
        }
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
        const val SPRING_STIFFNESS: Float = 38f
        const val SPRING_DAMPING: Float = 10.5f

        const val SEAL_BREAK_THRESHOLD: Float = 0.06f
        const val ACT2_TRIGGER_OPEN_THRESHOLD: Float = 0.65f
        const val ACT2_DESCENT_DURATION_SECONDS: Float = 3.2f
        const val ACT3_GROWTH_DURATION_SECONDS: Float = 5.6f
        const val TWO_HAND_FULL_OPEN_SPAN_METERS: Float = 0.72f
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
    }
}
