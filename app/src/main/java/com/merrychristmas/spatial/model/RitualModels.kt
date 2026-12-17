package com.merrychristmas.spatial.model

import com.merrychristmas.spatial.spatial.Vec3

/**
 * Explicit interactive ritual progression for the Mixed Reality Christmas experience.
 */
enum class RitualPhase {
    /** Beat 0 (Initial): Clean closed ceiling; miniature hatless Santa stands in front of user with his floating hat beside him. */
    PUT_ON_SANTA_HAT,

    /** Beat 1: Hat snapped onto mini Santa; brief joyful celebration hop (~0.8 s), then ceiling glides open left -> right. */
    CEILING_OPENING,

    /** Beat 2: After ceiling >= 0.96f open + 1.5 s stargazing pause; glowing floor reticle tracks aim. */
    CHOOSE_TREE_LOCATION,

    /** Beat 3: Santa glides & scales up beside the planted spot while the real Christmas tree grows (~6.5 s). */
    SANTA_HOVER_TREE_GROW,

    /** Beat 4a: After tree finishes blooming + 2.5 s pause; mysterious gift drifts from Santa to user. */
    MYSTERY_GIFT_READY,

    /** Beat 4b: Gift opened; lid lifts/tilts/fades, sparkles puff, PICO Space Pro rises & spins. */
    GIFT_OPENED_PICO
}

/**
 * Interactive drag/snap lifecycle for the floating Santa hat in [RitualPhase.PUT_ON_SANTA_HAT].
 */
enum class SantaHatState {
    /** Gently bobbing & tilting at its inviting rest spot beside mini Santa. */
    FLOATING_REST,

    /** Actively dragged by spatial drag gesture or direct near-hand pinch. */
    DRAGGING,

    /** Released far from Santa's head; smoothly springing back to its rest spot. */
    RETURNING,

    /** User tapped the hat directly; flying in a playful arc onto mini Santa's head over 0.65 s. */
    FLYING_TO_HEAD,

    /** Snapped flush onto mini Santa's head anchor (docked as a child of Santa for zero pop). */
    SNAPPED
}

/**
 * Legacy high-level 3-Act projection preserved for backward compatibility with scene helpers/tests.
 */
enum class RitualAct {
    /** Act 1: Clean closed ceiling; user slides the ceiling open left-to-right to reveal the winter sky. */
    ACT1_CEILING_SKY,

    /** Act 2: First snow falls through the skylight and the user chooses the tree spot. */
    ACT2_STAR_DESCENT,

    /** Act 3: Christmas tree sprouts in staged beats and becomes replayably interactive. */
    ACT3_TREE_BLOOM
}

/**
 * RGBA tint in normalized linear/sRGB [0..1] channels, independent of Android/SDK math classes
 * so pure JVM unit tests can verify palette transitions cleanly.
 */
data class RgbColor(
    val r: Float,
    val g: Float,
    val b: Float,
    val a: Float = 1f
)

/**
 * Selectable winter night sky moods visible through the opened ceiling.
 */
enum class SkyTheme(
    val displayName: String,
    val subtitle: String,
    val zenithColor: RgbColor,
    val horizonColor: RgbColor,
    val auroraPrimary: RgbColor,
    val auroraSecondary: RgbColor,
    val auroraVisibility: Float
) {
    NORDIC_EMERALD_AURORA(
        displayName = "Nordic Emerald Aurora",
        subtitle = "Emerald curtains, violet crown & dense starfield",
        zenithColor = RgbColor(0.03f, 0.06f, 0.16f),
        horizonColor = RgbColor(0.06f, 0.16f, 0.25f),
        auroraPrimary = RgbColor(0.22f, 0.94f, 0.68f, 0.85f),
        auroraSecondary = RgbColor(0.52f, 0.34f, 0.98f, 0.62f),
        auroraVisibility = 1.0f
    ),
    CHRISTMAS_STARLIGHT_VEIL(
        displayName = "Christmas Starlight Veil",
        subtitle = "Emerald-rose aurora ribbons & warm gold stars",
        zenithColor = RgbColor(0.06f, 0.06f, 0.17f),
        horizonColor = RgbColor(0.18f, 0.10f, 0.22f),
        auroraPrimary = RgbColor(0.28f, 0.88f, 0.62f, 0.78f),
        auroraSecondary = RgbColor(0.95f, 0.42f, 0.64f, 0.68f),
        auroraVisibility = 0.95f
    ),
    SILENT_MIDNIGHT_CLEAR(
        displayName = "Silent Midnight Clear",
        subtitle = "Deep sapphire zenith, silver moon & crisp Milky Way",
        zenithColor = RgbColor(0.02f, 0.04f, 0.12f),
        horizonColor = RgbColor(0.08f, 0.15f, 0.30f),
        auroraPrimary = RgbColor(0.42f, 0.70f, 1.00f, 0.45f),
        auroraSecondary = RgbColor(0.84f, 0.93f, 1.00f, 0.38f),
        auroraVisibility = 0.36f
    );

    fun next(): SkyTheme {
        val all = entries
        return all[(ordinal + 1) % all.size]
    }
}

/**
 * Selectable Christmas tree lighting themes in Act 3.
 */
enum class TreeTheme(
    val displayName: String,
    val primaryLightColor: RgbColor,
    val secondaryLightColor: RgbColor,
    val topperGlowColor: RgbColor,
    val auraColor: RgbColor
) {
    WARM_CLASSIC_GOLD(
        displayName = "Warm Classic Gold",
        primaryLightColor = RgbColor(1.00f, 0.82f, 0.44f),
        secondaryLightColor = RgbColor(1.00f, 0.48f, 0.30f),
        topperGlowColor = RgbColor(1.00f, 0.88f, 0.52f),
        auraColor = RgbColor(1.00f, 0.86f, 0.50f, 0.92f)
    ),
    NORDIC_AURORA_GLOW(
        displayName = "Nordic Aurora Glow",
        primaryLightColor = RgbColor(0.32f, 0.96f, 0.76f),
        secondaryLightColor = RgbColor(0.56f, 0.68f, 1.00f),
        topperGlowColor = RgbColor(0.74f, 1.00f, 0.92f),
        auraColor = RgbColor(0.40f, 0.95f, 0.82f, 0.92f)
    ),
    FESTIVE_CANDY_ROSE(
        displayName = "Festive Candy-Rose",
        primaryLightColor = RgbColor(1.00f, 0.42f, 0.64f),
        secondaryLightColor = RgbColor(1.00f, 0.86f, 0.58f),
        topperGlowColor = RgbColor(1.00f, 0.72f, 0.82f),
        auraColor = RgbColor(1.00f, 0.52f, 0.72f, 0.92f)
    );

    fun next(): TreeTheme {
        val all = entries
        return all[(ordinal + 1) % all.size]
    }
}

/**
 * Staged beats during Act 3 Christmas tree growth.
 */
enum class TreeGrowthBeat {
    SEED_IMPACT,
    TRUNK_RISE,
    FOLIAGE_TIERS_UNFOLD,
    ORNAMENTS_AND_LIGHTS,
    TOPPER_STAR_ILLUMINATE
}

/**
 * Discrete audio cues emitted by [RitualEngine] on state transitions and interactions.
 */
enum class RitualAudioCue {
    HAT_SNAP_CHIME,
    SEAL_BREAK,
    SKY_THEME_CHIME,
    STAR_DESCENT_START,
    STAR_LANDED,
    TRUNK_SPROUT,
    TIER_UNFOLD,
    ORNAMENTS_SPARKLE,
    TOPPER_FINALE,
    TREE_THEME_CHIME,
    SNOW_FLURRY_WHOOSH,
    RETICLE_READY,
    TREE_PLACED,
    SANTA_BLESSING,
    GIFT_APPEARED,
    GIFT_OPENED,
    HEADSET_SPIN_CHIME
}

/**
 * Source of a real-world ceiling or floor surface estimate.
 */
enum class SurfaceSource {
    /** Locked to a PICO OS 6 Room Capture semantic CEILING plane anchor. */
    ROOM_CAPTURE_CEILING,

    /** Synthesized from PICO OS 6 Room Capture semantic WALL plane anchors. */
    ROOM_CAPTURE_WALLS,

    /** Derived from PICO OS 6 Spatial Mesh CEILING-labeled vertices. */
    ROOM_CAPTURE_MESH,

    /** Locked to a generic detected horizontal plane without explicit room semantics. */
    PLANE_TRACKING,

    /** Head-height / manual slider fallback when no real room capture lock is active. */
    MANUAL_FALLBACK;

    val isRealWorldLocked: Boolean
        get() = this != MANUAL_FALLBACK
}

/**
 * Metric ceiling geometry specification in Stage world coordinates (meters, Y-up).
 *
 * The ceiling rectangle is centered at ([centerXMeters], [heightMeters], [centerZMeters]),
 * rotated around +Y by [yawDegrees] so local +X is the sliding-open axis (span [widthMeters])
 * and local +Z is the room depth axis (span [depthMeters]).
 */
data class CeilingPlacement(
    val centerXMeters: Float = 0f,
    val heightMeters: Float = DEFAULT_CEILING_HEIGHT_METERS,
    val centerZMeters: Float = 0f,
    val yawDegrees: Float = 0f,
    val widthMeters: Float = DEFAULT_ROOM_SPAN_METERS,
    val depthMeters: Float = DEFAULT_ROOM_SPAN_METERS,
    val rimThicknessMeters: Float = DEFAULT_RIM_THICKNESS_METERS,
    val source: SurfaceSource = SurfaceSource.MANUAL_FALLBACK
) {
    companion object {
        const val DEFAULT_HEAD_Y_METERS: Float = 1.55f
        const val DEFAULT_CEILING_OFFSET_ABOVE_HEAD_METERS: Float = 1.20f
        const val MIN_CLEARANCE_ABOVE_HEAD_METERS: Float = 0.35f
        const val MAX_CLEARANCE_ABOVE_HEAD_METERS: Float = 3.50f
        const val DEFAULT_CEILING_HEIGHT_METERS: Float =
            DEFAULT_HEAD_Y_METERS + DEFAULT_CEILING_OFFSET_ABOVE_HEAD_METERS
        const val MIN_CEILING_HEIGHT_METERS: Float =
            DEFAULT_HEAD_Y_METERS + MIN_CLEARANCE_ABOVE_HEAD_METERS
        const val MAX_CEILING_HEIGHT_METERS: Float =
            DEFAULT_HEAD_Y_METERS + MAX_CLEARANCE_ABOVE_HEAD_METERS
        const val DEFAULT_ROOM_SPAN_METERS: Float = 4.60f
        const val MIN_ROOM_SPAN_METERS: Float = 1.50f
        const val MAX_ROOM_SPAN_METERS: Float = 14.00f
        const val DEFAULT_RIM_THICKNESS_METERS: Float = 0.20f

        /** Minimum plausible ceiling Y in Stage space relative to the user's current [headY]. */
        fun minHeightForHead(headY: Float): Float = headY + MIN_CLEARANCE_ABOVE_HEAD_METERS

        /** Maximum plausible ceiling Y in Stage space relative to the user's current [headY]. */
        fun maxHeightForHead(headY: Float): Float = headY + MAX_CLEARANCE_ABOVE_HEAD_METERS
    }
}

/**
 * Metric floor / table landing position for the descending star-seed and growing tree.
 */
data class FloorPlacement(
    val xMeters: Float = 0f,
    val yMeters: Float = DEFAULT_FLOOR_Y_METERS,
    val zMeters: Float = DEFAULT_TREE_DISTANCE_Z_METERS,
    val source: SurfaceSource = SurfaceSource.MANUAL_FALLBACK
) {
    companion object {
        const val DEFAULT_FLOOR_OFFSET_BELOW_HEAD_METERS: Float = 1.45f
        const val MIN_FLOOR_CLEARANCE_BELOW_HEAD_METERS: Float = 0.30f
        const val MAX_FLOOR_DROP_BELOW_HEAD_METERS: Float = 2.60f
        const val DEFAULT_FLOOR_Y_METERS: Float = 0.0f
        const val DEFAULT_TREE_DISTANCE_Z_METERS: Float = -1.85f
        const val MIN_TREE_DISTANCE_METERS: Float = 1.10f
        const val MAX_TREE_DISTANCE_METERS: Float = 3.20f
        const val MIN_FLOOR_Y_METERS: Float = -0.35f
        const val MAX_FLOOR_Y_METERS: Float = 1.25f

        /** Lowest plausible floor Y in Stage space on the user's current story relative to [headY]. */
        fun minFloorYForHead(headY: Float): Float = headY - MAX_FLOOR_DROP_BELOW_HEAD_METERS

        /** Highest plausible landing surface Y (table/floor) relative to [headY]. */
        fun maxFloorYForHead(headY: Float): Float = headY - MIN_FLOOR_CLEARANCE_BELOW_HEAD_METERS
    }
}

/**
 * Evaluated spring-eased scale & spin values for every part of the growing Christmas tree in Act 3.
 */
data class TreeGrowthSnapshot(
    val activeBeat: TreeGrowthBeat,
    val seedImpactRingProgress: Float,
    val trunkScale: Float,
    val tier1Scale: Float,
    val tier2Scale: Float,
    val tier3Scale: Float,
    val tier4Scale: Float,
    val tier1TwistDegrees: Float,
    val tier2TwistDegrees: Float,
    val tier3TwistDegrees: Float,
    val tier4TwistDegrees: Float,
    val ornamentsScale: Float,
    val topperScale: Float,
    val lightsIntensity: Float
) {
    val tierScales: List<Float>
        get() = listOf(tier1Scale, tier2Scale, tier3Scale, tier4Scale)

    val tierTwists: List<Float>
        get() = listOf(tier1TwistDegrees, tier2TwistDegrees, tier3TwistDegrees, tier4TwistDegrees)
}

/**
 * Evaluated 3D pose of the descending star-seed during Act 2.
 */
data class StarDescentPose(
    val visible: Boolean,
    val xMeters: Float,
    val yMeters: Float,
    val zMeters: Float,
    val scale: Float,
    val yawDegrees: Float,
    val glowIntensity: Float
)

/**
 * Evaluated staged scale & lighting values for the 4-part real botanical hero Christmas tree.
 */
data class HeroTreeGrowthSnapshot(
    val activeBeat: TreeGrowthBeat,
    val baseScale: Float,
    val foliageScale: Float,
    val decorScale: Float,
    val starScale: Float,
    val lightsIntensity: Float,
    val seedImpactRingProgress: Float
)

/**
 * Evaluated arrival, lighting, halo & blessing fade state for Santa Claus.
 */
data class SantaAnimationSnapshot(
    val visible: Boolean,
    val arrivalProgress: Float,
    val blessingVisible: Boolean,
    val blessingOpacity: Float,
    val keyLightFactor: Float = arrivalProgress.coerceIn(0.25f, 1f),
    val haloIntensity: Float = arrivalProgress.coerceIn(0.2f, 1f)
)

/**
 * Evaluated Stage-space pose, drag state, target-head halo proximity, and snap feedback for the
 * tactile 3D Santa hat.
 */
data class SantaHatSnapshot(
    val visible: Boolean,
    val state: SantaHatState,
    val worldPosition: Vec3,
    val yawDegrees: Float,
    val tiltZDegrees: Float,
    val scale: Float,
    val targetHeadWorldPos: Vec3,
    val proximityToHead: Float,
    val showTargetHalo: Boolean,
    val showHatHalo: Boolean,
    val dockBounceScale: Float,
    val snapSparkleProgress: Float,
    val snapSparkleOrigin: Vec3
)

/**
 * Evaluated drift, lid opening, sparkle burst, and PICO Space Pro reveal showcase values.
 */
data class GiftRevealSnapshot(
    val giftVisible: Boolean,
    val driftProgress: Float,
    val openProgress: Float,
    val lidLiftMeters: Float,
    val lidTiltDegrees: Float,
    val lidSideOffsetMeters: Float,
    val lidOpacity: Float,
    val lidVisible: Boolean,
    val headsetVisible: Boolean,
    val headsetRiseMeters: Float,
    val headsetScale: Float,
    val headsetSpinAngleDegrees: Float,
    val sparkleBurstProgress: Float,
    val showcaseLightIntensity: Float
)

/**
 * Immutable UI / scene state snapshot shared across Stage, scene systems, and Cloud Crystal panels.
 */
data class RitualUiState(
    val skyOnlyMode: Boolean = false,
    val phase: RitualPhase = RitualPhase.PUT_ON_SANTA_HAT,
    val act: RitualAct = RitualAct.ACT1_CEILING_SKY,
    val santaHatSnapped: Boolean = false,
    val ceilingOpenProgress: Float = 0f,
    val skyTheme: SkyTheme = SkyTheme.NORDIC_EMERALD_AURORA,
    val treeTheme: TreeTheme = TreeTheme.WARM_CLASSIC_GOLD,
    val treeGrowthProgress: Float = 0f,
    val starDescentProgress: Float = 0f,
    val activeBeat: TreeGrowthBeat = TreeGrowthBeat.SEED_IMPACT,
    val ceilingPlacement: CeilingPlacement = CeilingPlacement(),
    val floorPlacement: FloorPlacement = FloorPlacement(),
    val treeDistanceMeters: Float = kotlin.math.abs(FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS),
    val treePlaced: Boolean = false,
    val santaBlessingVisible: Boolean = false,
    val isGiftReadyToOpen: Boolean = false,
    val constellationsEnabled: Boolean = true,
    val snowEnabled: Boolean = true,
    val audioEnabled: Boolean = true,
    val hudHidden: Boolean = false,
    val snowFlurryIntensity: Float = 0f,
    val spatialDataPermissionGranted: Boolean = false,
    val detectedPlaneCount: Int = 0
)
