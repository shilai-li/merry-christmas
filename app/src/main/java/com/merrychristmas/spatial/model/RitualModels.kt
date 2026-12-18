package com.merrychristmas.spatial.model

/**
 * Explicit interactive ritual progression for the Mixed Reality Christmas experience.
 */
enum class RitualPhase {
    /** Phase 1 (Initial): Clean closed ceiling; user slides left -> right or taps Open Sky. */
    CEILING_OPENING,

    /** Phase 2: Ceiling >= 0.96f open (0.0 s dead hold, while reticle fades in from 0.82f and ceiling finishes gliding to 1.0f); glowing floor reticle tracks aim. */
    CHOOSE_TREE_LOCATION,

    /** Phase 3: Hero Christmas tree blooms (~5.5 s overlapping smootherstep/spring beats), then rests serenely under the open sky. */
    TREE_BLOOM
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
    SEAL_BREAK,
    BALLOON_POP,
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
    TREE_PLACED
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
 * Immutable UI / scene state snapshot shared across Stage, scene systems, and Cloud Crystal panels.
 */
data class RitualUiState(
    val skyOnlyMode: Boolean = false,
    val phase: RitualPhase = RitualPhase.CEILING_OPENING,
    val act: RitualAct = RitualAct.ACT1_CEILING_SKY,
    val introPromptVisible: Boolean = true,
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
    val treeShowcaseReady: Boolean = false,
    val constellationsEnabled: Boolean = false,
    val snowEnabled: Boolean = true,
    val audioEnabled: Boolean = true,
    val hudHidden: Boolean = false,
    val snowFlurryIntensity: Float = 0f,
    val spatialDataPermissionGranted: Boolean = false,
    val detectedPlaneCount: Int = 0,
    val snowSwell: Float = 0f,
    val reticleRevealAlpha: Float = 0f
)
