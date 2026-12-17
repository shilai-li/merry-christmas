package com.merrychristmas.spatial.scene

import android.content.res.AssetManager

/**
 * Canonical 3D asset identifiers for Merry Christmas.
 *
 * Every filename under [SpatialAssetCatalog.MODELS_DIR] matches the `.glb` exports produced by
 * the Blender pipeline in `app/src/main/assets/models/`.
 */
enum class SpatialAssetId(
    val fileName: String,
    val defaultPivotAtBase: Boolean = true,
    val nominalHeightMeters: Float
) {
    TREE_TRUNK("tree_trunk.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.35f),
    TREE_TIER_1("tree_tier_1.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.45f),
    TREE_TIER_2("tree_tier_2.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.42f),
    TREE_TIER_3("tree_tier_3.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.38f),
    TREE_TIER_4("tree_tier_4.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.34f),
    TREE_ORNAMENTS("tree_ornaments.glb", defaultPivotAtBase = true, nominalHeightMeters = 1.60f),
    STAR_TOPPER("star_topper.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.16f),
    SNOWFLAKE_CRYSTAL("snowflake_crystal.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.06f),
    CEILING_TRIM_PANEL("ceiling_trim_panel.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.20f),
    SKY_HEMISPHERE("sky_hemisphere.glb", defaultPivotAtBase = false, nominalHeightMeters = 13.20f),
    AURORA_CURTAIN_1("aurora_curtain_1.glb", defaultPivotAtBase = false, nominalHeightMeters = 4.50f),
    AURORA_CURTAIN_2("aurora_curtain_2.glb", defaultPivotAtBase = false, nominalHeightMeters = 4.50f),
    AURORA_CURTAIN_3("aurora_curtain_3.glb", defaultPivotAtBase = false, nominalHeightMeters = 4.50f),
    HERO_TREE_BASE("hero_tree_base.glb", defaultPivotAtBase = true, nominalHeightMeters = 1.880f),
    HERO_TREE_FOLIAGE("hero_tree_foliage.glb", defaultPivotAtBase = true, nominalHeightMeters = 2.052f),
    HERO_TREE_DECOR("hero_tree_decor.glb", defaultPivotAtBase = true, nominalHeightMeters = 1.814f),
    HERO_TREE_STAR("hero_tree_star.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.340f),
    HERO_SANTA("hero_santa.glb", defaultPivotAtBase = true, nominalHeightMeters = 1.750f),
    HERO_SANTA_HATLESS("hero_santa_hatless.glb", defaultPivotAtBase = true, nominalHeightMeters = 1.658f),
    SANTA_HAT("santa_hat.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.317f),
    MYSTERY_GIFT_BASE("mystery_gift_base.glb", defaultPivotAtBase = true, nominalHeightMeters = 0.192f),
    MYSTERY_GIFT_LID("mystery_gift_lid.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.117f),
    PICO_SPACE_PRO("pico_space_pro.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.104f);

    /** Path relative to `app/src/main/assets/`. */
    val assetRelativePath: String
        get() = "${SpatialAssetCatalog.MODELS_DIR}/$fileName"

    /** PICO Spatial SDK `Entity.loadSuspend(...)` asset URI. */
    val assetUri: String
        get() = "asset://$assetRelativePath"
}

/**
 * Single source of truth for `.glb` model locations and availability checks.
 */
object SpatialAssetCatalog {
    const val MODELS_DIR: String = "models"

    val allAssets: List<SpatialAssetId> = SpatialAssetId.entries

    val treeFoliageTiers: List<SpatialAssetId> = listOf(
        SpatialAssetId.TREE_TIER_1,
        SpatialAssetId.TREE_TIER_2,
        SpatialAssetId.TREE_TIER_3,
        SpatialAssetId.TREE_TIER_4
    )

    val auroraCurtains: List<SpatialAssetId> = listOf(
        SpatialAssetId.AURORA_CURTAIN_1,
        SpatialAssetId.AURORA_CURTAIN_2,
        SpatialAssetId.AURORA_CURTAIN_3
    )

    val heroTreeParts: List<SpatialAssetId> = listOf(
        SpatialAssetId.HERO_TREE_BASE,
        SpatialAssetId.HERO_TREE_FOLIAGE,
        SpatialAssetId.HERO_TREE_DECOR,
        SpatialAssetId.HERO_TREE_STAR
    )

    val introSantaAssets: List<SpatialAssetId> = listOf(
        SpatialAssetId.HERO_SANTA_HATLESS,
        SpatialAssetId.SANTA_HAT
    )

    val finaleAssets: List<SpatialAssetId> = heroTreeParts + listOf(
        SpatialAssetId.HERO_SANTA_HATLESS,
        SpatialAssetId.SANTA_HAT,
        SpatialAssetId.MYSTERY_GIFT_BASE,
        SpatialAssetId.MYSTERY_GIFT_LID,
        SpatialAssetId.PICO_SPACE_PRO
    )

    /**
     * Returns true when the `.glb` file exists in APK assets.
     * Callers can use this to decide whether to load the authored mesh or build a procedural fallback.
     */
    fun isAssetAvailable(assetManager: AssetManager, assetId: SpatialAssetId): Boolean {
        return try {
            val entries = assetManager.list(MODELS_DIR) ?: return false
            entries.contains(assetId.fileName)
        } catch (_: Exception) {
            false
        }
    }
}
