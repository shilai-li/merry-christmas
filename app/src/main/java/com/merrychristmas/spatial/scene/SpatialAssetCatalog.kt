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
    CEILING_TRIM_PANEL("ceiling_trim_panel.glb", defaultPivotAtBase = false, nominalHeightMeters = 0.20f);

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
