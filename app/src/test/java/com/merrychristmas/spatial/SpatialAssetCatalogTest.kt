package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.SurfaceSource
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.scene.ChristmasSceneController
import com.merrychristmas.spatial.scene.SpatialAssetCatalog
import com.merrychristmas.spatial.scene.SpatialAssetId
import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.DetectedCeilingEstimate
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_X_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_Y_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_Z_METERS
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpatialAssetCatalogTest {

    @Test
    fun allExpectedGlbModelsAreRegisteredWithCanonicalPaths() {
        val expectedFileNames = setOf(
            "tree_trunk.glb",
            "tree_tier_1.glb",
            "tree_tier_2.glb",
            "tree_tier_3.glb",
            "tree_tier_4.glb",
            "tree_ornaments.glb",
            "star_topper.glb",
            "snowflake_crystal.glb",
            "ceiling_trim_panel.glb",
            "sky_hemisphere.glb",
            "aurora_curtain_1.glb",
            "aurora_curtain_2.glb",
            "aurora_curtain_3.glb",
            "hero_tree_base.glb",
            "hero_tree_foliage.glb",
            "hero_tree_decor.glb",
            "hero_tree_star.glb",
            "hero_santa.glb",
            "hero_santa_hatless.glb",
            "santa_hat.glb",
            "mystery_gift_base.glb",
            "mystery_gift_lid.glb",
            "pico_space_pro.glb"
        )

        val actualFileNames = SpatialAssetCatalog.allAssets.map { it.fileName }.toSet()
        assertEquals(expectedFileNames, actualFileNames)

        SpatialAssetCatalog.allAssets.forEach { asset ->
            assertEquals("models/${asset.fileName}", asset.assetRelativePath)
            assertEquals("asset://models/${asset.fileName}", asset.assetUri)
            assertTrue(asset.nominalHeightMeters > 0f)
        }
    }

    @Test
    fun auroraCurtainsAreRegisteredInCanonicalOrder() {
        assertEquals(
            listOf(
                SpatialAssetId.AURORA_CURTAIN_1,
                SpatialAssetId.AURORA_CURTAIN_2,
                SpatialAssetId.AURORA_CURTAIN_3
            ),
            SpatialAssetCatalog.auroraCurtains
        )
        assertEquals("models/sky_hemisphere.glb", SpatialAssetId.SKY_HEMISPHERE.assetRelativePath)
        assertEquals("asset://models/sky_hemisphere.glb", SpatialAssetId.SKY_HEMISPHERE.assetUri)
    }

    @Test
    fun finaleHeroAssetsAreRegisteredInCanonicalOrder() {
        assertEquals(
            listOf(
                SpatialAssetId.HERO_TREE_BASE,
                SpatialAssetId.HERO_TREE_FOLIAGE,
                SpatialAssetId.HERO_TREE_DECOR,
                SpatialAssetId.HERO_TREE_STAR
            ),
            SpatialAssetCatalog.heroTreeParts
        )
        assertEquals(
            listOf(SpatialAssetId.HERO_SANTA_HATLESS, SpatialAssetId.SANTA_HAT),
            SpatialAssetCatalog.introSantaAssets
        )
        assertEquals(9, SpatialAssetCatalog.finaleAssets.size)
        assertTrue(SpatialAssetCatalog.finaleAssets.contains(SpatialAssetId.HERO_SANTA_HATLESS))
        assertTrue(SpatialAssetCatalog.finaleAssets.contains(SpatialAssetId.SANTA_HAT))
        assertTrue(SpatialAssetCatalog.finaleAssets.contains(SpatialAssetId.MYSTERY_GIFT_BASE))
        assertTrue(SpatialAssetCatalog.finaleAssets.contains(SpatialAssetId.MYSTERY_GIFT_LID))
        assertTrue(SpatialAssetCatalog.finaleAssets.contains(SpatialAssetId.PICO_SPACE_PRO))
        assertEquals(0.026308f, SANTA_HAT_SNAP_X_METERS, 1e-6f)
        assertEquals(1.565982f, SANTA_HAT_SNAP_Y_METERS, 1e-6f)
        assertEquals(-0.105502f, SANTA_HAT_SNAP_Z_METERS, 1e-6f)
        assertEquals(SANTA_HAT_SNAP_X_METERS, ChristmasSceneController.HERO_SANTA_HAT_SNAP_X_METERS, 1e-6f)
        assertEquals(SANTA_HAT_SNAP_Y_METERS, ChristmasSceneController.HERO_SANTA_HAT_SNAP_Y_METERS, 1e-6f)
        assertEquals(SANTA_HAT_SNAP_Z_METERS, ChristmasSceneController.HERO_SANTA_HAT_SNAP_Z_METERS, 1e-6f)
    }

    @Test
    fun foliageTiersAreOrderedBottomToTop() {
        assertEquals(
            listOf(
                SpatialAssetId.TREE_TIER_1,
                SpatialAssetId.TREE_TIER_2,
                SpatialAssetId.TREE_TIER_3,
                SpatialAssetId.TREE_TIER_4
            ),
            SpatialAssetCatalog.treeFoliageTiers
        )
    }

    @Test
    fun surfaceProviderFallsBackToHeadRelativeMetricsAndClampsCeiling() {
        val provider = DefaultRoomSurfaceProvider()

        val defaultCeiling = provider.resolveCeilingPlacement(headY = 1.55f)
        assertEquals(2.75f, defaultCeiling.heightMeters, 0.001f)
        assertEquals(SurfaceSource.MANUAL_FALLBACK, defaultCeiling.source)

        val trackedCeiling = provider.resolveCeilingPlacement(
            detectedCeiling = DetectedCeilingEstimate(
                centerXMeters = 0.5f,
                heightMeters = 2.90f,
                centerZMeters = -0.3f,
                yawDegrees = 12f,
                widthMeters = 4.2f,
                depthMeters = 3.5f,
                source = SurfaceSource.ROOM_CAPTURE_CEILING
            )
        )
        assertEquals(2.90f, trackedCeiling.heightMeters, 0.001f)
        assertEquals(0.5f, trackedCeiling.centerXMeters, 0.001f)
        assertEquals(-0.3f, trackedCeiling.centerZMeters, 0.001f)
        assertEquals(12f, trackedCeiling.yawDegrees, 0.001f)
        assertEquals(SurfaceSource.ROOM_CAPTURE_CEILING, trackedCeiling.source)

        val clampedCeiling = provider.resolveCeilingPlacement(manualOverrideHeight = 9.0f)
        assertEquals(CeilingPlacement.MAX_CEILING_HEIGHT_METERS, clampedCeiling.heightMeters, 0.001f)
        assertEquals(SurfaceSource.MANUAL_FALLBACK, clampedCeiling.source)

        val defaultFloor = provider.resolveFloorPlacement(headY = 1.55f)
        assertEquals(0.10f, defaultFloor.yMeters, 0.001f)
        assertEquals(FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS, defaultFloor.zMeters, 0.001f)
    }

    @Test
    fun skyAndTreeThemesCycleCleanly() {
        assertEquals(SkyTheme.CHRISTMAS_STARLIGHT_VEIL, SkyTheme.NORDIC_EMERALD_AURORA.next())
        assertEquals(SkyTheme.SILENT_MIDNIGHT_CLEAR, SkyTheme.CHRISTMAS_STARLIGHT_VEIL.next())
        assertEquals(SkyTheme.NORDIC_EMERALD_AURORA, SkyTheme.SILENT_MIDNIGHT_CLEAR.next())

        assertEquals(TreeTheme.NORDIC_AURORA_GLOW, TreeTheme.WARM_CLASSIC_GOLD.next())
        assertEquals(TreeTheme.FESTIVE_CANDY_ROSE, TreeTheme.NORDIC_AURORA_GLOW.next())
        assertEquals(TreeTheme.WARM_CLASSIC_GOLD, TreeTheme.FESTIVE_CANDY_ROSE.next())
    }
}
