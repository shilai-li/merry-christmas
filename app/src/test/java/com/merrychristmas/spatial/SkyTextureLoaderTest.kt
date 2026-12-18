package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.scene.AuroraCurtainProfile
import com.merrychristmas.spatial.scene.BackgroundStarCatalog
import com.merrychristmas.spatial.scene.BackgroundStarSpectralClass
import com.merrychristmas.spatial.scene.ChristmasSceneController
import com.merrychristmas.spatial.scene.DecodedBitmapPayload
import com.merrychristmas.spatial.scene.EdgeBlendProfile
import com.merrychristmas.spatial.scene.LoadedSkyTexture
import com.merrychristmas.spatial.scene.ShootingStarCatalog
import com.merrychristmas.spatial.scene.ShootingStarMutableState
import com.merrychristmas.spatial.scene.SingleActiveSkyTextureStore
import com.merrychristmas.spatial.scene.SkyDecodeTier
import com.merrychristmas.spatial.scene.SkyDomeAssetPaths
import com.merrychristmas.spatial.scene.SkyDomeLoadPipeline
import com.merrychristmas.spatial.scene.SkyTextureGenerator
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SkyTextureLoaderTest {

    private class FakeBitmap(val id: String, val width: Int, val height: Int) {
        var recycled: Boolean = false
    }

    private class FakeTexture(val id: String) {
        var closed: Boolean = false
    }

    @Test
    fun canonical6kSkyAssetPathsMatchAllThreeThemes() {
        assertEquals(6144, SkyDomeAssetPaths.TARGET_SKY_DOME_SIZE_PX)
        assertEquals(
            "sky/sky_nordic_6k.webp",
            SkyDomeAssetPaths.assetPathForTheme(SkyTheme.NORDIC_EMERALD_AURORA)
        )
        assertEquals(
            "sky/sky_christmas_6k.webp",
            SkyDomeAssetPaths.assetPathForTheme(SkyTheme.CHRISTMAS_STARLIGHT_VEIL)
        )
        assertEquals(
            "sky/sky_midnight_6k.webp",
            SkyDomeAssetPaths.assetPathForTheme(SkyTheme.SILENT_MIDNIGHT_CLEAR)
        )
        assertEquals(3, SkyDomeAssetPaths.allAssetPaths.toSet().size)
        assertEquals(1024, SkyTextureGenerator.AURORA_TEX_WIDTH)
        assertEquals(512, SkyTextureGenerator.AURORA_TEX_HEIGHT)
    }

    @Test
    fun full6kDecodeSucceedsAndImmediatelyRecyclesBitmap() {
        val createdBitmaps = mutableListOf<FakeBitmap>()
        val loaded = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.NORDIC_EMERALD_AURORA,
            decodeAtSampleSize = { sampleSize ->
                assertEquals(1, sampleSize)
                val bmp = FakeBitmap("nordic_6k", 6144, 6144).also(createdBitmaps::add)
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            },
            upload = { bmp -> FakeTexture("tex_${bmp.id}") },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { error("Should not fall back to procedural on 6K success") }
        )

        assertNotNull(loaded)
        loaded!!
        assertEquals(SkyDecodeTier.FULL_6K, loaded.tier)
        assertEquals(6144, loaded.width)
        assertEquals(6144, loaded.height)
        assertEquals(1, createdBitmaps.size)
        assertTrue("CPU bitmap must be recycled immediately after upload", createdBitmaps.single().recycled)
    }

    @Test
    fun oomDuring6kDecodeRetriesCleanlyAtHalfResolution() {
        val attemptedSamples = mutableListOf<Int>()
        val createdBitmaps = mutableListOf<FakeBitmap>()
        val warnings = mutableListOf<String>()

        val loaded = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.CHRISTMAS_STARLIGHT_VEIL,
            decodeAtSampleSize = { sampleSize ->
                attemptedSamples.add(sampleSize)
                if (sampleSize == 1) {
                    throw OutOfMemoryError("Simulated 144MB decode OOM")
                }
                val bmp = FakeBitmap("christmas_3k", 3072, 3072).also(createdBitmaps::add)
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            },
            upload = { bmp -> FakeTexture("tex_${bmp.id}") },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { error("Should succeed on sampleSize=2") },
            onWarning = { warnings.add(it) }
        )

        assertEquals(listOf(1, 2), attemptedSamples)
        assertNotNull(loaded)
        loaded!!
        assertEquals(SkyDecodeTier.FALLBACK_HALF_RES, loaded.tier)
        assertEquals(3072, loaded.width)
        assertEquals(3072, loaded.height)
        assertTrue(createdBitmaps.single().recycled)
        assertEquals(1, warnings.size)
    }

    @Test
    fun nativeTextureUploadFailureStillRecycles6kBitmapAndFallsBackToHalfRes() {
        val createdBitmaps = mutableListOf<FakeBitmap>()

        val loaded = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.SILENT_MIDNIGHT_CLEAR,
            decodeAtSampleSize = { sampleSize ->
                val size = 6144 / sampleSize
                val bmp = FakeBitmap("midnight_$size", size, size).also(createdBitmaps::add)
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            },
            upload = { bmp ->
                if (bmp.width == 6144) {
                    throw RuntimeException("Simulated native max texture size failure")
                }
                FakeTexture("tex_${bmp.id}")
            },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { error("Should succeed at 3072x3072") }
        )

        assertNotNull(loaded)
        loaded!!
        assertEquals(SkyDecodeTier.FALLBACK_HALF_RES, loaded.tier)
        assertEquals(3072, loaded.width)
        assertEquals(2, createdBitmaps.size)
        assertTrue("6K bitmap must be recycled even when upload fails", createdBitmaps[0].recycled)
        assertTrue("3K bitmap must be recycled after upload", createdBitmaps[1].recycled)
    }

    @Test
    fun missingAssetFallsBackDirectlyToProceduralWithoutHalfResRetry() {
        val attemptedSamples = mutableListOf<Int>()
        val createdBitmaps = mutableListOf<FakeBitmap>()

        val loaded = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.NORDIC_EMERALD_AURORA,
            decodeAtSampleSize = { sampleSize ->
                attemptedSamples.add(sampleSize)
                null
            },
            upload = { bmp -> FakeTexture("tex_${bmp.id}") },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { theme ->
                val bmp = FakeBitmap("proc_${theme.name}", 1024, 1024).also(createdBitmaps::add)
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            }
        )

        assertEquals(listOf(1), attemptedSamples)
        assertNotNull(loaded)
        loaded!!
        assertEquals(SkyDecodeTier.PROCEDURAL_FALLBACK, loaded.tier)
        assertEquals(1024, loaded.width)
        assertTrue(createdBitmaps.single().recycled)
    }

    @Test
    fun singleActiveThemeStoreEvictsPreviousTextureImmediatelyOnSwitchAndClose() {
        val store = SingleActiveSkyTextureStore<FakeTexture>()
        val allTextures = mutableListOf<FakeTexture>()
        val appliedOrder = mutableListOf<String>()

        fun residentCount(): Int = allTextures.count { !it.closed }

        // 1. Frame-1 placeholder installed
        val placeholder = FakeTexture("placeholder").also(allTextures::add)
        assertTrue(
            store.installImmediate(
                LoadedSkyTexture(SkyTheme.NORDIC_EMERALD_AURORA, placeholder, 512, 512, SkyDecodeTier.PROCEDURAL_FALLBACK),
                onApply = { appliedOrder.add(it.texture.id) },
                onClose = { it.closed = true }
            )
        )
        assertEquals(1, residentCount())

        // 2. Async 6K Nordic finishes -> placeholder immediately evicted & closed
        val gen1 = store.beginRequest()
        val nordic6k = FakeTexture("nordic_6k").also(allTextures::add)
        assertTrue(
            store.commitLoaded(
                gen1,
                LoadedSkyTexture(SkyTheme.NORDIC_EMERALD_AURORA, nordic6k, 6144, 6144, SkyDecodeTier.FULL_6K),
                onApply = { appliedOrder.add(it.texture.id) },
                onClose = { it.closed = true }
            )
        )
        assertTrue(placeholder.closed)
        assertFalse(nordic6k.closed)
        assertEquals(1, residentCount())

        // 3. Rapid theme switch: Christmas starts (gen2), then Midnight starts (gen3) before Christmas finishes
        val gen2 = store.beginRequest()
        val gen3 = store.beginRequest()
        val midnight6k = FakeTexture("midnight_6k").also(allTextures::add)
        assertTrue(
            store.commitLoaded(
                gen3,
                LoadedSkyTexture(SkyTheme.SILENT_MIDNIGHT_CLEAR, midnight6k, 6144, 6144, SkyDecodeTier.FULL_6K),
                onApply = { appliedOrder.add(it.texture.id) },
                onClose = { it.closed = true }
            )
        )
        assertTrue("Previous 6K theme must be evicted immediately on swap", nordic6k.closed)
        assertFalse(midnight6k.closed)
        assertEquals(1, residentCount())

        // 4. Stale gen2 (Christmas) finishes late -> immediately disposed without overwriting Midnight
        val staleChristmas = FakeTexture("christmas_stale").also(allTextures::add)
        assertFalse(
            store.commitLoaded(
                gen2,
                LoadedSkyTexture(SkyTheme.CHRISTMAS_STARLIGHT_VEIL, staleChristmas, 6144, 6144, SkyDecodeTier.FULL_6K),
                onApply = { appliedOrder.add(it.texture.id) },
                onClose = { it.closed = true }
            )
        )
        assertTrue("Stale async load must be closed immediately", staleChristmas.closed)
        assertEquals(midnight6k, store.activeEntry?.texture)
        assertEquals(1, residentCount())

        // 5. Store close releases the last resident texture and rejects any post-close commit
        store.close { it.closed = true }
        assertTrue(midnight6k.closed)
        assertEquals(0, residentCount())
        assertNull(store.activeEntry)

        val postClose = FakeTexture("post_close").also(allTextures::add)
        assertFalse(
            store.commitLoaded(
                store.currentGeneration,
                LoadedSkyTexture(SkyTheme.NORDIC_EMERALD_AURORA, postClose, 6144, 6144, SkyDecodeTier.FULL_6K),
                onApply = { appliedOrder.add(it.texture.id) },
                onClose = { it.closed = true }
            )
        )
        assertTrue(postClose.closed)
        assertEquals(0, residentCount())
        assertEquals(listOf("placeholder", "nordic_6k", "midnight_6k"), appliedOrder)
    }

    @Test
    fun supersededRequestBailsOutBeforeUploadAndRecyclesCpuBitmap() {
        val store = SingleActiveSkyTextureStore<FakeTexture>()
        val gen1 = store.beginRequest()
        val createdBitmaps = mutableListOf<FakeBitmap>()
        var uploadCalls = 0

        // Case A: Superseded before decode even starts -> skips both decode and upload
        store.beginRequest() // gen2 supersedes gen1
        val skippedBeforeDecode = SkyDomeLoadPipeline.loadWithOomFallback<FakeBitmap, FakeTexture>(
            theme = SkyTheme.NORDIC_EMERALD_AURORA,
            decodeAtSampleSize = {
                error("Decode must be skipped when request is already stale")
            },
            upload = {
                uploadCalls++
                FakeTexture("should_not_upload")
            },
            recycle = {},
            createProceduralFallback = { error("Should not run procedural fallback when stale") },
            isStale = { store.isStale(gen1) }
        )
        assertNull(skippedBeforeDecode)
        assertEquals(0, uploadCalls)

        // Case B: Superseded mid-decode (after Bitmap decode, before GPU upload) -> recycles CPU bitmap without uploading
        val gen3 = store.beginRequest()
        val skippedBeforeUpload = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.CHRISTMAS_STARLIGHT_VEIL,
            decodeAtSampleSize = {
                val bmp = FakeBitmap("christmas_6k_stale", 6144, 6144).also(createdBitmaps::add)
                store.beginRequest() // gen4 arrives while decode was running
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            },
            upload = {
                uploadCalls++
                FakeTexture("should_not_upload")
            },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { error("Should not run procedural fallback when stale") },
            isStale = { store.isStale(gen3) }
        )
        assertNull(skippedBeforeUpload)
        assertEquals(0, uploadCalls)
        assertEquals(1, createdBitmaps.size)
        assertTrue("CPU bitmap must be recycled when superseded before upload", createdBitmaps.single().recycled)

        // Case C: Superseded AFTER upload (e.g. cancelled mid-upload) -> pipeline returns texture so commitLoaded closes it immediately
        val gen5 = store.beginRequest()
        val uploadedTextures = mutableListOf<FakeTexture>()
        val uploadedBeforeStale = SkyDomeLoadPipeline.loadWithOomFallback(
            theme = SkyTheme.SILENT_MIDNIGHT_CLEAR,
            decodeAtSampleSize = {
                val bmp = FakeBitmap("midnight_6k_late", 6144, 6144).also(createdBitmaps::add)
                DecodedBitmapPayload(bmp, bmp.width, bmp.height)
            },
            upload = { bmp ->
                val tex = FakeTexture("tex_${bmp.id}").also(uploadedTextures::add)
                store.close { it.closed = true } // store closed mid-upload
                tex
            },
            recycle = { bmp -> bmp.recycled = true },
            createProceduralFallback = { error("Should not run procedural fallback") },
            isStale = { store.isStale(gen5) }
        )
        assertNotNull("Uploaded texture must still be returned so caller can close it", uploadedBeforeStale)
        assertTrue("CPU bitmap must still be recycled", createdBitmaps.last().recycled)
        assertFalse(
            store.commitLoaded(
                gen5,
                uploadedBeforeStale!!,
                onApply = { error("Closed store must not apply texture") },
                onClose = { it.closed = true }
            )
        )
        assertTrue("Uploaded texture must be immediately closed when store was closed mid-upload", uploadedTextures.single().closed)
    }

    @Test
    fun backgroundStarCatalogProduces120OverheadPinpointsAcrossAllThreeSpectralBuckets() {
        val stars = BackgroundStarCatalog.stars
        assertEquals(120, stars.size)

        val buckets = stars.map { it.spectralClass }.toSet()
        assertEquals(BackgroundStarSpectralClass.entries.toSet(), buckets)

        stars.forEach { star ->
            assertEquals(BackgroundStarCatalog.BACKGROUND_STAR_RADIUS_METERS, star.position.length(), 0.02f)
            assertTrue("Background star must sit overhead (+Y)", star.position.y > 2.0f)
            assertTrue("Pinpoint radius must stay crisp at 4K/eye", star.radiusMeters in 0.014f..0.040f)
        }
    }

    @Test
    fun shootingStarCatalogEvaluatesValidZeroAllocOverheadArcs() {
        val state = ShootingStarMutableState()
        for (meteorIdx in 0 until ShootingStarCatalog.SHOOTING_STAR_COUNT) {
            var sawVisible = false
            var sawHidden = false
            for (step in 0..300) {
                val t = step * 0.1f
                ShootingStarCatalog.evaluateInto(meteorIdx, t, state)
                if (state.visible) {
                    sawVisible = true
                    val dist = sqrt(state.posX * state.posX + state.posY * state.posY + state.posZ * state.posZ)
                    assertEquals(ShootingStarCatalog.SHOOTING_STAR_RADIUS_METERS, dist, 0.05f)
                    assertTrue("Shooting star must stay overhead (+Y)", state.posY > 5.0f)
                    val qLen = sqrt(
                        state.rotX * state.rotX +
                            state.rotY * state.rotY +
                            state.rotZ * state.rotZ +
                            state.rotW * state.rotW
                    )
                    assertEquals(1f, qLen, 0.002f)
                    assertTrue(state.alpha in 0.01f..1f)
                    assertTrue(state.streakLength in 0.5f..2.1f)
                } else {
                    sawHidden = true
                }
            }
            assertTrue("Meteor $meteorIdx should streak periodically", sawVisible)
            assertTrue("Meteor $meteorIdx should rest hidden between streaks", sawHidden)
        }
    }

    @Test
    fun edgeBlendProfilesPeakAtCornerTaperAtHorizontalEndsAndReachExactZeroAtFarEdge() {
        assertEquals(512, SkyTextureGenerator.EDGE_BLEND_TEX_WIDTH)
        assertEquals(256, SkyTextureGenerator.EDGE_BLEND_TEX_HEIGHT)

        // Exact alpha & color continuity at the v = 0 ceiling-wall junction (zero hard seam!)
        assertEquals(
            EdgeBlendProfile.wallCurtainVerticalAlpha(0f),
            EdgeBlendProfile.ceilingFeatherInwardAlpha(0f),
            1e-6f
        )
        assertEquals(EdgeBlendProfile.JUNCTION_PEAK_ALPHA, EdgeBlendProfile.wallCurtainVerticalAlpha(0f), 0.001f)
        assertEquals(EdgeBlendProfile.wallCurtainColorAt(0f), EdgeBlendProfile.ceilingFeatherColorAt(0f))
        assertEquals(EdgeBlendProfile.JUNCTION_SEAM_COLOR, EdgeBlendProfile.wallCurtainColorAt(0f))

        // Vertical wall-wash blur veil (0.42 m): smooth Gaussian/cubic decay to exact 0 at v = 1
        assertEquals(0f, EdgeBlendProfile.wallCurtainVerticalAlpha(1f), 0f)
        var prevWall = EdgeBlendProfile.wallCurtainVerticalAlpha(0f)
        for (i in 1..20) {
            val cur = EdgeBlendProfile.wallCurtainVerticalAlpha(i / 20f)
            assertTrue("Wall alpha must decay monotonically", cur <= prevWall + 1e-6f)
            prevWall = cur
        }

        // Horizontal ceiling-edge blur veil (0.38 m): smooth Gaussian/cubic decay to exact 0 at v = 1
        assertEquals(0f, EdgeBlendProfile.ceilingFeatherInwardAlpha(1f), 0f)
        var prevFeather = EdgeBlendProfile.ceilingFeatherInwardAlpha(0f)
        for (i in 1..20) {
            val cur = EdgeBlendProfile.ceilingFeatherInwardAlpha(i / 20f)
            assertTrue("Ceiling feather alpha must decay monotonically", cur <= prevFeather + 1e-6f)
            prevFeather = cur
        }

        // Smooth corner feathering across u ∈ [0..0.08] & [0.92..1.0] prevents harsh corner overlaps
        assertEquals(0.08f, EdgeBlendProfile.CORNER_TAPER_FRACTION, 1e-6f)
        assertEquals(0f, EdgeBlendProfile.horizontalCornerTaper(0f), 0f)
        assertEquals(0f, EdgeBlendProfile.horizontalCornerTaper(1f), 0f)
        assertEquals(0.5f, EdgeBlendProfile.horizontalCornerTaper(0.04f), 0.01f)
        assertEquals(0.5f, EdgeBlendProfile.horizontalCornerTaper(0.96f), 0.01f)
        assertEquals(1f, EdgeBlendProfile.horizontalCornerTaper(0.08f), 1e-6f)
        assertEquals(1f, EdgeBlendProfile.horizontalCornerTaper(0.50f), 1e-6f)
        assertEquals(1f, EdgeBlendProfile.horizontalCornerTaper(0.92f), 1e-6f)

        // All 3 themes provide unified junction tints matching identically between wall & sky veils
        val wallTints = SkyTheme.entries.map { EdgeBlendProfile.wallTintForTheme(it) }.toSet()
        val featherTints = SkyTheme.entries.map { EdgeBlendProfile.ceilingFeatherTintForTheme(it) }.toSet()
        assertEquals(3, wallTints.size)
        assertEquals(3, featherTints.size)
        SkyTheme.entries.forEach { theme ->
            val w = EdgeBlendProfile.wallTintForTheme(theme)
            val f = EdgeBlendProfile.ceilingFeatherTintForTheme(theme)
            assertEquals("Wall & sky veils must share exact RGB tint at junction", w, f)
            assertTrue(w.r in 0f..1f && w.g in 0f..1f && w.b in 0f..1f)
        }

        // Cozy warm room-wall undertone on lower wall wash; atmospheric indigo-cyan haze inward into sky
        val wallLower = EdgeBlendProfile.wallCurtainColorAt(1f)
        assertTrue("Lower wall wash should carry a warm golden undertone (r > b)", wallLower.r > wallLower.b)
        val featherSeam = EdgeBlendProfile.ceilingFeatherColorAt(0f)
        assertTrue("Ceiling feather junction should blend warm wall tone (r > b)", featherSeam.r > featherSeam.b)
        val featherInner = EdgeBlendProfile.ceilingFeatherColorAt(1f)
        assertTrue("Inner ceiling feather should melt into deep night-sky indigo (b > r)", featherInner.b > featherInner.r)
    }

    @Test
    fun auroraCurtainProfileFadesToExactZeroOnAllBordersAndPeaksAtLowerRim() {
        val width = SkyTextureGenerator.AURORA_TEX_WIDTH
        assertEquals(256, SkyTextureGenerator.GLOW_ORB_TEX_SIZE)
        assertTrue(AuroraCurtainProfile.RAY_COUNT >= 120)

        var nordicPeak = 0f
        var midnightPeak = 0f
        for (theme in SkyTheme.entries) {
            val cols = AuroraCurtainProfile.buildColumns(width, theme)
            val pal = AuroraCurtainProfile.paletteForTheme(theme)

            // Exact 0.0 alpha on all 4 borders (including 2-pixel CLAMP_TO_EDGE guard)
            assertEquals(0f, cols.edgeU[0], 0f)
            assertEquals(0f, cols.edgeU[1], 0f)
            assertEquals(0f, cols.edgeU[width - 2], 0f)
            assertEquals(0f, cols.edgeU[width - 1], 0f)
            for (i in 0..16) {
                val t = i / 16f
                assertEquals(0f, AuroraCurtainProfile.sampleAlpha(0f, t, cols, pal), 0f)
                assertEquals(0f, AuroraCurtainProfile.sampleAlpha(1f, t, cols, pal), 0f)
                assertEquals(0f, AuroraCurtainProfile.sampleAlpha(t, 0f, cols, pal), 0f)
                assertEquals(0f, AuroraCurtainProfile.sampleAlpha(t, 1f, cols, pal), 0f)
            }

            // Find global peak alpha across interior (u, v) -> must sit in lower ionization rim (v ~ 0.68..0.90)
            var peakAlpha = 0f
            var peakV = 0f
            for (ui in 160..860 step 12) {
                val u = ui / (width - 1f)
                for (vi in 20..490 step 6) {
                    val v = vi / 511f
                    val a = AuroraCurtainProfile.sampleAlpha(u, v, cols, pal)
                    if (a > peakAlpha) {
                        peakAlpha = a
                        peakV = v
                    }
                }
            }
            assertTrue("${theme.name} peak alpha must be > 0", peakAlpha > 0.08f)
            assertTrue("${theme.name} bright rim should sit near bottom (peakV=$peakV)", peakV in 0.68f..0.90f)

            // Verify vertical striation contrast across interior u (non-flat smooth rays)
            val horizontalSamples = mutableListOf<Float>()
            for (ui in 200..820 step 5) {
                horizontalSamples.add(AuroraCurtainProfile.sampleAlpha(ui / (width - 1f), peakV, cols, pal))
            }
            val spread = horizontalSamples.max() - horizontalSamples.min()
            assertTrue("${theme.name} should exhibit distinct vertical striation spread=$spread", spread > peakAlpha * 0.25f)

            // Packed ARGB respects 0 on zero-alpha borders
            assertEquals(0, AuroraCurtainProfile.samplePackedArgb(512, 0, 0f, 0f, cols, pal))
            assertEquals(0, AuroraCurtainProfile.samplePackedArgb(0, 400, 0.78f, 1f, cols, pal))

            if (theme == SkyTheme.NORDIC_EMERALD_AURORA) nordicPeak = peakAlpha
            if (theme == SkyTheme.SILENT_MIDNIGHT_CLEAR) midnightPeak = peakAlpha
        }
        assertTrue(
            "SILENT_MIDNIGHT_CLEAR aurora ($midnightPeak) must stay whisper-subtle vs NORDIC ($nordicPeak)",
            midnightPeak < nordicPeak * 0.35f
        )
    }

    @Test
    fun snowfallKinematicsStaySlowGentleAndPeaceful() {
        assertTrue(ChristmasSceneController.SNOW_FALL_SPEED_MIN_MPS in 0.10f..0.13f)
        assertTrue(ChristmasSceneController.SNOW_FALL_SPEED_MAX_MPS in 0.20f..0.24f)
        assertTrue(
            ChristmasSceneController.SNOW_FALL_SPEED_MAX_MPS >
                ChristmasSceneController.SNOW_FALL_SPEED_MIN_MPS
        )

        val minDriftSpeed = ChristmasSceneController.SNOW_SWAY_AMP_MIN_METERS *
            ChristmasSceneController.SNOW_SWAY_FREQ_MIN_RAD_S
        val maxDriftSpeed = ChristmasSceneController.SNOW_SWAY_AMP_MAX_METERS *
            ChristmasSceneController.SNOW_SWAY_FREQ_MAX_RAD_S
        assertTrue("Min horizontal drift speed ($minDriftSpeed) should be ~0.04 m/s", minDriftSpeed in 0.035f..0.05f)
        assertTrue("Max horizontal drift speed ($maxDriftSpeed) should be ~0.09 m/s", maxDriftSpeed in 0.08f..0.095f)

        assertEquals(12f, ChristmasSceneController.SNOW_SPIN_SPEED_MIN_DEG_S, 0.01f)
        assertEquals(32f, ChristmasSceneController.SNOW_SPIN_SPEED_MAX_DEG_S, 0.01f)
        assertTrue(
            "Snow flurry speed boost must stay gentle",
            ChristmasSceneController.SNOW_FLURRY_SPEED_BOOST_FACTOR <= 0.30f
        )
    }
}
