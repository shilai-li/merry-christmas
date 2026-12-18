package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.SkyTheme
import com.pico.spatial.core.ecs.resource.TextureResource
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/**
 * Manages GPU [TextureResource]s for the winter night sky dome (`6144x6144` Blender azimuthal
 * WebP assets with single-active-theme VRAM eviction), high-res `1024x512` vertical-ray aurora
 * curtains, landing ripple ring, and glowing fairy sprites.
 *
 * Every decoded or generated [Bitmap] is recycled immediately after GPU upload; all returned
 * [TextureResource] handles are tracked and released via [closeAll].
 */
class SkyTextureGenerator(
    assetManager: AssetManager? = null
) {
    private val trackedTextures = mutableListOf<TextureResource>()
    private val auroraCurtainCache = HashMap<SkyTheme, TextureResource>()
    private val nightCloudCache = HashMap<SkyTheme, TextureResource>()
    private val skyDomeStore = SingleActiveSkyTextureStore<TextureResource>()
    private val skyDomeLoader = SkyDomeAssetLoader(
        assetManager = assetManager,
        proceduralBitmapFactory = ::createProceduralSkyDomeBitmap
    )

    val activeSkyDomeEntry: LoadedSkyTexture<TextureResource>?
        get() = skyDomeStore.activeEntry

    /**
     * Installs a fast, tiny procedural sky texture on frame 1 so the scene is never uninitialized
     * while the full `6144x6144` WebP decodes asynchronously on [Dispatchers.IO].
     * Automatically evicted and closed the instant the 6K texture finishes uploading.
     */
    fun installInitialPlaceholderSkyDome(
        theme: SkyTheme,
        onApply: (TextureResource) -> Unit
    ) {
        val bmp = createProceduralSkyDomeBitmap(theme, sizePx = 512)
        val resource = try {
            TextureResource.create(bmp)
        } finally {
            if (!bmp.isRecycled) bmp.recycle()
        }
        val entry = LoadedSkyTexture(
            theme = theme,
            texture = resource,
            width = 512,
            height = 512,
            tier = SkyDecodeTier.PROCEDURAL_FALLBACK
        )
        skyDomeStore.installImmediate(
            loaded = entry,
            onApply = { onApply(it.texture) },
            onClose = { prev -> runCatching { prev.close() } }
        )
    }

    /**
     * Asynchronously decodes & uploads the active `6144x6144` Blender sky dome for [theme] on
     * [Dispatchers.IO], recycles the CPU bitmap immediately, applies the new GPU texture on
     * [Dispatchers.Main.immediate], and immediately closes the previous theme's [TextureResource]
     * so only **ONE** sky dome texture is resident in GPU VRAM at a time.
     */
    suspend fun loadAndActivateSkyDomeAsync(
        theme: SkyTheme,
        onApplyOnMain: (LoadedSkyTexture<TextureResource>) -> Unit
    ) {
        val requestToken = withContext(Dispatchers.Main.immediate) {
            if (skyDomeStore.isClosed) return@withContext -1L
            val active = skyDomeStore.activeEntry
            if (active != null &&
                active.theme == theme &&
                active.tier != SkyDecodeTier.PROCEDURAL_FALLBACK
            ) {
                return@withContext -1L
            }
            skyDomeStore.beginRequest()
        }
        if (requestToken < 0L) return

        val loaded = skyDomeLoader.loadSkyDomeTextureAsync(
            theme = theme,
            isStale = { skyDomeStore.isStale(requestToken) }
        ) ?: return

        withContext(NonCancellable + Dispatchers.Main.immediate) {
            skyDomeStore.commitLoaded(
                requestGeneration = requestToken,
                loaded = loaded,
                onApply = onApplyOnMain,
                onClose = { evicted -> runCatching { evicted.close() } }
            )
        }
    }

    fun getAuroraCurtainTexture(theme: SkyTheme): TextureResource {
        return auroraCurtainCache.getOrPut(theme) {
            createAuroraCurtainBitmap(theme).uploadAndRecycle()
        }
    }

    /**
     * Generates a seamless `512x512` azimuthal high-altitude wispy winter night cloud canopy
     * (`ARGB_8888`, `BlendingMode.TRANSPARENT`) that drifts gently at `R = 96 m` below the aurora
     * and stars, catching subtle silver moonlight while leaving clear openings for stars to shine.
     */
    fun getNightCloudCanopyTexture(theme: SkyTheme): TextureResource {
        return nightCloudCache.getOrPut(theme) {
            createNightCloudCanopyBitmap(theme).uploadAndRecycle()
        }
    }

    fun createLandingRippleTexture(): TextureResource {
        return createLandingRippleBitmap().uploadAndRecycle()
    }

    /**
     * Generates a crisp `512x512` luminous floor placement reticle texture featuring a soft glowing
     * outer halo ring, a delicate crisp champagne-gold inner ring, and subtle four-way starlight
     * ticks so the `~0.85 m` radius tree placement target reads effortlessly on any real floor.
     */
    fun createTreeReticleTexture(): TextureResource {
        return createTreeReticleBitmap().uploadAndRecycle()
    }

    fun createGlowOrbTexture(): TextureResource {
        return createGlowOrbBitmap().uploadAndRecycle()
    }

    /**
     * Generates a `512x256` RGBA vertical wall-wash gradient texture (`BlendingMode.TRANSPARENT`,
     * `CLAMP_TO_EDGE`) for the 4 upper-wall veils hanging from `y = 0` down to `y = -0.42 m`.
     * Meets [createCeilingEdgeFeatherTexture] at the exact same soft blended corner color & alpha
     * at `y = 0` and dissolves smoothly via C1 Gaussian/cubic bell falloff to exact `alpha = 0`
     * at the bottom edge, with smooth corner feathering (`u ∈ [0..0.08]` & `[0.92..1.0]`).
     */
    fun createWallBlendGradientTexture(): TextureResource {
        return createWallBlendGradientBitmap().uploadAndRecycle()
    }

    /**
     * Generates a `512x256` RGBA horizontal ceiling-edge blur veil texture (`BlendingMode.TRANSPARENT`,
     * `CLAMP_TO_EDGE`) for the 4 strips extending `0.38 m` inward from the room walls across the
     * open sky. Meets [createWallBlendGradientTexture] at the exact same soft corner color & alpha
     * at `v = 0` and dissolves through soft indigo-cyan atmospheric twilight haze to exact
     * `alpha = 0` into the deep 6K starry sky, with smooth corner feathering (`u ∈ [0..0.08]` & `[0.92..1.0]`).
     */
    fun createCeilingEdgeFeatherTexture(): TextureResource {
        return createCeilingEdgeFeatherBitmap().uploadAndRecycle()
    }

    fun closeAll() {
        skyDomeStore.close { tex -> runCatching { tex.close() } }
        trackedTextures.forEach { texture -> runCatching { texture.close() } }
        trackedTextures.clear()
        auroraCurtainCache.clear()
        nightCloudCache.clear()
    }

    private fun Bitmap.uploadAndRecycle(): TextureResource {
        return try {
            TextureResource.create(this).also { trackedTextures.add(it) }
        } finally {
            if (!isRecycled) recycle()
        }
    }

    /**
     * Azimuthal upper-hemisphere procedural fallback matching `sky_hemisphere.glb`'s equidistant
     * azimuthal UVs (zenith at center `(0.5, 0.5)`, horizon ring at `r = 0.5`).
     */
    private fun createProceduralSkyDomeBitmap(
        theme: SkyTheme,
        sizePx: Int = 1024
    ): Bitmap {
        val bmp = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val cx = sizePx * 0.5f
        val cy = sizePx * 0.5f
        val radius = sizePx * 0.5f

        // 1. Deep velvet-night zenith to twilight-horizon azimuthal radial gradient
        val deepZenith = RgbColor(
            r = theme.zenithColor.r * 0.52f,
            g = theme.zenithColor.g * 0.55f,
            b = theme.zenithColor.b * 0.64f
        )
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                cx, cy, radius,
                intArrayOf(
                    deepZenith.toAndroidColor(255),
                    theme.zenithColor.toAndroidColor(255),
                    blendAndroidColor(theme.zenithColor, theme.horizonColor, 0.55f),
                    theme.horizonColor.toAndroidColor(255)
                ),
                floatArrayOf(0f, 0.35f, 0.76f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, sizePx.toFloat(), sizePx.toFloat(), bgPaint)

        // 2. Diagonal Milky Way luminous band across the azimuthal disc
        val milkyWayPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val milkyWayColor = if (theme == SkyTheme.CHRISTMAS_STARLIGHT_VEIL) {
            RgbColor(0.62f, 0.60f, 0.84f)
        } else {
            RgbColor(0.46f, 0.65f, 0.94f)
        }
        val milkyWayAlphaBase = if (theme == SkyTheme.SILENT_MIDNIGHT_CLEAR) 34 else 24
        for (i in 0 until 20) {
            val t = (i / 19f) * 2f - 1f
            val px = cx + t * radius * 0.86f
            val py = cy + t * radius * 0.42f + sin(t * 2.4f) * radius * 0.08f
            val puffR = sizePx * (0.09f + (i % 3) * 0.025f)
            val alpha = (milkyWayAlphaBase + (i % 3) * 5).coerceIn(14, 44)
            milkyWayPaint.shader = RadialGradient(
                px, py, puffR,
                intArrayOf(milkyWayColor.toAndroidColor(alpha), Color.TRANSPARENT),
                floatArrayOf(0f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawCircle(px, py, puffR, milkyWayPaint)
        }

        // 3. Pinpoint procedural winter starfield across the azimuthal disc
        val rng = Random(20261224 + theme.ordinal * 31)
        val starPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val starCount = if (theme == SkyTheme.SILENT_MIDNIGHT_CLEAR) 620 else 440
        val scaleF = sizePx / 1024f
        for (i in 0 until starCount) {
            val angle = rng.nextFloat() * 2f * PI.toFloat()
            val dist = kotlin.math.sqrt(rng.nextFloat()) * radius * 0.98f
            val x = cx + cos(angle) * dist
            val y = cy + sin(angle) * dist
            val tier = rng.nextFloat()
            val r = when {
                tier > 0.96f -> (1.6f + rng.nextFloat() * 0.5f) * scaleF
                tier > 0.80f -> (1.0f + rng.nextFloat() * 0.4f) * scaleF
                else -> (0.55f + rng.nextFloat() * 0.4f) * scaleF
            }
            val tint = when {
                tier > 0.94f && theme == SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> Color.rgb(255, 228, 178)
                tier > 0.90f -> Color.rgb(198, 228, 255)
                tier > 0.80f -> Color.rgb(250, 240, 220)
                else -> Color.rgb(232, 240, 255)
            }
            val alpha = (110 + rng.nextInt(125)).coerceAtMost(235)
            starPaint.color = Color.argb(alpha, Color.red(tint), Color.green(tint), Color.blue(tint))
            canvas.drawCircle(x, y, r, starPaint)
        }

        // 4. Crescent moon around el ~42 deg, az ~35 deg (matching sky_hemisphere.glb azimuthal UV:
        //    u = 0.5 + r * sin(az), v = 0.5 + r * cos(az) where -Z forward maps to bottom half)
        val moonDist = radius * ((90f - 42f) / 90f)
        val moonAz = (35f * PI / 180.0).toFloat()
        val moonX = cx + sin(moonAz) * moonDist
        val moonY = cy + cos(moonAz) * moonDist
        val moonR = 16f * scaleF
        val moonHalo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                moonX, moonY, moonR * 3.8f,
                intArrayOf(
                    Color.argb(90, 232, 242, 255),
                    Color.argb(28, 175, 210, 255),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.45f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(moonX, moonY, moonR * 3.8f, moonHalo)
        val moonDisk = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(246, 250, 255) }
        canvas.drawCircle(moonX, moonY, moonR, moonDisk)
        val moonShadow = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = deepZenith.toAndroidColor(250) }
        canvas.drawCircle(moonX + moonR * 0.42f, moonY - moonR * 0.14f, moonR * 0.88f, moonShadow)

        return bmp
    }

    /**
     * Generates a high-resolution (`1024x512`, `ARGB_8888`) per-pixel aurora curtain texture
     * tailored for Blender's curved 3D aurora ribbon UVs (`U` along ribbon arc, `V` altitude):
     * - `y = height - 1` (`v_gltf = 1.0`) is the bottom edge; `y = 0` (`v_gltf = 0.0`) is the top.
     * - Crisp, organically scalloped lower ionization rim (`v ~ 0.72..0.89`) with faint nitrogen
     *   rose-magenta pinch on the brightest folded peaks.
     * - Fine, continuous Gaussian-profiled vertical magnetic-field-line striations (zero hard
     *   rectangle seams) softening gracefully as they rise into the upper oxygen-emission crown.
     * - Exact `0.0` alpha (`RGBA = 0,0,0,0`) across a 2-pixel guard on all 4 borders so
     *   `CLAMP_TO_EDGE` bilinear/trilinear filtering never leaks a polygon edge.
     */
    internal fun createAuroraCurtainBitmap(theme: SkyTheme): Bitmap {
        val width = AURORA_TEX_WIDTH
        val height = AURORA_TEX_HEIGHT
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(width * height)
        val cols = AuroraCurtainProfile.buildColumns(width, theme)
        val palette = AuroraCurtainProfile.paletteForTheme(theme)
        val invHm1 = 1f / (height - 1).toFloat()

        for (y in 2 until height - 2) {
            val v = y * invHm1
            val borderV = AuroraCurtainProfile.verticalBorderFade(v)
            if (borderV <= 0f) continue
            val rowOffset = y * width
            for (x in 2 until width - 2) {
                val packed = AuroraCurtainProfile.samplePackedArgb(
                    x = x,
                    y = y,
                    v = v,
                    borderV = borderV,
                    cols = cols,
                    palette = palette
                )
                if (packed != 0) {
                    pixels[rowOffset + x] = packed
                }
            }
        }
        bmp.setPixels(pixels, 0, width, 0, 0, width, height)
        return bmp
    }

    /**
     * Generates a `512x512` seamless upper-hemisphere azimuthal winter cirrus cloud canopy texture
     * (`BlendingMode.TRANSPARENT`, `CLAMP_TO_EDGE`). Uses domain-warped trigonometric FBM in
     * projected dome space so wispy high-altitude clouds drift organically across the stars with
     * soft moonlight silver-lining scatter and exact `0` alpha near the horizon ring.
     */
    internal fun createNightCloudCanopyBitmap(theme: SkyTheme): Bitmap {
        val size = NIGHT_CLOUD_TEX_SIZE
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(size * size)
        val half = (size - 1) * 0.5f
        val invHalf = 1f / half

        // Base tint & moonlight scatter color tuned per sky mood (never cartoonish or opaque)
        val cloudPalette = when (theme) {
            SkyTheme.NORDIC_EMERALD_AURORA -> floatArrayOf(0.24f, 0.36f, 0.48f, 0.62f, 0.78f, 0.88f, 0.30f)
            SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> floatArrayOf(0.32f, 0.28f, 0.42f, 0.80f, 0.72f, 0.66f, 0.28f)
            SkyTheme.SILENT_MIDNIGHT_CLEAR -> floatArrayOf(0.22f, 0.30f, 0.46f, 0.68f, 0.78f, 0.94f, 0.22f)
        }
        val baseR = cloudPalette[0]
        val baseG = cloudPalette[1]
        val baseB = cloudPalette[2]
        val moonR = cloudPalette[3]
        val moonG = cloudPalette[4]
        val moonB = cloudPalette[5]
        val peakAlpha = cloudPalette[6]
        val phase = theme.ordinal * 1.73f
        // Moon azimuthal coordinates matching sky_hemisphere.glb (az=35 deg, el=42 deg)
        val moonRFrac = (90f - 42f) / 90f
        val moonAz = (35f * PI / 180.0).toFloat()
        val moonNx = sin(moonAz) * moonRFrac
        val moonNy = cos(moonAz) * moonRFrac

        for (y in 2 until size - 2) {
            val ny = (y - half) * invHalf
            val ny2 = ny * ny
            val rowOffset = y * size
            for (x in 2 until size - 2) {
                val nx = (x - half) * invHalf
                val r2 = nx * nx + ny2
                if (r2 >= 0.94f * 0.94f) continue
                val r = sqrt(r2)

                // Horizon & near-zenith-clear atmospheric envelope
                val horizonFade = 1f - smoothstepUnit((r - 0.64f) / 0.29f)
                if (horizonFade <= 0.002f) continue

                // Stretched cirrus domain warp (wind-sheared winter cloud bands)
                val wx = nx * 2.65f + ny * 1.15f
                val wy = -nx * 0.95f + ny * 3.10f
                val warpX = wx + 0.55f * sin(wy * 1.7f + phase) + 0.24f * cos(wx * 2.9f - phase)
                val warpY = wy + 0.48f * cos(wx * 1.9f - phase * 0.6f) + 0.22f * sin(wy * 3.2f + phase)

                val n1 = 0.5f + 0.5f * sin(warpX * 1.85f + phase) * cos(warpY * 1.45f - phase * 0.5f)
                val n2 = 0.5f + 0.5f * sin(warpX * 3.9f - warpY * 2.4f + 1.2f)
                val n3 = 0.5f + 0.5f * cos(warpX * 7.6f + warpY * 5.8f - 0.7f)
                val n4 = 0.5f + 0.5f * sin(warpX * 13.5f - warpY * 9.2f + 2.1f)
                val fbm = n1 * 0.48f + n2 * 0.28f + n3 * 0.16f + n4 * 0.08f

                // Sparse wispy threshold so >65% of the sky stays crystal clear for 6K stars
                val cloud = smoothstepUnit((fbm - 0.54f) / 0.34f)
                if (cloud <= 0.002f) continue

                val rawA = (cloud * cloud * horizonFade * peakAlpha).coerceIn(0f, 0.36f)
                val a = (rawA * 255f + triangularDither(x, y, 131) * 0.8f + 0.5f).toInt().coerceIn(0, 255)
                if (a == 0) continue

                // Gentle silver-lining Mie forward scatter near the crescent Moon
                val mdx = nx - moonNx
                val mdy = ny - moonNy
                val mDist = sqrt(mdx * mdx + mdy * mdy)
                val moonScatter = exp(-mDist * mDist / (2f * 0.24f * 0.24f)) * (0.45f + 0.55f * n3)

                val rc = ((baseR + (moonR - baseR) * moonScatter) * 255f).toInt().coerceIn(0, 255)
                val gc = ((baseG + (moonG - baseG) * moonScatter) * 255f).toInt().coerceIn(0, 255)
                val bc = ((baseB + (moonB - baseB) * moonScatter) * 255f).toInt().coerceIn(0, 255)
                pixels[rowOffset + x] = Color.argb(a, rc, gc, bc)
            }
        }
        bmp.setPixels(pixels, 0, size, 0, 0, size, size)
        return bmp
    }

    private fun createLandingRippleBitmap(): Bitmap {
        val size = 256
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = size * 0.5f
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, c,
                intArrayOf(
                    Color.TRANSPARENT,
                    Color.argb(45, 255, 235, 165),
                    Color.argb(230, 255, 224, 130),
                    Color.argb(180, 140, 255, 220),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.56f, 0.78f, 0.88f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, c, paint)
        return bmp
    }

    internal fun createWallBlendGradientBitmap(): Bitmap {
        val width = EDGE_BLEND_TEX_WIDTH
        val height = EDGE_BLEND_TEX_HEIGHT
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(width * height)
        val uTaper = FloatArray(width) { x ->
            val u = x.toFloat() / (width - 1).toFloat()
            EdgeBlendProfile.horizontalCornerTaper(u)
        }

        for (y in 0 until height) {
            val v = y.toFloat() / (height - 1).toFloat()
            val vAlpha = EdgeBlendProfile.wallCurtainVerticalAlpha(v)
            val color = EdgeBlendProfile.wallCurtainColorAt(v)
            val r = (color.r * 255f).toInt().coerceIn(0, 255)
            val g = (color.g * 255f).toInt().coerceIn(0, 255)
            val b = (color.b * 255f).toInt().coerceIn(0, 255)
            val rowOffset = y * width
            if (vAlpha <= 0f) {
                continue
            }
            for (x in 1 until width - 1) {
                val raw = vAlpha * uTaper[x]
                if (raw <= 0f) continue
                val dither = triangularDither(x, y, 17) * 0.75f
                val a = (raw * 255f + dither + 0.5f).toInt().coerceIn(0, 255)
                pixels[rowOffset + x] = if (a == 0) 0 else Color.argb(a, r, g, b)
            }
        }
        bmp.setPixels(pixels, 0, width, 0, 0, width, height)
        return bmp
    }

    internal fun createCeilingEdgeFeatherBitmap(): Bitmap {
        val width = EDGE_BLEND_TEX_WIDTH
        val height = EDGE_BLEND_TEX_HEIGHT
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(width * height)
        val uTaper = FloatArray(width) { x ->
            val u = x.toFloat() / (width - 1).toFloat()
            EdgeBlendProfile.horizontalCornerTaper(u)
        }

        for (y in 0 until height) {
            val v = y.toFloat() / (height - 1).toFloat()
            val vAlpha = EdgeBlendProfile.ceilingFeatherInwardAlpha(v)
            val color = EdgeBlendProfile.ceilingFeatherColorAt(v)
            val r = (color.r * 255f).toInt().coerceIn(0, 255)
            val g = (color.g * 255f).toInt().coerceIn(0, 255)
            val b = (color.b * 255f).toInt().coerceIn(0, 255)
            val rowOffset = y * width
            if (vAlpha <= 0f) {
                continue
            }
            for (x in 1 until width - 1) {
                val raw = vAlpha * uTaper[x]
                if (raw <= 0f) continue
                val dither = triangularDither(x, y, 17) * 0.75f
                val a = (raw * 255f + dither + 0.5f).toInt().coerceIn(0, 255)
                pixels[rowOffset + x] = if (a == 0) 0 else Color.argb(a, r, g, b)
            }
        }
        bmp.setPixels(pixels, 0, width, 0, 0, width, height)
        return bmp
    }

    private fun createTreeReticleBitmap(): Bitmap {
        val size = 512
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = size * 0.5f

        // 1. Soft radial floor halo + outer luminous ring (golden-champagne with gentle ice-cyan edge)
        val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, c,
                intArrayOf(
                    Color.argb(46, 255, 244, 210),
                    Color.argb(18, 220, 240, 255),
                    Color.TRANSPARENT,
                    Color.argb(38, 170, 222, 255),
                    Color.argb(235, 255, 232, 162),
                    Color.argb(248, 255, 248, 222),
                    Color.argb(185, 165, 228, 255),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.16f, 0.58f, 0.78f, 0.875f, 0.895f, 0.93f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, c, ringPaint)

        // 2. Crisp thin inner accent ring for precision placement feedback
        val innerRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
            color = Color.argb(150, 255, 242, 200)
        }
        canvas.drawCircle(c, c, c * 0.82f, innerRingPaint)

        // 3. Four subtle directional hairline ticks pointing inward toward the tree trunk center
        val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
            strokeCap = Paint.Cap.ROUND
            color = Color.argb(215, 255, 246, 214)
        }
        val tickOuter = c * 0.86f
        val tickInner = c * 0.76f
        for (i in 0 until 4) {
            val angle = i * (PI.toFloat() * 0.5f)
            val ca = cos(angle)
            val sa = sin(angle)
            canvas.drawLine(
                c + ca * tickInner,
                c + sa * tickInner,
                c + ca * tickOuter,
                c + sa * tickOuter,
                tickPaint
            )
        }
        return bmp
    }

    private fun createGlowOrbBitmap(): Bitmap {
        val size = GLOW_ORB_TEX_SIZE
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(size * size)
        val half = (size - 1) * 0.5f
        val invHalf = 1f / half

        for (y in 0 until size) {
            val dy = (y - half) * invHalf
            val dy2 = dy * dy
            val rowOffset = y * size
            for (x in 0 until size) {
                val dx = (x - half) * invHalf
                val r2 = dx * dx + dy2
                if (r2 >= 0.96f * 0.96f) continue
                val r = sqrt(r2)
                // Smooth Airy-disc radial bloom (tight core + soft exponential aureole + cubic zero window)
                val core = exp(-r2 / (2f * 0.115f * 0.115f))
                val inner = 0.56f * exp(-r / 0.21f)
                val outer = 0.16f * exp(-r / 0.44f)
                val win = 1f - smoothstepUnit((r - 0.68f) / 0.28f)
                val raw = ((core + inner + outer) / 1.48f * win).coerceIn(0f, 1f)
                if (raw <= 0f) continue
                val a = (raw * 255f + triangularDither(x, y, 53) * 0.75f + 0.5f).toInt().coerceIn(0, 255)
                if (a == 0) continue
                // Subtle warm-ivory outer tint while keeping core pure neutral white for spectral tinting
                val warm = smoothstepUnit(r / 0.75f)
                val rc = 255
                val gc = (255f - warm * 10f).toInt().coerceIn(0, 255)
                val bc = (255f - warm * 24f).toInt().coerceIn(0, 255)
                pixels[rowOffset + x] = Color.argb(a, rc, gc, bc)
            }
        }
        bmp.setPixels(pixels, 0, size, 0, 0, size, size)
        return bmp
    }

    private fun RgbColor.toAndroidColor(alpha: Int): Int {
        return Color.argb(
            alpha.coerceIn(0, 255),
            (r * 255f).toInt().coerceIn(0, 255),
            (g * 255f).toInt().coerceIn(0, 255),
            (b * 255f).toInt().coerceIn(0, 255)
        )
    }

    private fun blendAndroidColor(a: RgbColor, b: RgbColor, t: Float): Int {
        val k = t.coerceIn(0f, 1f)
        return Color.argb(
            255,
            ((a.r + (b.r - a.r) * k) * 255f).toInt().coerceIn(0, 255),
            ((a.g + (b.g - a.g) * k) * 255f).toInt().coerceIn(0, 255),
            ((a.b + (b.b - a.b) * k) * 255f).toInt().coerceIn(0, 255)
        )
    }

    companion object {
        const val AURORA_TEX_WIDTH: Int = 1024
        const val AURORA_TEX_HEIGHT: Int = 512
        const val NIGHT_CLOUD_TEX_SIZE: Int = 512
        const val GLOW_ORB_TEX_SIZE: Int = 256
        const val EDGE_BLEND_TEX_WIDTH: Int = 512
        const val EDGE_BLEND_TEX_HEIGHT: Int = 256
    }
}

private fun smoothstepUnit(x: Float): Float {
    val c = x.coerceIn(0f, 1f)
    return c * c * (3f - 2f * c)
}

/** Deterministic triangular-PDF noise in `[-1f, +1f]` for anti-banding 8-bit quantization. */
internal fun triangularDither(x: Int, y: Int, salt: Int): Float {
    var h1 = (x * 374761393) xor (y * 668265263) xor (salt * 1442695041)
    h1 = (h1 xor (h1 ushr 13)) * 1274126177
    val u1 = ((h1 xor (h1 ushr 16)) and 0xFFFF) * (1f / 65535f)
    var h2 = (x * 2654435761L.toInt()) xor (y * 2246822519L.toInt()) xor (salt * 3266489917L.toInt())
    h2 = (h2 xor (h2 ushr 13)) * 1274126177
    val u2 = ((h2 xor (h2 ushr 16)) and 0xFFFF) * (1f / 65535f)
    return u1 + u2 - 1f
}

/** Theme palette and master intensity for the `1024x512` procedural 3D aurora curtain texture. */
data class AuroraPalette(
    val fringeColor: RgbColor,
    val lowerRimColor: RgbColor,
    val midCurtainColor: RgbColor,
    val upperCrownColor: RgbColor,
    val masterIntensity: Float
)

/** Precomputed 1D horizontal profiles across the aurora curtain texture width. */
class AuroraColumnArrays(
    val edgeU: FloatArray,
    val scallopV: FloatArray,
    val sheetFold: FloatArray,
    val raySharp: FloatArray,
    val raySoft: FloatArray,
    val raySpan: FloatArray
)

/**
 * Pure-Kotlin generator for the `1024x512` vertical-ray aurora curtain texture (shared by
 * [SkyTextureGenerator] and JVM unit tests). Uses Gaussian-profiled vertical magnetic-field-line
 * striations so adjacent rays blend seamlessly with zero hard vertical edges, and fades smoothly
 * to exact `0f` alpha along all 4 texture borders.
 */
object AuroraCurtainProfile {
    const val RAY_COUNT: Int = 180

    fun paletteForTheme(theme: SkyTheme): AuroraPalette = when (theme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> AuroraPalette(
            fringeColor = RgbColor(0.92f, 0.28f, 0.58f),
            lowerRimColor = RgbColor(0.14f, 1.00f, 0.64f),
            midCurtainColor = RgbColor(0.10f, 0.84f, 0.86f),
            upperCrownColor = RgbColor(0.56f, 0.22f, 0.90f),
            masterIntensity = 0.96f
        )

        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> AuroraPalette(
            fringeColor = RgbColor(0.98f, 0.36f, 0.58f),
            lowerRimColor = RgbColor(0.24f, 0.98f, 0.68f),
            midCurtainColor = RgbColor(0.98f, 0.56f, 0.70f),
            upperCrownColor = RgbColor(0.76f, 0.24f, 0.62f),
            masterIntensity = 0.90f
        )

        SkyTheme.SILENT_MIDNIGHT_CLEAR -> AuroraPalette(
            fringeColor = RgbColor(0.50f, 0.72f, 1.00f),
            lowerRimColor = RgbColor(0.42f, 0.74f, 1.00f),
            midCurtainColor = RgbColor(0.56f, 0.76f, 0.98f),
            upperCrownColor = RgbColor(0.68f, 0.66f, 0.96f),
            masterIntensity = 0.14f
        )
    }

    fun horizontalEdgeFade(u: Float): Float {
        val c = u.coerceIn(0f, 1f)
        if (c <= 0.002f || c >= 0.998f) return 0f
        val sineEnv = sin(c * PI.toFloat()).coerceIn(0f, 1f).pow(1.65f)
        val guard = smoothstepUnit((c - 0.002f) / 0.048f) * smoothstepUnit((0.998f - c) / 0.048f)
        return sineEnv * guard
    }

    fun verticalBorderFade(v: Float): Float {
        val c = v.coerceIn(0f, 1f)
        if (c <= 0.004f || c >= 0.996f) return 0f
        val topGuard = smoothstepUnit((c - 0.004f) / 0.070f)
        val botGuard = smoothstepUnit((0.996f - c) / 0.055f)
        return topGuard * botGuard
    }

    fun buildColumns(width: Int, theme: SkyTheme): AuroraColumnArrays {
        val edgeU = FloatArray(width)
        val scallopV = FloatArray(width)
        val sheetFold = FloatArray(width)
        val raySharp = FloatArray(width)
        val raySoft = FloatArray(width)
        val rayHeightNum = FloatArray(width)
        val rayHeightDen = FloatArray(width)

        val phase = theme.ordinal * 2.05f
        val piF = PI.toFloat()
        val invWm1 = 1f / (width - 1).coerceAtLeast(1).toFloat()

        for (x in 0 until width) {
            val u = x * invWm1
            edgeU[x] = if (x <= 1 || x >= width - 2) 0f else horizontalEdgeFade(u)
            scallopV[x] = (
                0.810f -
                    0.048f * sin(u * 4.0f * piF + phase) -
                    0.022f * cos(u * 9.0f * piF - phase * 0.7f) -
                    0.010f * sin(u * 17.0f * piF + phase * 1.4f)
                ).coerceIn(0.71f, 0.89f)
            sheetFold[x] = 0.36f + 0.64f * (
                0.5f + 0.5f * sin(u * 5.0f * piF + phase) * cos(u * 2.3f * piF - phase * 0.4f)
                )
        }

        // Accumulate smooth Gaussian-profiled vertical magnetic-field-line striations
        // (mix of jittered stratified + free random centers eliminates any periodic picket-fence rhythm)
        val rng = Random(20261224 + theme.ordinal * 131)
        for (i in 0 until RAY_COUNT) {
            val rawU = if (i % 3 == 0) {
                0.03f + rng.nextFloat() * 0.94f
            } else {
                (i + rng.nextFloat() * 0.98f) / RAY_COUNT
            }
            val centerU = rawU.coerceIn(0.025f, 0.975f)
            val cluster = 0.24f + 0.76f * (0.5f + 0.5f * sin(centerU * 6.5f * piF + phase + 0.4f))
            val subCluster = 0.30f + 0.70f * (0.5f + 0.5f * cos(centerU * 17.0f * piF - phase * 0.8f))
            val amp = (0.18f + 0.98f * rng.nextFloat().pow(1.25f)) * cluster * subCluster
            val sigmaSharp = 0.0012f + 0.0044f * rng.nextFloat().pow(1.6f)
            val sigmaSoft = sigmaSharp * 2.85f
            val localHeight = (0.58f + 0.24f * cluster * (0.50f + 0.50f * rng.nextFloat())).coerceIn(0.50f, 0.84f)

            val cx = centerU * (width - 1)
            val radPx = ceil(sigmaSoft * 3.8f * width).toInt()
            val x0 = floor(cx - radPx).toInt().coerceAtLeast(2)
            val x1 = ceil(cx + radPx).toInt().coerceAtMost(width - 3)
            val inv2s2 = 0.5f / (sigmaSharp * sigmaSharp)
            val inv2f2 = 0.5f / (sigmaSoft * sigmaSoft)
            for (x in x0..x1) {
                val du = x * invWm1 - centerU
                val du2 = du * du
                val ws = exp(-du2 * inv2s2)
                val wf = exp(-du2 * inv2f2)
                raySharp[x] += amp * ws
                raySoft[x] += amp * wf
                val hw = amp * wf
                rayHeightNum[x] += hw * localHeight
                rayHeightDen[x] += hw
            }
        }

        // Normalize striation arrays smoothly across the ribbon width
        var maxSharp = 1e-4f
        var maxSoft = 1e-4f
        for (x in 0 until width) {
            if (raySharp[x] > maxSharp) maxSharp = raySharp[x]
            if (raySoft[x] > maxSoft) maxSoft = raySoft[x]
        }
        val raySpan = FloatArray(width)
        for (x in 0 until width) {
            raySharp[x] = (raySharp[x] / maxSharp).pow(1.12f)
            raySoft[x] = (raySoft[x] / maxSoft).pow(0.95f)
            val baseSpan = if (rayHeightDen[x] > 1e-5f) rayHeightNum[x] / rayHeightDen[x] else 0.62f
            raySpan[x] = baseSpan.coerceIn(0.46f, 0.80f)
        }

        return AuroraColumnArrays(
            edgeU = edgeU,
            scallopV = scallopV,
            sheetFold = sheetFold,
            raySharp = raySharp,
            raySoft = raySoft,
            raySpan = raySpan
        )
    }

    /** Evaluates raw normalized alpha in `[0f, 1f]` at normalized `(u, v)` without Android Color. */
    fun sampleAlpha(u: Float, v: Float, cols: AuroraColumnArrays, palette: AuroraPalette): Float {
        val width = cols.edgeU.size
        if (width < 5) return 0f
        val uc = u.coerceIn(0f, 1f)
        val vc = v.coerceIn(0f, 1f)
        val borderV = verticalBorderFade(vc)
        if (borderV <= 0f) return 0f
        val x = (uc * (width - 1)).toInt().coerceIn(0, width - 1)
        val eu = cols.edgeU[x]
        if (eu <= 0f) return 0f
        val density = evaluateVerticalDensity(x, vc, cols)
        if (density <= 0f) return 0f
        val combined = density * eu * borderV * palette.masterIntensity
        return (1f - exp(-1.55f * combined)).coerceIn(0f, 0.92f)
    }

    internal fun samplePackedArgb(
        x: Int,
        y: Int,
        v: Float,
        borderV: Float,
        cols: AuroraColumnArrays,
        palette: AuroraPalette
    ): Int {
        val eu = cols.edgeU[x]
        if (eu <= 0f) return 0
        val density = evaluateVerticalDensity(x, v, cols)
        if (density <= 1e-5f) return 0
        val rawAlpha = (1f - exp(-1.55f * density * eu * borderV * palette.masterIntensity)).coerceIn(0f, 0.92f)
        val a = (rawAlpha * 255f + triangularDither(x, y, 89) * 0.85f + 0.5f).toInt().coerceIn(0, 255)
        if (a == 0) return 0

        val dv = v - cols.scallopV[x]
        val alt = if (dv < 0f) (-dv / cols.raySpan[x]).coerceIn(0f, 1f) else 0f
        val fLm = smoothstepUnit((alt - 0.06f) / 0.38f)
        val fMh = smoothstepUnit((alt - 0.40f) / 0.50f)

        var r = palette.lowerRimColor.r + (palette.midCurtainColor.r - palette.lowerRimColor.r) * fLm
        var g = palette.lowerRimColor.g + (palette.midCurtainColor.g - palette.lowerRimColor.g) * fLm
        var b = palette.lowerRimColor.b + (palette.midCurtainColor.b - palette.lowerRimColor.b) * fLm

        r += (palette.upperCrownColor.r - r) * fMh
        g += (palette.upperCrownColor.g - g) * fMh
        b += (palette.upperCrownColor.b - b) * fMh

        // Subtle nitrogen rose-magenta pinch along the crispest folded lower rim edge
        val fringeBell = exp(-((dv - 0.008f) / 0.017f).let { it * it })
        val fringeW = (fringeBell * smoothstepUnit((cols.raySharp[x] - 0.35f) / 0.55f) * 0.46f).coerceIn(0f, 0.46f)
        r += (palette.fringeColor.r - r) * fringeW
        g += (palette.fringeColor.g - g) * fringeW
        b += (palette.fringeColor.b - b) * fringeW

        val ri = (r * 255f + 0.5f).toInt().coerceIn(0, 255)
        val gi = (g * 255f + 0.5f).toInt().coerceIn(0, 255)
        val bi = (b * 255f + 0.5f).toInt().coerceIn(0, 255)
        return (a shl 24) or (ri shl 16) or (gi shl 8) or bi
    }

    private fun evaluateVerticalDensity(x: Int, v: Float, cols: AuroraColumnArrays): Float {
        val dv = v - cols.scallopV[x]
        val sharp = cols.raySharp[x]
        val soft = cols.raySoft[x]
        val fold = cols.sheetFold[x]

        if (dv >= 0f) {
            if (dv > 0.11f) return 0f
            val below = exp(-(dv / 0.025f).let { it * it })
            val baseRim = 0.62f * exp(-(-0.036f / 0.030f).let { it * it }) * (0.45f + 0.55f * sharp)
            val baseVal = 0.34f * fold + 0.72f * sharp + baseRim
            return baseVal * below
        }

        val alt = -dv / cols.raySpan[x]
        if (alt >= 1.0f) return 0f
        val sheet = exp(-alt * 2.40f) * (1f - smoothstepUnit((alt - 0.54f) / 0.46f))
        val rayBlend = sharp + (soft - sharp) * smoothstepUnit((alt - 0.08f) / 0.66f)
        val rays = rayBlend * exp(-alt * 1.85f) * (1f - smoothstepUnit((alt - 0.30f) / 0.70f))
        val rim = 0.62f * exp(-((alt - 0.036f) / 0.030f).let { it * it }) * (0.45f + 0.55f * sharp)
        return 0.34f * fold * sheet + 0.72f * rays + rim
    }
}

/**
 * Pure-Kotlin soft-blur gradient curves and theme-harmonized atmospheric tints for the 4-edge
 * ceiling-to-wall junction veils (shared by [SkyTextureGenerator], [ChristmasSceneController],
 * and JVM unit tests).
 *
 * Both the downward wall-wash veil (`0.42 m`) and the inward sky-feather veil (`0.38 m`) share
 * the **exact same color and alpha at `v = 0`** (`y = 0` ceiling-wall junction) and decay via a
 * C1-smooth Gaussian × cubic-window bell (`dα/dv = 0` at both `v = 0` and `v = 1`) to exact
 * `alpha = 0f`, eliminating any hard geometric cutoff line around the open skylight.
 */
object EdgeBlendProfile {
    /** Unified soft peak alpha shared by both wall and sky veils at the `v = 0` junction. */
    const val JUNCTION_PEAK_ALPHA: Float = 0.86f
    const val WALL_BLEND_PEAK_ALPHA: Float = JUNCTION_PEAK_ALPHA
    const val CEILING_FEATHER_PEAK_ALPHA: Float = JUNCTION_PEAK_ALPHA
    const val CORNER_TAPER_FRACTION: Float = 0.08f

    private const val WALL_GAUSSIAN_SIGMA: Float = 0.42f
    private const val FEATHER_GAUSSIAN_SIGMA: Float = 0.44f

    /** Exact shared warm-wall / twilight-mist color at `v = 0` so wall and sky veils meet seamlessly. */
    val JUNCTION_SEAM_COLOR: RgbColor = RgbColor(0.92f, 0.88f, 0.84f)

    /**
     * Soft horizontal corner end-taper across `u ∈ [0..0.08]` and `[0.92..1.0]` using cubic
     * smoothstep so perpendicular wall veils and ceiling feathers blend softly at all 4 corners
     * with zero sharp overlapping rectangles.
     */
    fun horizontalCornerTaper(u: Float): Float {
        val clamped = u.coerceIn(0f, 1f)
        val dist = minOf(clamped, 1f - clamped)
        if (dist <= 0f) return 0f
        if (dist >= CORNER_TAPER_FRACTION) return 1f
        val s = (dist / CORNER_TAPER_FRACTION).coerceIn(0f, 1f)
        return s * s * (3f - 2f * s)
    }

    /**
     * Vertical alpha curve for the `0.42 m` wall-wash blur veil (`v = 0` at ceiling seam `y = 0`,
     * `v = 1` at lower wall `y = -0.42 m`). Uses a C1-smooth Gaussian × cubic bell peaking at
     * [WALL_BLEND_PEAK_ALPHA] with zero slope at `v = 0` and dissolving to exact `0f` at `v = 1`.
     */
    fun wallCurtainVerticalAlpha(v: Float): Float {
        return gaussianBellAlpha(v, WALL_BLEND_PEAK_ALPHA, WALL_GAUSSIAN_SIGMA)
    }

    /**
     * Inward alpha curve for the `0.38 m` ceiling-edge blur veil (`v = 0` at wall junction,
     * `v = 1` inward in open sky). Uses a C1-smooth Gaussian × cubic bell matching
     * [wallCurtainVerticalAlpha] at `v = 0` and dissolving to exact `0f` into the 6K night sky.
     */
    fun ceilingFeatherInwardAlpha(v: Float): Float {
        return gaussianBellAlpha(v, CEILING_FEATHER_PEAK_ALPHA, FEATHER_GAUSSIAN_SIGMA)
    }

    /**
     * Multi-stop downward wall color transition baked into the wall-wash veil:
     * starts at [JUNCTION_SEAM_COLOR] (`v = 0`) and warms gently into cozy evening room light
     * as alpha dissolves to `0.0` down the real passthrough wall.
     */
    fun wallCurtainColorAt(v: Float): RgbColor {
        val t = v.coerceIn(0f, 1f)
        val warmMist = RgbColor(0.96f, 0.91f, 0.82f)
        val cozyGold = RgbColor(0.99f, 0.90f, 0.76f)
        return if (t < 0.40f) {
            val k = smoothstep01(t / 0.40f)
            lerpRgb(JUNCTION_SEAM_COLOR, warmMist, k)
        } else {
            val k = smoothstep01((t - 0.40f) / 0.60f)
            lerpRgb(warmMist, cozyGold, k)
        }
    }

    /**
     * Multi-stop inward sky-feather color transition baked into the ceiling-edge blur veil:
     * starts at the exact same [JUNCTION_SEAM_COLOR] at `v = 0`, shifts smoothly through soft
     * atmospheric indigo-cyan twilight haze, and melts into deep night-sky indigo as alpha fades
     * to `0.0` into the 6K starry sky.
     */
    fun ceilingFeatherColorAt(v: Float): RgbColor {
        val t = v.coerceIn(0f, 1f)
        val twilightHaze = RgbColor(0.42f, 0.58f, 0.78f)
        val deepSkyIndigo = RgbColor(0.14f, 0.22f, 0.42f)
        return if (t < 0.35f) {
            val k = smoothstep01(t / 0.35f)
            lerpRgb(JUNCTION_SEAM_COLOR, twilightHaze, k)
        } else {
            val k = smoothstep01((t - 0.35f) / 0.65f)
            lerpRgb(twilightHaze, deepSkyIndigo, k)
        }
    }

    /**
     * Unified theme-harmonized junction tint shared by both wall and ceiling veils so their
     * RGB values match identically at `y = 0` with zero visual seam.
     */
    fun junctionTintForTheme(theme: SkyTheme): RgbColor = when (theme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> RgbColor(0.22f, 0.32f, 0.38f)
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> RgbColor(0.34f, 0.26f, 0.32f)
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> RgbColor(0.20f, 0.25f, 0.38f)
    }

    /** Theme-harmonized wall-wash veil tint (unified with [ceilingFeatherTintForTheme] at `y = 0`). */
    fun wallTintForTheme(theme: SkyTheme): RgbColor = junctionTintForTheme(theme)

    /** Theme-harmonized ceiling-edge blur veil tint (unified with [wallTintForTheme] at `y = 0`). */
    fun ceilingFeatherTintForTheme(theme: SkyTheme): RgbColor = junctionTintForTheme(theme)

    private fun gaussianBellAlpha(v: Float, peakAlpha: Float, sigma: Float): Float {
        val t = v.coerceIn(0f, 1f)
        if (t >= 1f) return 0f
        val gaussian = exp(-(t * t) / (2f * sigma * sigma))
        val cubicWindow = 1f - smoothstep01(t)
        return (peakAlpha * gaussian * cubicWindow).coerceIn(0f, peakAlpha)
    }

    private fun smoothstep01(x: Float): Float {
        val c = x.coerceIn(0f, 1f)
        return c * c * (3f - 2f * c)
    }

    private fun lerpRgb(a: RgbColor, b: RgbColor, t: Float): RgbColor {
        val k = t.coerceIn(0f, 1f)
        return RgbColor(
            r = a.r + (b.r - a.r) * k,
            g = a.g + (b.g - a.g) * k,
            b = a.b + (b.b - a.b) * k
        )
    }
}
