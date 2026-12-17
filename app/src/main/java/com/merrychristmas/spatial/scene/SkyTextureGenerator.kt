package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.SkyTheme
import com.pico.spatial.core.ecs.resource.TextureResource
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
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
     * Generates a crisp, lush high-resolution (`1024x512`) vertical-ray aurora curtain texture
     * tailored for Blender's curved 3D aurora ribbon UVs (`U` along ribbon arc, `V` altitude):
     * - Bright glowing emerald/cyan (or theme-matched) lower ionization rim (`y ~ 72%..86%`)
     * - Smooth upward vertical magnetic-field striations transitioning into ethereal violet/rose
     *   upper oxygen-emission filaments
     * - Zero hard edges on all 4 borders (smooth horizontal end taper + soft bottom/top fade).
     */
    internal fun createAuroraCurtainBitmap(theme: SkyTheme): Bitmap {
        val width = AURORA_TEX_WIDTH
        val height = AURORA_TEX_HEIGHT
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        val lowerRimColor: RgbColor
        val midCurtainColor: RgbColor
        val upperCrownColor: RgbColor
        val masterIntensity: Float
        when (theme) {
            SkyTheme.NORDIC_EMERALD_AURORA -> {
                lowerRimColor = RgbColor(0.18f, 1.00f, 0.72f)
                midCurtainColor = RgbColor(0.16f, 0.86f, 0.88f)
                upperCrownColor = RgbColor(0.56f, 0.30f, 0.98f)
                masterIntensity = 1.00f
            }

            SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> {
                lowerRimColor = RgbColor(0.28f, 0.96f, 0.68f)
                midCurtainColor = RgbColor(0.96f, 0.62f, 0.72f)
                upperCrownColor = RgbColor(0.86f, 0.28f, 0.56f)
                masterIntensity = 0.94f
            }

            SkyTheme.SILENT_MIDNIGHT_CLEAR -> {
                lowerRimColor = RgbColor(0.36f, 0.78f, 1.00f)
                midCurtainColor = RgbColor(0.54f, 0.74f, 0.98f)
                upperCrownColor = RgbColor(0.70f, 0.64f, 0.96f)
                masterIntensity = 0.44f
            }
        }

        val phaseSeed = theme.ordinal * 1.9f

        // Layer 1: Soft continuous atmospheric curtain glow (eliminates gaps between fine rays)
        val softColumns = 72
        for (i in 0 until softColumns) {
            val u = (i + 0.5f) / softColumns
            val edgeFade = sin(u * PI.toFloat()).coerceIn(0f, 1f).pow(1.65f)
            val fold = 0.55f + 0.45f * sin(u * 4.5f * PI.toFloat() + phaseSeed) *
                cos(u * 2.1f * PI.toFloat() - phaseSeed * 0.5f)
            val x = u * width
            val colW = (width.toFloat() / softColumns) * 2.4f
            val topY = height * (0.06f + 0.14f * (0.5f + 0.5f * cos(u * 5.2f * PI.toFloat() + phaseSeed)))
            val bottomY = height * (0.93f - 0.03f * sin(u * 3.0f * PI.toFloat()))
            val peakA = (62f * edgeFade * fold * masterIntensity).toInt().coerceIn(0, 96)
            if (peakA < 2) continue

            paint.shader = LinearGradient(
                x, topY, x, bottomY,
                intArrayOf(
                    Color.TRANSPARENT,
                    upperCrownColor.toAndroidColor((peakA * 0.46f).toInt()),
                    midCurtainColor.toAndroidColor((peakA * 0.78f).toInt()),
                    lowerRimColor.toAndroidColor(peakA),
                    lowerRimColor.toAndroidColor((peakA * 0.35f).toInt()),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.24f, 0.54f, 0.78f, 0.90f, 1.00f),
                Shader.TileMode.CLAMP
            )
            canvas.drawRect(x - colW * 0.5f, topY, x + colW * 0.5f, bottomY, paint)
        }

        // Layer 2: Crisp fine vertical magnetic-field striations with luminous lower rim
        val rayCount = 156
        val rng = Random(20261224 + theme.ordinal * 97)
        for (i in 0 until rayCount) {
            val u = ((i + 0.15f + rng.nextFloat() * 0.70f) / rayCount).coerceIn(0.015f, 0.985f)
            val edgeFade = sin(u * PI.toFloat()).coerceIn(0f, 1f).pow(1.85f)
            val clusterWave = 0.38f + 0.62f * (0.5f + 0.5f * sin(u * 7.0f * PI.toFloat() + phaseSeed))
            val fineWave = 0.42f + 0.58f * (0.5f + 0.5f * sin(u * 23.0f * PI.toFloat() + i * 0.37f))
            val x = u * width
            val rayW = (width / 170f) * (0.65f + rng.nextFloat() * 1.45f)

            // Vary top height smoothly across curtains so rays taper organically into deep space
            val rayHeightFrac = 0.58f + 0.32f * clusterWave * (0.6f + 0.4f * rng.nextFloat())
            val bottomY = height * (0.91f - 0.04f * sin(u * 6.0f * PI.toFloat() + phaseSeed))
            val topY = (bottomY - height * rayHeightFrac).coerceAtLeast(height * 0.03f)

            val peakA = (138f * edgeFade * clusterWave * fineWave * masterIntensity)
                .toInt()
                .coerceIn(0, 165)
            if (peakA < 3) continue

            paint.shader = LinearGradient(
                x, topY, x, bottomY,
                intArrayOf(
                    Color.TRANSPARENT,
                    upperCrownColor.toAndroidColor((peakA * 0.42f).toInt()),
                    midCurtainColor.toAndroidColor((peakA * 0.74f).toInt()),
                    lowerRimColor.toAndroidColor(peakA),
                    lowerRimColor.toAndroidColor((peakA * 0.92f).toInt()),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.22f, 0.56f, 0.79f, 0.88f, 1.00f),
                Shader.TileMode.CLAMP
            )
            canvas.drawRect(x - rayW * 0.5f, topY, x + rayW * 0.5f, bottomY, paint)
        }

        // Layer 3: Subtle bright ionization ribbon along the curved lower edge (zero hard edges)
        val rimSegments = 64
        for (i in 0 until rimSegments) {
            val u = (i + 0.5f) / rimSegments
            val edgeFade = sin(u * PI.toFloat()).coerceIn(0f, 1f).pow(2.0f)
            val ripple = 0.5f + 0.5f * sin(u * 9.0f * PI.toFloat() + phaseSeed * 1.3f)
            val x = u * width
            val segW = (width.toFloat() / rimSegments) * 1.8f
            val centerY = height * (0.81f - 0.035f * sin(u * 6.0f * PI.toFloat() + phaseSeed))
            val halfH = height * (0.075f + 0.03f * ripple)
            val rimAlpha = (95f * edgeFade * (0.55f + 0.45f * ripple) * masterIntensity)
                .toInt()
                .coerceIn(0, 128)
            if (rimAlpha < 2) continue

            paint.shader = LinearGradient(
                x, centerY - halfH, x, centerY + halfH,
                intArrayOf(
                    Color.TRANSPARENT,
                    lowerRimColor.toAndroidColor(rimAlpha),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.52f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawRect(x - segW * 0.5f, centerY - halfH, x + segW * 0.5f, centerY + halfH, paint)
        }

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
            for (x in 0 until width) {
                val a = (vAlpha * uTaper[x] * 255f + 0.5f).toInt().coerceIn(0, 255)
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
            for (x in 0 until width) {
                val a = (vAlpha * uTaper[x] * 255f + 0.5f).toInt().coerceIn(0, 255)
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
        val size = 128
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = size * 0.5f
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, c,
                intArrayOf(
                    Color.argb(255, 255, 255, 255),
                    Color.argb(190, 255, 245, 215),
                    Color.argb(65, 255, 230, 175),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.32f, 0.65f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, c, paint)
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
        const val EDGE_BLEND_TEX_WIDTH: Int = 512
        const val EDGE_BLEND_TEX_HEIGHT: Int = 256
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
        val twilightHaze = RgbColor(0.56f, 0.72f, 0.90f)
        val deepSkyIndigo = RgbColor(0.26f, 0.36f, 0.62f)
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
        SkyTheme.NORDIC_EMERALD_AURORA -> RgbColor(0.32f, 0.42f, 0.46f)
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> RgbColor(0.46f, 0.36f, 0.40f)
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> RgbColor(0.30f, 0.34f, 0.46f)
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
