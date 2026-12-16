package com.merrychristmas.spatial.scene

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
import kotlin.math.sin
import kotlin.random.Random

/**
 * Generates crisp procedural [TextureResource]s for the winter night sky dome, aurora curtains,
 * volumetric starlight shafts, landing ripple ring, and glowing fairy sprites.
 *
 * Every generated [Bitmap] is recycled immediately after GPU upload; all returned [TextureResource]
 * handles are tracked and released via [closeAll].
 */
class SkyTextureGenerator {
    private val trackedTextures = mutableListOf<TextureResource>()
    private val skyDomeCache = HashMap<SkyTheme, TextureResource>()
    private val auroraCurtainCache = HashMap<SkyTheme, TextureResource>()

    fun getSkyDomeTexture(theme: SkyTheme): TextureResource {
        return skyDomeCache.getOrPut(theme) {
            createSkyDomeBitmap(theme).uploadAndRecycle()
        }
    }

    fun getAuroraCurtainTexture(theme: SkyTheme): TextureResource {
        return auroraCurtainCache.getOrPut(theme) {
            createAuroraCurtainBitmap(theme).uploadAndRecycle()
        }
    }

    fun createStarlightShaftTexture(): TextureResource {
        return createStarlightShaftBitmap().uploadAndRecycle()
    }

    fun createLandingRippleTexture(): TextureResource {
        return createLandingRippleBitmap().uploadAndRecycle()
    }

    fun createGlowOrbTexture(): TextureResource {
        return createGlowOrbBitmap().uploadAndRecycle()
    }

    fun closeAll() {
        trackedTextures.forEach { texture -> runCatching { texture.close() } }
        trackedTextures.clear()
        skyDomeCache.clear()
        auroraCurtainCache.clear()
    }

    private fun Bitmap.uploadAndRecycle(): TextureResource {
        val resource = TextureResource.create(this)
        recycle()
        trackedTextures.add(resource)
        return resource
    }

    private fun createSkyDomeBitmap(theme: SkyTheme): Bitmap {
        val width = 1024
        val height = 512
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)

        // 1. Deep panoramic twilight-to-zenith winter night sky gradient
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        bgPaint.shader = LinearGradient(
            0f, 0f, 0f, height.toFloat(),
            intArrayOf(
                theme.zenithColor.toAndroidColor(255),
                blendAndroidColor(theme.zenithColor, theme.horizonColor, 0.45f),
                theme.horizonColor.toAndroidColor(255),
                theme.zenithColor.toAndroidColor(255)
            ),
            floatArrayOf(0f, 0.36f, 0.62f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        // 2. Soft Milky Way & subtle upper-zenith aurora wash painted into the sky
        val nebulaPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        for (i in 0 until 14) {
            val cx = (i / 14f) * width
            val cy = height * (0.20f + 0.14f * sin(i * 0.65f))
            val radius = 110f + (i % 3) * 40f
            val baseColor = if (i % 2 == 0) theme.auroraPrimary else theme.auroraSecondary
            val alpha = (56 * theme.auroraVisibility + 20).toInt().coerceIn(18, 92)
            nebulaPaint.shader = RadialGradient(
                cx, cy, radius,
                intArrayOf(baseColor.toAndroidColor(alpha), Color.TRANSPARENT),
                floatArrayOf(0f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawCircle(cx, cy, radius, nebulaPaint)
        }

        // 3. Dense crisp winter starfield (deterministic seed per theme for visual stability)
        val rng = Random(20261224 + theme.ordinal * 31)
        val starPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val starCount = if (theme == SkyTheme.SILENT_MIDNIGHT_CLEAR) 620 else 460
        for (i in 0 until starCount) {
            val x = rng.nextFloat() * width
            val y = rng.nextFloat() * (height * 0.68f)
            val tier = rng.nextFloat()
            val radius = when {
                tier > 0.96f -> 2.8f + rng.nextFloat() * 1.6f
                tier > 0.80f -> 1.6f + rng.nextFloat() * 0.9f
                else -> 0.8f + rng.nextFloat() * 0.8f
            }
            val tint = when {
                tier > 0.94f && theme == SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> Color.rgb(255, 232, 175)
                tier > 0.90f -> Color.rgb(205, 235, 255)
                tier > 0.82f -> Color.rgb(255, 245, 224)
                else -> Color.WHITE
            }
            val alpha = (145 + rng.nextInt(110)).coerceAtMost(255)

            if (radius > 2.2f) {
                starPaint.shader = RadialGradient(
                    x, y, radius * 3.8f,
                    intArrayOf(Color.argb(alpha, Color.red(tint), Color.green(tint), Color.blue(tint)), Color.TRANSPARENT),
                    floatArrayOf(0f, 1f),
                    Shader.TileMode.CLAMP
                )
                canvas.drawCircle(x, y, radius * 3.8f, starPaint)
                starPaint.shader = null
            }

            starPaint.color = Color.argb(alpha, Color.red(tint), Color.green(tint), Color.blue(tint))
            canvas.drawCircle(x, y, radius, starPaint)
        }

        // 4. Luminous silver-gold crescent moon in upper sky quadrant
        val moonX = width * 0.28f
        val moonY = height * 0.22f
        val moonRadius = 22f
        val moonHalo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                moonX, moonY, moonRadius * 4.2f,
                intArrayOf(
                    Color.argb(120, 235, 244, 255),
                    Color.argb(42, 180, 215, 255),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.45f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(moonX, moonY, moonRadius * 4.2f, moonHalo)

        val moonDisk = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(248, 250, 255)
        }
        canvas.drawCircle(moonX, moonY, moonRadius, moonDisk)
        val moonShadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = theme.zenithColor.toAndroidColor(245)
        }
        canvas.drawCircle(moonX + moonRadius * 0.42f, moonY - moonRadius * 0.14f, moonRadius * 0.88f, moonShadow)

        return bmp
    }

    private fun createAuroraCurtainBitmap(theme: SkyTheme): Bitmap {
        val width = 512
        val height = 256
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)

        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val streakCount = 48
        for (i in 0 until streakCount) {
            val u = i.toFloat() / (streakCount - 1)
            val edgeFade = sin(u * PI.toFloat()).coerceIn(0f, 1f)
            val wave = 0.5f + 0.5f * sin(u * 5.5f * PI.toFloat() + theme.ordinal)
            val x = u * width
            val bandW = width / 26f * (0.7f + 0.8f * wave)
            val topY = height * (0.08f + 0.18f * cos(u * 4f * PI.toFloat()))
            val bottomY = height * 0.94f
            val peakAlpha = ((135f * edgeFade * (0.45f + 0.55f * wave)) * theme.auroraVisibility)
                .toInt()
                .coerceIn(14, 175)

            paint.shader = LinearGradient(
                x, topY, x, bottomY,
                intArrayOf(
                    Color.TRANSPARENT,
                    theme.auroraSecondary.toAndroidColor((peakAlpha * 0.72f).toInt()),
                    theme.auroraPrimary.toAndroidColor(peakAlpha),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.34f, 0.72f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawRect(x - bandW * 0.5f, topY, x + bandW * 0.5f, bottomY, paint)
        }

        return bmp
    }

    private fun createStarlightShaftBitmap(): Bitmap {
        val width = 256
        val height = 512
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // Soft volumetric beam: brightest near ceiling opening, feathered at edges and floor
        val center = width * 0.5f
        for (strip in 0 until 24) {
            val u = (strip + 0.5f) / 24f
            val distFromCenter = kotlin.math.abs(u - 0.5f) * 2f
            val radialFalloff = (1f - distFromCenter).coerceIn(0f, 1f)
            val smoothFalloff = radialFalloff * radialFalloff * (3f - 2f * radialFalloff)
            val rayVariation = 0.75f + 0.25f * sin(strip * 1.9f)
            val alpha = (115f * smoothFalloff * rayVariation).toInt().coerceIn(0, 140)
            val x = u * width
            val stripW = width / 20f

            paint.shader = LinearGradient(
                x, 0f, x, height.toFloat(),
                intArrayOf(
                    Color.argb(alpha, 255, 252, 236),
                    Color.argb((alpha * 0.65f).toInt(), 215, 245, 255),
                    Color.argb((alpha * 0.22f).toInt(), 255, 240, 200),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0f, 0.32f, 0.75f, 1f),
                Shader.TileMode.CLAMP
            )
            canvas.drawRect(x - stripW * 0.5f, 0f, x + stripW * 0.5f, height.toFloat(), paint)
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
}
