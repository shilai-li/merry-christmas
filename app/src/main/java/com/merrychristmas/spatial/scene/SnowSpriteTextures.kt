package com.merrychristmas.spatial.scene

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import com.pico.spatial.core.ecs.resource.TextureResource

/**
 * Procedural `ARGB_8888` [Bitmap] & [TextureResource] generator for the 3 depth-layered snowfall
 * billboard sprite tiers (matching [SkyTextureGenerator] upload-and-recycle conventions):
 *
 * - **Tier 0 (`NEAR_BOKEH`, `128x128`):** Soft radial optical bokeh disc with gentle frost-tinted
 *   rim dissolving cleanly to `alpha = 0` before the quad border.
 * - **Tier 1 (`MID_CRYSTAL`, `128x128`):** Crisp anti-aliased 6-point crystal snowflake with
 *   delicate twin side branches and a subtle cool slate-blue micro-shadow/halo under the bright
 *   snow-white core so flakes read cleanly against both bright warm passthrough walls and the
 *   dark winter night sky.
 * - **Tier 2 (`FAR_VEIL`, `64x64`):** Crisp soft-edged glowing dot with a faint slate-blue
 *   contrast halo for distant atmospheric depth.
 */
object SnowSpriteTextures {

    /**
     * Generates and uploads the [TextureResource] for [tier], immediately recycling the temporary
     * CPU [Bitmap] after GPU upload.
     */
    fun createTierTexture(tier: SnowTier): TextureResource {
        val bmp = createTierBitmap(tier)
        return try {
            TextureResource.create(bmp)
        } finally {
            if (!bmp.isRecycled) bmp.recycle()
        }
    }

    /**
     * Creates all 3 tier [TextureResource]s indexed by [SnowTier.index].
     * If any upload throws, already-created textures are closed before rethrowing.
     */
    fun createAllTierTextures(): Array<TextureResource> {
        val created = ArrayList<TextureResource>(SnowTier.ALL.size)
        try {
            for (tier in SnowTier.ALL) {
                created.add(createTierTexture(tier))
            }
            return created.toTypedArray()
        } catch (t: Throwable) {
            created.forEach { tex -> runCatching { tex.close() } }
            throw t
        }
    }

    fun createTierBitmap(tier: SnowTier): Bitmap = when (tier) {
        SnowTier.NEAR_BOKEH -> createNearBokehBitmap(tier.textureSizePx)
        SnowTier.MID_CRYSTAL -> createMidCrystalBitmap(tier.textureSizePx)
        SnowTier.FAR_VEIL -> createFarVeilBitmap(tier.textureSizePx)
    }

    /** Tier 0 (`128x128`): soft translucent radial bokeh disc with delicate optical frost rim. */
    internal fun createNearBokehBitmap(sizePx: Int = SnowTier.NEAR_BOKEH.textureSizePx): Bitmap {
        val bmp = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = sizePx * 0.5f
        val r = c * 0.94f

        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, r,
                intArrayOf(
                    Color.argb(232, 255, 255, 255),
                    Color.argb(196, 244, 250, 255),
                    Color.argb(128, 224, 240, 254),
                    Color.argb(72, 200, 224, 246),
                    Color.argb(26, 178, 208, 236),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.30f, 0.56f, 0.74f, 0.88f, 1.00f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, r, paint)
        return bmp
    }

    /**
     * Tier 1 (`128x128`): crisp anti-aliased 6-point snowflake with delicate double V-branches
     * and a subtle cool slate-blue micro-shadow/halo under the bright snow-white core for dual
     * contrast against bright warm passthrough walls and dark night skies.
     */
    internal fun createMidCrystalBitmap(sizePx: Int = SnowTier.MID_CRYSTAL.textureSizePx): Bitmap {
        val bmp = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = sizePx * 0.5f
        val scale = sizePx / 128f
        val armLen = c * 0.76f

        // 1. Subtle cool slate-blue contrast halo so the bright crystal reads on bright warm walls
        val haloRadius = c * 0.92f
        val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, haloRadius,
                intArrayOf(
                    Color.argb(104, 88, 120, 158),
                    Color.argb(66, 108, 140, 178),
                    Color.argb(24, 146, 178, 214),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.34f, 0.68f, 1.00f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, haloRadius, haloPaint)

        // 2. Under-stroke: cool slate-blue micro-shadow tracing the 6 arms & side branches
        val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = Color.argb(122, 74, 104, 142)
        }
        drawSixPointCrystalStrokes(
            canvas = canvas,
            center = c,
            armLen = armLen,
            mainWidth = 6.2f * scale,
            innerBranchWidth = 4.6f * scale,
            outerBranchWidth = 3.8f * scale,
            paint = shadowPaint
        )

        // 3. Soft icy-white inner glow behind the crisp core (luminous against the dark night sky)
        val coreGlowRadius = c * 0.42f
        val coreGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, coreGlowRadius,
                intArrayOf(
                    Color.argb(215, 255, 255, 255),
                    Color.argb(115, 224, 242, 255),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.48f, 1.00f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, coreGlowRadius, coreGlowPaint)

        // 4. Crisp snow-white 6-point crystal arms & twin V-branches
        val crystalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = Color.argb(250, 251, 254, 255)
        }
        drawSixPointCrystalStrokes(
            canvas = canvas,
            center = c,
            armLen = armLen,
            mainWidth = 3.3f * scale,
            innerBranchWidth = 2.3f * scale,
            outerBranchWidth = 1.8f * scale,
            paint = crystalPaint
        )

        // 5. Crisp sparkling crystalline center hub (slate-blue rim -> ice-white -> pure white)
        val hubShadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(132, 78, 110, 148)
        }
        canvas.drawCircle(c, c, 7.0f * scale, hubShadow)

        val hubRim = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(252, 228, 243, 255)
        }
        canvas.drawCircle(c, c, 5.4f * scale, hubRim)

        val hubCore = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.argb(255, 255, 255, 255)
        }
        canvas.drawCircle(c, c, 3.6f * scale, hubCore)

        return bmp
    }

    /** Tier 2 (`64x64`): crisp soft-edged glowing dot with a faint cool slate-blue contrast halo. */
    internal fun createFarVeilBitmap(sizePx: Int = SnowTier.FAR_VEIL.textureSizePx): Bitmap {
        val bmp = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val c = sizePx * 0.5f

        val haloRadius = c * 0.90f
        val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, haloRadius,
                intArrayOf(
                    Color.argb(92, 90, 122, 160),
                    Color.argb(56, 112, 144, 182),
                    Color.argb(18, 152, 184, 218),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.36f, 0.68f, 1.00f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, haloRadius, haloPaint)

        val dotRadius = c * 0.54f
        val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                c, c, dotRadius,
                intArrayOf(
                    Color.argb(255, 255, 255, 255),
                    Color.argb(244, 244, 250, 255),
                    Color.argb(128, 218, 236, 254),
                    Color.TRANSPARENT
                ),
                floatArrayOf(0.00f, 0.42f, 0.74f, 1.00f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(c, c, dotRadius, dotPaint)
        return bmp
    }

    private fun drawSixPointCrystalStrokes(
        canvas: Canvas,
        center: Float,
        armLen: Float,
        mainWidth: Float,
        innerBranchWidth: Float,
        outerBranchWidth: Float,
        paint: Paint
    ) {
        canvas.save()
        canvas.translate(center, center)
        for (k in 0 until 6) {
            canvas.save()
            canvas.rotate(k * 60f)

            // Main radial arm
            paint.strokeWidth = mainWidth
            canvas.drawLine(0f, 0f, 0f, -armLen, paint)

            // Inner V-branch pair
            paint.strokeWidth = innerBranchWidth
            val innerY = -armLen * 0.44f
            val innerTipX = armLen * 0.24f
            val innerTipY = -armLen * 0.66f
            canvas.drawLine(0f, innerY, -innerTipX, innerTipY, paint)
            canvas.drawLine(0f, innerY, innerTipX, innerTipY, paint)

            // Outer delicate V-branch pair
            paint.strokeWidth = outerBranchWidth
            val outerY = -armLen * 0.70f
            val outerTipX = armLen * 0.16f
            val outerTipY = -armLen * 0.86f
            canvas.drawLine(0f, outerY, -outerTipX, outerTipY, paint)
            canvas.drawLine(0f, outerY, outerTipX, outerTipY, paint)

            canvas.restore()
        }
        canvas.restore()
    }
}
