package com.merrychristmas.spatial.scene

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Three depth-layered sprite tiers for the 180-flake billboard snowfall pool.
 *
 * Each tier shares a single `UnlitMaterial(BlendingMode.TRANSPARENT)` and procedural bitmap
 * texture (zero per-flake `setBaseColor` calls at runtime) plus one shared 2-triangle plane mesh
 * (`180 x 2 = 360` triangles total vs `36 x 372 = 13,392` for cloned GLB crystals).
 */
enum class SnowTier(
    val index: Int,
    val minDiameterMeters: Float,
    val maxDiameterMeters: Float,
    val minFallSpeedMps: Float,
    val maxFallSpeedMps: Float,
    val minSpinSpeedDegPerSec: Float,
    val maxSpinSpeedDegPerSec: Float,
    val shimmerAmplitude: Float,
    val materialAlpha: Float,
    val textureSizePx: Int
) {
    /** Tier 0 (15% = 27/180): soft translucent radial bokeh disc for subtle near-field depth. */
    NEAR_BOKEH(
        index = 0,
        minDiameterMeters = 0.026f,
        maxDiameterMeters = 0.042f,
        minFallSpeedMps = 0.14f,
        maxFallSpeedMps = 0.20f,
        minSpinSpeedDegPerSec = 4f,
        maxSpinSpeedDegPerSec = 10f,
        shimmerAmplitude = 0.06f,
        materialAlpha = 0.60f,
        textureSizePx = 128
    ),

    /** Tier 1 (45% = 81/180): crisp 6-point crystal with subtle slate-blue micro-contrast halo. */
    MID_CRYSTAL(
        index = 1,
        minDiameterMeters = 0.018f,
        maxDiameterMeters = 0.032f,
        minFallSpeedMps = 0.12f,
        maxFallSpeedMps = 0.17f,
        minSpinSpeedDegPerSec = 12f,
        maxSpinSpeedDegPerSec = 32f,
        shimmerAmplitude = 0.14f,
        materialAlpha = 0.96f,
        textureSizePx = 128
    ),

    /** Tier 2 (40% = 72/180): delicate soft-edged distant atmospheric dot with faint halo. */
    FAR_VEIL(
        index = 2,
        minDiameterMeters = 0.010f,
        maxDiameterMeters = 0.018f,
        minFallSpeedMps = 0.10f,
        maxFallSpeedMps = 0.14f,
        minSpinSpeedDegPerSec = 6f,
        maxSpinSpeedDegPerSec = 14f,
        shimmerAmplitude = 0.09f,
        materialAlpha = 0.84f,
        textureSizePx = 64
    );

    companion object {
        val ALL: Array<SnowTier> = entries.toTypedArray()

        /**
         * Exact interleaved 15% near bokeh / 45% mid crystal / 40% far veil assignment (period 20).
         * At [SnowfallField.DEFAULT_FLAKE_COUNT] (180), this yields 27 / 81 / 72 flakes and keeps
         * all three tiers balanced even while `snowSwell` is partially ramped in.
         */
        fun forIndex(index: Int): SnowTier {
            val m = ((index % 20) + 20) % 20
            return when (m) {
                2, 9, 16 -> NEAR_BOKEH
                0, 3, 4, 6, 8, 10, 12, 14, 18 -> MID_CRYSTAL
                else -> FAR_VEIL
            }
        }
    }
}

/**
 * Pure-Kotlin, Android-free, zero-allocation simulation for the 3-tier layered slow snowfall.
 *
 * All horizontal positions (`posX`, `posZ`) live in ceiling-local meters centered on the room
 * ceiling footprint (`[-fullWidth/2, +fullWidth/2] x [-fullDepth/2, +fullDepth/2]`); vertical
 * `posY` lives in Stage meters between `floorY + 0.04` and `ceilingY - 0.04`.
 *
 * State is stored in flat primitive arrays (structure-of-arrays) so the 60/90 Hz [step] loop
 * performs zero heap allocations and skips disabled tails cleanly.
 */
class SnowfallField(
    val flakeCount: Int = DEFAULT_FLAKE_COUNT,
    seed: Int = DEFAULT_SEED
) {
    init {
        require(flakeCount >= 0) { "flakeCount must be non-negative (was $flakeCount)" }
    }

    val tierIndices: IntArray = IntArray(flakeCount)
    val baseNormX: FloatArray = FloatArray(flakeCount)
    val baseNormZ: FloatArray = FloatArray(flakeCount)
    val baseDiameterMeters: FloatArray = FloatArray(flakeCount)
    val fallSpeedMps: FloatArray = FloatArray(flakeCount)
    val spinSpeedDegPerSec: FloatArray = FloatArray(flakeCount)

    private val ampX1: FloatArray = FloatArray(flakeCount)
    private val freqX1: FloatArray = FloatArray(flakeCount)
    private val ampX2: FloatArray = FloatArray(flakeCount)
    private val freqX2: FloatArray = FloatArray(flakeCount)
    private val ampZ1: FloatArray = FloatArray(flakeCount)
    private val freqZ1: FloatArray = FloatArray(flakeCount)
    private val ampZ2: FloatArray = FloatArray(flakeCount)
    private val freqZ2: FloatArray = FloatArray(flakeCount)
    private val phase1: FloatArray = FloatArray(flakeCount)
    private val phase2: FloatArray = FloatArray(flakeCount)
    private val twinkleFreqRadPerSec: FloatArray = FloatArray(flakeCount)
    private val shimmerAmplitude: FloatArray = FloatArray(flakeCount)

    val yNormalized: FloatArray = FloatArray(flakeCount)
    val rollDegrees: FloatArray = FloatArray(flakeCount)
    val posX: FloatArray = FloatArray(flakeCount)
    val posY: FloatArray = FloatArray(flakeCount)
    val posZ: FloatArray = FloatArray(flakeCount)
    val scaleMeters: FloatArray = FloatArray(flakeCount)
    val visible: BooleanArray = BooleanArray(flakeCount)

    var activeVisibleCount: Int = 0
        private set

    var smoothedFlurry: Float = 0f
        private set

    private var hasAnyVisible: Boolean = false

    init {
        val rng = Random(seed)
        val twoPi = (2.0 * PI).toFloat()
        for (i in 0 until flakeCount) {
            val tier = SnowTier.forIndex(i)
            tierIndices[i] = tier.index

            // Low-discrepancy R2-inspired horizontal stratification with gentle jitter so snow
            // spreads evenly left-to-right and front-to-back without grid artifacts or clumping.
            val uFrac = ((i * GOLDEN_X + 0.17f) % 1f + (rng.nextFloat() - 0.5f) * 0.09f).coerceIn(0f, 1f)
            val wFrac = ((i * GOLDEN_Z + 0.43f) % 1f + (rng.nextFloat() - 0.5f) * 0.09f).coerceIn(0f, 1f)
            val depthSpread = if (tier == SnowTier.NEAR_BOKEH) 0.84f else 1.0f
            baseNormX[i] = (uFrac * 2f - 1f)
            baseNormZ[i] = (wFrac * 2f - 1f) * depthSpread

            yNormalized[i] = (((i * GOLDEN_Y) % 1f) * 0.90f + rng.nextFloat() * 0.10f).coerceIn(0f, 0.9999f)
            baseDiameterMeters[i] = lerp(tier.minDiameterMeters, tier.maxDiameterMeters, rng.nextFloat())
            fallSpeedMps[i] = lerp(tier.minFallSpeedMps, tier.maxFallSpeedMps, rng.nextFloat())

            val spinSign = if (rng.nextBoolean()) 1f else -1f
            spinSpeedDegPerSec[i] = spinSign * lerp(tier.minSpinSpeedDegPerSec, tier.maxSpinSpeedDegPerSec, rng.nextFloat())
            rollDegrees[i] = rng.nextFloat() * 360f

            // Dual-harmonic breeze curl parameters (gentle ~0.04..0.09 m/s peak drift)
            ampX1[i] = lerp(0.085f, 0.135f, rng.nextFloat())
            freqX1[i] = lerp(0.36f, 0.52f, rng.nextFloat())
            ampX2[i] = lerp(0.024f, 0.048f, rng.nextFloat())
            freqX2[i] = lerp(0.84f, 1.18f, rng.nextFloat())

            ampZ1[i] = lerp(0.075f, 0.125f, rng.nextFloat())
            freqZ1[i] = lerp(0.32f, 0.48f, rng.nextFloat())
            ampZ2[i] = lerp(0.022f, 0.044f, rng.nextFloat())
            freqZ2[i] = lerp(0.78f, 1.08f, rng.nextFloat())

            phase1[i] = rng.nextFloat() * twoPi
            phase2[i] = rng.nextFloat() * twoPi
            twinkleFreqRadPerSec[i] = lerp(1.4f, 3.6f, rng.nextFloat())
            shimmerAmplitude[i] = tier.shimmerAmplitude
        }
    }

    fun tierOf(index: Int): SnowTier = SnowTier.ALL[tierIndices[index]]

    /**
     * Advances all flakes by [dt] seconds and updates [posX], [posY], [posZ], [rollDegrees],
     * [scaleMeters], and [visible] in place.
     *
     * Returns the count of visible flakes (0 when disabled or `snowSwell <= MIN_ACTIVE_SWELL`).
     */
    fun step(
        ceilingY: Float,
        floorY: Float,
        fullWidthMeters: Float,
        fullDepthMeters: Float,
        openRightLocalX: Float,
        snowEnabled: Boolean,
        snowSwell: Float,
        flurryIntensity: Float,
        dt: Float,
        timeSeconds: Float,
        minVisibleY: Float = Float.NEGATIVE_INFINITY
    ): Int {
        val safeSwell = if (snowEnabled && snowSwell.isFinite()) snowSwell.coerceIn(0f, 1f) else 0f
        if (safeSwell <= MIN_ACTIVE_SWELL || flakeCount == 0) {
            smoothedFlurry = 0f
            activeVisibleCount = 0
            if (hasAnyVisible) {
                for (i in 0 until flakeCount) {
                    visible[i] = false
                    scaleMeters[i] = 0f
                }
                hasAnyVisible = false
            }
            return 0
        }

        val safeDt = if (dt.isFinite() && dt > 0f) dt else 0f
        val safeTime = if (timeSeconds.isFinite()) timeSeconds else 0f
        val safeFloorY = if (floorY.isFinite()) floorY else 0f
        val safeCeilingY = if (ceilingY.isFinite()) ceilingY else safeFloorY + 2.4f
        val topY = safeCeilingY - CEILING_CLEARANCE_METERS
        val bottomY = safeFloorY + FLOOR_CLEARANCE_METERS
        val spanY = (topY - bottomY).coerceAtLeast(MIN_VERTICAL_SPAN_METERS)
        val effectiveTopY = bottomY + spanY

        val safeWidth = if (fullWidthMeters.isFinite()) fullWidthMeters.coerceAtLeast(MIN_HORIZONTAL_SPAN_METERS) else 4.0f
        val safeDepth = if (fullDepthMeters.isFinite()) fullDepthMeters.coerceAtLeast(MIN_HORIZONTAL_SPAN_METERS) else 4.0f
        val safeOpenRightX = if (openRightLocalX.isFinite()) openRightLocalX else safeWidth * 0.5f

        val halfSpanX = (safeWidth * 0.5f * HORIZONTAL_MARGIN_RATIO).coerceAtLeast(0.25f)
        val halfSpanZ = (safeDepth * 0.5f * HORIZONTAL_MARGIN_RATIO).coerceAtLeast(0.25f)

        // Smoothly damp flurry bursts (e.g. instant 0 -> 0.85 jump on tree tap) so flakes never pop laterally.
        val targetFlurry = if (flurryIntensity.isFinite()) flurryIntensity.coerceIn(0f, 1f) else 0f
        if (safeDt > 0f) {
            val blend = (1f - exp(-safeDt * FLURRY_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedFlurry += (targetFlurry - smoothedFlurry) * blend
            if (abs(targetFlurry - smoothedFlurry) < 0.001f) {
                smoothedFlurry = targetFlurry
            }
        } else if (targetFlurry == 0f) {
            smoothedFlurry = 0f
        }

        val speedBoost = 1f + smoothedFlurry * FLURRY_SPEED_BOOST_FACTOR
        val swirlBoost = 1f + smoothedFlurry * FLURRY_SWIRL_BOOST_FACTOR
        val scaleBoost = 1f + smoothedFlurry * FLURRY_SCALE_BOOST_FACTOR
        val shimmerBoost = 1f + smoothedFlurry * FLURRY_SHIMMER_BOOST_FACTOR

        val dtOverSpanY = (safeDt * speedBoost) / spanY
        val swellCursor = safeSwell * (flakeCount + SWELL_RAMP_FLAKES)
        val invSwellRamp = 1f / SWELL_RAMP_FLAKES
        val swellSizeFactor = 0.45f + 0.55f * safeSwell

        var visibleCount = 0
        for (i in 0 until flakeCount) {
            val swellGate = smoothstep01((swellCursor - i) * invSwellRamp)
            if (swellGate <= 0.001f) {
                visible[i] = false
                scaleMeters[i] = 0f
                continue
            }

            // Integrate vertical descent with clean modular wrap inside [0, 1) (where both fades are 0)
            var yn = yNormalized[i] - fallSpeedMps[i] * dtOverSpanY
            if (yn < 0f || yn >= 1f) {
                yn -= floor(yn)
                if (yn >= 1f || !yn.isFinite()) yn = 0f
            }
            yNormalized[i] = yn
            val y = bottomY + yn * spanY

            val baseX = baseNormX[i] * halfSpanX
            val baseZ = baseNormZ[i] * halfSpanZ
            val p1 = phase1[i]
            val p2 = phase2[i]

            // Dual-harmonic horizontal breeze curl
            val curlX = (sin(safeTime * freqX1[i] + p1 + y * 0.85f) * ampX1[i] +
                cos(safeTime * freqX2[i] + p2 - baseZ * 0.65f) * ampX2[i]) * swirlBoost
            val curlZ = (cos(safeTime * freqZ1[i] + p2 + y * 0.72f) * ampZ1[i] +
                sin(safeTime * freqZ2[i] + p1 + baseX * 0.58f) * ampZ2[i]) * swirlBoost

            val x = baseX + curlX
            val z = baseZ + curlZ

            posX[i] = x
            posY[i] = y
            posZ[i] = z

            // Advance subtle per-flake in-plane roll spin
            var roll = (rollDegrees[i] + spinSpeedDegPerSec[i] * safeDt) % 360f
            if (roll < 0f) roll += 360f
            rollDegrees[i] = roll

            val ceilFade = computeCeilingFade(y = y, topY = effectiveTopY, spanY = spanY)
            val floorFade = computeFloorFade(y = y, bottomY = bottomY, spanY = spanY)
            val frontFade = computeArrivalFrontFade(y = y, minVisibleY = minVisibleY)
            val edgeFade = computeEdgeReveal(localX = x, openRightX = safeOpenRightX, fullWidth = safeWidth)
            val twinkle = 1f + sin(safeTime * twinkleFreqRadPerSec[i] + p1) * (shimmerAmplitude[i] * shimmerBoost)

            val finalScale = baseDiameterMeters[i] * swellGate * swellSizeFactor *
                ceilFade * floorFade * frontFade * edgeFade * twinkle * scaleBoost
            if (finalScale.isFinite() && finalScale >= MIN_VISIBLE_SCALE_METERS) {
                scaleMeters[i] = finalScale
                visible[i] = true
                visibleCount++
            } else {
                scaleMeters[i] = 0f
                visible[i] = false
            }
        }

        activeVisibleCount = visibleCount
        hasAnyVisible = visibleCount > 0
        return visibleCount
    }

    companion object {
        const val DEFAULT_FLAKE_COUNT: Int = 180
        const val DEFAULT_SEED: Int = 20261225
        const val MIN_ACTIVE_SWELL: Float = 0.002f
        const val FALL_SPEED_MIN_MPS: Float = 0.10f
        const val FALL_SPEED_MAX_MPS: Float = 0.20f
        const val FLURRY_SPEED_BOOST_FACTOR: Float = 0.25f
        const val FLURRY_SCALE_BOOST_FACTOR: Float = 0.16f
        const val FLURRY_SWIRL_BOOST_FACTOR: Float = 0.42f
        const val FLURRY_SHIMMER_BOOST_FACTOR: Float = 0.45f
        const val FLURRY_SMOOTH_RATE: Float = 8.0f

        const val CEILING_CLEARANCE_METERS: Float = 0.04f
        const val FLOOR_CLEARANCE_METERS: Float = 0.04f
        const val CEILING_FADE_BAND_METERS: Float = 0.14f
        const val FLOOR_FADE_BAND_METERS: Float = 0.42f
        const val ARRIVAL_FRONT_FADE_BAND_METERS: Float = 0.45f
        const val EDGE_REVEAL_FEATHER_METERS: Float = 0.36f
        const val MIN_VISIBLE_SCALE_METERS: Float = 0.0008f
        const val NEAR_EYE_FADE_MIN_METERS: Float = 0.20f
        const val NEAR_EYE_FADE_MAX_METERS: Float = 0.40f

        private const val MIN_VERTICAL_SPAN_METERS: Float = 0.80f
        private const val MIN_HORIZONTAL_SPAN_METERS: Float = 0.60f
        private const val HORIZONTAL_MARGIN_RATIO: Float = 0.92f
        private const val SWELL_RAMP_FLAKES: Float = 18f
        private const val MAX_BILLBOARD_PITCH_RAD: Float = (88.5 * PI / 180.0).toFloat()
        private const val DEG_TO_RAD: Float = (PI / 180.0).toFloat()

        // Quasirandom low-discrepancy constants (R2 sequence for XZ, golden ratio for Y)
        private const val GOLDEN_X: Float = 0.75487766f
        private const val GOLDEN_Z: Float = 0.56984030f
        private const val GOLDEN_Y: Float = 0.61803400f

        /** Soft fade-in from the ceiling (`0f` at [topY], `1f` once `CEILING_FADE_BAND_METERS` below). */
        fun computeCeilingFade(y: Float, topY: Float, spanY: Float): Float {
            if (!y.isFinite() || !topY.isFinite() || !spanY.isFinite()) return 0f
            val band = minOf(CEILING_FADE_BAND_METERS, spanY.coerceAtLeast(0.4f) * 0.25f)
            return smoothstep01((topY - y) / band)
        }

        /** Soft melt-fade near the floor (`0f` at [bottomY], `1f` once `FLOOR_FADE_BAND_METERS` above). */
        fun computeFloorFade(y: Float, bottomY: Float, spanY: Float): Float {
            if (!y.isFinite() || !bottomY.isFinite() || !spanY.isFinite()) return 0f
            val band = minOf(FLOOR_FADE_BAND_METERS, spanY.coerceAtLeast(0.4f) * 0.25f)
            return smoothstep01((y - bottomY) / band)
        }

        /**
         * Descending snow arrival front mask so room snowflakes cascade progressively down from
         * the open sky rather than popping in simultaneously at floor level.
         */
        fun computeArrivalFrontFade(y: Float, minVisibleY: Float): Float {
            if (!y.isFinite()) return 0f
            if (minVisibleY == Float.NEGATIVE_INFINITY || !minVisibleY.isFinite()) return 1f
            return smoothstep01((y - minVisibleY) / ARRIVAL_FRONT_FADE_BAND_METERS)
        }

        /**
         * Progressive left-to-right sliding-edge reveal in ceiling-local X:
         * - `0f` everywhere under the closed right ceiling (`localX >= openRightX`)
         * - Smooth C1 transition across `[openRightX - feather, openRightX]`
         * - `1f` everywhere under the open left sky (`localX <= openRightX - feather`)
         */
        fun computeEdgeReveal(localX: Float, openRightX: Float, fullWidth: Float): Float {
            if (!localX.isFinite() || !openRightX.isFinite() || !fullWidth.isFinite()) return 0f
            val feather = minOf(EDGE_REVEAL_FEATHER_METERS, fullWidth.coerceAtLeast(0.5f) * 0.22f)
            return smoothstep01((openRightX - localX) / feather)
        }

        /** Soft comfort shrink when a snowflake drifts very close to the user's eyes (`0.20..0.40 m`). */
        fun computeNearEyeFade(dx: Float, dy: Float, dz: Float): Float {
            val distSq = dx * dx + dy * dy + dz * dz
            if (!distSq.isFinite() || distSq >= NEAR_EYE_FADE_MAX_METERS * NEAR_EYE_FADE_MAX_METERS) {
                return 1f
            }
            if (distSq <= NEAR_EYE_FADE_MIN_METERS * NEAR_EYE_FADE_MIN_METERS) {
                return 0f
            }
            val dist = sqrt(distSq)
            return smoothstep01((dist - NEAR_EYE_FADE_MIN_METERS) / (NEAR_EYE_FADE_MAX_METERS - NEAR_EYE_FADE_MIN_METERS))
        }

        /**
         * Transforms a Stage-world head position into ceiling-local XZ/Y coordinates matching
         * `snowfallRoot` positioned at `(ceilingCenterX, 0, ceilingCenterZ)` with yaw `ceilingYawDeg`.
         */
        fun worldToCeilingLocalInto(
            worldX: Float,
            worldY: Float,
            worldZ: Float,
            ceilingCenterX: Float,
            ceilingCenterZ: Float,
            ceilingYawDeg: Float,
            outXyz: FloatArray
        ) {
            if (!worldX.isFinite() || !worldY.isFinite() || !worldZ.isFinite() ||
                !ceilingCenterX.isFinite() || !ceilingCenterZ.isFinite() || !ceilingYawDeg.isFinite()
            ) {
                outXyz[0] = 0f
                outXyz[1] = 1.55f
                outXyz[2] = 0f
                return
            }
            val dx = worldX - ceilingCenterX
            val dz = worldZ - ceilingCenterZ
            val rad = ceilingYawDeg * DEG_TO_RAD
            val c = cos(rad)
            val s = sin(rad)
            // Inverse of R_y(yaw) where local +X = (c, 0, -s) and local +Z = (s, 0, c)
            outXyz[0] = dx * c - dz * s
            outXyz[1] = worldY
            outXyz[2] = dx * s + dz * c
        }

        /**
         * Zero-allocation quaternion `qYaw * qPitch * qRoll` orienting a unit XY plane's `+Z`
         * normal toward `(targetX, targetY, targetZ)` from `(fromX, fromY, fromZ)` with in-plane
         * roll [rollDegrees] around local `+Z`. Matches `computeBillboardFacingUser` sign conventions
         * while allowing full pitch (up to `maxPitchRad`) for overhead snowflakes.
         */
        fun computeBillboardWithRollInto(
            fromX: Float,
            fromY: Float,
            fromZ: Float,
            targetX: Float,
            targetY: Float,
            targetZ: Float,
            rollDegrees: Float,
            outXyzw: FloatArray,
            maxPitchRad: Float = MAX_BILLBOARD_PITCH_RAD
        ) {
            val dx = targetX - fromX
            val dy = targetY - fromY
            val dz = targetZ - fromZ
            if (!dx.isFinite() || !dy.isFinite() || !dz.isFinite() || !rollDegrees.isFinite()) {
                outXyzw[0] = 0f
                outXyzw[1] = 0f
                outXyzw[2] = 0f
                outXyzw[3] = 1f
                return
            }
            val horiz = hypot(dx, dz)
            val yawRad = if (horiz > 1e-4f) atan2(dx, dz) else 0f
            val pitchRad = if (horiz > 1e-4f || abs(dy) > 1e-4f) {
                (-atan2(dy, horiz)).coerceIn(-maxPitchRad, maxPitchRad)
            } else {
                0f
            }
            val rollRad = rollDegrees * DEG_TO_RAD

            val hy = yawRad * 0.5f
            val hp = pitchRad * 0.5f
            val hr = rollRad * 0.5f
            val sy = sin(hy)
            val cy = cos(hy)
            val sp = sin(hp)
            val cp = cos(hp)
            val sr = sin(hr)
            val cr = cos(hr)

            // qYP = qYaw(0, sy, 0, cy) * qPitch(sp, 0, 0, cp)
            val ypx = cy * sp
            val ypy = sy * cp
            val ypz = -sy * sp
            val ypw = cy * cp

            // q = qYP * qRoll(0, 0, sr, cr)
            outXyzw[0] = ypx * cr + ypy * sr
            outXyzw[1] = ypy * cr - ypx * sr
            outXyzw[2] = ypw * sr + ypz * cr
            outXyzw[3] = ypw * cr - ypz * sr
        }

        private fun smoothstep01(x: Float): Float {
            if (!x.isFinite() || x <= 0f) return 0f
            if (x >= 1f) return 1f
            return x * x * (3f - 2f * x)
        }

        private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t
    }
}

/**
 * Pure-Kotlin, zero-allocation simulation for the sky-origin snowfall column rendered INSIDE
 * `skyWorldEntity` (`PortalWorldComponent`) above the ceiling plane (`y in [0, SKY_TOP_HEIGHT_METERS]`).
 *
 * Because this column lives in the portal world, PICO's portal stencil automatically clips it to
 * the open ceiling aperture while snowflakes visibly emerge high up in the starry night sky
 * (`+16 m` above the roof), drift through a widening conical frustum, and pour straight down
 * through the ceiling opening into the room.
 */
class SkySnowfallField(
    val flakeCount: Int = DEFAULT_SKY_FLAKE_COUNT,
    seed: Int = DEFAULT_SKY_SEED
) {
    init {
        require(flakeCount >= 0) { "flakeCount must be non-negative (was $flakeCount)" }
    }

    val tierIndices: IntArray = IntArray(flakeCount)
    val baseNormX: FloatArray = FloatArray(flakeCount)
    val baseNormZ: FloatArray = FloatArray(flakeCount)
    val baseDiameterMeters: FloatArray = FloatArray(flakeCount)
    val fallSpeedMps: FloatArray = FloatArray(flakeCount)
    val spinSpeedDegPerSec: FloatArray = FloatArray(flakeCount)

    private val ampX: FloatArray = FloatArray(flakeCount)
    private val freqX: FloatArray = FloatArray(flakeCount)
    private val ampZ: FloatArray = FloatArray(flakeCount)
    private val freqZ: FloatArray = FloatArray(flakeCount)
    private val phase1: FloatArray = FloatArray(flakeCount)
    private val phase2: FloatArray = FloatArray(flakeCount)
    private val twinkleFreqRadPerSec: FloatArray = FloatArray(flakeCount)
    private val shimmerAmplitude: FloatArray = FloatArray(flakeCount)

    val uNormalized: FloatArray = FloatArray(flakeCount)
    val rollDegrees: FloatArray = FloatArray(flakeCount)
    val posX: FloatArray = FloatArray(flakeCount)
    val posY: FloatArray = FloatArray(flakeCount)
    val posZ: FloatArray = FloatArray(flakeCount)
    val scaleMeters: FloatArray = FloatArray(flakeCount)
    val visible: BooleanArray = BooleanArray(flakeCount)

    var activeVisibleCount: Int = 0
        private set

    var smoothedFlurry: Float = 0f
        private set

    private var hasAnyVisible: Boolean = false

    init {
        val rng = Random(seed)
        val twoPi = (2.0 * PI).toFloat()
        for (i in 0 until flakeCount) {
            val tier = SnowTier.forIndex(i)
            tierIndices[i] = tier.index

            val uFrac = ((i * GOLDEN_X + 0.31f) % 1f + (rng.nextFloat() - 0.5f) * 0.08f).coerceIn(0f, 1f)
            val wFrac = ((i * GOLDEN_Z + 0.67f) % 1f + (rng.nextFloat() - 0.5f) * 0.08f).coerceIn(0f, 1f)
            baseNormX[i] = uFrac * 2f - 1f
            baseNormZ[i] = wFrac * 2f - 1f

            uNormalized[i] = (((i * GOLDEN_Y) % 1f) * 0.92f + rng.nextFloat() * 0.08f).coerceIn(0f, 0.9999f)
            baseDiameterMeters[i] = lerp(tier.minDiameterMeters, tier.maxDiameterMeters, rng.nextFloat())
            fallSpeedMps[i] = lerp(tier.minFallSpeedMps, tier.maxFallSpeedMps, rng.nextFloat())

            val spinSign = if (rng.nextBoolean()) 1f else -1f
            spinSpeedDegPerSec[i] = spinSign * lerp(tier.minSpinSpeedDegPerSec, tier.maxSpinSpeedDegPerSec, rng.nextFloat())
            rollDegrees[i] = rng.nextFloat() * 360f

            ampX[i] = lerp(0.10f, 0.18f, rng.nextFloat())
            freqX[i] = lerp(0.32f, 0.54f, rng.nextFloat())
            ampZ[i] = lerp(0.10f, 0.17f, rng.nextFloat())
            freqZ[i] = lerp(0.30f, 0.50f, rng.nextFloat())
            phase1[i] = rng.nextFloat() * twoPi
            phase2[i] = rng.nextFloat() * twoPi
            twinkleFreqRadPerSec[i] = lerp(1.2f, 3.2f, rng.nextFloat())
            shimmerAmplitude[i] = tier.shimmerAmplitude
        }
    }

    /**
     * Advances sky-origin snowflakes in portal-local coordinates (`y = 0` at the ceiling opening,
     * `y = SKY_TOP_HEIGHT_METERS` high in the open winter sky).
     */
    fun step(
        fullWidthMeters: Float,
        fullDepthMeters: Float,
        snowEnabled: Boolean,
        skySnowVisibility: Float,
        flurryIntensity: Float,
        dt: Float,
        timeSeconds: Float
    ): Int {
        val safeVis = if (snowEnabled && skySnowVisibility.isFinite()) skySnowVisibility.coerceIn(0f, 1f) else 0f
        if (safeVis <= SnowfallField.MIN_ACTIVE_SWELL || flakeCount == 0) {
            smoothedFlurry = 0f
            activeVisibleCount = 0
            if (hasAnyVisible) {
                for (i in 0 until flakeCount) {
                    visible[i] = false
                    scaleMeters[i] = 0f
                }
                hasAnyVisible = false
            }
            return 0
        }

        val safeDt = if (dt.isFinite() && dt > 0f) dt else 0f
        val safeTime = if (timeSeconds.isFinite()) timeSeconds else 0f
        val safeWidth = if (fullWidthMeters.isFinite()) fullWidthMeters.coerceAtLeast(1.0f) else 4.6f
        val safeDepth = if (fullDepthMeters.isFinite()) fullDepthMeters.coerceAtLeast(1.0f) else 4.6f
        val baseHalfX = safeWidth * 0.52f
        val baseHalfZ = safeDepth * 0.52f

        val targetFlurry = if (flurryIntensity.isFinite()) flurryIntensity.coerceIn(0f, 1f) else 0f
        if (safeDt > 0f) {
            val blend = (1f - exp(-safeDt * SnowfallField.FLURRY_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedFlurry += (targetFlurry - smoothedFlurry) * blend
        } else if (targetFlurry == 0f) {
            smoothedFlurry = 0f
        }

        val speedBoost = 1f + smoothedFlurry * SnowfallField.FLURRY_SPEED_BOOST_FACTOR
        val swirlBoost = 1f + smoothedFlurry * SnowfallField.FLURRY_SWIRL_BOOST_FACTOR
        val scaleBoost = 1f + smoothedFlurry * SnowfallField.FLURRY_SCALE_BOOST_FACTOR
        val invTravelScale = (safeDt * speedBoost) / SKY_EFFECTIVE_SPAN_METERS

        var visibleCount = 0
        for (i in 0 until flakeCount) {
            var u = uNormalized[i] - fallSpeedMps[i] * invTravelScale
            if (u < 0f || u >= 1f) {
                u -= floor(u)
                if (u >= 1f || !u.isFinite()) u = 0f
            }
            uNormalized[i] = u

            // Non-linear height curve concentrates flakes gently near the lower sky while matching
            // room-side entry speed at y -> 0 and giving deep parallax drift up to +16 m.
            val y = SKY_TOP_HEIGHT_METERS * u.toDouble().pow(SKY_HEIGHT_EXPONENT).toFloat()

            // Conical spread keeps the entire upward view frustum filled through the ceiling portal
            val frustumSpread = 1f + y * SKY_FRUSTUM_SPREAD_PER_METER
            val p1 = phase1[i]
            val p2 = phase2[i]
            val driftScale = (1f + y * 0.14f) * swirlBoost
            val curlX = sin(safeTime * freqX[i] + p1 + y * 0.35f) * ampX[i] * driftScale
            val curlZ = cos(safeTime * freqZ[i] + p2 + y * 0.31f) * ampZ[i] * driftScale

            posX[i] = baseNormX[i] * baseHalfX * frustumSpread + curlX
            posY[i] = y
            posZ[i] = baseNormZ[i] * baseHalfZ * frustumSpread + curlZ

            var roll = (rollDegrees[i] + spinSpeedDegPerSec[i] * safeDt) % 360f
            if (roll < 0f) roll += 360f
            rollDegrees[i] = roll

            val topFade = smoothstep01((SKY_TOP_HEIGHT_METERS - y) / SKY_TOP_FADE_BAND_METERS)
            val bottomFade = smoothstep01(y / SKY_BOTTOM_HANDOFF_METERS)
            val altitudeScale = 1f + y * SKY_ALTITUDE_SCALE_PER_METER
            val twinkle = 1f + sin(safeTime * twinkleFreqRadPerSec[i] + p1) * shimmerAmplitude[i]

            val finalScale = baseDiameterMeters[i] * altitudeScale * safeVis *
                topFade * bottomFade * twinkle * scaleBoost
            if (finalScale.isFinite() && finalScale >= SnowfallField.MIN_VISIBLE_SCALE_METERS) {
                scaleMeters[i] = finalScale
                visible[i] = true
                visibleCount++
            } else {
                scaleMeters[i] = 0f
                visible[i] = false
            }
        }

        activeVisibleCount = visibleCount
        hasAnyVisible = visibleCount > 0
        return visibleCount
    }

    companion object {
        const val DEFAULT_SKY_FLAKE_COUNT: Int = 160
        const val DEFAULT_SKY_SEED: Int = 20261226
        const val SKY_TOP_HEIGHT_METERS: Float = 16.0f
        const val SKY_TOP_FADE_BAND_METERS: Float = 3.8f
        const val SKY_BOTTOM_HANDOFF_METERS: Float = 0.18f
        const val SKY_FRUSTUM_SPREAD_PER_METER: Float = 0.26f
        const val SKY_ALTITUDE_SCALE_PER_METER: Float = 0.20f
        private const val SKY_EFFECTIVE_SPAN_METERS: Float = 8.5f
        private const val SKY_HEIGHT_EXPONENT: Double = 1.35

        private const val GOLDEN_X: Float = 0.75487766f
        private const val GOLDEN_Z: Float = 0.56984030f
        private const val GOLDEN_Y: Float = 0.61803400f

        private fun smoothstep01(x: Float): Float {
            if (!x.isFinite() || x <= 0f) return 0f
            if (x >= 1f) return 1f
            return x * x * (3f - 2f * x)
        }

        private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t
    }
}
