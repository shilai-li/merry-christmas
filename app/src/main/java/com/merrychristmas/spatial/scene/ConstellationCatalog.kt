package com.merrychristmas.spatial.scene

import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.SkyTheme
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/** Pure-Kotlin 3D vector for unit-testable celestial geometry. */
data class Vec3f(
    val x: Float,
    val y: Float,
    val z: Float
) {
    fun length(): Float = sqrt(x * x + y * y + z * z)

    fun normalized(): Vec3f {
        val len = length()
        if (len < 1e-6f) return Vec3f(0f, 1f, 0f)
        return Vec3f(x / len, y / len, z / len)
    }

    operator fun plus(other: Vec3f): Vec3f = Vec3f(x + other.x, y + other.y, z + other.z)
    operator fun minus(other: Vec3f): Vec3f = Vec3f(x - other.x, y - other.y, z - other.z)
    operator fun times(scale: Float): Vec3f = Vec3f(x * scale, y * scale, z * scale)
    operator fun unaryMinus(): Vec3f = Vec3f(-x, -y, -z)
}

/** Pure-Kotlin unit quaternion `(x, y, z, w)` matching PICO Spatial SDK's `Quat(x, y, z, w)`. */
data class Quatf(
    val x: Float,
    val y: Float,
    val z: Float,
    val w: Float
) {
    fun length(): Float = sqrt(x * x + y * y + z * z + w * w)

    /** Rotates vector [v] by this unit quaternion: `v' = v + w*t + (q.xyz x t)`, `t = 2*(q.xyz x v)`. */
    fun rotate(v: Vec3f): Vec3f {
        val tx = 2f * (y * v.z - z * v.y)
        val ty = 2f * (z * v.x - x * v.z)
        val tz = 2f * (x * v.y - y * v.x)
        return Vec3f(
            x = v.x + w * tx + (y * tz - z * ty),
            y = v.y + w * ty + (z * tx - x * tz),
            z = v.z + w * tz + (x * ty - y * tx)
        )
    }
}

/**
 * A single star within a winter constellation positioned in portal-local celestial coordinates:
 * - [azimuthDeg]: `0° = -Z (forward)`, `90° = +X (right)`, `180° = +Z (back)`, `270° = -X (left)`
 * - [elevationDeg]: `0° = horizon`, `90° = straight overhead (+Y zenith)`
 */
data class ConstellationStar(
    val name: String,
    val azimuthDeg: Float,
    val elevationDeg: Float,
    val magnitude: Float,
    val color: RgbColor,
    val isHero: Boolean = false
) {
    fun toUnitPosition(): Vec3f =
        ConstellationCatalog.sphericalToCartesian(azimuthDeg, elevationDeg, 1f)

    fun toDomePosition(radius: Float = ConstellationCatalog.CONSTELLATION_SPHERE_RADIUS): Vec3f =
        ConstellationCatalog.sphericalToCartesian(azimuthDeg, elevationDeg, radius)
}

/** Undirected luminous line segment connecting `stars[fromIndex]` and `stars[toIndex]`. */
data class ConstellationEdge(
    val fromIndex: Int,
    val toIndex: Int
)

/** Complete asterism definition for one overhead winter night constellation. */
data class ConstellationSpec(
    val id: String,
    val displayName: String,
    val stars: List<ConstellationStar>,
    val edges: List<ConstellationEdge>
)

/** Midpoint, orientation quaternion (aligning local `+Y` along the edge), and length of a 3D line segment. */
data class SegmentTransform(
    val midpoint: Vec3f,
    val rotation: Quatf,
    val length: Float
)

/**
 * Pure-Kotlin catalog of 6 iconic winter night constellations arranged across the overhead ceiling
 * hemisphere (`elevation ~32°..84°`) so every asterism sits cleanly inside an open room skylight
 * portal without overlap.
 *
 * All constellation shapes are projected via an exact spherical exponential map around each
 * constellation's celestial anchor so proportions and angles remain undistorted even near zenith.
 */
object ConstellationCatalog {
    /** Radius inside the 12 m sky dome so constellations have deep stereoscopic parallax behind the aurora. */
    const val CONSTELLATION_SPHERE_RADIUS: Float = 9.4f

    /** Slender starlight-thin cylinder radius (meters) at 9.4 m dome distance (~0.07° apparent width at 4K/eye). */
    const val CONSTELLATION_LINE_RADIUS_METERS: Float = 0.0058f

    private const val DEG_TO_RAD: Float = (PI / 180.0).toFloat()
    private const val RAD_TO_DEG: Float = (180.0 / PI).toFloat()

    // Realistic spectral star tints (K/M warm amber, G/F warm white, A crisp silver-white, B icy blue-white)
    private val COLOR_WARM_AMBER = RgbColor(1.00f, 0.68f, 0.36f)
    private val COLOR_WARM_GOLD = RgbColor(1.00f, 0.84f, 0.56f)
    private val COLOR_WARM_WHITE = RgbColor(1.00f, 0.94f, 0.84f)
    private val COLOR_SILVER_WHITE = RgbColor(0.95f, 0.97f, 1.00f)
    private val COLOR_BLUE_WHITE = RgbColor(0.76f, 0.89f, 1.00f)
    private val COLOR_ICY_BLUE = RgbColor(0.62f, 0.83f, 1.00f)

    /**
     * All 6 winter night constellations distributed across distinct sectors of the overhead dome:
     * 1. **Orion** — Forward hero centerpiece (`az ~ 0°`, `el ~ 37°..61°`)
     * 2. **Taurus** — Forward-right following Orion's belt (`az ~ 58°`, `el ~ 39°..53°`)
     * 3. **Cassiopeia** — Iconic 5-star W on the right-rear sky (`az ~ 122°`, `el ~ 50°..58°`)
     * 4. **Ursa Major (Big Dipper)** — Iconic 7-star ladle overhead-rear (`az ~ 192°`, `el ~ 45°..55°`)
     * 5. **Cygnus (Northern Cross)** — Soaring cross on the left sky (`az ~ 278°`, `el ~ 37°..59°`)
     * 6. **Ursa Minor (Polaris)** — Near-zenith crown directly overhead (`el ~ 68°..84°`)
     */
    val constellations: List<ConstellationSpec> = listOf(
        buildOrion(),
        buildTaurus(),
        buildCassiopeia(),
        buildUrsaMajor(),
        buildCygnus(),
        buildUrsaMinor()
    )

    val totalStarCount: Int = constellations.sumOf { it.stars.size }
    val totalEdgeCount: Int = constellations.sumOf { it.edges.size }

    /**
     * Converts `(azimuthDeg, elevationDeg, radius)` into portal-local Y-up Cartesian coordinates
     * (`0° az = -Z`, `90° az = +X`, `90° el = +Y`).
     */
    fun sphericalToCartesian(
        azimuthDeg: Float,
        elevationDeg: Float,
        radius: Float = CONSTELLATION_SPHERE_RADIUS
    ): Vec3f {
        val az = azimuthDeg * DEG_TO_RAD
        val el = elevationDeg * DEG_TO_RAD
        val cosEl = cos(el)
        return Vec3f(
            x = radius * cosEl * sin(az),
            y = radius * sin(el),
            z = -radius * cosEl * cos(az)
        )
    }

    /**
     * Computes midpoint, length, and unit quaternion rotating local `+Y` onto `(end - start)` for
     * orienting a unit-height Y-aligned cylinder or box between two 3D star positions.
     */
    fun computeSegmentTransform(start: Vec3f, end: Vec3f): SegmentTransform {
        val midpoint = (start + end) * 0.5f
        val delta = end - start
        val length = delta.length()
        val rotation = if (length < 1e-6f) {
            Quatf(0f, 0f, 0f, 1f)
        } else {
            rotationFromAxisToVector(Vec3f(0f, 1f, 0f), delta)
        }
        return SegmentTransform(midpoint = midpoint, rotation = rotation, length = length)
    }

    /**
     * Computes the orientation quaternion for a halo billboard plane (local `+Z` normal) positioned
     * at [starPos] so it faces directly toward the dome center `(0, 0, 0)`.
     */
    fun computeInwardFacingRotation(starPos: Vec3f): Quatf {
        return rotationFromAxisToVector(Vec3f(0f, 0f, 1f), -starPos)
    }

    /**
     * Singularity-free shortest-arc quaternion rotating [fromAxis] onto [targetDir].
     */
    fun rotationFromAxisToVector(fromAxis: Vec3f, targetDir: Vec3f): Quatf {
        val a = fromAxis.normalized()
        val b = targetDir.normalized()
        val dot = (a.x * b.x + a.y * b.y + a.z * b.z).coerceIn(-1f, 1f)

        if (dot > 0.9999f) {
            return Quatf(0f, 0f, 0f, 1f)
        }
        if (dot < -0.9999f) {
            val ortho = if (abs(a.x) < 0.9f) Vec3f(1f, 0f, 0f) else Vec3f(0f, 1f, 0f)
            val axis = cross(a, ortho).normalized()
            return Quatf(axis.x, axis.y, axis.z, 0f)
        }

        val c = cross(a, b)
        val w = 1f + dot
        val invLen = 1f / sqrt(c.x * c.x + c.y * c.y + c.z * c.z + w * w)
        return Quatf(c.x * invLen, c.y * invLen, c.z * invLen, w * invLen)
    }

    /** Angular separation in degrees between two unit-sphere directions. */
    fun angularSeparationDegrees(a: Vec3f, b: Vec3f): Float {
        val na = a.normalized()
        val nb = b.normalized()
        val dot = (na.x * nb.x + na.y * nb.y + na.z * nb.z).coerceIn(-1f, 1f)
        return acos(dot) * RAD_TO_DEG
    }

    /** Core star orb radius (meters) scaled cleanly by apparent visual magnitude for 4K/eye crispness. */
    fun starCoreRadiusMeters(magnitude: Float): Float {
        val brightness = ((5.2f - magnitude) / 5.2f).coerceIn(0.18f, 1.0f)
        return 0.030f + brightness * 0.022f
    }

    /** Soft additive halo quad width/height (meters) around constellation stars. */
    fun starHaloSizeMeters(magnitude: Float, isHero: Boolean): Float {
        val brightness = ((5.2f - magnitude) / 5.2f).coerceIn(0.18f, 1.0f)
        return if (isHero) {
            0.36f + brightness * 0.18f
        } else {
            0.17f + brightness * 0.10f
        }
    }

    /** Harmonious theme-aware starlight-silver tint for delicate connecting constellation filaments. */
    fun lineColorForTheme(theme: SkyTheme): RgbColor = when (theme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> RgbColor(0.70f, 0.94f, 0.92f, 0.26f)
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> RgbColor(0.99f, 0.89f, 0.68f, 0.28f)
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> RgbColor(0.78f, 0.90f, 1.00f, 0.34f)
    }

    private fun cross(a: Vec3f, b: Vec3f): Vec3f = Vec3f(
        x = a.y * b.z - a.z * b.y,
        y = a.z * b.x - a.x * b.z,
        z = a.x * b.y - a.y * b.x
    )

    /**
     * Maps local 2D sky-chart offsets `(uDeg, vDeg)` onto the celestial sphere around
     * `(centerAzDeg, centerElDeg)` via the spherical exponential map.
     * - `+uDeg`: right when looking up from inside the room
     * - `+vDeg`: higher toward the zenith
     */
    private fun tangentStar(
        centerAzDeg: Float,
        centerElDeg: Float,
        uDeg: Float,
        vDeg: Float,
        name: String,
        magnitude: Float,
        color: RgbColor,
        isHero: Boolean = false
    ): ConstellationStar {
        val azRad = centerAzDeg * DEG_TO_RAD
        val elRad = centerElDeg * DEG_TO_RAD

        val cx = cos(elRad) * sin(azRad)
        val cy = sin(elRad)
        val cz = -cos(elRad) * cos(azRad)

        val rx = cos(azRad)
        val rz = sin(azRad)

        val ux = -sin(elRad) * sin(azRad)
        val uy = cos(elRad)
        val uz = sin(elRad) * cos(azRad)

        val uRad = uDeg * DEG_TO_RAD
        val vRad = vDeg * DEG_TO_RAD
        val r = hypot(uRad, vRad)

        val px: Float
        val py: Float
        val pz: Float
        if (r < 1e-6f) {
            px = cx
            py = cy
            pz = cz
        } else {
            val cosR = cos(r)
            val sinR = sin(r)
            val du = uRad / r
            val dv = vRad / r
            val tx = rx * du + ux * dv
            val ty = uy * dv
            val tz = rz * du + uz * dv
            px = cx * cosR + tx * sinR
            py = cy * cosR + ty * sinR
            pz = cz * cosR + tz * sinR
        }

        val invLen = 1f / sqrt(px * px + py * py + pz * pz)
        val nx = px * invLen
        val ny = (py * invLen).coerceIn(-1f, 1f)
        val nz = pz * invLen

        val elOut = asin(ny) * RAD_TO_DEG
        var azOut = atan2(nx, -nz) * RAD_TO_DEG
        if (azOut < 0f) azOut += 360f

        return ConstellationStar(
            name = name,
            azimuthDeg = azOut,
            elevationDeg = elOut,
            magnitude = magnitude,
            color = color,
            isHero = isHero
        )
    }

    private fun buildOrion(): ConstellationSpec {
        val az = 0f
        val el = 48f
        val stars = listOf(
            tangentStar(az, el, -7.2f, 8.8f, "Betelgeuse", 0.45f, COLOR_WARM_AMBER, isHero = true),
            tangentStar(az, el, 6.2f, 7.2f, "Bellatrix", 1.64f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, -0.4f, 12.2f, "Meissa", 3.39f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, -2.8f, -0.8f, "Alnitak", 1.77f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, 0.0f, 0.2f, "Alnilam", 1.69f, COLOR_SILVER_WHITE, isHero = true),
            tangentStar(az, el, 2.8f, 1.2f, "Mintaka", 2.23f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, -5.6f, -10.2f, "Saiph", 2.09f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, 6.8f, -9.6f, "Rigel", 0.13f, COLOR_ICY_BLUE, isHero = true)
        )
        val edges = listOf(
            ConstellationEdge(2, 0), // Meissa - Betelgeuse
            ConstellationEdge(2, 1), // Meissa - Bellatrix
            ConstellationEdge(0, 1), // Betelgeuse - Bellatrix
            ConstellationEdge(0, 3), // Betelgeuse - Alnitak
            ConstellationEdge(1, 5), // Bellatrix - Mintaka
            ConstellationEdge(3, 4), // Belt: Alnitak - Alnilam
            ConstellationEdge(4, 5), // Belt: Alnilam - Mintaka
            ConstellationEdge(3, 6), // Alnitak - Saiph
            ConstellationEdge(5, 7), // Mintaka - Rigel
            ConstellationEdge(6, 7)  // Saiph - Rigel
        )
        return ConstellationSpec("orion", "Orion", stars, edges)
    }

    private fun buildTaurus(): ConstellationSpec {
        val az = 58f
        val el = 45f
        val stars = listOf(
            tangentStar(az, el, -1.5f, -2.5f, "Aldebaran", 0.86f, COLOR_WARM_AMBER, isHero = true),
            tangentStar(az, el, -1.0f, 2.8f, "Ain", 3.53f, COLOR_WARM_GOLD, isHero = false),
            tangentStar(az, el, 2.8f, 1.6f, "Hyadum II", 3.77f, COLOR_WARM_WHITE, isHero = false),
            tangentStar(az, el, 6.4f, -0.8f, "Hyadum I", 3.65f, COLOR_WARM_WHITE, isHero = false),
            tangentStar(az, el, 2.4f, -2.0f, "Theta Tauri", 3.40f, COLOR_WARM_WHITE, isHero = false),
            tangentStar(az, el, -10.2f, 7.8f, "Elnath", 1.65f, COLOR_BLUE_WHITE, isHero = true),
            tangentStar(az, el, -10.8f, -3.2f, "Tianguan", 3.00f, COLOR_BLUE_WHITE, isHero = false)
        )
        val edges = listOf(
            ConstellationEdge(5, 1), // Elnath - Ain
            ConstellationEdge(1, 2), // Ain - Hyadum II
            ConstellationEdge(2, 3), // Hyadum II - Hyadum I (V vertex)
            ConstellationEdge(6, 0), // Tianguan - Aldebaran
            ConstellationEdge(0, 4), // Aldebaran - Theta Tauri
            ConstellationEdge(4, 3)  // Theta Tauri - Hyadum I (V vertex)
        )
        return ConstellationSpec("taurus", "Taurus", stars, edges)
    }

    private fun buildCassiopeia(): ConstellationSpec {
        val az = 122f
        val el = 54f
        val stars = listOf(
            tangentStar(az, el, -10.2f, 2.6f, "Caph", 2.28f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, -4.8f, -3.6f, "Schedar", 2.24f, COLOR_WARM_GOLD, isHero = true),
            tangentStar(az, el, 0.0f, 1.8f, "Gamma Cassiopeiae", 2.15f, COLOR_BLUE_WHITE, isHero = true),
            tangentStar(az, el, 5.4f, -3.2f, "Ruchbah", 2.68f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 10.2f, 3.4f, "Segin", 3.35f, COLOR_BLUE_WHITE, isHero = false)
        )
        val edges = listOf(
            ConstellationEdge(0, 1),
            ConstellationEdge(1, 2),
            ConstellationEdge(2, 3),
            ConstellationEdge(3, 4)
        )
        return ConstellationSpec("cassiopeia", "Cassiopeia", stars, edges)
    }

    private fun buildUrsaMajor(): ConstellationSpec {
        val az = 194f
        val el = 50f
        val stars = listOf(
            tangentStar(az, el, 9.4f, 4.2f, "Dubhe", 1.79f, COLOR_WARM_GOLD, isHero = true),
            tangentStar(az, el, 8.6f, -3.0f, "Merak", 2.37f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 2.2f, -3.6f, "Phecda", 2.44f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 1.6f, 2.2f, "Megrez", 3.32f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, -3.8f, 3.0f, "Alioth", 1.77f, COLOR_SILVER_WHITE, isHero = true),
            tangentStar(az, el, -8.4f, 4.2f, "Mizar", 2.23f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, -13.0f, 1.0f, "Alkaid", 1.86f, COLOR_BLUE_WHITE, isHero = true)
        )
        val edges = listOf(
            ConstellationEdge(0, 1), // Bowl front
            ConstellationEdge(1, 2), // Bowl bottom
            ConstellationEdge(2, 3), // Bowl back
            ConstellationEdge(3, 0), // Bowl top
            ConstellationEdge(3, 4), // Handle inner
            ConstellationEdge(4, 5), // Handle mid
            ConstellationEdge(5, 6)  // Handle tip
        )
        return ConstellationSpec("ursa_major", "Ursa Major", stars, edges)
    }

    private fun buildCygnus(): ConstellationSpec {
        val az = 278f
        val el = 48f
        val stars = listOf(
            tangentStar(az, el, 0.0f, 10.2f, "Deneb", 1.25f, COLOR_SILVER_WHITE, isHero = true),
            tangentStar(az, el, 0.0f, 1.6f, "Sadr", 2.23f, COLOR_WARM_WHITE, isHero = true),
            tangentStar(az, el, -10.0f, 1.0f, "Gienah", 2.48f, COLOR_WARM_GOLD, isHero = false),
            tangentStar(az, el, 9.8f, 2.6f, "Fawaris", 2.87f, COLOR_BLUE_WHITE, isHero = false),
            tangentStar(az, el, 0.4f, -10.4f, "Albireo", 3.05f, COLOR_WARM_GOLD, isHero = false)
        )
        val edges = listOf(
            ConstellationEdge(0, 1), // Deneb - Sadr
            ConstellationEdge(1, 4), // Sadr - Albireo
            ConstellationEdge(2, 1), // Gienah - Sadr
            ConstellationEdge(1, 3)  // Sadr - Fawaris
        )
        return ConstellationSpec("cygnus", "Cygnus", stars, edges)
    }

    private fun buildUrsaMinor(): ConstellationSpec {
        val az = 330f
        val el = 78f
        val stars = listOf(
            tangentStar(az, el, 0.0f, 5.4f, "Polaris", 1.98f, COLOR_SILVER_WHITE, isHero = true),
            tangentStar(az, el, -1.6f, 1.8f, "Yildun", 4.35f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, -2.0f, -1.8f, "Epsilon Ursae Minoris", 4.21f, COLOR_WARM_WHITE, isHero = false),
            tangentStar(az, el, -0.4f, -5.0f, "Zeta Ursae Minoris", 4.29f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 3.2f, -5.6f, "Eta Ursae Minoris", 4.95f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 4.4f, -8.8f, "Pherkad", 3.00f, COLOR_SILVER_WHITE, isHero = false),
            tangentStar(az, el, 0.4f, -9.0f, "Kochab", 2.07f, COLOR_WARM_AMBER, isHero = true)
        )
        val edges = listOf(
            ConstellationEdge(0, 1), // Polaris - Yildun
            ConstellationEdge(1, 2), // Yildun - Epsilon
            ConstellationEdge(2, 3), // Epsilon - Zeta
            ConstellationEdge(3, 6), // Bowl top
            ConstellationEdge(6, 5), // Bowl outer
            ConstellationEdge(5, 4), // Bowl bottom
            ConstellationEdge(4, 3)  // Bowl inner
        )
        return ConstellationSpec("ursa_minor", "Ursa Minor", stars, edges)
    }
}

/** Spectral material bucket for the 120 pre-allocated pinpoint 3D background stars. */
enum class BackgroundStarSpectralClass(val color: RgbColor) {
    WARM_AMBER(RgbColor(1.00f, 0.78f, 0.50f, 1f)),
    PURE_WHITE(RgbColor(0.96f, 0.98f, 1.00f, 1f)),
    ICY_BLUE(RgbColor(0.70f, 0.87f, 1.00f, 1f))
}

/** Precomputed 3D position, radius, and spectral bucket for one pinpoint background star. */
data class BackgroundStarSpec(
    val position: Vec3f,
    val radiusMeters: Float,
    val spectralClass: BackgroundStarSpectralClass
)

/**
 * Pure-Kotlin catalog generating 120 pinpoint 3D background stars distributed smoothly via a
 * golden-angle spherical Fibonacci lattice across the overhead hemisphere (`R = 10.6 m`, behind
 * the 9.4 m constellations and in front of the 12.0 m Blender sky dome for deep stereoscopic depth).
 */
object BackgroundStarCatalog {
    const val BACKGROUND_STAR_COUNT: Int = 120
    const val BACKGROUND_STAR_RADIUS_METERS: Float = 10.6f

    private const val GOLDEN_ANGLE_DEG: Float = 137.50777f

    val stars: List<BackgroundStarSpec> = buildList(BACKGROUND_STAR_COUNT) {
        val rng = kotlin.random.Random(2026122401)
        val minSinEl = sin((14f * PI / 180.0).toFloat())
        val maxSinEl = sin((87.5f * PI / 180.0).toFloat())

        for (i in 0 until BACKGROUND_STAR_COUNT) {
            val frac = (i + 0.5f) / BACKGROUND_STAR_COUNT
            val jitterSinEl = (rng.nextFloat() - 0.5f) * 0.025f
            val sinEl = (minSinEl + frac * (maxSinEl - minSinEl) + jitterSinEl).coerceIn(minSinEl, maxSinEl)
            val elDeg = (asin(sinEl) * (180.0 / PI)).toFloat()
            val azDeg = ((i * GOLDEN_ANGLE_DEG + rng.nextFloat() * 14f) % 360f + 360f) % 360f

            val pos = ConstellationCatalog.sphericalToCartesian(
                azimuthDeg = azDeg,
                elevationDeg = elDeg,
                radius = BACKGROUND_STAR_RADIUS_METERS
            )

            // Crisp pinpoint sizes (~0.016m - 0.036m at 10.6m = ~0.08° - 0.19° angular diameter)
            val tier = rng.nextFloat()
            val radius = when {
                tier > 0.90f -> 0.029f + rng.nextFloat() * 0.007f
                tier > 0.55f -> 0.021f + rng.nextFloat() * 0.007f
                else -> 0.015f + rng.nextFloat() * 0.006f
            }

            val spectralRoll = rng.nextFloat()
            val spectral = when {
                spectralRoll < 0.24f -> BackgroundStarSpectralClass.WARM_AMBER
                spectralRoll < 0.68f -> BackgroundStarSpectralClass.PURE_WHITE
                else -> BackgroundStarSpectralClass.ICY_BLUE
            }

            add(BackgroundStarSpec(position = pos, radiusMeters = radius, spectralClass = spectral))
        }
    }
}

/** Zero-allocation evaluated pose & luminous alpha for an animated 3D shooting star. */
class ShootingStarMutableState {
    var visible: Boolean = false
    var posX: Float = 0f
    var posY: Float = 10f
    var posZ: Float = 0f
    var rotX: Float = 0f
    var rotY: Float = 0f
    var rotZ: Float = 0f
    var rotW: Float = 1f
    var streakLength: Float = 0.8f
    var alpha: Float = 0f
}

/**
 * Pure-Kotlin deterministic trajectory evaluator for 2 pre-allocated 3D shooting stars that streak
 * periodically across the overhead sky dome (`R = 10.2 m`) with zero per-frame object allocations.
 */
object ShootingStarCatalog {
    const val SHOOTING_STAR_COUNT: Int = 2
    const val SHOOTING_STAR_RADIUS_METERS: Float = 10.2f
    const val SHOOTING_STAR_THICKNESS_METERS: Float = 0.0085f

    private class MeteorArc(
        val startX: Float,
        val startY: Float,
        val startZ: Float,
        val endX: Float,
        val endY: Float,
        val endZ: Float
    )

    private fun meteorArc(
        startAzDeg: Float,
        startElDeg: Float,
        endAzDeg: Float,
        endElDeg: Float
    ): MeteorArc {
        val s = ConstellationCatalog.sphericalToCartesian(startAzDeg, startElDeg, 1f)
        val e = ConstellationCatalog.sphericalToCartesian(endAzDeg, endElDeg, 1f)
        return MeteorArc(s.x, s.y, s.z, e.x, e.y, e.z)
    }

    private val arcsA = arrayOf(
        meteorArc(335f, 70f, 38f, 44f),
        meteorArc(118f, 74f, 62f, 40f),
        meteorArc(210f, 68f, 276f, 42f),
        meteorArc(18f, 76f, 316f, 46f),
        meteorArc(284f, 64f, 224f, 38f)
    )

    private val arcsB = arrayOf(
        meteorArc(156f, 72f, 92f, 42f),
        meteorArc(252f, 75f, 194f, 44f),
        meteorArc(58f, 69f, 126f, 40f),
        meteorArc(312f, 66f, 248f, 39f),
        meteorArc(188f, 76f, 134f, 48f)
    )

    private val periods = floatArrayOf(7.8f, 11.4f)
    private val phaseOffsets = floatArrayOf(1.6f, 5.2f)
    private val streakDurations = floatArrayOf(1.15f, 1.05f)

    /**
     * Evaluates shooting star [index] (`0` or `1`) at [timeSeconds] into [out] with zero object
     * allocations (all start/end unit vectors are precomputed primitive floats).
     */
    fun evaluateInto(index: Int, timeSeconds: Float, out: ShootingStarMutableState) {
        val safeIdx = index.coerceIn(0, SHOOTING_STAR_COUNT - 1)
        val period = periods[safeIdx]
        val shifted = timeSeconds + phaseOffsets[safeIdx]
        if (shifted < 0f) {
            out.visible = false
            out.alpha = 0f
            return
        }

        val cycleIndex = (shifted / period).toInt()
        val localT = shifted - cycleIndex * period
        val duration = streakDurations[safeIdx]
        if (localT > duration) {
            out.visible = false
            out.alpha = 0f
            return
        }

        val u = (localT / duration).coerceIn(0f, 1f)
        // Smooth ease-out kinematic progression along the great-circle arc
        val eased = 1f - (1f - u) * (1f - u)

        val arcTable = if (safeIdx == 0) arcsA else arcsB
        val arc = arcTable[cycleIndex % arcTable.size]

        // Slerp-like normalized chord interpolation using precomputed primitive floats (0 allocations)
        val curX = arc.startX + (arc.endX - arc.startX) * eased
        val curY = arc.startY + (arc.endY - arc.startY) * eased
        val curZ = arc.startZ + (arc.endZ - arc.startZ) * eased
        val curInvLen = 1f / sqrt(curX * curX + curY * curY + curZ * curZ).coerceAtLeast(1e-6f)
        val nx = curX * curInvLen
        val ny = curY * curInvLen
        val nz = curZ * curInvLen

        val prevEased = (eased - 0.04f).coerceAtLeast(0f)
        val pX = arc.startX + (arc.endX - arc.startX) * prevEased
        val pY = arc.startY + (arc.endY - arc.startY) * prevEased
        val pZ = arc.startZ + (arc.endZ - arc.startZ) * prevEased
        val pInvLen = 1f / sqrt(pX * pX + pY * pY + pZ * pZ).coerceAtLeast(1e-6f)

        val dirX = nx - pX * pInvLen
        val dirY = ny - pY * pInvLen
        val dirZ = nz - pZ * pInvLen
        val dirLen = sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ)

        // Rapid ignition followed by graceful luminous trail fade
        val fadeIn = (u / 0.16f).coerceIn(0f, 1f)
        val fadeOut = ((1f - u) / 0.65f).coerceIn(0f, 1f)
        val envelope = fadeIn * fadeOut * fadeOut

        out.visible = envelope > 0.01f && dirLen > 1e-5f
        if (!out.visible) {
            out.alpha = 0f
            return
        }

        val r = SHOOTING_STAR_RADIUS_METERS
        out.posX = nx * r
        out.posY = ny * r
        out.posZ = nz * r
        out.streakLength = 0.55f + 1.45f * sin(u * PI.toFloat()).coerceIn(0f, 1f)
        out.alpha = (0.92f * envelope).coerceIn(0f, 1f)

        // Orient cylinder +Y along flight direction without allocating Vec3f/Quatf
        val tx = dirX / dirLen
        val ty = dirY / dirLen
        val tz = dirZ / dirLen
        // Shortest-arc quaternion from (0, 1, 0) to (tx, ty, tz): cross = (tz, 0, -tx), dot = ty
        val dot = ty.coerceIn(-1f, 1f)
        if (dot > 0.9999f) {
            out.rotX = 0f; out.rotY = 0f; out.rotZ = 0f; out.rotW = 1f
        } else if (dot < -0.9999f) {
            out.rotX = 1f; out.rotY = 0f; out.rotZ = 0f; out.rotW = 0f
        } else {
            val w = 1f + dot
            val invQ = 1f / sqrt(tz * tz + tx * tx + w * w)
            out.rotX = tz * invQ
            out.rotY = 0f
            out.rotZ = -tx * invQ
            out.rotW = w * invQ
        }
    }
}
