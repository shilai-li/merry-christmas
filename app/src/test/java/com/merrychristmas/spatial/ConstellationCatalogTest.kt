package com.merrychristmas.spatial

import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.scene.ConstellationCatalog
import com.merrychristmas.spatial.scene.Vec3f
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ConstellationCatalogTest {

    @Test
    fun catalogContainsAllSixWinterConstellationsWithCanonicalStars() {
        val specs = ConstellationCatalog.constellations
        assertEquals(6, specs.size)

        val ids = specs.map { it.id }.toSet()
        assertEquals(
            setOf("orion", "taurus", "cassiopeia", "ursa_major", "cygnus", "ursa_minor"),
            ids
        )

        val orion = specs.first { it.id == "orion" }
        val orionNames = orion.stars.map { it.name }.toSet()
        assertTrue(
            orionNames.containsAll(
                listOf("Betelgeuse", "Rigel", "Bellatrix", "Saiph", "Meissa", "Alnitak", "Alnilam", "Mintaka")
            )
        )
        assertEquals(5, specs.first { it.id == "cassiopeia" }.stars.size)
        assertEquals(7, specs.first { it.id == "ursa_major" }.stars.size)
        val cygnusNames = specs.first { it.id == "cygnus" }.stars.map { it.name }.toSet()
        assertTrue(cygnusNames.containsAll(listOf("Deneb", "Sadr", "Gienah", "Fawaris", "Albireo")))
        assertTrue(specs.first { it.id == "taurus" }.stars.any { it.name == "Aldebaran" })
        assertTrue(specs.first { it.id == "ursa_minor" }.stars.any { it.name == "Polaris" })
    }

    @Test
    fun allStarsSitInsideOverheadVisibleCeilingDomeWithValidUnitPositions() {
        for (spec in ConstellationCatalog.constellations) {
            assertTrue("${spec.id} must have stars", spec.stars.isNotEmpty())
            for (star in spec.stars) {
                assertTrue(
                    "${spec.id}/${star.name} elevation ${star.elevationDeg} must be in [28°, 88°]",
                    star.elevationDeg in 28f..88f
                )
                assertTrue(
                    "${spec.id}/${star.name} azimuth ${star.azimuthDeg} must be in [0°, 360°)",
                    star.azimuthDeg >= 0f && star.azimuthDeg < 360f
                )

                val unit = star.toUnitPosition()
                assertEquals(1f, unit.length(), 0.001f)
                assertTrue("${spec.id}/${star.name} must be overhead (+Y)", unit.y > 0.45f)

                val dome = star.toDomePosition()
                assertEquals(ConstellationCatalog.CONSTELLATION_SPHERE_RADIUS, dome.length(), 0.01f)

                val coreR = ConstellationCatalog.starCoreRadiusMeters(star.magnitude)
                val haloS = ConstellationCatalog.starHaloSizeMeters(star.magnitude, star.isHero)
                assertTrue(coreR in 0.03f..0.15f)
                assertTrue(haloS > coreR * 2f)
            }
        }
    }

    @Test
    fun allEdgesHaveValidBoundsNonZeroLengthAndExactQuaternionOrientation() {
        val localUp = Vec3f(0f, 1f, 0f)
        val localForward = Vec3f(0f, 0f, 1f)

        for (spec in ConstellationCatalog.constellations) {
            assertTrue("${spec.id} must have connecting edges", spec.edges.isNotEmpty())
            val positions = spec.stars.map { it.toDomePosition() }

            for (edge in spec.edges) {
                assertTrue(edge.fromIndex in spec.stars.indices)
                assertTrue(edge.toIndex in spec.stars.indices)
                assertNotEquals(edge.fromIndex, edge.toIndex)

                val start = positions[edge.fromIndex]
                val end = positions[edge.toIndex]
                val seg = ConstellationCatalog.computeSegmentTransform(start, end)

                assertTrue(
                    "${spec.id} edge ${edge.fromIndex}-${edge.toIndex} length ${seg.length} must be > 0.3m",
                    seg.length > 0.3f
                )
                assertEquals(1f, seg.rotation.length(), 0.001f)

                // Midpoint must lie halfway between start and end
                val expectedMid = (start + end) * 0.5f
                assertEquals(expectedMid.x, seg.midpoint.x, 0.001f)
                assertEquals(expectedMid.y, seg.midpoint.y, 0.001f)
                assertEquals(expectedMid.z, seg.midpoint.z, 0.001f)

                // Rotating cylinder local +Y by seg.rotation must match normalized edge direction
                val expectedDir = (end - start).normalized()
                val rotatedUp = seg.rotation.rotate(localUp)
                assertEquals(expectedDir.x, rotatedUp.x, 0.002f)
                assertEquals(expectedDir.y, rotatedUp.y, 0.002f)
                assertEquals(expectedDir.z, rotatedUp.z, 0.002f)
            }

            // Inward-facing halo billboard normal (+Z) must point directly toward dome center
            for (pos in positions) {
                val inwardRot = ConstellationCatalog.computeInwardFacingRotation(pos)
                assertEquals(1f, inwardRot.length(), 0.001f)
                val expectedInward = (-pos).normalized()
                val rotatedNormal = inwardRot.rotate(localForward)
                assertEquals(expectedInward.x, rotatedNormal.x, 0.002f)
                assertEquals(expectedInward.y, rotatedNormal.y, 0.002f)
                assertEquals(expectedInward.z, rotatedNormal.z, 0.002f)
            }
        }
    }

    @Test
    fun constellationsOccupyDistinctOverheadSkySectorsWithoutOverlap() {
        val specs = ConstellationCatalog.constellations
        for (i in specs.indices) {
            for (j in i + 1 until specs.size) {
                val a = specs[i]
                val b = specs[j]
                var minSeparationDeg = Float.MAX_VALUE
                for (sa in a.stars) {
                    val pa = sa.toUnitPosition()
                    for (sb in b.stars) {
                        val pb = sb.toUnitPosition()
                        val sep = ConstellationCatalog.angularSeparationDegrees(pa, pb)
                        if (sep < minSeparationDeg) minSeparationDeg = sep
                    }
                }
                assertTrue(
                    "Constellations ${a.id} and ${b.id} are too close (min separation = $minSeparationDeg°)",
                    minSeparationDeg >= 10.0f
                )
            }
        }
    }

    @Test
    fun spectralTintsAndThemeLineColorsAreRealisticAndDistinct() {
        val allStars = ConstellationCatalog.constellations.flatMap { it.stars }.associateBy { it.name }

        val betelgeuse = allStars.getValue("Betelgeuse")
        val aldebaran = allStars.getValue("Aldebaran")
        val rigel = allStars.getValue("Rigel")
        val polaris = allStars.getValue("Polaris")

        // Warm red/orange giants have stronger red than blue channel
        assertTrue(betelgeuse.color.r > betelgeuse.color.b + 0.3f)
        assertTrue(aldebaran.color.r > aldebaran.color.b + 0.3f)
        // Hot blue supergiant Rigel has stronger blue than red channel
        assertTrue(rigel.color.b > rigel.color.r + 0.2f)
        // Polaris sits near zenith (> 78°) and is crisp silver-white
        assertTrue(polaris.elevationDeg >= 78f)
        assertTrue(abs(polaris.color.r - polaris.color.b) < 0.1f)

        // All 3 sky themes expose distinct luminous translucent line colors
        val lineColors = SkyTheme.entries.map { ConstellationCatalog.lineColorForTheme(it) }
        assertEquals(3, lineColors.toSet().size)
        lineColors.forEach { c ->
            assertTrue(c.a in 0.25f..0.75f)
        }
    }
}
