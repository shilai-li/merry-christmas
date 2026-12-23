package com.merrychristmas.spatial.model

import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.Vec3
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.random.Random

/**
 * Discrete Chinese-only spatial guide stages shown before and at the start of the ceiling opening.
 */
enum class BalloonGuideStage {
    /** Guide hidden once the user pops the first balloon (or after the roof opens). */
    HIDDEN,

    /** On launch before any balloon is popped: tell user to look at the balloon and pinch-click with finger. */
    FIND_AND_POP_BALLOONS,

    /** All balloons cracked: directional sign right beneath the starting roof opening edge. */
    LOOK_UP_ROOF_OPENING
}

/**
 * Immutable discrete UI state for the floating Chinese-only spatial guide sign.
 */
data class BalloonGuideState(
    val stage: BalloonGuideStage = BalloonGuideStage.FIND_AND_POP_BALLOONS,
    val remainingInBatch: Int = 10
)

/**
 * Pure-Kotlin deterministic countdown scheduler between cracking the final balloon and opening
 * the ceiling sky (`5.0 s` default), giving the user a beat to look up before the roof opens.
 */
class BalloonSkyOpenScheduler(
    val delaySeconds: Float = DEFAULT_DELAY_SECONDS
) {
    init {
        require(delaySeconds.isFinite() && delaySeconds >= 0f) {
            "delaySeconds must be finite and non-negative (was $delaySeconds)"
        }
    }

    var isPending: Boolean = false
        private set

    var remainingSeconds: Float = 0f
        private set

    /** Arms the countdown after the final closed-sky balloon pops. */
    fun schedule() {
        isPending = true
        remainingSeconds = delaySeconds
    }

    /** Cancels any pending sky-open countdown (e.g., if the sky opens or closes manually). */
    fun cancel() {
        isPending = false
        remainingSeconds = 0f
    }

    /**
     * Advances the countdown by [dt] seconds. Returns `true` on the exact frame the delay
     * finishes so the caller opens the ceiling sky once.
     */
    fun step(dt: Float): Boolean {
        if (!isPending) return false
        val safeDt = if (dt.isFinite() && dt > 0f) dt else 0f
        remainingSeconds = (remainingSeconds - safeDt).coerceAtLeast(0f)
        if (remainingSeconds <= 0f) {
            isPending = false
            remainingSeconds = 0f
            return true
        }
        return false
    }

    companion object {
        const val DEFAULT_DELAY_SECONDS: Float = 5.0f
        const val BALLOON_WALL_MARGIN_METERS: Float = 0.45f
        const val BALLOON_MIN_HEAD_CLEARANCE_METERS: Float = 0.80f
        const val BALLOON_MIN_PAIR_SPACING_METERS: Float = 0.70f

        /**
         * Scatters [count] festive balloons across the entire room footprint (anywhere around the
         * room in 360 degrees at varied heights and distances) while staying safely inside the
         * walls, clear of the user's head, and comfortably below the ceiling.
         */
        fun generateRoomBalloonAnchors(
            count: Int,
            ceiling: CeilingPlacement,
            floor: FloorPlacement,
            headPos: Vec3,
            seed: Int
        ): List<Vec3> {
            if (count <= 0) return emptyList()
            val rng = Random(seed)
            val usableHalfW = (ceiling.widthMeters * 0.5f - BALLOON_WALL_MARGIN_METERS).coerceAtLeast(0.75f)
            val usableHalfD = (ceiling.depthMeters * 0.5f - BALLOON_WALL_MARGIN_METERS).coerceAtLeast(0.75f)
            val yawRad = (ceiling.yawDegrees * PI / 180.0).toFloat()
            val cosY = cos(yawRad)
            val sinY = sin(yawRad)

            val minY = (floor.yMeters + 1.05f).coerceAtLeast(headPos.y - 0.35f)
            val maxY = maxOf(
                minY + 0.15f,
                minOf(ceiling.heightMeters - 0.48f, headPos.y + 0.65f)
            )
            val baseAngle = rng.nextFloat() * (2.0 * PI).toFloat()
            val sectorStep = (2.0 * PI).toFloat() / count.toFloat()

            val placed = ArrayList<Vec3>(count)
            for (i in 0 until count) {
                var bestCandidate: Vec3? = null
                var bestScore = Float.NEGATIVE_INFINITY

                for (attempt in 0 until 14) {
                    val jitterAngle = (rng.nextFloat() - 0.5f) * sectorStep * 0.68f
                    val angle = baseAngle + i * sectorStep + jitterAngle
                    val radial = 0.34f + rng.nextFloat() * 0.58f
                    val localX = cos(angle) * usableHalfW * radial
                    val localZ = sin(angle) * usableHalfD * radial

                    // Ceiling-local -> Stage world: local +X = (cosY, -sinY), local +Z = (sinY, cosY)
                    val rawX = ceiling.centerXMeters + localX * cosY + localZ * sinY
                    val rawZ = ceiling.centerZMeters - localX * sinY + localZ * cosY
                    val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                        x = rawX,
                        z = rawZ,
                        ceiling = ceiling,
                        wallMarginMeters = BALLOON_WALL_MARGIN_METERS
                    )

                    val headDist = hypot(clampedX - headPos.x, clampedZ - headPos.z)
                    var minPairDist = Float.POSITIVE_INFINITY
                    for (prev in placed) {
                        val d = hypot(clampedX - prev.x, clampedZ - prev.z)
                        if (d < minPairDist) minPairDist = d
                    }

                    val heightFrac = ((i + 0.5f) / count.toFloat() + (rng.nextFloat() - 0.5f) * 0.36f)
                        .coerceIn(0f, 1f)
                    val y = minY + (maxY - minY) * heightFrac

                    val candidate = Vec3(clampedX, y, clampedZ)
                    val clearOfHead = headDist >= BALLOON_MIN_HEAD_CLEARANCE_METERS
                    val clearOfPeers = minPairDist >= BALLOON_MIN_PAIR_SPACING_METERS
                    if (clearOfHead && clearOfPeers) {
                        bestCandidate = candidate
                        break
                    }
                    val score = minOf(headDist, BALLOON_MIN_HEAD_CLEARANCE_METERS) +
                        minOf(minPairDist, BALLOON_MIN_PAIR_SPACING_METERS)
                    if (score > bestScore) {
                        bestScore = score
                        bestCandidate = candidate
                    }
                }
                placed.add(bestCandidate ?: Vec3(ceiling.centerXMeters, (minY + maxY) * 0.5f, ceiling.centerZMeters))
            }
            return placed
        }

        /**
         * Places the final batch of [count] balloons high up near the **roof opening side**
         * (`localX` near `-ceiling.widthMeters / 2`, where the ceiling portal starts sliding open
         * left -> right) so the user is naturally looking up at the opening edge when they crack
         * the last balloon and see the sky slowly open.
         */
        fun generateRoofOpeningSideBalloonAnchors(
            count: Int,
            ceiling: CeilingPlacement,
            floor: FloorPlacement,
            headPos: Vec3,
            seed: Int
        ): List<Vec3> {
            if (count <= 0) return emptyList()
            val rng = Random(seed)
            val fullW = ceiling.widthMeters.coerceAtLeast(1.5f)
            val halfW = fullW * 0.5f
            val usableHalfD = (ceiling.depthMeters * 0.5f - BALLOON_WALL_MARGIN_METERS).coerceAtLeast(0.65f)
            val yawRad = (ceiling.yawDegrees * PI / 180.0).toFloat()
            val cosY = cos(yawRad)
            val sinY = sin(yawRad)

            // Opening edge is localX = -halfW; cluster balloons strictly along that opening side
            val xMin = -halfW + BALLOON_WALL_MARGIN_METERS
            val xMax = maxOf(xMin + 0.10f, minOf(xMin + 0.90f, -halfW + fullW * 0.36f))

            // High up near the ceiling opening seam so popping them draws gaze upward to the roof
            val maxY = (ceiling.heightMeters - 0.36f).coerceAtLeast(floor.yMeters + 1.30f)
            val minY = minOf(
                maxY - 0.08f,
                maxOf(ceiling.heightMeters - 0.82f, floor.yMeters + 1.25f, headPos.y + 0.14f)
            )

            // Bias Z band slightly toward user's ceiling-local Z in long rooms so all balloons stay in view
            val dxHead = headPos.x - ceiling.centerXMeters
            val dzHead = headPos.z - ceiling.centerZMeters
            val headLocalZ = (dxHead * sinY + dzHead * cosY).coerceIn(-usableHalfD * 0.45f, usableHalfD * 0.45f)
            val zHalfSpan = minOf(usableHalfD * 0.82f, 1.45f)
            val zStart = (headLocalZ - zHalfSpan).coerceAtLeast(-usableHalfD)
            val zEnd = (headLocalZ + zHalfSpan).coerceAtMost(usableHalfD)

            val placed = ArrayList<Vec3>(count)
            for (i in 0 until count) {
                val frac = if (count == 1) 0.5f else i.toFloat() / (count - 1).toFloat()
                val zJitter = (rng.nextFloat() - 0.5f) * 0.24f
                val localZ = (zStart + (zEnd - zStart) * frac + zJitter).coerceIn(-usableHalfD, usableHalfD)
                val xFrac = ((i % 3) * 0.38f + rng.nextFloat() * 0.24f).coerceIn(0f, 1f)
                val localX = xMin + (xMax - xMin) * xFrac

                val rawX = ceiling.centerXMeters + localX * cosY + localZ * sinY
                val rawZ = ceiling.centerZMeters - localX * sinY + localZ * cosY
                val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                    x = rawX,
                    z = rawZ,
                    ceiling = ceiling,
                    wallMarginMeters = BALLOON_WALL_MARGIN_METERS
                )

                val yFrac = ((i % 2) * 0.45f + rng.nextFloat() * 0.50f).coerceIn(0f, 1f)
                val y = minY + (maxY - minY) * yFrac
                placed.add(Vec3(clampedX, y, clampedZ))
            }
            return placed
        }

        /**
         * Computes the 3D anchor for the directional Chinese sign right beneath the **starting
         * roof opening side** (`localX` near `-ceiling.widthMeters / 2`), aligned along the room
         * depth with the user so they look straight up at the exact edge where the sky opens.
         */
        fun computeRoofOpeningSignAnchor(
            ceiling: CeilingPlacement,
            floor: FloorPlacement,
            headPos: Vec3,
            dropBelowCeilingMeters: Float = 0.46f
        ): Vec3 {
            val fullW = ceiling.widthMeters.coerceAtLeast(1.5f)
            val halfW = fullW * 0.5f
            val usableHalfD = (ceiling.depthMeters * 0.5f - BALLOON_WALL_MARGIN_METERS).coerceAtLeast(0.55f)
            val yawRad = (ceiling.yawDegrees * PI / 180.0).toFloat()
            val cosY = cos(yawRad)
            val sinY = sin(yawRad)

            val localX = -halfW + minOf(0.75f, maxOf(BALLOON_WALL_MARGIN_METERS, fullW * 0.22f))
            val dxHead = headPos.x - ceiling.centerXMeters
            val dzHead = headPos.z - ceiling.centerZMeters
            val localZ = (dxHead * sinY + dzHead * cosY).coerceIn(-usableHalfD, usableHalfD)

            val rawX = ceiling.centerXMeters + localX * cosY + localZ * sinY
            val rawZ = ceiling.centerZMeters - localX * sinY + localZ * cosY
            val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                x = rawX,
                z = rawZ,
                ceiling = ceiling,
                wallMarginMeters = BALLOON_WALL_MARGIN_METERS
            )
            val minY = floor.yMeters + 1.45f
            val maxY = maxOf(minY, ceiling.heightMeters - 0.30f)
            val y = (ceiling.heightMeters - dropBelowCeilingMeters).coerceIn(minY, maxY)
            return Vec3(clampedX, y, clampedZ)
        }
    }
}
