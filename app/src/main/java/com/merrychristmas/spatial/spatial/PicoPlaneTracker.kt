package com.merrychristmas.spatial.spatial

import android.util.Log
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.sense.base.AnchorUpdate
import com.pico.spatial.sense.base.SemanticLabelType
import com.pico.spatial.sense.base.TrackingState
import com.pico.spatial.sense.plane.PlaneAnchor
import com.pico.spatial.sense.plane.PlaneOrientation
import com.pico.spatial.sense.plane.PlaneTrackingManager
import com.pico.spatial.sense.world.WorldTrackingManager
import com.pico.spatial.sense.world.WorldTrackingResult
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch

/**
 * Snapshot of currently resolved real-world ceiling and floor surfaces from [PlaneTrackingManager].
 */
data class RoomSurfaceSnapshot(
    val ceilingY: Float?,
    val ceilingSpanX: Float?,
    val ceilingSpanZ: Float?,
    val floorY: Float?,
    val planeCount: Int
)

/**
 * Wraps PICO OS 6 `PlaneTrackingManager` and `WorldTrackingManager` for Full Space Mixed Reality.
 *
 * Must only be started inside a Full Space `Stage` after `com.picovr.permission.SPATIAL_DATA`
 * has been granted. All SDK calls are guarded so unavailable or paused tracking degrades cleanly
 * to the manual fallback surface provider.
 */
class PicoPlaneTracker(
    private val scope: CoroutineScope,
    private val headYProvider: () -> Float,
    private val onSurfaceSnapshot: (RoomSurfaceSnapshot) -> Unit
) {
    private val planes = ConcurrentHashMap<UUID, ObservedPlane>()
    private var collectorJob: Job? = null
    private var started: Boolean = false

    fun start() {
        if (started) return
        started = true

        // Follow PICO SDK recommended sequence: subscribe to anchorUpdates() first,
        // then start PlaneTrackingManager, then load initial snapshot.
        collectorJob = scope.launch(Dispatchers.Default) {
            PlaneTrackingManager.anchorUpdates()
                .catch { error ->
                    Log.w(TAG, "PlaneTrackingManager flow ended: ${error.message}")
                }
                .collect { update ->
                    when (update.event) {
                        AnchorUpdate.Event.ADDED,
                        AnchorUpdate.Event.UPDATED,
                        AnchorUpdate.Event.LOADED -> {
                            planes[update.anchor.anchorUUID] = update.anchor.toObservedPlane()
                            publishSnapshot()
                        }

                        AnchorUpdate.Event.REMOVED -> {
                            planes.remove(update.anchor.anchorUUID)
                            publishSnapshot()
                        }

                        AnchorUpdate.Event.UNKNOWN -> Unit
                    }
                }
        }

        scope.launch(Dispatchers.Default) {
            runCatching {
                PlaneTrackingManager.start()
                if (PlaneTrackingManager.state == TrackingState.RUNNING) {
                    val initialAnchors = PlaneTrackingManager.loadAllAnchors()
                    initialAnchors.forEach { anchor ->
                        planes[anchor.anchorUUID] = anchor.toObservedPlane()
                    }
                    publishSnapshot()
                }
            }.onFailure { error ->
                Log.w(TAG, "PlaneTrackingManager start failed; using manual fallback: ${error.message}")
            }
        }
    }

    fun stop() {
        if (!started) return
        started = false
        collectorJob?.cancel()
        collectorJob = null
        planes.clear()
        runCatching { PlaneTrackingManager.stop() }
    }

    /**
     * Best-effort creation of a persistent world anchor for the planted Christmas tree.
     * Returns the created anchor UUID or null if world tracking is unavailable.
     */
    suspend fun tryCreateTreeWorldAnchor(position: Vector3): UUID? {
        return runCatching {
            when (val result = WorldTrackingManager.createAnchor(position, EulerAngles(0f, 0f, 0f), "merry_christmas_tree")) {
                is WorldTrackingResult.Success -> result.data?.anchorUUID
                is WorldTrackingResult.Error -> {
                    Log.d(TAG, "World anchor skipped: ${result.errorMessage}")
                    null
                }
            }
        }.getOrNull()
    }

    private fun publishSnapshot() {
        val currentHeadY = headYProvider()
        val snapshotPlanes = planes.values.toList()
        val ceiling = DefaultRoomSurfaceProvider.selectBestCeilingPlane(snapshotPlanes, currentHeadY)
        val floor = DefaultRoomSurfaceProvider.selectBestFloorOrTablePlane(snapshotPlanes, currentHeadY)
        onSurfaceSnapshot(
            RoomSurfaceSnapshot(
                ceilingY = ceiling?.yMeters,
                ceilingSpanX = ceiling?.widthMeters,
                ceilingSpanZ = ceiling?.depthMeters,
                floorY = floor?.yMeters,
                planeCount = snapshotPlanes.size
            )
        )
    }

    private fun PlaneAnchor.toObservedPlane(): ObservedPlane {
        val kind = when (semantics) {
            SemanticLabelType.CEILING -> PlaneKind.CEILING
            SemanticLabelType.FLOOR -> PlaneKind.FLOOR
            SemanticLabelType.TABLE -> PlaneKind.TABLE
            else -> when (planeOrientation) {
                PlaneOrientation.HORIZONTAL_DOWNWARD -> PlaneKind.HORIZONTAL_DOWNWARD
                PlaneOrientation.HORIZONTAL_UPWARD -> PlaneKind.HORIZONTAL_UPWARD
                else -> PlaneKind.OTHER
            }
        }
        return ObservedPlane(
            id = anchorUUID.toString(),
            yMeters = transform.position.y,
            widthMeters = boundingBoxSize.x,
            depthMeters = boundingBoxSize.y,
            kind = kind
        )
    }

    companion object {
        private const val TAG = "PicoPlaneTracker"
    }
}
