package com.merrychristmas.spatial.spatial

import android.util.Log
import com.merrychristmas.spatial.model.SurfaceSource
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.sense.base.AnchorUpdate
import com.pico.spatial.sense.base.SemanticLabelType
import com.pico.spatial.sense.base.TrackingState
import com.pico.spatial.sense.mesh.MeshAnchor
import com.pico.spatial.sense.mesh.MeshTrackingManager
import com.pico.spatial.sense.plane.PlaneAnchor
import com.pico.spatial.sense.plane.PlaneOrientation
import com.pico.spatial.sense.plane.PlaneTrackingManager
import com.pico.spatial.sense.world.WorldTrackingManager
import com.pico.spatial.sense.world.WorldTrackingResult
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Wraps PICO OS 6 Room Capture sensing (`PlaneTrackingManager`, supplementary `MeshTrackingManager`,
 * and `WorldTrackingManager`) for Full Space Mixed Reality.
 *
 * Must only be started inside a Full Space `Stage` after `com.picovr.permission.SPATIAL_DATA`
 * has been granted. Extracts full 3D Stage-space poses (`center`, `yaw`, `width × depth`, and
 * polygon vertices) for `CEILING`, `WALL`, `FLOOR`, and `TABLE` Room Capture anchors, and degrades
 * cleanly to manual fallback if Room Capture data is unavailable.
 */
class PicoPlaneTracker(
    private val scope: CoroutineScope,
    private val headPoseProvider: () -> Vec3,
    private val onSurfaceSnapshot: (RoomSurfaceSnapshot) -> Unit
) {
    private val planes = ConcurrentHashMap<UUID, ObservedPlane>()
    private val ceilingMeshPointsByAnchor = ConcurrentHashMap<UUID, List<Vec3>>()
    private var planeCollectorJob: Job? = null
    private var meshCollectorJob: Job? = null
    private var started: Boolean = false
    private var meshRunning: Boolean = false
    @Volatile
    private var lastPublishedSnapshot: RoomSurfaceSnapshot? = null
    @Volatile
    private var lastSolvedHeadPose: Vec3? = null

    fun start() {
        if (started) return
        started = true

        // Follow PICO SDK recommended sequence: subscribe to anchorUpdates() first,
        // then start PlaneTrackingManager, then load initial Room Capture snapshot.
        planeCollectorJob = scope.launch(Dispatchers.Default) {
            PlaneTrackingManager.anchorUpdates()
                .catch { error ->
                    Log.w(TAG, "PlaneTrackingManager flow ended: ${error.message}")
                }
                .collect { update ->
                    when (update.event) {
                        AnchorUpdate.Event.ADDED,
                        AnchorUpdate.Event.UPDATED,
                        AnchorUpdate.Event.LOADED -> {
                            val previous = planes[update.anchor.anchorUUID]
                            val observed = update.anchor.toObservedPlane(update.event.name, previous)
                            planes[update.anchor.anchorUUID] = observed
                            publishSnapshot(force = update.event != AnchorUpdate.Event.UPDATED)
                        }

                        AnchorUpdate.Event.REMOVED -> {
                            planes.remove(update.anchor.anchorUUID)
                            publishSnapshot(force = true)
                        }

                        AnchorUpdate.Event.UNKNOWN -> Unit
                    }
                }
        }

        scope.launch(Dispatchers.Default) {
            startAndLoadPlanes()
            // Start supplementary MeshTrackingManager unless PlaneTrackingManager already
            // delivered an explicit semantic ROOM_CAPTURE_CEILING lock for this room.
            val current = computeCurrentSnapshot()
            if (current.ceiling?.source != SurfaceSource.ROOM_CAPTURE_CEILING) {
                startMeshSupplement()
            }
        }
    }

    /**
     * Notifies the tracker of HMD movement in Stage space. Re-solves the active room/story
     * whenever the user moves more than 0.35m horizontally or vertically (e.g. walking between
     * rooms or stairs) even if static Room Capture anchors do not re-emit.
     */
    fun onHeadPoseUpdated(head: Vec3) {
        if (!started || !head.isFinite()) return
        val prev = lastSolvedHeadPose
        val movedFar = prev == null ||
            hypot(head.x - prev.x, head.z - prev.z) > HEAD_RESOLVE_THRESHOLD_METERS ||
            abs(head.y - prev.y) > HEAD_RESOLVE_THRESHOLD_METERS
        if (!movedFar) return
        lastSolvedHeadPose = head
        scope.launch(Dispatchers.Default) {
            publishSnapshot(force = false)
            val current = computeCurrentSnapshot()
            if (!meshRunning && current.ceiling?.source != SurfaceSource.ROOM_CAPTURE_CEILING) {
                startMeshSupplement()
            }
        }
    }

    /**
     * Re-queries PICO OS 6 Room Capture plane & mesh anchors on demand (e.g. from the "Refresh Room"
     * button after scanning a room or walking into another room).
     */
    fun refresh() {
        scope.launch(Dispatchers.Default) {
            if (!started) {
                start()
                return@launch
            }
            Log.i(TAG, "Refreshing Room Capture anchors on user request")
            startAndLoadPlanes()
            val current = computeCurrentSnapshot()
            if (current.ceiling?.source != SurfaceSource.ROOM_CAPTURE_CEILING) {
                startMeshSupplement()
                loadAllMeshAnchors()
            }
        }
    }

    fun stop() {
        if (!started) return
        started = false
        planeCollectorJob?.cancel()
        planeCollectorJob = null
        stopMeshSupplement()
        planes.clear()
        ceilingMeshPointsByAnchor.clear()
        lastPublishedSnapshot = null
        lastSolvedHeadPose = null
        runCatching { PlaneTrackingManager.stop() }
    }

    /**
     * Best-effort creation of a persistent world anchor for the planted Christmas tree.
     * Returns the created anchor UUID or null if world tracking is unavailable.
     */
    suspend fun tryCreateTreeWorldAnchor(position: Vector3): UUID? {
        return runCatching {
            when (
                val result = WorldTrackingManager.createAnchor(
                    position,
                    EulerAngles(0f, 0f, 0f),
                    "merry_christmas_tree"
                )
            ) {
                is WorldTrackingResult.Success -> result.data?.anchorUUID
                is WorldTrackingResult.Error -> {
                    Log.d(TAG, "World anchor skipped: ${result.errorMessage}")
                    null
                }
            }
        }.getOrNull()
    }

    private suspend fun startAndLoadPlanes() {
        runCatching {
            if (PlaneTrackingManager.state != TrackingState.RUNNING) {
                PlaneTrackingManager.start()
            }
            // During Stage transition PlaneTrackingManager may briefly report PAUSED/INITIALIZED;
            // wait briefly until RUNNING before loading the initial snapshot.
            var attempts = 0
            while (PlaneTrackingManager.state != TrackingState.RUNNING && attempts < START_RETRY_ATTEMPTS) {
                delay(START_RETRY_DELAY_MS)
                attempts++
                if (PlaneTrackingManager.state == TrackingState.PAUSED ||
                    PlaneTrackingManager.state == TrackingState.STOPPED ||
                    PlaneTrackingManager.state == TrackingState.INITIALIZED
                ) {
                    runCatching { PlaneTrackingManager.start() }
                }
            }
            Log.i(TAG, "PlaneTrackingManager state=${PlaneTrackingManager.state} (attempts=$attempts)")
            if (PlaneTrackingManager.state == TrackingState.RUNNING) {
                val initialAnchors = PlaneTrackingManager.loadAllAnchors()
                Log.i(TAG, "PlaneTrackingManager.loadAllAnchors() returned ${initialAnchors.size} anchors")
                planes.clear()
                initialAnchors.forEach { anchor ->
                    planes[anchor.anchorUUID] = anchor.toObservedPlane("LOAD_ALL", null)
                }
                publishSnapshot(force = true)
            }
        }.onFailure { error ->
            Log.w(TAG, "PlaneTrackingManager start/load failed; using fallback: ${error.message}")
        }
    }

    private suspend fun startMeshSupplement() {
        if (meshRunning || !started) return
        meshRunning = true
        meshCollectorJob = scope.launch(Dispatchers.Default) {
            MeshTrackingManager.anchorUpdates()
                .catch { error ->
                    Log.w(TAG, "MeshTrackingManager flow ended: ${error.message}")
                }
                .collect { update ->
                    when (update.event) {
                        AnchorUpdate.Event.ADDED,
                        AnchorUpdate.Event.UPDATED,
                        AnchorUpdate.Event.LOADED -> {
                            recordMeshAnchor(update.anchor)
                            publishSnapshot()
                        }

                        AnchorUpdate.Event.REMOVED -> {
                            if (ceilingMeshPointsByAnchor.remove(update.anchor.anchorUUID) != null) {
                                publishSnapshot()
                            }
                        }

                        AnchorUpdate.Event.UNKNOWN -> Unit
                    }
                }
        }
        runCatching {
            if (MeshTrackingManager.state != TrackingState.RUNNING) {
                MeshTrackingManager.start()
            }
            Log.i(TAG, "MeshTrackingManager supplement state=${MeshTrackingManager.state}")
            loadAllMeshAnchors()
        }.onFailure { error ->
            Log.w(TAG, "MeshTrackingManager supplement unavailable: ${error.message}")
        }
    }

    private suspend fun loadAllMeshAnchors() {
        runCatching {
            if (MeshTrackingManager.state == TrackingState.RUNNING) {
                val meshAnchors = MeshTrackingManager.loadAllAnchors()
                Log.i(TAG, "MeshTrackingManager.loadAllAnchors() returned ${meshAnchors.size} mesh anchors")
                meshAnchors.forEach { recordMeshAnchor(it) }
                if (meshAnchors.isNotEmpty()) {
                    publishSnapshot()
                }
            }
        }
    }

    private fun stopMeshSupplement() {
        if (!meshRunning && meshCollectorJob == null) return
        meshRunning = false
        meshCollectorJob?.cancel()
        meshCollectorJob = null
        runCatching { MeshTrackingManager.stop() }
    }

    private fun recordMeshAnchor(anchor: MeshAnchor) {
        val verts = anchor.vertices
        val sems = anchor.semantics
        if (verts.isEmpty() || sems.isEmpty()) {
            ceilingMeshPointsByAnchor.remove(anchor.anchorUUID)
            return
        }
        val pos = anchor.transform.position
        val q = anchor.transform.quaternion
        val anchorPos = Vec3(pos.x, pos.y, pos.z)
        val anchorQuat = Quat4(q.x, q.y, q.z, q.w)

        // Downsample dense ceiling vertices to keep room-solving lightweight
        val count = minOf(verts.size, sems.size)
        val step = (count / 64).coerceAtLeast(1)
        val ceilingPts = ArrayList<Vec3>()
        var i = 0
        while (i < count) {
            if (sems[i] == SemanticLabelType.CEILING) {
                val lv = verts[i]
                val wv = anchorPos + anchorQuat.rotate(Vec3(lv.x, lv.y, lv.z))
                if (wv.isFinite()) {
                    ceilingPts.add(wv)
                }
            }
            i += step
        }
        if (ceilingPts.isNotEmpty()) {
            ceilingMeshPointsByAnchor[anchor.anchorUUID] = ceilingPts
        } else {
            ceilingMeshPointsByAnchor.remove(anchor.anchorUUID)
        }
    }

    private fun computeCurrentSnapshot(): RoomSurfaceSnapshot {
        val head = headPoseProvider()
        lastSolvedHeadPose = head
        val snapshotPlanes = planes.values.toList()
        val meshPts = if (ceilingMeshPointsByAnchor.isEmpty()) {
            emptyList()
        } else {
            ceilingMeshPointsByAnchor.values.flatten()
        }
        return DefaultRoomSurfaceProvider.solveRoomSurfaces(
            planes = snapshotPlanes,
            headY = head.y,
            headX = head.x,
            headZ = head.z,
            ceilingMeshPoints = meshPts
        )
    }

    private fun publishSnapshot(force: Boolean = false) {
        val snapshot = computeCurrentSnapshot()
        val prev = lastPublishedSnapshot
        if (!force && prev != null && snapshotsEquivalent(prev, snapshot)) {
            return
        }
        lastPublishedSnapshot = snapshot

        val c = snapshot.ceiling
        val f = snapshot.floor
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "RoomSnapshot planes=%d walls=%d ceiling=%s floor=%s",
                snapshot.planeCount,
                snapshot.wallCount,
                if (c != null) {
                    String.format(
                        Locale.US,
                        "[%s center=(%.2f,%.2f,%.2f) span=%.2fx%.2fm yaw=%.1fdeg]",
                        c.source.name,
                        c.centerXMeters,
                        c.heightMeters,
                        c.centerZMeters,
                        c.widthMeters,
                        c.depthMeters,
                        c.yawDegrees
                    )
                } else {
                    "null"
                },
                if (f != null) {
                    String.format(Locale.US, "[%s y=%.2fm]", f.source.name, f.yMeters)
                } else {
                    "null"
                }
            )
        )

        // Release MeshTrackingManager overhead only after an explicit ROOM_CAPTURE_CEILING plane
        // lock (keep MeshTrackingManager active under ROOM_CAPTURE_WALLS so rooms without a CEILING
        // plane anchor can still acquire real Spatial Mesh CEILING vertices).
        if (meshRunning && c?.source == SurfaceSource.ROOM_CAPTURE_CEILING) {
            Log.i(TAG, "Stopping MeshTrackingManager supplement after ROOM_CAPTURE_CEILING lock")
            stopMeshSupplement()
        }

        onSurfaceSnapshot(snapshot)
    }

    private fun snapshotsEquivalent(a: RoomSurfaceSnapshot, b: RoomSurfaceSnapshot): Boolean {
        if (a.planeCount != b.planeCount || a.wallCount != b.wallCount) return false
        val ca = a.ceiling
        val cb = b.ceiling
        if ((ca == null) != (cb == null)) return false
        if (ca != null && cb != null) {
            if (ca.source != cb.source) return false
            if (kotlin.math.abs(ca.centerXMeters - cb.centerXMeters) > 0.01f) return false
            if (kotlin.math.abs(ca.heightMeters - cb.heightMeters) > 0.01f) return false
            if (kotlin.math.abs(ca.centerZMeters - cb.centerZMeters) > 0.01f) return false
            if (kotlin.math.abs(ca.widthMeters - cb.widthMeters) > 0.01f) return false
            if (kotlin.math.abs(ca.depthMeters - cb.depthMeters) > 0.01f) return false
            if (kotlin.math.abs(ca.yawDegrees - cb.yawDegrees) > 0.25f) return false
        }
        val fa = a.floor
        val fb = b.floor
        if ((fa == null) != (fb == null)) return false
        if (fa != null && fb != null) {
            if (fa.source != fb.source) return false
            if (kotlin.math.abs(fa.yMeters - fb.yMeters) > 0.01f) return false
        }
        return true
    }

    private fun PlaneAnchor.toObservedPlane(
        sourceEvent: String,
        previous: ObservedPlane?
    ): ObservedPlane {
        val kind = when {
            semantics == SemanticLabelType.CEILING && planeOrientation != PlaneOrientation.VERTICAL ->
                PlaneKind.CEILING
            semantics == SemanticLabelType.FLOOR && planeOrientation != PlaneOrientation.VERTICAL ->
                PlaneKind.FLOOR
            semantics == SemanticLabelType.WALL || semantics == SemanticLabelType.VIRTUAL_WALL ->
                PlaneKind.WALL
            semantics == SemanticLabelType.TABLE &&
                (planeOrientation == PlaneOrientation.HORIZONTAL_UPWARD ||
                    planeOrientation == PlaneOrientation.UNKNOWN_ORIENTATION) ->
                PlaneKind.TABLE
            planeOrientation == PlaneOrientation.HORIZONTAL_DOWNWARD ->
                PlaneKind.HORIZONTAL_DOWNWARD
            planeOrientation == PlaneOrientation.HORIZONTAL_UPWARD ->
                PlaneKind.HORIZONTAL_UPWARD
            planeOrientation == PlaneOrientation.VERTICAL ->
                PlaneKind.VERTICAL
            else -> PlaneKind.OTHER
        }
        val pos = transform.position
        val quat = transform.quaternion
        val localVerts = vertices.map { Vec3(it.x, it.y, it.z) }

        val observed = ObservedPlane.fromAnchorData(
            id = anchorUUID.toString(),
            position = Vec3(pos.x, pos.y, pos.z),
            rotation = Quat4(quat.x, quat.y, quat.z, quat.w),
            boundingBoxX = boundingBoxSize.x,
            boundingBoxY = boundingBoxSize.y,
            localVertices = localVerts,
            kind = kind
        )

        val shouldLog = previous == null ||
            sourceEvent != "UPDATED" ||
            previous.kind != observed.kind ||
            kotlin.math.abs(previous.centerX - observed.centerX) > 0.05f ||
            kotlin.math.abs(previous.yMeters - observed.yMeters) > 0.05f ||
            kotlin.math.abs(previous.centerZ - observed.centerZ) > 0.05f ||
            kotlin.math.abs(previous.widthMeters - observed.widthMeters) > 0.05f ||
            kotlin.math.abs(previous.depthMeters - observed.depthMeters) > 0.05f ||
            kotlin.math.abs(previous.yawDegrees - observed.yawDegrees) > 1.0f

        if (shouldLog) {
            val sampleVerts = localVerts.take(3).joinToString(",") {
                String.format(Locale.US, "(%.2f,%.2f,%.2f)", it.x, it.y, it.z)
            }
            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "PlaneAnchor[%s] id=%s sem=%s orient=%s rawPos=(%.2f,%.2f,%.2f) rawQuat=(%.3f,%.3f,%.3f,%.3f) bbox=(%.2f,%.2f) verts=%d[%s] -> resolved center=(%.2f,%.2f,%.2f) span=%.2fx%.2fm yaw=%.1fdeg y=[%.2f..%.2f]",
                    sourceEvent,
                    anchorUUID.toString().take(8),
                    semantics.name,
                    planeOrientation.name,
                    pos.x, pos.y, pos.z,
                    quat.x, quat.y, quat.z, quat.w,
                    boundingBoxSize.x, boundingBoxSize.y,
                    localVerts.size,
                    sampleVerts,
                    observed.centerX, observed.yMeters, observed.centerZ,
                    observed.widthMeters, observed.depthMeters,
                    observed.yawDegrees,
                    observed.minY, observed.maxY
                )
            )
        }
        return observed
    }

    companion object {
        private const val TAG = "PicoPlaneTracker"
        private const val HEAD_RESOLVE_THRESHOLD_METERS = 0.35f
        private const val START_RETRY_ATTEMPTS = 8
        private const val START_RETRY_DELAY_MS = 250L
    }
}
