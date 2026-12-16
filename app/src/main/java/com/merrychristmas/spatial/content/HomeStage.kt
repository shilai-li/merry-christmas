package com.merrychristmas.spatial.content

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.util.Log
import androidx.core.app.ActivityCompat
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.merrychristmas.spatial.audio.HolidaySoundEngine
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.SurfaceSource
import com.merrychristmas.spatial.model.TreeTheme
import java.util.concurrent.atomic.AtomicReference
import com.merrychristmas.spatial.scene.ChristmasSceneController
import com.merrychristmas.spatial.scene.GlbSpatialAssetRenderer
import com.merrychristmas.spatial.spatial.PICO_SPATIAL_DATA_PERMISSION
import com.merrychristmas.spatial.spatial.PicoPlaneTracker
import com.merrychristmas.spatial.spatial.TwoHandGestureDetector
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.ui.ControlPanelStateHolder
import com.merrychristmas.spatial.ui.RitualControlCallbacks
import com.pico.spatial.core.ecs.AttachmentPanelComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.tracking.controller.ControllerTrackingProvider
import com.pico.spatial.tracking.hand.HandJoint
import com.pico.spatial.tracking.hand.HandTrackingProvider
import com.pico.spatial.tracking.hmd.HMDTrackingProvider
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.ButtonDefaults
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.attachmentPanelComponent
import com.pico.spatial.ui.foundation.gesture.TargetEntity
import com.pico.spatial.ui.foundation.gesture.detectSpatialDragGesture
import com.pico.spatial.ui.foundation.gesture.detectSpatialTapGesture
import com.pico.spatial.ui.platform.containers.LocalSpatialNavigator
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val TAG = "HomeStage"
private const val REQUEST_CODE_SPATIAL_DATA = 1225
private const val FRAME_STEP_DELAY_MS = 16L
private const val DRAG_FULL_OPEN_PIXELS = 420f

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

/**
 * Root Full Space (`StageStyle.Mixed`) composable orchestrating:
 * - Runtime `com.picovr.permission.SPATIAL_DATA` permission & `PlaneTrackingManager` ceiling/floor
 *   detection with automatic manual height/position fallback (`headY + 1.20 m` / `headY - 1.45 m`).
 * - Two-hand horizontal push-apart ceiling gesture (`HandTrackingProvider` + `ControllerTrackingProvider`),
 *   direct ceiling pinch-drag, and tap-sky / tap-tree replayable interactions.
 * - Pre-allocated 3-Act ECS scene (`ChristmasSceneController`) driven at ~60 Hz without Compose
 *   recomposition storms.
 * - Compact hideable 2D `Planar` control panel (`ControlPanelWindow`) for clean video recording.
 */
@Composable
fun HomeStage() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val spatialNavigator = LocalSpatialNavigator.current

    val engine = remember { RitualEngine() }
    val assetRenderer = remember(context) { GlbSpatialAssetRenderer(context.assets) }
    val sceneController = remember(assetRenderer) { ChristmasSceneController(assetRenderer) }
    val soundEngine = remember(context) { HolidaySoundEngine(context, scope) }
    val twoHandDetector = remember { TwoHandGestureDetector() }

    val hmdProvider = remember { HMDTrackingProvider() }
    val handProvider = remember { HandTrackingProvider() }
    val controllerProvider = remember { ControllerTrackingProvider() }

    // Thread-safe non-Compose holder for high-frequency HMD head pose updates
    val latestHeadPoseRef = remember {
        AtomicReference(Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f))
    }
    var hudHidden by remember { mutableStateOf(false) }
    var permissionGranted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, PICO_SPATIAL_DATA_PERMISSION) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val planeTracker = remember(scope) {
        PicoPlaneTracker(
            scope = scope,
            headPoseProvider = { latestHeadPoseRef.get() },
            onSurfaceSnapshot = { snapshot ->
                engine.updateRoomSurfaceSnapshot(snapshot)
            }
        )
    }

    // Request SPATIAL_DATA runtime permission once via ActivityCompat (per PICO OS 6 docs)
    // and start PlaneTrackingManager automatically as soon as granted.
    LaunchedEffect(Unit) {
        engine.setSpatialDataPermissionGranted(permissionGranted)
        if (permissionGranted) {
            planeTracker.start()
        } else {
            val activity = context.findActivity()
            if (activity != null) {
                runCatching {
                    ActivityCompat.requestPermissions(
                        activity,
                        arrayOf(PICO_SPATIAL_DATA_PERMISSION),
                        REQUEST_CODE_SPATIAL_DATA
                    )
                }.onFailure { err ->
                    Log.w(TAG, "SPATIAL_DATA permission request skipped; using manual fallback: ${err.message}")
                }
                // Check for up to 30s while user responds to the system permission dialog
                repeat(60) {
                    delay(500L)
                    val grantedNow = ContextCompat.checkSelfPermission(
                        context,
                        PICO_SPATIAL_DATA_PERMISSION
                    ) == PackageManager.PERMISSION_GRANTED
                    if (grantedNow) {
                        permissionGranted = true
                        engine.setSpatialDataPermissionGranted(true)
                        planeTracker.start()
                        return@LaunchedEffect
                    }
                }
            }
        }
    }

    // Register callbacks for the compact hideable Planar control panel
    val controlCallbacks = remember(engine, soundEngine, planeTracker) {
        object : RitualControlCallbacks {
            private fun publishNow() {
                ControlPanelStateHolder.publish(engine.snapshotUiState())
            }

            override fun onCeilingOpenChanged(progress: Float) {
                engine.setTargetCeilingOpen(progress)
                publishNow()
            }

            override fun onSelectSkyTheme(theme: SkyTheme) {
                engine.selectSkyTheme(theme)
                publishNow()
            }

            override fun onSelectTreeTheme(theme: TreeTheme) {
                engine.selectTreeTheme(theme)
                publishNow()
            }

            override fun onCeilingHeightOverrideChanged(heightMeters: Float) {
                engine.setManualCeilingHeightOverride(heightMeters)
                publishNow()
            }

            override fun onRefreshRoomCapture() {
                engine.setManualCeilingHeightOverride(null)
                engine.reanchorTreeToUser()
                if (permissionGranted) {
                    planeTracker.refresh()
                }
                publishNow()
            }

            override fun onTreeDistanceChanged(distanceMeters: Float) {
                engine.setManualTreeDistance(distanceMeters)
                publishNow()
            }

            override fun onToggleSnow(enabled: Boolean) {
                engine.setSnowEnabled(enabled)
                publishNow()
            }

            override fun onToggleStarlightShafts(enabled: Boolean) {
                engine.setStarlightShaftsEnabled(enabled)
                publishNow()
            }

            override fun onToggleSeamGuide(visible: Boolean) {
                engine.setSeamGuideVisible(visible)
                publishNow()
            }

            override fun onToggleAudio(enabled: Boolean) {
                engine.setAudioEnabled(enabled)
                soundEngine.enabled = enabled
                publishNow()
            }

            override fun onToggleHudHidden(hidden: Boolean) {
                engine.setHudHidden(hidden)
                hudHidden = hidden
                publishNow()
            }

            override fun onTriggerSnowFlurry() {
                engine.triggerSnowFlurry(1.0f)
                publishNow()
            }

            override fun onReplayTreeGrowth() {
                engine.replayTreeGrowth()
                publishNow()
            }

            override fun onReplayRitual() {
                engine.replayFullRitual()
                publishNow()
            }
        }
    }

    // Manage Planar control panel visibility (closed cleanly when hudHidden == true for video capture)
    LaunchedEffect(hudHidden) {
        if (hudHidden) {
            spatialNavigator.closeWindowContainer(
                id = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_ID,
                tag = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_TAG
            )
        } else {
            spatialNavigator.openWindowContainer(
                id = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_ID,
                tag = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_TAG
            )
        }
    }

    // Discreet peripheral restore pill shown ONLY while the Planar control panel is hidden
    val restoreHudAttachment = attachmentPanelComponent {
        Button(
            onClick = { controlCallbacks.onToggleHudHidden(false) },
            colors = ButtonDefaults.buttonColors(
                containerColor = Color(0x660D1322),
                contentColor = Color(0xCCFFFFFF)
            ),
            shape = RoundedCornerShape(999.dp),
            modifier = Modifier
                .background(Color.Transparent)
                .padding(4.dp)
        ) {
            Text(text = "Show Controls", fontSize = 14.sp)
        }
    }
    val restoreHudEntity = remember {
        Entity().apply {
            setName("restore_hud_chip")
            components.set(TransformComponent().apply {
                setPosition(Vector3(-0.92f, 0.78f, -1.40f))
                setEulerAngles(EulerAngles(0f, 24f, 0f))
            })
            components.set(restoreHudAttachment)
            enabled = false
        }
    }

    LaunchedEffect(hudHidden) {
        restoreHudEntity.enabled = hudHidden
    }

    // Tracking providers + cleanup lifecycle
    DisposableEffect(Unit) {
        ControlPanelStateHolder.callbacks = controlCallbacks

        runCatching { hmdProvider.start() }
        runCatching { handProvider.start() }
        runCatching { controllerProvider.start() }

        val hmdJob = scope.launch(Dispatchers.Default) {
            hmdProvider.dataFlow.collect { data ->
                val p = data.hmdPose.position
                if (p.x.isFinite() && p.y.isFinite() && p.z.isFinite() &&
                    abs(p.y) < RitualEngine.MAX_VALID_STAGE_COORD_METERS
                ) {
                    val headVec = Vec3(p.x, p.y, p.z)
                    latestHeadPoseRef.set(headVec)
                    val fwd = data.hmdPose.rotation.rotateVector(Vector3(0f, 0f, -1f))
                    val horizLen = hypot(fwd.x, fwd.z)
                    val fwdX = if (horizLen > 0.15f) fwd.x / horizLen else null
                    val fwdZ = if (horizLen > 0.15f) fwd.z / horizLen else null
                    engine.updateHeadPose(p.x, p.y, p.z, fwdX, fwdZ)
                    planeTracker.onHeadPoseUpdated(headVec)
                }
            }
        }

        val handsActiveTimestamp = AtomicReference(0L)
        val handJob = scope.launch(Dispatchers.Default) {
            handProvider.dataFlow.collect { data ->
                val leftPalm = data.left?.let { runCatching { it[HandJoint.Index.PALM].position }.getOrNull() }
                val rightPalm = data.right?.let { runCatching { it[HandJoint.Index.PALM].position }.getOrNull() }
                if (leftPalm != null && rightPalm != null) {
                    handsActiveTimestamp.set(System.currentTimeMillis())
                    val pinchBoost = (data.leftPinch?.pinchValue ?: 0f) > 0.55f ||
                        (data.rightPinch?.pinchValue ?: 0f) > 0.55f
                    val gesture = twoHandDetector.update(
                        headY = latestHeadPoseRef.get().y,
                        leftX = leftPalm.x,
                        leftY = leftPalm.y,
                        leftZ = leftPalm.z,
                        rightX = rightPalm.x,
                        rightY = rightPalm.y,
                        rightZ = rightPalm.z,
                        pinchBoost = pinchBoost
                    )
                    if (gesture.separationDeltaMeters != 0f) {
                        engine.applyTwoHandSpreadDelta(gesture.separationDeltaMeters)
                    } else if (gesture.justReleased) {
                        engine.onCeilingGestureReleased(gesture.lastDirectionOpening)
                    }
                }
            }
        }

        val controllerJob = scope.launch(Dispatchers.Default) {
            controllerProvider.dataFlow.collect { data ->
                // Fall back to dual-controller spread only when bare hands are not actively tracked
                if (System.currentTimeMillis() - handsActiveTimestamp.get() < 450L) return@collect
                val leftPos = data.left?.position?.takeIf { it != Vector3.ZERO }
                val rightPos = data.right?.position?.takeIf { it != Vector3.ZERO }
                val gesture = twoHandDetector.update(
                    headY = latestHeadPoseRef.get().y,
                    leftX = leftPos?.x,
                    leftY = leftPos?.y,
                    leftZ = leftPos?.z,
                    rightX = rightPos?.x,
                    rightY = rightPos?.y,
                    rightZ = rightPos?.z,
                    pinchBoost = false
                )
                if (gesture.separationDeltaMeters != 0f) {
                    engine.applyTwoHandSpreadDelta(gesture.separationDeltaMeters)
                } else if (gesture.justReleased) {
                    engine.onCeilingGestureReleased(gesture.lastDirectionOpening)
                }
            }
        }

        onDispose {
            hmdJob.cancel()
            handJob.cancel()
            controllerJob.cancel()
            runCatching { hmdProvider.stop() }
            runCatching { handProvider.stop() }
            runCatching { controllerProvider.stop() }
            planeTracker.stop()
            ControlPanelStateHolder.clearCallbacks(controlCallbacks)
            spatialNavigator.closeWindowContainer(
                id = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_ID,
                tag = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_TAG
            )
            runCatching { restoreHudEntity.destroy(true) }
            sceneController.release()
            soundEngine.release()
        }
    }

    // Load authored Blender .glb assets asynchronously off the initial frame
    LaunchedEffect(sceneController) {
        sceneController.loadAuthoredAssetsAsync()
    }

    // Smooth ~60 Hz ECS animation loop (no per-frame Compose recomposition!)
    LaunchedEffect(sceneController) {
        var lastNanos = System.nanoTime()
        var lastPublishedOpenPct = -1
        var lastPublishedGrowthPct = -1
        var lastPublishedAct: RitualAct? = null
        var lastPublishedSky: SkyTheme? = null
        var lastPublishedTree: TreeTheme? = null
        var lastPublishedCeilingCm = -1
        var lastPublishedCeilingWidthCm = -1
        var lastPublishedCeilingDepthCm = -1
        var lastPublishedFloorCm = -1
        var lastPublishedDistCm = -1
        var lastPublishedCeilingSource: SurfaceSource? = null
        var lastPublishedFloorSource: SurfaceSource? = null
        var lastPublishedSnow: Boolean? = null
        var lastPublishedShafts: Boolean? = null
        var lastPublishedSeam: Boolean? = null
        var lastPublishedAudio: Boolean? = null
        var lastPublishedHud: Boolean? = null
        var lastPublishedPermission: Boolean? = null
        var lastPublishedPlanes = -1
        var anchoredTreeForRun = false

        while (isActive) {
            val now = System.nanoTime()
            val dt = ((now - lastNanos) / 1_000_000_000f).coerceIn(0.001f, RitualEngine.MAX_DT_SECONDS)
            lastNanos = now

            val cues = engine.step(dt)
            cues.forEach { soundEngine.play(it) }

            // Best-effort WorldTrackingManager anchor once star-seed lands in Act 3
            if (engine.act == RitualAct.ACT3_TREE_BLOOM && !anchoredTreeForRun && permissionGranted) {
                anchoredTreeForRun = true
                val fp = engine.floorPlacement
                scope.launch(Dispatchers.Default) {
                    planeTracker.tryCreateTreeWorldAnchor(Vector3(fp.xMeters, fp.yMeters, fp.zMeters))
                }
            } else if (engine.act == RitualAct.ACT1_CEILING_SKY) {
                anchoredTreeForRun = false
            }

            withContext(Dispatchers.Main.immediate) {
                sceneController.syncFrame(engine, dt)
            }

            // Publish quantized state updates to Planar UI whenever any discrete or visible field changes
            val snap = engine.snapshotUiState()
            val openPct = (snap.ceilingOpenProgress * 100f).roundToInt()
            val growthPct = (snap.treeGrowthProgress * 100f).roundToInt()
            val ceilingCm = (snap.ceilingPlacement.heightMeters * 100f).roundToInt()
            val ceilingWidthCm = (snap.ceilingPlacement.widthMeters * 100f).roundToInt()
            val ceilingDepthCm = (snap.ceilingPlacement.depthMeters * 100f).roundToInt()
            val floorCm = (snap.floorPlacement.yMeters * 100f).roundToInt()
            val distCm = (snap.treeDistanceMeters * 100f).roundToInt()

            if (openPct != lastPublishedOpenPct ||
                growthPct != lastPublishedGrowthPct ||
                snap.act != lastPublishedAct ||
                snap.skyTheme != lastPublishedSky ||
                snap.treeTheme != lastPublishedTree ||
                ceilingCm != lastPublishedCeilingCm ||
                ceilingWidthCm != lastPublishedCeilingWidthCm ||
                ceilingDepthCm != lastPublishedCeilingDepthCm ||
                floorCm != lastPublishedFloorCm ||
                distCm != lastPublishedDistCm ||
                snap.ceilingPlacement.source != lastPublishedCeilingSource ||
                snap.floorPlacement.source != lastPublishedFloorSource ||
                snap.snowEnabled != lastPublishedSnow ||
                snap.starlightShaftsEnabled != lastPublishedShafts ||
                snap.seamGuideVisible != lastPublishedSeam ||
                snap.audioEnabled != lastPublishedAudio ||
                snap.hudHidden != lastPublishedHud ||
                snap.spatialDataPermissionGranted != lastPublishedPermission ||
                snap.detectedPlaneCount != lastPublishedPlanes
            ) {
                lastPublishedOpenPct = openPct
                lastPublishedGrowthPct = growthPct
                lastPublishedAct = snap.act
                lastPublishedSky = snap.skyTheme
                lastPublishedTree = snap.treeTheme
                lastPublishedCeilingCm = ceilingCm
                lastPublishedCeilingWidthCm = ceilingWidthCm
                lastPublishedCeilingDepthCm = ceilingDepthCm
                lastPublishedFloorCm = floorCm
                lastPublishedDistCm = distCm
                lastPublishedCeilingSource = snap.ceilingPlacement.source
                lastPublishedFloorSource = snap.floorPlacement.source
                lastPublishedSnow = snap.snowEnabled
                lastPublishedShafts = snap.starlightShaftsEnabled
                lastPublishedSeam = snap.seamGuideVisible
                lastPublishedAudio = snap.audioEnabled
                lastPublishedHud = snap.hudHidden
                lastPublishedPermission = snap.spatialDataPermissionGranted
                lastPublishedPlanes = snap.detectedPlaneCount
                ControlPanelStateHolder.publish(snap)
            }

            delay(FRAME_STEP_DELAY_MS)
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        SpatialView(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(sceneController) {
                    detectSpatialTapGesture(
                        context = context,
                        targetedToEntity = TargetEntity.any()
                    ) { tap ->
                        when (tap.targetEntity?.getName()) {
                            ChristmasSceneController.ENTITY_CEILING_INTERACT -> {
                                if (engine.ceilingOpen < 0.15f) {
                                    engine.setTargetCeilingOpen(1f)
                                } else {
                                    engine.cycleSkyTheme()
                                }
                            }

                            ChristmasSceneController.ENTITY_TREE_INTERACT -> {
                                engine.onTreeTapped()
                            }
                        }
                    }
                }
                .pointerInput(sceneController) {
                    var lastDragOpening = true
                    var dragSign = 1f
                    detectSpatialDragGesture(
                        context = context,
                        targetedToEntity = TargetEntity.hit(sceneController.ceilingInteractEntity),
                        onDragStart = { _, _ ->
                            dragSign = 0f
                        },
                        onDragEnd = {
                            engine.onCeilingGestureReleased(lastDragOpening)
                        },
                        onDrag = { drag ->
                            val dx = drag.dragAmount.x
                            if (abs(dx) > 0.5f) {
                                // When starting from closed, pulling either outward side breaks the seal cleanly
                                if (dragSign == 0f) {
                                    dragSign = if (engine.ceilingOpen < 0.06f) {
                                        if (dx >= 0f) 1f else -1f
                                    } else {
                                        1f
                                    }
                                }
                                val signedDelta = dx * dragSign
                                lastDragOpening = signedDelta > 0f
                                engine.applyCeilingSwipeDelta(signedDelta / DRAG_FULL_OPEN_PIXELS)
                            }
                        }
                    )
                },
            initial = { content, _ ->
                sceneController.buildBaseScene()
                content.addEntity(sceneController.sceneRoot)
                content.addEntity(restoreHudEntity)
            }
        )
    }
}
