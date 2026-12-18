package com.merrychristmas.spatial.content

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.util.Log
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.LifecycleOwner
import com.merrychristmas.spatial.audio.HolidaySoundEngine
import com.merrychristmas.spatial.audio.StoneCeilingCue
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.RitualAudioCue
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.scene.ChristmasSceneController
import com.merrychristmas.spatial.scene.GlbSpatialAssetRenderer
import com.merrychristmas.spatial.spatial.MAX_VALID_TRACKING_COORD_METERS
import com.merrychristmas.spatial.spatial.PICO_HAND_TRACKING_PERMISSION
import com.merrychristmas.spatial.spatial.PICO_SPATIAL_DATA_PERMISSION
import com.merrychristmas.spatial.spatial.PicoPlaneTracker
import com.merrychristmas.spatial.spatial.Quat4
import com.merrychristmas.spatial.spatial.SpatialRay
import com.merrychristmas.spatial.spatial.TwoHandGestureDetector
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.computeTreeReticleTarget
import com.merrychristmas.spatial.spatial.freshTrackingSampleOrNull
import com.merrychristmas.spatial.spatial.isWithinArmReach
import com.merrychristmas.spatial.spatial.projectHorizontalDragAlongAxis
import com.merrychristmas.spatial.ui.ControlPanelStateHolder
import com.merrychristmas.spatial.ui.IntroPromptMetrics
import com.merrychristmas.spatial.ui.IntroPromptPanel
import com.merrychristmas.spatial.ui.ReticlePromptMetrics
import com.merrychristmas.spatial.ui.ReticlePromptPanel
import com.merrychristmas.spatial.ui.RitualControlCallbacks
import com.merrychristmas.spatial.ui.TreeShowcaseDockMetrics
import com.merrychristmas.spatial.ui.TreeShowcaseDockPanel
import com.pico.spatial.core.ecs.AttachmentPanelComponent
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.tracking.DataProvider
import com.pico.spatial.tracking.controller.ControllerPose
import com.pico.spatial.tracking.controller.ControllerTrackingData
import com.pico.spatial.tracking.controller.ControllerTrackingProvider
import com.pico.spatial.tracking.hand.HandJoint
import com.pico.spatial.tracking.hand.HandTrackingData
import com.pico.spatial.tracking.hand.HandTrackingProvider
import com.pico.spatial.tracking.hmd.HMDTrackingData
import com.pico.spatial.tracking.hmd.HMDTrackingProvider
import com.pico.spatial.ui.foundation.content.AttachmentPanelStyle
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.panelSize
import com.pico.spatial.ui.foundation.gesture.TargetEntity
import com.pico.spatial.ui.foundation.gesture.detectSpatialDragGesture
import com.pico.spatial.ui.foundation.gesture.detectSpatialTapGesture
import com.pico.spatial.ui.platform.LengthUnit
import com.pico.spatial.ui.platform.LocalPhysicalLengthConverter
import com.pico.spatial.ui.platform.Material
import com.pico.spatial.ui.platform.MaterialHighlight
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val TAG = "HomeStage"
private const val REQUEST_CODE_SPATIAL_PERMISSIONS = 1225
private const val FRAME_STEP_DELAY_MS = 11L
private const val DRAG_FULL_OPEN_PIXELS = 840f
private const val CEILING_OPENED_SETTLE_THRESHOLD = 0.992f
private const val CEILING_CLOSED_SETTLE_THRESHOLD = 0.008f
private const val CEILING_TAP_CYCLE_MIN_OPEN = 0.15f
private const val HAND_SAMPLE_TIMEOUT_MS = 450L
private const val CONTROLLER_SAMPLE_TIMEOUT_MS = 600L
private const val HAND_GRANT_SETTLE_DELAY_MS = 150L
private const val HAND_RECOVERY_CHECK_DELAY_MS = 1_500L
private const val HAND_RECOVERY_RESTART_PAUSE_MS = 250L

private data class ControllerPoseSample(
    val position: Vec3,
    val rotation: Quat4
)

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

private fun Context.hasPermission(permission: String): Boolean =
    ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

private fun Vector3.isPlausibleTrackingPos(): Boolean {
    if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return false
    if (this == Vector3.ZERO) return false
    return abs(x) <= MAX_VALID_TRACKING_COORD_METERS &&
        abs(y) <= MAX_VALID_TRACKING_COORD_METERS &&
        abs(z) <= MAX_VALID_TRACKING_COORD_METERS
}

private fun extractControllerSample(pose: ControllerPose?): ControllerPoseSample? {
    if (pose == null) return null
    val p = pose.position
    if (!p.isPlausibleTrackingPos()) return null
    val r = pose.rotation
    val normSq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w
    if (!normSq.isFinite() || normSq < 0.25f) return null
    return ControllerPoseSample(
        position = Vec3(p.x, p.y, p.z),
        rotation = Quat4(r.x, r.y, r.z, r.w)
    )
}

/**
 * Root Full Space (`StageStyle.Mixed`) composable orchestrating the streamlined 3-phase
 * Mixed Reality Christmas sky & tree ritual:
 * 1. Clean closed room ceiling; swipe/drag left -> right (or tap `Open Sky`) to glide open the
 *    6K winter night sky, curved 3D aurora curtains, constellations, stars, and slow layered snow.
 * 2. Aim & tap the glowing floor reticle (or `Plant Tree`) to place the hero Nordmann fir.
 * 3. The Christmas tree blooms smoothly over 5.5 s and rests serenely beneath the open sky with
 *    replayable sky-tap, tree-tap, ceiling-swipe, and the compact Cloud Crystal showcase dock.
 */
@Composable
fun HomeStage() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val lengthConverter = LocalPhysicalLengthConverter.current

    val engine = remember { RitualEngine(skyOnlyMode = false) }
    val assetRenderer = remember(context) { GlbSpatialAssetRenderer(context.assets) }
    val sceneController = remember(assetRenderer, context, scope) {
        ChristmasSceneController(
            assetRenderer = assetRenderer,
            assetManager = context.assets,
            externalScope = scope
        )
    }
    val soundEngine = remember(context) { HolidaySoundEngine(context, scope) }
    val twoHandDetector = remember { TwoHandGestureDetector() }

    val hmdProvider = remember { HMDTrackingProvider() }
    val controllerProvider = remember { ControllerTrackingProvider() }
    // HandTrackingProvider is instantiated lazily inside DisposableEffect ONLY AFTER
    // com.picovr.permission.HAND_TRACKING is granted.
    val activeHandProviderRef = remember { AtomicReference<HandTrackingProvider?>(null) }
    val handPermissionGrantedAtLaunch = remember {
        context.hasPermission(PICO_HAND_TRACKING_PERMISSION)
    }

    // Lock-free non-Compose holders for high-frequency 60/90 Hz tracking samples + timestamps
    val latestHeadPoseRef = remember {
        AtomicReference(Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f))
    }
    val hasValidHeadPoseRef = remember { AtomicBoolean(false) }
    val latestHeadForward3DRef = remember { AtomicReference(Vec3(0f, 0f, -1f)) }
    val latestHeadForwardXZRef = remember { AtomicReference(Vec3(0f, 0f, -1f)) }
    val headPacketSeq = remember { AtomicLong(0L) }
    val latestRightAimRayRef = remember { AtomicReference<SpatialRay?>(null) }
    val latestRightControllerRayRef = remember { AtomicReference<SpatialRay?>(null) }
    val latestLeftPalmRef = remember { AtomicReference<Vec3?>(null) }
    val latestRightPalmRef = remember { AtomicReference<Vec3?>(null) }
    val latestHandPinchBoostRef = remember { AtomicBoolean(false) }
    val leftHandTimestampMs = remember { AtomicLong(0L) }
    val rightHandTimestampMs = remember { AtomicLong(0L) }
    val handPacketSeq = remember { AtomicLong(0L) }
    val latestLeftControllerRef = remember { AtomicReference<ControllerPoseSample?>(null) }
    val latestRightControllerRef = remember { AtomicReference<ControllerPoseSample?>(null) }
    val leftControllerTimestampMs = remember { AtomicLong(0L) }
    val rightControllerTimestampMs = remember { AtomicLong(0L) }
    val controllerPacketSeq = remember { AtomicLong(0L) }
    val handsActiveTimestamp = remember { AtomicLong(0L) }

    // Pause raised-hand swipe detector while a direct SpatialDragGesture is driving the ceiling
    val activeSpatialDragOnCeilingRef = remember { AtomicBoolean(false) }

    var permissionGranted by remember {
        mutableStateOf(context.hasPermission(PICO_SPATIAL_DATA_PERMISSION))
    }
    var handPermissionGranted by remember {
        mutableStateOf(handPermissionGrantedAtLaunch)
    }
    var handResumeKickNonce by remember { mutableIntStateOf(0) }

    val planeTracker = remember(scope) {
        PicoPlaneTracker(
            scope = scope,
            headPoseProvider = { latestHeadPoseRef.get() },
            onSurfaceSnapshot = { snapshot ->
                engine.updateRoomSurfaceSnapshot(snapshot)
            }
        )
    }

    fun syncPermissionsFromSystem(): Pair<Boolean, Boolean> {
        val spatialNow = context.hasPermission(PICO_SPATIAL_DATA_PERMISSION)
        val handNow = context.hasPermission(PICO_HAND_TRACKING_PERMISSION)
        if (spatialNow != permissionGranted) {
            permissionGranted = spatialNow
            engine.setSpatialDataPermissionGranted(spatialNow)
        }
        if (spatialNow) {
            planeTracker.start()
        }
        if (handNow != handPermissionGranted) {
            handPermissionGranted = handNow
        }
        return spatialNow to handNow
    }

    // Re-check runtime permissions immediately whenever the host Activity resumes
    DisposableEffect(context) {
        val lifecycleOwner = context.findActivity() as? LifecycleOwner
        if (lifecycleOwner == null) {
            onDispose {}
        } else {
            val observer = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_RESUME) {
                    val (_, handNow) = syncPermissionsFromSystem()
                    val activeProvider = activeHandProviderRef.get()
                    val state = runCatching { activeProvider?.state }.getOrNull()
                    if (handNow && handPacketSeq.get() == 0L && state != DataProvider.State.STARTED) {
                        handResumeKickNonce += 1
                    }
                }
            }
            lifecycleOwner.lifecycle.addObserver(observer)
            onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
        }
    }

    // Request SPATIAL_DATA + HAND_TRACKING together once on launch
    LaunchedEffect(Unit) {
        engine.setSpatialDataPermissionGranted(context.hasPermission(PICO_SPATIAL_DATA_PERMISSION))
        val (spatialNow, handNow) = syncPermissionsFromSystem()
        val missing = buildList {
            if (!spatialNow) add(PICO_SPATIAL_DATA_PERMISSION)
            if (!handNow) add(PICO_HAND_TRACKING_PERMISSION)
        }
        if (missing.isEmpty()) return@LaunchedEffect

        val activity = context.findActivity() ?: return@LaunchedEffect
        Log.i(TAG, "Requesting runtime permissions: ${missing.joinToString()}")
        runCatching {
            ActivityCompat.requestPermissions(
                activity,
                missing.toTypedArray(),
                REQUEST_CODE_SPATIAL_PERMISSIONS
            )
        }.onFailure { err ->
            Log.w(TAG, "Runtime permission request skipped; fallbacks active: ${err.message}")
        }
        repeat(60) {
            delay(500L)
            val (s, h) = syncPermissionsFromSystem()
            if (s && h) return@LaunchedEffect
        }
    }

    // Callbacks for the compact floating Cloud Crystal diegetic pills
    val controlCallbacks = remember(engine) {
        object : RitualControlCallbacks {
            private fun publishNow() {
                ControlPanelStateHolder.publish(engine.snapshotUiState())
            }

            override fun onOpenSky() {
                engine.setTargetCeilingOpen(1f)
                publishNow()
            }

            override fun onConfirmTreePlacement() {
                if (engine.confirmTreePlacement()) {
                    publishNow()
                }
            }

            override fun onCycleSkyTheme() {
                engine.cycleSkyTheme()
                publishNow()
            }

            override fun onTriggerSnowFlurry() {
                engine.triggerSnowFlurry(1f)
            }

            override fun onReplayRitual() {
                activeSpatialDragOnCeilingRef.set(false)
                twoHandDetector.reset()
                engine.replayFullRitual()
                publishNow()
            }
        }
    }

    // Native Cloud Crystal AttachmentPanel styles & exact physical meter scales
    val introPromptStyle = remember {
        AttachmentPanelStyle(
            backgroundMaterial = Material.Regular,
            cornerRadius = IntroPromptMetrics.CornerRadiusDp,
            highlight = MaterialHighlight.Automatic
        )
    }
    val reticlePromptStyle = remember {
        AttachmentPanelStyle(
            backgroundMaterial = Material.Regular,
            cornerRadius = ReticlePromptMetrics.CornerRadiusDp,
            highlight = MaterialHighlight.Automatic
        )
    }
    val showcaseDockStyle = remember {
        AttachmentPanelStyle(
            backgroundMaterial = Material.Regular,
            cornerRadius = TreeShowcaseDockMetrics.CornerRadiusDp,
            highlight = MaterialHighlight.Automatic
        )
    }
    val introPromptPanelSize = panelSize(
        IntroPromptMetrics.PanelWidthDp,
        IntroPromptMetrics.PanelHeightDp
    )
    val introPromptPhysicalScale = remember(lengthConverter) {
        val naturalWidthMeters = lengthConverter
            .dpToLength(IntroPromptMetrics.PanelWidthDp, LengthUnit.Meters)
            .takeIf { it.isFinite() }?.coerceAtLeast(0.10f) ?: 0.50f
        (IntroPromptMetrics.PHYSICAL_WIDTH_METERS / naturalWidthMeters).coerceIn(0.05f, 4.0f)
    }
    val reticlePromptPanelSize = panelSize(
        ReticlePromptMetrics.PanelWidthDp,
        ReticlePromptMetrics.PanelHeightDp
    )
    val reticlePromptPhysicalScale = remember(lengthConverter) {
        val naturalWidthMeters = lengthConverter
            .dpToLength(ReticlePromptMetrics.PanelWidthDp, LengthUnit.Meters)
            .takeIf { it.isFinite() }?.coerceAtLeast(0.10f) ?: 0.50f
        (ReticlePromptMetrics.PHYSICAL_WIDTH_METERS / naturalWidthMeters).coerceIn(0.05f, 4.0f)
    }
    val showcaseDockPanelSize = panelSize(
        TreeShowcaseDockMetrics.PanelWidthDp,
        TreeShowcaseDockMetrics.PanelHeightDp
    )
    val showcaseDockPhysicalScale = remember(lengthConverter) {
        val naturalWidthMeters = lengthConverter
            .dpToLength(TreeShowcaseDockMetrics.PanelWidthDp, LengthUnit.Meters)
            .takeIf { it.isFinite() }?.coerceAtLeast(0.10f) ?: 0.50f
        (TreeShowcaseDockMetrics.PHYSICAL_WIDTH_METERS / naturalWidthMeters).coerceIn(0.05f, 4.0f)
    }

    // Tracking providers + cleanup lifecycle
    DisposableEffect(Unit) {
        ControlPanelStateHolder.callbacks = controlCallbacks
        ControlPanelStateHolder.publish(engine.snapshotUiState())

        val hmdListener = DataProvider.DataListener<HMDTrackingData> { data ->
            runCatching {
                val p = data.hmdPose.position
                val r = data.hmdPose.rotation
                val qNormSq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w
                if (p.x.isFinite() && p.y.isFinite() && p.z.isFinite() &&
                    abs(p.y) < RitualEngine.MAX_VALID_STAGE_COORD_METERS &&
                    qNormSq.isFinite() && qNormSq > 0.25f
                ) {
                    latestHeadPoseRef.set(Vec3(p.x, p.y, p.z))
                    val fwd = r.rotateVector(Vector3(0f, 0f, -1f))
                    val fwdLen3 = sqrt(fwd.x * fwd.x + fwd.y * fwd.y + fwd.z * fwd.z)
                    if (fwdLen3.isFinite() && fwdLen3 > 0.1f) {
                        latestHeadForward3DRef.set(Vec3(fwd.x / fwdLen3, fwd.y / fwdLen3, fwd.z / fwdLen3))
                    }
                    val horizLen = hypot(fwd.x, fwd.z)
                    if (horizLen > 0.15f) {
                        latestHeadForwardXZRef.set(Vec3(fwd.x / horizLen, 0f, fwd.z / horizLen))
                    }
                    hasValidHeadPoseRef.set(true)
                    headPacketSeq.incrementAndGet()
                }
            }
        }
        val controllerListener = DataProvider.DataListener<ControllerTrackingData> { data ->
            runCatching {
                val nowMs = System.currentTimeMillis()
                val leftCtrl = extractControllerSample(data.left)
                val rightCtrl = extractControllerSample(data.right)
                latestLeftControllerRef.set(leftCtrl)
                latestRightControllerRef.set(rightCtrl)
                if (leftCtrl != null) leftControllerTimestampMs.set(nowMs)
                if (rightCtrl != null) rightControllerTimestampMs.set(nowMs)
                latestRightControllerRayRef.set(
                    rightCtrl?.let { ctrl ->
                        val dir = ctrl.rotation.rotate(Vec3(0f, 0f, -1f))
                        SpatialRay(origin = ctrl.position, direction = dir).takeIf { it.isValid() }
                    }
                )
                controllerPacketSeq.incrementAndGet()
            }
        }
        hmdProvider.addListener(hmdListener)
        controllerProvider.addListener(controllerListener)

        val hmdStart = runCatching { hmdProvider.start() }.getOrNull()
        val ctrlStart = runCatching { controllerProvider.start() }.getOrNull()
        Log.i(
            TAG,
            "Tracking providers started: hmd=(result=$hmdStart state=${runCatching { hmdProvider.state }.getOrNull()}) ctrl=(result=$ctrlStart state=${runCatching { controllerProvider.state }.getOrNull()})"
        )

        onDispose {
            runCatching { hmdProvider.removeListener(hmdListener) }
            runCatching { controllerProvider.removeListener(controllerListener) }
            runCatching { hmdProvider.stop() }
            runCatching { controllerProvider.stop() }
            planeTracker.stop()
            ControlPanelStateHolder.clearCallbacks(controlCallbacks)
            sceneController.release()
            soundEngine.updateCeilingSlideMotion(0f, 0f, false)
            soundEngine.release()
        }
    }

    // Instantiate & start HandTrackingProvider ONLY after com.picovr.permission.HAND_TRACKING is granted
    DisposableEffect(handPermissionGranted) {
        if (!handPermissionGranted) {
            activeHandProviderRef.set(null)
            latestLeftPalmRef.set(null)
            latestRightPalmRef.set(null)
            latestRightAimRayRef.set(null)
            leftHandTimestampMs.set(0L)
            rightHandTimestampMs.set(0L)
            Log.i(TAG, "HandTrackingProvider deferred until $PICO_HAND_TRACKING_PERMISSION is granted")
            onDispose {}
        } else {
            val provider = HandTrackingProvider()
            activeHandProviderRef.set(provider)
            val handListener = DataProvider.DataListener<HandTrackingData> { data ->
                runCatching {
                    val nowMs = System.currentTimeMillis()
                    val leftPalm = data.left
                        ?.let { runCatching { it[HandJoint.Index.PALM].position }.getOrNull() }
                        ?.takeIf { it.isPlausibleTrackingPos() }
                        ?.let { Vec3(it.x, it.y, it.z) }
                    val rightPalm = data.right
                        ?.let { runCatching { it[HandJoint.Index.PALM].position }.getOrNull() }
                        ?.takeIf { it.isPlausibleTrackingPos() }
                        ?.let { Vec3(it.x, it.y, it.z) }
                    latestLeftPalmRef.set(leftPalm)
                    latestRightPalmRef.set(rightPalm)
                    if (leftPalm != null) leftHandTimestampMs.set(nowMs)
                    if (rightPalm != null) rightHandTimestampMs.set(nowMs)
                    latestHandPinchBoostRef.set(
                        (data.leftPinch?.pinchValue ?: 0f) > 0.55f ||
                            (data.rightPinch?.pinchValue ?: 0f) > 0.55f
                    )

                    val rightAim = data.rightAim?.takeIf { it.isReady }
                    latestRightAimRayRef.set(
                        rightAim?.aimPose?.let { aim ->
                            val ap = aim.position
                            val dir = aim.rotation.rotateVector(Vector3(0f, 0f, -1f))
                            SpatialRay(
                                origin = Vec3(ap.x, ap.y, ap.z),
                                direction = Vec3(dir.x, dir.y, dir.z)
                            ).takeIf { it.isValid() }
                        }
                    )
                    if (leftPalm != null || rightPalm != null) {
                        handsActiveTimestamp.set(nowMs)
                    }
                    handPacketSeq.incrementAndGet()
                }
            }
            provider.addListener(handListener)

            var started = false
            val startJob = scope.launch(Dispatchers.Main.immediate) {
                if (!handPermissionGrantedAtLaunch) {
                    delay(HAND_GRANT_SETTLE_DELAY_MS)
                }
                val result = runCatching {
                    provider.start().also { started = true }
                }.onFailure { err ->
                    Log.w(TAG, "HandTrackingProvider.start() threw: ${err.message}")
                }.getOrNull()
                Log.i(
                    TAG,
                    "HandTrackingProvider start result=$result state=${runCatching { provider.state }.getOrNull()} support=${runCatching { provider.supportState }.getOrNull()}"
                )

                delay(HAND_RECOVERY_CHECK_DELAY_MS)
                val nowState = runCatching { provider.state }.getOrNull()
                val nowSupport = runCatching { provider.supportState }.getOrNull()
                val nowMs = System.currentTimeMillis()
                val controllersActive = (nowMs - leftControllerTimestampMs.get()) <= CONTROLLER_SAMPLE_TIMEOUT_MS ||
                    (nowMs - rightControllerTimestampMs.get()) <= CONTROLLER_SAMPLE_TIMEOUT_MS
                val needsRecovery = handPacketSeq.get() == 0L && (
                    nowState == DataProvider.State.STOPPED ||
                        nowState == DataProvider.State.CREATED ||
                        nowSupport == DataProvider.SupportState.WITHOUT_PERMISSION ||
                        (nowSupport == DataProvider.SupportState.DEVICE_NOT_SUPPORTED && !controllersActive)
                    )
                if (needsRecovery) {
                    if (started) {
                        runCatching { provider.stop() }
                        started = false
                    }
                    delay(HAND_RECOVERY_RESTART_PAUSE_MS)
                    val retryResult = runCatching {
                        provider.start().also { started = true }
                    }.getOrNull()
                    Log.i(
                        TAG,
                        "HandTrackingProvider recovery restart result=$retryResult state=${runCatching { provider.state }.getOrNull()} support=${runCatching { provider.supportState }.getOrNull()}"
                    )
                }
            }
            onDispose {
                startJob.cancel()
                activeHandProviderRef.compareAndSet(provider, null)
                runCatching { provider.removeListener(handListener) }
                if (started) {
                    runCatching { provider.stop() }
                }
                latestLeftPalmRef.set(null)
                latestRightPalmRef.set(null)
                latestRightAimRayRef.set(null)
                leftHandTimestampMs.set(0L)
                rightHandTimestampMs.set(0L)
            }
        }
    }

    LaunchedEffect(handResumeKickNonce) {
        if (handResumeKickNonce == 0 || !handPermissionGranted) return@LaunchedEffect
        val provider = activeHandProviderRef.get() ?: return@LaunchedEffect
        val state = runCatching { provider.state }.getOrNull()
        if (state == DataProvider.State.STARTED || handPacketSeq.get() > 0L) return@LaunchedEffect
        runCatching { provider.stop() }
        delay(HAND_RECOVERY_RESTART_PAUSE_MS)
        val result = runCatching { provider.start() }.getOrNull()
        Log.i(
            TAG,
            "HandTrackingProvider resume kick result=$result state=${runCatching { provider.state }.getOrNull()}"
        )
    }

    // Staggered async GLB pre-warm: sky dome + aurora curtains in parallel first, then hero tree
    LaunchedEffect(sceneController) {
        sceneController.loadAuthoredAssetsAsync(skyOnlyMode = engine.skyOnlyMode)
    }

    // Smooth ~90 Hz ECS animation loop (zero per-frame Compose recomposition!)
    LaunchedEffect(sceneController) {
        var lastNanos = System.nanoTime()
        var smoothedDt = 0f
        var lastPublishedPhase: RitualPhase? = null
        var lastPublishedIntroVisible: Boolean? = null
        var lastPublishedShowcaseReady: Boolean? = null
        var lastPublishedSky: SkyTheme? = null
        var lastPublishedTree: TreeTheme? = null
        var lastPublishedTreePlaced: Boolean? = null
        var lastPublishedSkyOnly: Boolean? = null
        var anchoredTreeForRun = false
        var prevCeilingOpen = engine.ceilingOpen
        var wasCeilingSliding = false
        var lastProcessedHeadSeq = -1L
        var lastProcessedHandSeq = -1L
        var lastProcessedCtrlSeq = -1L

        try {
            while (isActive) {
                val now = System.nanoTime()
                val nowMs = System.currentTimeMillis()
                val rawDt = ((now - lastNanos) / 1_000_000_000f).coerceIn(0.001f, RitualEngine.MAX_DT_SECONDS)
                lastNanos = now
                smoothedDt = if (smoothedDt <= 0f) rawDt else smoothedDt * 0.65f + rawDt * 0.35f
                val dt = smoothedDt.coerceIn(0.001f, RitualEngine.MAX_DT_SECONDS)

                val headPos = latestHeadPoseRef.get()
                val headFwdXZ = latestHeadForwardXZRef.get()
                val hasHead = hasValidHeadPoseRef.get()
                val curHeadSeq = headPacketSeq.get()
                if (curHeadSeq != lastProcessedHeadSeq && hasHead) {
                    lastProcessedHeadSeq = curHeadSeq
                    engine.updateHeadPose(headPos.x, headPos.y, headPos.z, headFwdXZ.x, headFwdXZ.z)
                    planeTracker.onHeadPoseUpdated(headPos)
                }

                val freshLeftPalm = freshTrackingSampleOrNull(
                    latestLeftPalmRef.get(),
                    leftHandTimestampMs.get(),
                    nowMs,
                    HAND_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it, headPos) }
                val freshRightPalm = freshTrackingSampleOrNull(
                    latestRightPalmRef.get(),
                    rightHandTimestampMs.get(),
                    nowMs,
                    HAND_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it, headPos) }
                val handsRecentlyActive =
                    freshLeftPalm != null ||
                        freshRightPalm != null ||
                        (nowMs - handsActiveTimestamp.get()) < HAND_SAMPLE_TIMEOUT_MS
                val freshLeftCtrl = freshTrackingSampleOrNull(
                    latestLeftControllerRef.get(),
                    leftControllerTimestampMs.get(),
                    nowMs,
                    CONTROLLER_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it.position, headPos) }
                val freshRightCtrl = freshTrackingSampleOrNull(
                    latestRightControllerRef.get(),
                    rightControllerTimestampMs.get(),
                    nowMs,
                    CONTROLLER_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it.position, headPos) }

                // Raised-hand/controller left -> right ceiling swipe (paused during direct drag on ceiling)
                val curHandSeq = handPacketSeq.get()
                val curCtrlSeq = controllerPacketSeq.get()
                if (!activeSpatialDragOnCeilingRef.get()) {
                    val ceilingRad = (engine.ceilingPlacement.yawDegrees * PI / 180.0).toFloat()
                    val axisX = cos(ceilingRad)
                    val axisZ = -sin(ceilingRad)
                    if (curHandSeq != lastProcessedHandSeq) {
                        lastProcessedHandSeq = curHandSeq
                        val gesture = twoHandDetector.update(
                            headY = headPos.y,
                            leftX = freshLeftPalm?.x,
                            leftY = freshLeftPalm?.y,
                            leftZ = freshLeftPalm?.z,
                            rightX = freshRightPalm?.x,
                            rightY = freshRightPalm?.y,
                            rightZ = freshRightPalm?.z,
                            pinchBoost = latestHandPinchBoostRef.get(),
                            axisX = axisX,
                            axisZ = axisZ
                        )
                        if (gesture.swipeDeltaMeters != 0f) {
                            engine.applyCeilingSwipeMeters(gesture.swipeDeltaMeters)
                        } else if (gesture.justReleased) {
                            engine.onCeilingGestureReleased(gesture.lastDirectionOpening)
                        }
                    } else if (!handsRecentlyActive && curCtrlSeq != lastProcessedCtrlSeq) {
                        lastProcessedCtrlSeq = curCtrlSeq
                        val leftPos = freshLeftCtrl?.position
                        val rightPos = freshRightCtrl?.position
                        val gesture = twoHandDetector.update(
                            headY = headPos.y,
                            leftX = leftPos?.x,
                            leftY = leftPos?.y,
                            leftZ = leftPos?.z,
                            rightX = rightPos?.x,
                            rightY = rightPos?.y,
                            rightZ = rightPos?.z,
                            pinchBoost = false,
                            axisX = axisX,
                            axisZ = axisZ
                        )
                        if (gesture.swipeDeltaMeters != 0f) {
                            engine.applyCeilingSwipeMeters(gesture.swipeDeltaMeters)
                        } else if (gesture.justReleased) {
                            engine.onCeilingGestureReleased(gesture.lastDirectionOpening)
                        }
                    }
                } else {
                    lastProcessedHandSeq = curHandSeq
                    lastProcessedCtrlSeq = curCtrlSeq
                }

                val cues = engine.step(dt)
                val openNow = engine.ceilingOpen
                val realTimeSpeed = abs(openNow - prevCeilingOpen) / dt
                val slideSpeed = maxOf(abs(engine.ceilingOpenVelocity), realTimeSpeed)
                val isSlidingNow = slideSpeed >= HolidaySoundEngine.STATIONARY_SPEED_THRESHOLD

                if (isSlidingNow && !wasCeilingSliding) {
                    soundEngine.playStoneCue(StoneCeilingCue.CEILING_SLIDE_START)
                }
                if (prevCeilingOpen < CEILING_OPENED_SETTLE_THRESHOLD &&
                    openNow >= CEILING_OPENED_SETTLE_THRESHOLD
                ) {
                    soundEngine.playStoneCue(StoneCeilingCue.CEILING_OPENED)
                } else if (prevCeilingOpen > CEILING_CLOSED_SETTLE_THRESHOLD &&
                    openNow <= CEILING_CLOSED_SETTLE_THRESHOLD
                ) {
                    soundEngine.playStoneCue(StoneCeilingCue.CEILING_CLOSED)
                }

                soundEngine.updateCeilingSlideMotion(openNow, slideSpeed, engine.audioEnabled)
                prevCeilingOpen = openNow
                wasCeilingSliding = isSlidingNow

                cues.forEach { cue ->
                    if (cue != RitualAudioCue.SEAL_BREAK) {
                        soundEngine.play(cue)
                    }
                }

                // Best-effort WorldTrackingManager anchor once user confirms tree placement
                if (!engine.skyOnlyMode &&
                    engine.phase == RitualPhase.TREE_BLOOM &&
                    !anchoredTreeForRun &&
                    permissionGranted
                ) {
                    anchoredTreeForRun = true
                    val fp = engine.floorPlacement
                    scope.launch(Dispatchers.Default) {
                        planeTracker.tryCreateTreeWorldAnchor(Vector3(fp.xMeters, fp.yMeters, fp.zMeters))
                    }
                } else if (engine.phase == RitualPhase.CEILING_OPENING ||
                    engine.phase == RitualPhase.CHOOSE_TREE_LOCATION
                ) {
                    anchoredTreeForRun = false
                }

                // Update glowing floor Tree Placement Reticle aim from HMD gaze or pointing ray
                val canAimReticle = !engine.skyOnlyMode && (
                    engine.phase == RitualPhase.CHOOSE_TREE_LOCATION ||
                        (engine.phase == RitualPhase.CEILING_OPENING &&
                            engine.targetCeilingOpen >= RitualEngine.RETICLE_REVEAL_START_OPEN &&
                            engine.ceilingOpen >= RitualEngine.RETICLE_REVEAL_START_OPEN)
                    )
                if (canAimReticle) {
                    val headFwd3D = latestHeadForward3DRef.get()
                    val floorY = engine.floorPlacement.yMeters
                    val rightCtrlRay = if (!handsRecentlyActive) latestRightControllerRayRef.get() else null
                    val rightHandRay = if (handsRecentlyActive) latestRightAimRayRef.get() else null
                    val activeRay = when {
                        rightCtrlRay != null && rightCtrlRay.direction.y < -0.10f -> rightCtrlRay
                        rightHandRay != null &&
                            rightHandRay.direction.y < -0.12f &&
                            rightHandRay.origin.y > floorY + 0.50f &&
                            (rightHandRay.direction.x * headFwdXZ.x + rightHandRay.direction.z * headFwdXZ.z) > 0.30f ->
                            rightHandRay
                        else -> SpatialRay(origin = headPos, direction = headFwd3D)
                    }
                    val target = computeTreeReticleTarget(
                        rayOrigin = activeRay.origin,
                        rayDirection = activeRay.direction,
                        headPos = headPos,
                        headForwardXZ = headFwdXZ,
                        floorY = floorY,
                        ceiling = engine.ceilingPlacement
                    )
                    engine.updateReticleTarget(target.x, target.z)
                }

                val snap = engine.snapshotUiState()
                withContext(Dispatchers.Main.immediate) {
                    sceneController.syncFrame(engine, dt, headPos, headFwdXZ, snap)
                }

                // Publish UI state strictly when discrete phase/visibility fields change (keeps Compose
                // 100% idle during continuous ceiling glide, snow swell, reticle reveal & tree bloom)
                if (snap.phase != lastPublishedPhase ||
                    snap.introPromptVisible != lastPublishedIntroVisible ||
                    snap.treeShowcaseReady != lastPublishedShowcaseReady ||
                    snap.skyTheme != lastPublishedSky ||
                    snap.treeTheme != lastPublishedTree ||
                    snap.treePlaced != lastPublishedTreePlaced ||
                    snap.skyOnlyMode != lastPublishedSkyOnly
                ) {
                    lastPublishedPhase = snap.phase
                    lastPublishedIntroVisible = snap.introPromptVisible
                    lastPublishedShowcaseReady = snap.treeShowcaseReady
                    lastPublishedSky = snap.skyTheme
                    lastPublishedTree = snap.treeTheme
                    lastPublishedTreePlaced = snap.treePlaced
                    lastPublishedSkyOnly = snap.skyOnlyMode
                    ControlPanelStateHolder.publish(snap)
                }

                delay(FRAME_STEP_DELAY_MS)
            }
        } finally {
            soundEngine.updateCeilingSlideMotion(0f, 0f, false)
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
                                if (engine.ceilingOpen >= CEILING_TAP_CYCLE_MIN_OPEN) {
                                    engine.cycleSkyTheme()
                                } else if (engine.skyOnlyMode) {
                                    engine.setTargetCeilingOpen(1f)
                                }
                            }

                            ChristmasSceneController.ENTITY_RETICLE_INTERACT -> {
                                if (engine.confirmTreePlacement()) {
                                    ControlPanelStateHolder.publish(engine.snapshotUiState())
                                }
                            }

                            ChristmasSceneController.ENTITY_TREE_INTERACT -> {
                                if (!engine.skyOnlyMode) {
                                    engine.onTreeTapped()
                                }
                            }
                        }
                    }
                }
                .pointerInput(sceneController) {
                    var draggingCeiling = false
                    var lastDragOpening = true
                    fun finishDrag() {
                        if (draggingCeiling) {
                            draggingCeiling = false
                            activeSpatialDragOnCeilingRef.set(false)
                            engine.onCeilingGestureReleased(lastDragOpening)
                        }
                    }
                    detectSpatialDragGesture(
                        context = context,
                        targetedToEntity = TargetEntity.any { entity ->
                            entity.getName() == ChristmasSceneController.ENTITY_CEILING_INTERACT
                        },
                        onDragStart = { _, drag ->
                            if (drag.targetEntity?.getName() == ChristmasSceneController.ENTITY_CEILING_INTERACT) {
                                draggingCeiling = true
                                lastDragOpening = true
                                activeSpatialDragOnCeilingRef.set(true)
                                twoHandDetector.reset()
                            } else {
                                draggingCeiling = false
                            }
                        },
                        onDragEnd = { finishDrag() },
                        onDragCancel = { finishDrag() },
                        onDrag = { drag ->
                            if (!draggingCeiling) return@detectSpatialDragGesture
                            val (axisX, axisZ) = sceneController.getCeilingRightAxisInViewSpace(
                                engine.ceilingPlacement
                            )
                            val projectedDelta = projectHorizontalDragAlongAxis(
                                dragX = drag.dragAmount.x,
                                dragZ = drag.dragAmount.z,
                                axisX = axisX,
                                axisZ = axisZ
                            )
                            if (abs(projectedDelta) > 0.5f) {
                                lastDragOpening = projectedDelta > 0f
                                engine.applyCeilingSwipeDelta(projectedDelta / DRAG_FULL_OPEN_PIXELS)
                            }
                        }
                    )
                },
            attachments = {
                AttachmentPanel(
                    id = IntroPromptMetrics.PANEL_ID,
                    style = introPromptStyle,
                    size = introPromptPanelSize,
                    alignment = AttachmentPanelComponent.Alignment.CENTER
                ) {
                    IntroPromptPanel()
                }
                AttachmentPanel(
                    id = ReticlePromptMetrics.PANEL_ID,
                    style = reticlePromptStyle,
                    size = reticlePromptPanelSize,
                    alignment = AttachmentPanelComponent.Alignment.CENTER
                ) {
                    ReticlePromptPanel()
                }
                AttachmentPanel(
                    id = TreeShowcaseDockMetrics.PANEL_ID,
                    style = showcaseDockStyle,
                    size = showcaseDockPanelSize,
                    alignment = AttachmentPanelComponent.Alignment.CENTER
                ) {
                    TreeShowcaseDockPanel()
                }
            },
            update = { _, attachments ->
                sceneController.attachDiegeticPanels(
                    introPromptEntity = attachments.entity(IntroPromptMetrics.PANEL_ID),
                    reticlePromptEntity = attachments.entity(ReticlePromptMetrics.PANEL_ID),
                    showcaseDockEntity = attachments.entity(TreeShowcaseDockMetrics.PANEL_ID),
                    introPromptScale = introPromptPhysicalScale,
                    reticlePromptScale = reticlePromptPhysicalScale,
                    showcaseDockScale = showcaseDockPhysicalScale
                )
            },
            initial = { content, attachments ->
                sceneController.buildBaseScene()
                content.addEntity(sceneController.sceneRoot)
                sceneController.attachDiegeticPanels(
                    introPromptEntity = attachments.entity(IntroPromptMetrics.PANEL_ID),
                    reticlePromptEntity = attachments.entity(ReticlePromptMetrics.PANEL_ID),
                    showcaseDockEntity = attachments.entity(TreeShowcaseDockMetrics.PANEL_ID),
                    introPromptScale = introPromptPhysicalScale,
                    reticlePromptScale = reticlePromptPhysicalScale,
                    showcaseDockScale = showcaseDockPhysicalScale
                )
            }
        )
    }
}
