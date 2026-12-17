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
import com.merrychristmas.spatial.ui.GiftBlessingCardMetrics
import com.merrychristmas.spatial.ui.GiftBlessingCardPanel
import com.merrychristmas.spatial.ui.HatPromptMetrics
import com.merrychristmas.spatial.ui.HatPromptPanel
import com.merrychristmas.spatial.ui.ReticlePromptMetrics
import com.merrychristmas.spatial.ui.ReticlePromptPanel
import com.merrychristmas.spatial.ui.RitualControlCallbacks
import com.pico.spatial.core.container.SpatialViewContent
import com.pico.spatial.core.ecs.AttachmentPanelComponent
import com.pico.spatial.core.ecs.ViewCoordinateSpace
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.tracking.DataProvider
import com.pico.spatial.tracking.controller.ControllerPose
import com.pico.spatial.tracking.controller.ControllerTrackingData
import com.pico.spatial.tracking.controller.ControllerTrackingProvider
import com.pico.spatial.tracking.hand.HandJoint
import com.pico.spatial.tracking.hand.HandPinch
import com.pico.spatial.tracking.hand.HandPose
import com.pico.spatial.tracking.hand.HandTrackingData
import com.pico.spatial.tracking.hand.HandTrackingProvider
import com.pico.spatial.tracking.hmd.HMDTrackingData
import com.pico.spatial.tracking.hmd.HMDTrackingProvider
import com.pico.spatial.ui.foundation.content.AttachmentPanelStyle
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.panelSize
import com.pico.spatial.ui.foundation.gesture.TargetEntity
import com.pico.spatial.ui.foundation.gesture.data.InteractionKind
import com.pico.spatial.ui.foundation.gesture.detectSpatialDragGesture
import com.pico.spatial.ui.foundation.gesture.detectSpatialTapGesture
import com.pico.spatial.ui.geometry.Offset3D
import com.pico.spatial.ui.platform.LengthUnit
import com.pico.spatial.ui.platform.LocalPhysicalLengthConverter
import com.pico.spatial.ui.platform.Material
import com.pico.spatial.ui.platform.MaterialHighlight
import com.pico.spatial.ui.platform.PhysicalLengthConverter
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
private const val FRAME_STEP_DELAY_MS = 16L
private const val DRAG_FULL_OPEN_PIXELS = 840f
private const val CEILING_OPENED_SETTLE_THRESHOLD = 0.992f
private const val CEILING_CLOSED_SETTLE_THRESHOLD = 0.008f
private const val CEILING_TAP_CYCLE_MIN_OPEN = 0.15f
private const val HAND_SAMPLE_TIMEOUT_MS = 450L
private const val CONTROLLER_SAMPLE_TIMEOUT_MS = 600L
private const val HAND_GRANT_SETTLE_DELAY_MS = 150L
private const val HAND_RECOVERY_CHECK_DELAY_MS = 1_500L
private const val HAND_RECOVERY_RESTART_PAUSE_MS = 250L
private const val PINCH_GRAB_START_VALUE = 0.65f
private const val PINCH_GRAB_HOLD_VALUE = 0.42f
private const val PINCH_TIP_START_METERS = 0.028f
private const val PINCH_TIP_HOLD_METERS = 0.042f
private const val INDIRECT_HAT_DRAG_GAIN = 1.25f

private enum class PinchHand { NONE, LEFT, RIGHT }
private enum class ActiveDragTarget { NONE, SANTA_HAT, CEILING }

private data class HandPinchSample(
    val position: Vec3,
    val pinchValue: Float,
    val tipDistanceMeters: Float
) {
    val isPinchStart: Boolean
        get() = pinchValue >= PINCH_GRAB_START_VALUE || tipDistanceMeters <= PINCH_TIP_START_METERS
    val isPinchHold: Boolean
        get() = pinchValue >= PINCH_GRAB_HOLD_VALUE || tipDistanceMeters <= PINCH_TIP_HOLD_METERS
}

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

private fun extractHandPinchSample(handPose: HandPose?, pinch: HandPinch?): HandPinchSample? {
    val indexTip = handPose
        ?.let { runCatching { it[HandJoint.Index.INDEX_TIP].position }.getOrNull() }
        ?.takeIf { it.isPlausibleTrackingPos() }
    val thumbTip = handPose
        ?.let { runCatching { it[HandJoint.Index.THUMB_TIP].position }.getOrNull() }
        ?.takeIf { it.isPlausibleTrackingPos() }
    val tipMid = if (indexTip != null && thumbTip != null) {
        Vec3(
            (indexTip.x + thumbTip.x) * 0.5f,
            (indexTip.y + thumbTip.y) * 0.5f,
            (indexTip.z + thumbTip.z) * 0.5f
        )
    } else {
        null
    }
    val tipDist = if (indexTip != null && thumbTip != null) {
        val dx = indexTip.x - thumbTip.x
        val dy = indexTip.y - thumbTip.y
        val dz = indexTip.z - thumbTip.z
        sqrt(dx * dx + dy * dy + dz * dz).takeIf { it.isFinite() } ?: Float.POSITIVE_INFINITY
    } else {
        Float.POSITIVE_INFINITY
    }
    val pinchPos = pinch?.takeIf { it.isReady }?.pinchPose?.position
        ?.takeIf { it.isPlausibleTrackingPos() }
        ?.let { Vec3(it.x, it.y, it.z) }
        ?: tipMid
        ?: return null
    val pinchValue = (pinch?.pinchValue ?: 0f).takeIf { it.isFinite() }?.coerceIn(0f, 1f) ?: 0f
    return HandPinchSample(
        position = pinchPos,
        pinchValue = pinchValue,
        tipDistanceMeters = tipDist
    )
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

private fun dist3(a: Vec3, b: Vec3): Float {
    val dx = a.x - b.x
    val dy = a.y - b.y
    val dz = a.z - b.z
    return sqrt(dx * dx + dy * dy + dz * dz)
}

/**
 * Converts an incremental `detectSpatialDragGesture` `dragAmount` (in `ViewCoordinateSpace.Local`
 * pixels, where `+Y` is down) into a Stage-world 3D translation delta in meters (`+Y` is up).
 */
private fun convertDragPixelsToStageDelta(
    dragAmount: Offset3D,
    content: SpatialViewContent?,
    sceneController: ChristmasSceneController,
    lengthConverter: PhysicalLengthConverter,
    interactionKind: InteractionKind
): Vec3 {
    val viewDelta = if (content != null) {
        runCatching {
            val origin = content.convertPosition(
                Vector3.ZERO,
                ViewCoordinateSpace.Local,
                content.localSpatialCoordinateSpace
            )
            val end = content.convertPosition(
                Vector3(dragAmount.x, dragAmount.y, dragAmount.z),
                ViewCoordinateSpace.Local,
                content.localSpatialCoordinateSpace
            )
            Vector3(end.x - origin.x, end.y - origin.y, end.z - origin.z)
        }.getOrNull()?.takeIf { it.x.isFinite() && it.y.isFinite() && it.z.isFinite() }
    } else {
        null
    } ?: run {
        val metersPerPx = with(lengthConverter) { dpToLength(1f.toDp(), LengthUnit.Meters) }
            .takeIf { it.isFinite() && it > 0f } ?: 0.001f
        Vector3(
            dragAmount.x * metersPerPx,
            -dragAmount.y * metersPerPx,
            dragAmount.z * metersPerPx
        )
    }
    val stageDelta = sceneController.convertViewDeltaToStage(viewDelta)
    val gain = when (interactionKind) {
        InteractionKind.DirectPinch, InteractionKind.Poke -> 1.0f
        else -> INDIRECT_HAT_DRAG_GAIN
    }
    return stageDelta * gain
}

/**
 * Root Full Space (`StageStyle.Mixed`) composable orchestrating the pure, uncluttered diegetic
 * 3D Christmas ritual (zero floating menus):
 * 1. Miniature hatless Santa appears right in front of the user; drag (direct pinch, eye-pinch,
 *    controller, or tap fallback) his floating hat onto his head.
 * 2. Santa celebrates and the real ceiling glides smoothly open left -> right with massive
 *    stone-gate rumble, 6K winter sky, curved 3D aurora, constellations, stars, and slow snow.
 * 3. Aim & tap the glowing floor reticle (or `Plant Here`) to plant the real Christmas tree.
 * 4. Santa scales up & glides beside the growing tree, floats a mystery gift box, and opens it to
 *    reveal the spinning PICO Space Pro with replayable sky-tap, tree-tap, and `Replay Story`.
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
    val spatialContentRef = remember { AtomicReference<SpatialViewContent?>(null) }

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
    val latestLeftPinchRef = remember { AtomicReference<HandPinchSample?>(null) }
    val latestRightPinchRef = remember { AtomicReference<HandPinchSample?>(null) }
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

    // Mutual-exclusion refs between SDK detectSpatialDragGesture and direct near-hand pinch-grab
    val activeSpatialDragOnHatRef = remember { AtomicBoolean(false) }
    val directPinchHandRef = remember { AtomicReference(PinchHand.NONE) }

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

    // Callbacks for the compact floating Cloud Crystal diegetic prompt & blessing/reveal cards
    val controlCallbacks = remember(engine) {
        object : RitualControlCallbacks {
            private fun publishNow() {
                ControlPanelStateHolder.publish(engine.snapshotUiState())
            }

            override fun onConfirmTreePlacement() {
                if (engine.confirmTreePlacement()) {
                    publishNow()
                }
            }

            override fun onOpenMysteryGift() {
                if (engine.openMysteryGift()) {
                    publishNow()
                }
            }

            override fun onMoveTree() {
                engine.beginMoveTree()
                publishNow()
            }

            override fun onReplayRitual() {
                activeSpatialDragOnHatRef.set(false)
                directPinchHandRef.set(PinchHand.NONE)
                engine.replayFullRitual()
                publishNow()
            }
        }
    }

    // Native Cloud Crystal AttachmentPanel styles & exact physical meter scales
    val hatPromptStyle = remember {
        AttachmentPanelStyle(
            backgroundMaterial = Material.Regular,
            cornerRadius = HatPromptMetrics.CornerRadiusDp,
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
    val blessingCardStyle = remember {
        AttachmentPanelStyle(
            backgroundMaterial = Material.Regular,
            cornerRadius = GiftBlessingCardMetrics.CornerRadiusDp,
            highlight = MaterialHighlight.Automatic
        )
    }
    val hatPromptPanelSize = panelSize(
        HatPromptMetrics.PanelWidthDp,
        HatPromptMetrics.PanelHeightDp
    )
    val hatPromptPhysicalScale = remember(lengthConverter) {
        val naturalWidthMeters = lengthConverter
            .dpToLength(HatPromptMetrics.PanelWidthDp, LengthUnit.Meters)
            .takeIf { it.isFinite() }?.coerceAtLeast(0.10f) ?: 0.50f
        (HatPromptMetrics.PHYSICAL_WIDTH_METERS / naturalWidthMeters).coerceIn(0.05f, 4.0f)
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
    val blessingCardPanelSize = panelSize(
        GiftBlessingCardMetrics.PanelWidthDp,
        GiftBlessingCardMetrics.PanelHeightDp
    )
    val blessingCardPhysicalScale = remember(lengthConverter) {
        val naturalWidthMeters = lengthConverter
            .dpToLength(GiftBlessingCardMetrics.PanelWidthDp, LengthUnit.Meters)
            .takeIf { it.isFinite() }?.coerceAtLeast(0.10f) ?: 0.50f
        (GiftBlessingCardMetrics.PHYSICAL_WIDTH_METERS / naturalWidthMeters).coerceIn(0.05f, 4.0f)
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
            spatialContentRef.set(null)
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
            latestLeftPinchRef.set(null)
            latestRightPinchRef.set(null)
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
                    val leftPinch = extractHandPinchSample(data.left, data.leftPinch)
                    val rightPinch = extractHandPinchSample(data.right, data.rightPinch)
                    latestLeftPinchRef.set(leftPinch)
                    latestRightPinchRef.set(rightPinch)
                    if (leftPinch != null) leftHandTimestampMs.set(nowMs)
                    if (rightPinch != null) rightHandTimestampMs.set(nowMs)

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
                    if (leftPinch != null || rightPinch != null || leftPalm != null || rightPalm != null) {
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
                latestLeftPinchRef.set(null)
                latestRightPinchRef.set(null)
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

    // Load miniature hatless Santa, floating hat, sky dome, aurora & snowflakes immediately
    LaunchedEffect(sceneController) {
        sceneController.loadAuthoredAssetsAsync(skyOnlyMode = engine.skyOnlyMode)
    }

    // Smooth ~60 Hz ECS animation + direct near-hand pinch-grab loop (zero per-frame Compose recomposition!)
    LaunchedEffect(sceneController) {
        var lastNanos = System.nanoTime()
        var lastPublishedPhase: RitualPhase? = null
        var lastPublishedHatSnapped: Boolean? = null
        var lastPublishedSky: SkyTheme? = null
        var lastPublishedTree: TreeTheme? = null
        var lastPublishedGiftReady: Boolean? = null
        var lastPublishedBlessingVisible: Boolean? = null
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
                val dt = ((now - lastNanos) / 1_000_000_000f).coerceIn(0.001f, RitualEngine.MAX_DT_SECONDS)
                lastNanos = now

                val headPos = latestHeadPoseRef.get()
                val headFwdXZ = latestHeadForwardXZRef.get()
                val hasHead = hasValidHeadPoseRef.get()
                val curHeadSeq = headPacketSeq.get()
                if (curHeadSeq != lastProcessedHeadSeq && hasHead) {
                    lastProcessedHeadSeq = curHeadSeq
                    engine.updateHeadPose(headPos.x, headPos.y, headPos.z, headFwdXZ.x, headFwdXZ.z)
                    planeTracker.onHeadPoseUpdated(headPos)
                }

                val freshLeftPinch = freshTrackingSampleOrNull(
                    latestLeftPinchRef.get(),
                    leftHandTimestampMs.get(),
                    nowMs,
                    HAND_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it.position, headPos) }
                val freshRightPinch = freshTrackingSampleOrNull(
                    latestRightPinchRef.get(),
                    rightHandTimestampMs.get(),
                    nowMs,
                    HAND_SAMPLE_TIMEOUT_MS
                )?.takeIf { !hasHead || isWithinArmReach(it.position, headPos) }
                val handsRecentlyActive =
                    freshLeftPinch != null ||
                        freshRightPinch != null ||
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

                // Direct near-hand pinch-grab for the floating Santa hat (within 0.18 m of hat)
                if (!engine.skyOnlyMode && engine.phase == RitualPhase.PUT_ON_SANTA_HAT) {
                    if (!activeSpatialDragOnHatRef.get()) {
                        when (directPinchHandRef.get()) {
                            PinchHand.NONE -> {
                                val hatBrimPos = engine.evaluateSantaHat().worldPosition
                                val hatCenter = Vec3(hatBrimPos.x, hatBrimPos.y + 0.025f, hatBrimPos.z)
                                val chosen = when {
                                    freshRightPinch != null &&
                                        freshRightPinch.isPinchStart &&
                                        dist3(freshRightPinch.position, hatCenter) <= RitualEngine.HAT_DIRECT_PINCH_GRAB_RADIUS_METERS ->
                                        PinchHand.RIGHT to freshRightPinch
                                    freshLeftPinch != null &&
                                        freshLeftPinch.isPinchStart &&
                                        dist3(freshLeftPinch.position, hatCenter) <= RitualEngine.HAT_DIRECT_PINCH_GRAB_RADIUS_METERS ->
                                        PinchHand.LEFT to freshLeftPinch
                                    else -> null
                                }
                                if (chosen != null && engine.beginHatDrag(chosen.second.position)) {
                                    directPinchHandRef.set(chosen.first)
                                    Log.i(TAG, "Direct near-hand hat grab started (${chosen.first})")
                                }
                            }

                            PinchHand.LEFT -> {
                                if (freshLeftPinch != null && freshLeftPinch.isPinchHold) {
                                    val snapped = engine.updateHatDirectPinchPosition(freshLeftPinch.position)
                                    if (snapped || engine.phase != RitualPhase.PUT_ON_SANTA_HAT) {
                                        directPinchHandRef.set(PinchHand.NONE)
                                    }
                                } else {
                                    engine.endHatDrag()
                                    directPinchHandRef.set(PinchHand.NONE)
                                }
                            }

                            PinchHand.RIGHT -> {
                                if (freshRightPinch != null && freshRightPinch.isPinchHold) {
                                    val snapped = engine.updateHatDirectPinchPosition(freshRightPinch.position)
                                    if (snapped || engine.phase != RitualPhase.PUT_ON_SANTA_HAT) {
                                        directPinchHandRef.set(PinchHand.NONE)
                                    }
                                } else {
                                    engine.endHatDrag()
                                    directPinchHandRef.set(PinchHand.NONE)
                                }
                            }
                        }
                    }
                } else {
                    if (directPinchHandRef.get() != PinchHand.NONE) {
                        directPinchHandRef.set(PinchHand.NONE)
                    }
                    if (activeSpatialDragOnHatRef.get()) {
                        activeSpatialDragOnHatRef.set(false)
                    }
                }

                // Raised-hand/controller ceiling swipe is active only in sky-only mode so lifting
                // hands to grab the Santa hat or enjoy the tree never accidentally moves the ceiling.
                val curHandSeq = handPacketSeq.get()
                val curCtrlSeq = controllerPacketSeq.get()
                if (engine.skyOnlyMode) {
                    val ceilingRad = (engine.ceilingPlacement.yawDegrees * PI / 180.0).toFloat()
                    val axisX = cos(ceilingRad)
                    val axisZ = -sin(ceilingRad)
                    if (curHandSeq != lastProcessedHandSeq) {
                        lastProcessedHandSeq = curHandSeq
                        val leftPalm = latestLeftPalmRef.get()
                        val rightPalm = latestRightPalmRef.get()
                        val gesture = twoHandDetector.update(
                            headY = headPos.y,
                            leftX = leftPalm?.x,
                            leftY = leftPalm?.y,
                            leftZ = leftPalm?.z,
                            rightX = rightPalm?.x,
                            rightY = rightPalm?.y,
                            rightZ = rightPalm?.z,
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
                    engine.phase == RitualPhase.SANTA_HOVER_TREE_GROW &&
                    !anchoredTreeForRun &&
                    permissionGranted
                ) {
                    anchoredTreeForRun = true
                    val fp = engine.floorPlacement
                    scope.launch(Dispatchers.Default) {
                        planeTracker.tryCreateTreeWorldAnchor(Vector3(fp.xMeters, fp.yMeters, fp.zMeters))
                    }
                } else if (engine.phase == RitualPhase.PUT_ON_SANTA_HAT ||
                    engine.phase == RitualPhase.CEILING_OPENING ||
                    engine.phase == RitualPhase.CHOOSE_TREE_LOCATION
                ) {
                    anchoredTreeForRun = false
                }

                // Update glowing floor Tree Placement Reticle aim from HMD gaze or pointing ray
                if (!engine.skyOnlyMode && engine.phase == RitualPhase.CHOOSE_TREE_LOCATION) {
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

                withContext(Dispatchers.Main.immediate) {
                    sceneController.syncFrame(engine, dt, headPos)
                }

                // Publish UI state strictly when discrete phase/reveal fields change (keeps Compose
                // 100% idle during continuous ceiling glide & tree growth animations)
                val snap = engine.snapshotUiState()
                if (snap.phase != lastPublishedPhase ||
                    snap.santaHatSnapped != lastPublishedHatSnapped ||
                    snap.skyTheme != lastPublishedSky ||
                    snap.treeTheme != lastPublishedTree ||
                    snap.isGiftReadyToOpen != lastPublishedGiftReady ||
                    snap.santaBlessingVisible != lastPublishedBlessingVisible ||
                    snap.skyOnlyMode != lastPublishedSkyOnly
                ) {
                    lastPublishedPhase = snap.phase
                    lastPublishedHatSnapped = snap.santaHatSnapped
                    lastPublishedSky = snap.skyTheme
                    lastPublishedTree = snap.treeTheme
                    lastPublishedGiftReady = snap.isGiftReadyToOpen
                    lastPublishedBlessingVisible = snap.santaBlessingVisible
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
                            ChristmasSceneController.ENTITY_SANTA_HAT_INTERACT -> {
                                if (engine.onSantaHatTapped()) {
                                    Log.i(TAG, "Santa hat tapped — launching playful arc to head")
                                }
                            }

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

                            ChristmasSceneController.ENTITY_GIFT_INTERACT -> {
                                if (engine.openMysteryGift()) {
                                    ControlPanelStateHolder.publish(engine.snapshotUiState())
                                }
                            }

                            ChristmasSceneController.ENTITY_HEADSET_INTERACT -> {
                                engine.onHeadsetTapped()
                            }
                        }
                    }
                }
                .pointerInput(sceneController, lengthConverter) {
                    var activeDrag = ActiveDragTarget.NONE
                    var lastDragOpening = true
                    fun finishDrag() {
                        when (activeDrag) {
                            ActiveDragTarget.SANTA_HAT -> {
                                activeDrag = ActiveDragTarget.NONE
                                activeSpatialDragOnHatRef.set(false)
                                val snapped = engine.endHatDrag()
                                Log.i(TAG, "Spatial hat drag ended (snapped=$snapped)")
                                if (snapped) {
                                    ControlPanelStateHolder.publish(engine.snapshotUiState())
                                }
                            }

                            ActiveDragTarget.CEILING -> {
                                activeDrag = ActiveDragTarget.NONE
                                engine.onCeilingGestureReleased(lastDragOpening)
                            }

                            ActiveDragTarget.NONE -> Unit
                        }
                    }
                    detectSpatialDragGesture(
                        context = context,
                        targetedToEntity = TargetEntity.any { entity ->
                            val name = entity.getName()
                            name == ChristmasSceneController.ENTITY_SANTA_HAT_INTERACT ||
                                (name == ChristmasSceneController.ENTITY_CEILING_INTERACT && engine.skyOnlyMode)
                        },
                        onDragStart = { _, drag ->
                            val targetName = drag.targetEntity?.getName()
                            activeDrag = when {
                                targetName == ChristmasSceneController.ENTITY_SANTA_HAT_INTERACT &&
                                    directPinchHandRef.get() == PinchHand.NONE &&
                                    engine.beginHatDrag() -> {
                                    activeSpatialDragOnHatRef.set(true)
                                    Log.i(TAG, "Spatial hat drag started (kind=${drag.interactionKind})")
                                    ActiveDragTarget.SANTA_HAT
                                }

                                targetName == ChristmasSceneController.ENTITY_CEILING_INTERACT &&
                                    engine.skyOnlyMode -> {
                                    lastDragOpening = true
                                    ActiveDragTarget.CEILING
                                }

                                else -> ActiveDragTarget.NONE
                            }
                        },
                        onDragEnd = { finishDrag() },
                        onDragCancel = { finishDrag() },
                        onDrag = { drag ->
                            when (activeDrag) {
                                ActiveDragTarget.SANTA_HAT -> {
                                    if (engine.phase != RitualPhase.PUT_ON_SANTA_HAT) {
                                        activeDrag = ActiveDragTarget.NONE
                                        activeSpatialDragOnHatRef.set(false)
                                    } else {
                                        val stageDelta = convertDragPixelsToStageDelta(
                                            dragAmount = drag.dragAmount,
                                            content = spatialContentRef.get(),
                                            sceneController = sceneController,
                                            lengthConverter = lengthConverter,
                                            interactionKind = drag.interactionKind
                                        )
                                        val isIndirect = drag.interactionKind != InteractionKind.DirectPinch &&
                                            drag.interactionKind != InteractionKind.Poke
                                        val snapped = engine.applyHatDragDeltaMeters(stageDelta, isIndirect = isIndirect)
                                        if (snapped) {
                                            activeDrag = ActiveDragTarget.NONE
                                            activeSpatialDragOnHatRef.set(false)
                                            Log.i(TAG, "Spatial hat drag snapped onto Santa's head")
                                            ControlPanelStateHolder.publish(engine.snapshotUiState())
                                        }
                                    }
                                }

                                ActiveDragTarget.CEILING -> {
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

                                ActiveDragTarget.NONE -> Unit
                            }
                        }
                    )
                },
            attachments = {
                AttachmentPanel(
                    id = HatPromptMetrics.PANEL_ID,
                    style = hatPromptStyle,
                    size = hatPromptPanelSize,
                    alignment = AttachmentPanelComponent.Alignment.CENTER
                ) {
                    HatPromptPanel()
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
                    id = GiftBlessingCardMetrics.PANEL_ID,
                    style = blessingCardStyle,
                    size = blessingCardPanelSize,
                    alignment = AttachmentPanelComponent.Alignment.CENTER
                ) {
                    GiftBlessingCardPanel()
                }
            },
            update = { content, attachments ->
                spatialContentRef.set(content)
                sceneController.attachDiegeticPanels(
                    hatPromptEntity = attachments.entity(HatPromptMetrics.PANEL_ID),
                    reticlePromptEntity = attachments.entity(ReticlePromptMetrics.PANEL_ID),
                    blessingCardEntity = attachments.entity(GiftBlessingCardMetrics.PANEL_ID),
                    hatPromptScale = hatPromptPhysicalScale,
                    reticlePromptScale = reticlePromptPhysicalScale,
                    blessingCardScale = blessingCardPhysicalScale
                )
            },
            initial = { content, attachments ->
                spatialContentRef.set(content)
                sceneController.buildBaseScene()
                content.addEntity(sceneController.sceneRoot)
                sceneController.attachDiegeticPanels(
                    hatPromptEntity = attachments.entity(HatPromptMetrics.PANEL_ID),
                    reticlePromptEntity = attachments.entity(ReticlePromptMetrics.PANEL_ID),
                    blessingCardEntity = attachments.entity(GiftBlessingCardMetrics.PANEL_ID),
                    hatPromptScale = hatPromptPhysicalScale,
                    reticlePromptScale = reticlePromptPhysicalScale,
                    blessingCardScale = blessingCardPhysicalScale
                )
            }
        )
    }
}
