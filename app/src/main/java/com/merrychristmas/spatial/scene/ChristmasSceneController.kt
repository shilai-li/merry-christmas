package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.util.Log
import com.merrychristmas.spatial.model.BalloonGuideStage
import com.merrychristmas.spatial.model.BalloonGuideState
import com.merrychristmas.spatial.model.BalloonSkyOpenScheduler
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.HeroTreeGrowthSnapshot
import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.spatial.CEILING_BOUNDARY_HALF_THICKNESS_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_CROSS_DROP_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_DEPTH_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_DROP_METERS
import com.merrychristmas.spatial.spatial.CeilingPortalLayout
import com.merrychristmas.spatial.spatial.DefaultRoomSurfaceProvider
import com.merrychristmas.spatial.spatial.Quat4
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.WALL_BLEND_HEIGHT_METERS
import com.merrychristmas.spatial.spatial.WALL_BLEND_INSET_METERS
import com.merrychristmas.spatial.spatial.computeBillboardFacingUser
import com.merrychristmas.spatial.spatial.computeCeilingEdgeBlendOpacity
import com.merrychristmas.spatial.spatial.computeCeilingPortalLayout
import com.merrychristmas.spatial.spatial.computeHeroTreeScale
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.DirectionalLightComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.PointLightComponent
import com.pico.spatial.core.ecs.PortalComponent
import com.pico.spatial.core.ecs.PortalWorldComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.Material
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.MaterialTextureParameter
import com.pico.spatial.core.ecs.resource.MaterialTextureSampler
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.PhysicallyBasedMaterial
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.PortalMaterial
import com.pico.spatial.core.ecs.resource.SamplerMagFilter
import com.pico.spatial.core.ecs.resource.SamplerMinFilter
import com.pico.spatial.core.ecs.resource.SamplerWrapMode
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.ecs.resource.TextureResource
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.sin
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.yield

/**
 * Owns the pre-allocated PICO Spatial ECS scene graph for the streamlined 3-phase Mixed Reality
 * Christmas sky & tree ritual:
 *
 * - **Phase 1 (`CEILING_OPENING`):** Full-ceiling `PortalComponent` + `PortalWorldComponent`
 *   revealing a 6K panoramic winter night sky dome, 3D flowing additive aurora curtains,
 *   planetarium constellations, background stars, and shooting stars while closed ceiling areas
 *   remain 100% clean real VST passthrough, framed by soft 4-edge gradient veils once opened.
 * - **Phase 2 (`CHOOSE_TREE_LOCATION`):** A pre-allocated 180-sprite 3-tier billboard snowfall
 *   pool (1 shared 2-tri plane mesh, 3 procedural textures, 3 shared unlit transparent materials)
 *   and a glowing floor placement reticle.
 * - **Phase 3 (`TREE_BLOOM`):** 4-part hero Nordmann fir (`hero_tree_{base,foliage,decor,star}.glb`)
 *   blooming in smooth overlapping beats with a dual `PointLightComponent` rig (warm golden core +
 *   cool sky rim-fill), 18 shared-material additive fairy-light glow halos, and a billboarded
 *   golden star topper halo.
 */
class ChristmasSceneController(
    private val assetRenderer: SpatialAssetRenderer,
    assetManager: AssetManager? = null,
    externalScope: CoroutineScope? = null,
    private val enableTree: Boolean = false
) {
    val sceneRoot: Entity = Entity().apply { setName("merry_christmas_root") }
    val ceilingInteractEntity: Entity = Entity().apply { setName(ENTITY_CEILING_INTERACT) }
    val reticleInteractEntity: Entity = Entity().apply { setName(ENTITY_RETICLE_INTERACT) }
    val treeInteractEntity: Entity = Entity().apply { setName(ENTITY_TREE_INTERACT) }

    // Bridges SpatialView local origin -> exact Stage world coordinate space (meters, Y-up, ground=0)
    // via sceneRoot.convertPositionFrom/convertRotationFrom/convertScaleFrom(..., null).
    private val stageSpaceRoot = Entity().apply { setName("stage_space_root") }

    // Oriented room-ceiling frame positioned at (centerX, heightY, centerZ) with room yawDegrees
    private val portalRoot = Entity().apply { setName("ceiling_portal_root") }

    private val textureGen = SkyTextureGenerator(assetManager)
    private val ownedScope: CoroutineScope? = if (externalScope == null) {
        CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    } else {
        null
    }
    private val sceneScope: CoroutineScope = externalScope ?: ownedScope!!
    private var skyTextureLoadJob: Job? = null
    private var treeAssetLoadJob: Job? = null
    private val authoredAssetsLoadStarted = AtomicBoolean(false)
    private val treeAssetsLoadStarted = AtomicBoolean(false)
    private val skyPrewarmDone = CompletableDeferred<Unit>()
    private val mountedAssets = HashSet<SpatialAssetId>()
    @Volatile
    private var prewarmUrgent: Boolean = false

    private val disposableMeshes = mutableListOf<MeshResource>()
    private val disposableTextures = mutableListOf<TextureResource>()
    private val disposableMaterials = mutableListOf<Material>()

    private val clampTrilinearSampler = MaterialTextureSampler().apply {
        sWrapMode = SamplerWrapMode.CLAMP_TO_EDGE
        tWrapMode = SamplerWrapMode.CLAMP_TO_EDGE
        magFilter = SamplerMagFilter.LINEAR
        minFilter = SamplerMinFilter.LINEAR_MIPMAP_LINEAR
    }

    // Act 1: Portal World, 180 m 6K Blender Sky Dome, 118-136 m 3D Aurora Curtains, 96 m Night Clouds & Stars
    private val skyWorldEntity = Entity().apply { setName("sky_portal_world") }
    private val skyDomePivot = Entity().apply { setName("winter_sky_dome_pivot") }
    private val skyDomeFallbackEntity = Entity().apply { setName("winter_sky_dome_fallback") }
    private val nightCloudPivot = Entity().apply { setName("winter_night_cloud_pivot") }
    private var nightCloudMaterial: UnlitMaterial? = null
    private var nightCloudMounted: Boolean = false
    private val backgroundStarsRoot = Entity().apply { setName("winter_background_stars_root") }
    private val shootingStarsRoot = Entity().apply { setName("winter_shooting_stars_root") }
    private val shootingStarEntities = Array(ShootingStarCatalog.SHOOTING_STAR_COUNT) { idx ->
        Entity().apply { setName("winter_shooting_star_$idx") }
    }
    private val shootingStarMaterials = mutableListOf<UnlitMaterial>()
    private val shootingStarStates = Array(ShootingStarCatalog.SHOOTING_STAR_COUNT) {
        ShootingStarMutableState()
    }
    private val lastShootingStarAlpha = FloatArray(ShootingStarCatalog.SHOOTING_STAR_COUNT) { -1f }
    private val constellationsRoot = Entity().apply { setName("winter_constellations_root") }
    private val auroraFallbackEntities = Array(3) { idx -> Entity().apply { setName("aurora_curtain_fallback_$idx") } }
    private val auroraAuthoredPivots = Array(3) { idx -> Entity().apply { setName("aurora_curtain_pivot_$idx") } }
    private val auroraUsingAuthored = BooleanArray(3) { false }
    private val ceilingPortalEntity = Entity().apply { setName("ceiling_sky_portal") }
    private val leftTrimPivot = Entity().apply { setName("ceiling_trim_left") }
    private val rightTrimPivot = Entity().apply { setName("ceiling_trim_right") }
    private val frontTrimPivot = Entity().apply { setName("ceiling_trim_front") }
    private val backTrimPivot = Entity().apply { setName("ceiling_trim_back") }

    // 4-edge ceiling-to-wall gradient transition: vertical wall-wash curtains + horizontal sky feathers
    private val wallBlendLeftEntity = Entity().apply { setName("wall_blend_left") }
    private val wallBlendRightEntity = Entity().apply { setName("wall_blend_right") }
    private val wallBlendFrontEntity = Entity().apply { setName("wall_blend_front") }
    private val wallBlendBackEntity = Entity().apply { setName("wall_blend_back") }
    private val ceilingFeatherLeftEntity = Entity().apply { setName("ceiling_feather_left") }
    private val ceilingFeatherRightEntity = Entity().apply { setName("ceiling_feather_right") }
    private val ceilingFeatherFrontEntity = Entity().apply { setName("ceiling_feather_front") }
    private val ceilingFeatherBackEntity = Entity().apply { setName("ceiling_feather_back") }
    private var wallBlendMaterial: UnlitMaterial? = null
    private var ceilingFeatherMaterial: UnlitMaterial? = null
    private var lastWallBlendTheme: SkyTheme? = null
    private var lastWallBlendAlpha: Float = -1f
    private var lastCeilingFeatherTheme: SkyTheme? = null
    private var lastCeilingFeatherAlpha: Float = -1f

    private var skyDomeMaterial: UnlitMaterial? = null
    private var constellationLineMaterial: UnlitMaterial? = null
    private val constellationStars = mutableListOf<ConstellationStarSlot>()
    private val auroraMaterials = mutableListOf<UnlitMaterial>()
    private var portalComponent: PortalComponent? = null

    // Beat 2: 180-Sprite Room Snowfall Pool + 160-Sprite Sky-Origin Portal Snowfall Pool
    private val snowfallRoot = Entity().apply { setName("snowfall_pool_root") }
    private val snowfallField = SnowfallField()
    private val snowflakeSlots = ArrayList<SnowflakeSpriteSlot>(SnowfallField.DEFAULT_FLAKE_COUNT)
    private val skySnowfallRoot = Entity().apply { setName("sky_snowfall_pool_root") }
    private val skySnowfallField = SkySnowfallField()
    private val skySnowflakeSlots = ArrayList<SnowflakeSpriteSlot>(SkySnowfallField.DEFAULT_SKY_FLAKE_COUNT)
    private var roomSnowFrontY: Float = Float.POSITIVE_INFINITY
    private var roomSnowFrontInitialized: Boolean = false
    private val scratchHeadLocal = FloatArray(3)
    private val scratchSnowQuat = FloatArray(4)

    private val treeReticleRoot = Entity().apply { setName("tree_placement_reticle_root") }
    private val treeReticleRingEntity = Entity().apply { setName("tree_placement_reticle_ring") }
    private val treeReticleDotEntity = Entity().apply { setName("tree_placement_reticle_dot") }
    private var treeReticleRingMaterial: UnlitMaterial? = null
    private var treeReticleDotMaterial: UnlitMaterial? = null
    private var lastReticleRingAlpha: Float = 0f
    private var lastReticleDotAlpha: Float = 0f
    private var wasReticleVisuallyVisible: Boolean = false
    private var lastReticlePromptPivotScale: Float = -1f
    private var lastReticleSessionId: Int = -1
    private var smoothedReticleX: Float = 0f
    private var smoothedReticleZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS

    private val landingRingEntity = Entity().apply { setName("star_landing_ripple") }
    private var landingRingMaterial: UnlitMaterial? = null

    // Phase 3: 4-Part Hero Nordmann Fir, Dual PointLight Rig & Soft Additive Fairy-Light Halos
    private val treeRoot = Entity().apply { setName("christmas_tree_root") }
    private val heroTreeBasePivot = Entity().apply { setName("hero_tree_base_pivot") }
    private val heroTreeFoliagePivot = Entity().apply { setName("hero_tree_foliage_pivot") }
    private val heroTreeDecorPivot = Entity().apply { setName("hero_tree_decor_pivot") }
    private val heroTreeStarPivot = Entity().apply { setName("hero_tree_star_pivot") }
    private val heroTreeStarOffset = Entity().apply { setName("hero_tree_star_offset") }
    private val topperHaloEntity = Entity().apply { setName("tree_topper_halo") }
    private var topperHaloMaterial: UnlitMaterial? = null
    private val fairyHalosRoot = Entity().apply { setName("tree_fairy_halos_root") }
    private var fairyHaloMaterial: UnlitMaterial? = null
    private val fairyHaloSlots = ArrayList<FairyHaloSlot>(FAIRY_HALO_COUNT)
    private var lastFairyHaloUpdateTime: Float = -1f

    // Exactly 2 PointLightComponents in the entire scene (warm interior core + cool sky rim-fill)
    private val crownPointLightEntity = Entity().apply { setName("tree_crown_light") }
    private var crownPointLight: PointLightComponent? = null
    private var lastCrownLightTheme: TreeTheme? = null
    private var lastCrownLightIntensity: Float = -1f
    private val rimPointLightEntity = Entity().apply { setName("tree_rim_light") }
    private var rimPointLight: PointLightComponent? = null
    private var lastRimLightSkyTheme: SkyTheme? = null
    private var lastRimLightIntensity: Float = -1f
    private var skyDirectionalLight: DirectionalLightComponent? = null
    private var lastLandingRingAlpha: Float = -1f
    private var lastTreeRootX: Float = Float.NaN
    private var lastTreeRootY: Float = Float.NaN
    private var lastTreeRootZ: Float = Float.NaN
    private var lastTreeRootScale: Float = Float.NaN
    private var lastHeroBaseScale: Float = Float.NaN
    private var lastHeroFoliageScale: Float = Float.NaN
    private var lastHeroDecorScale: Float = Float.NaN
    private var lastHeroStarScale: Float = Float.NaN
    private var ceilingInteractableAttached: Boolean = true

    // 10 Festive Floating Christmas Balloons in a single batch (7 scattered around the room +
    // 3 floating higher near the roof opening side); cracking the last balloon opens the sky slowly!
    private val balloonsRoot = Entity().apply { setName("sky_balloons_root") }
    private val balloonPivots = Array(BALLOON_COUNT) { idx -> Entity().apply { setName("sky_balloon_pivot_$idx") } }
    private val balloonInteractEntities = Array(BALLOON_COUNT) { idx -> Entity().apply { setName("$ENTITY_BALLOON_PREFIX$idx") } }
    private val balloonBodyMaterials = mutableListOf<PhysicallyBasedMaterial>()
    private val balloonPopped = BooleanArray(BALLOON_COUNT) { false }
    private val balloonPopFlash = FloatArray(BALLOON_COUNT) { 0f }
    private val balloonWorldPositions = Array(BALLOON_COUNT) { Vec3() }
    private val balloonRoomAnchors = arrayOfNulls<Vec3>(BALLOON_COUNT)
    private var balloonRoomAnchorsReady: Boolean = false
    private var balloonAnchorsLockedToRealRoom: Boolean = false
    private var balloonSpawnRound: Int = 0
    private var balloonsAllPopped: Boolean = false
    private var balloonsAllowWhenSkyOpen: Boolean = false
    private var hasOpenedSkySinceBalloonReset: Boolean = false
    private val balloonSkyOpenScheduler = BalloonSkyOpenScheduler()
    private var balloonsAppearProgress: Float = 1f

    // Pre-allocated radial explosion burst particles (BALLOON_COUNT * BURST_PER_BALLOON)
    private val burstParticlesRoot = Entity().apply { setName("balloon_burst_particles_root") }
    private val burstSlots = ArrayList<BalloonBurstParticle>(BALLOON_COUNT * BURST_PARTICLES_PER_BALLOON)

    // Floating Cloud Crystal diegetic AttachmentPanels (NO OpacityControllerComponent on
    // AttachmentPanel pivots — use enabled on both pivot & child + subtle scale easing).
    private val introPromptPivot = Entity().apply { setName("intro_prompt_panel_pivot") }
    private var attachedIntroPromptEntity: Entity? = null
    private var lastAppliedIntroPromptScale: Float = -1f
    private var lastIntroPromptPivotScale: Float = -1f
    private var lastIntroPromptPos: Vec3? = null
    private var lastIntroPromptRot: Quat4? = null
    private var introPromptAnchorFwdXZ: Vec3? = null
    private var hasSmoothedIntroPromptPos: Boolean = false
    private var smoothedIntroPromptPos: Vec3 = Vec3()

    private val reticlePromptPivot = Entity().apply { setName("reticle_prompt_panel_pivot") }
    private var attachedReticlePromptEntity: Entity? = null
    private var lastAppliedReticlePromptScale: Float = -1f
    private var lastReticlePromptPos: Vec3? = null
    private var lastReticlePromptRot: Quat4? = null

    private val showcaseDockPivot = Entity().apply { setName("tree_showcase_dock_pivot") }
    private val dockDragHandleEntity = Entity().apply { setName(ENTITY_DOCK_DRAG_HANDLE) }
    private var attachedShowcaseDockEntity: Entity? = null
    private var lastAppliedShowcaseDockScale: Float = -1f
    private var lastShowcaseDockPivotScale: Float = -1f
    private var lastShowcaseDockPos: Vec3? = null
    private var lastShowcaseDockRot: Quat4? = null
    private var showcaseDockReveal: Float = 0f
    private var hasSmoothedShowcaseDockPos: Boolean = false
    private var smoothedShowcaseDockPos: Vec3 = Vec3()
    private var fixedSkyOnlyDockRot: Quat4? = null

    private var appliedSkyTheme: SkyTheme? = null
    private val lastAuroraAlpha = FloatArray(3) { -1f }
    private var lastConstellationLineTheme: SkyTheme? = null
    private var lastConstellationLineAlpha: Float = -1f
    private var lastConstellationTwinkleTime: Float = -1f
    private var lastTopperHaloAlpha: Float = -1f
    private var lastTopperHaloTheme: TreeTheme? = null
    private var skyOnlyFinaleSuppressed: Boolean = false
    @Volatile
    private var stageToViewRotation: Quat = Quat.identity()
    private var lastStagePos: Vector3? = null
    private var lastStageRot: Quat? = null
    private var lastStageScale: Vector3? = null
    private var lastStageOriginLogged: Vector3? = null
    private var lastLoggedCeiling: CeilingPlacement? = null
    private var lastCeilingColliderWidth: Float = -1f
    private var lastCeilingColliderDepth: Float = -1f
    private var lastPortalCenterX: Float = Float.NaN
    private var lastPortalCenterY: Float = Float.NaN
    private var lastPortalCenterZ: Float = Float.NaN
    private var lastPortalYaw: Float = Float.NaN
    private var lastPortalOpenWidth: Float = Float.NaN
    private var lastPortalFullDepth: Float = Float.NaN
    private var lastPortalOpenCenterX: Float = Float.NaN
    private var lastEdgeBlendOpenW: Float = Float.NaN
    private var lastEdgeBlendFullW: Float = Float.NaN
    private var lastEdgeBlendFullD: Float = Float.NaN
    private var lastEdgeBlendLeftX: Float = Float.NaN
    private var lastSnowRootX: Float = Float.NaN
    private var lastSnowRootZ: Float = Float.NaN
    private var lastSnowRootYaw: Float = Float.NaN
    private var built: Boolean = false
    @Volatile
    private var released: Boolean = false

    /**
     * Synchronously creates the lightweight procedural structural hierarchy (portal, sky dome,
     * aurora curtains, lights, interaction hitboxes) so the Stage renders
     * immediately on frame 1 while `.glb` meshes load asynchronously.
     */
    fun buildBaseScene() {
        if (built || released) return
        built = true

        stageSpaceRoot.components.set(TransformComponent())
        portalRoot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, CeilingPlacement.DEFAULT_CEILING_HEIGHT_METERS, 0f))
        })

        setupLighting()
        setupCeilingSkyPortal()
        setupBalloonCluster()
        setupSnowfallSpritePool()
        if (enableTree) {
            setupReticleAndRipple()
            setupTreeHierarchy()
        }

        // Portal & its sibling PortalWorld live under portalRoot so they align flush with the
        // captured room ceiling's exact 3D center, yaw, and wall-to-wall dimensions.
        portalRoot.addChild(skyWorldEntity)
        portalRoot.addChild(ceilingPortalEntity)
        portalRoot.addChild(leftTrimPivot)
        portalRoot.addChild(rightTrimPivot)
        portalRoot.addChild(frontTrimPivot)
        portalRoot.addChild(backTrimPivot)
        portalRoot.addChild(wallBlendLeftEntity)
        portalRoot.addChild(wallBlendRightEntity)
        portalRoot.addChild(wallBlendFrontEntity)
        portalRoot.addChild(wallBlendBackEntity)
        portalRoot.addChild(ceilingFeatherLeftEntity)
        portalRoot.addChild(ceilingFeatherRightEntity)
        portalRoot.addChild(ceilingFeatherFrontEntity)
        portalRoot.addChild(ceilingFeatherBackEntity)
        portalRoot.addChild(ceilingInteractEntity)

        stageSpaceRoot.addChild(portalRoot)
        stageSpaceRoot.addChild(balloonsRoot)
        stageSpaceRoot.addChild(burstParticlesRoot)
        stageSpaceRoot.addChild(snowfallRoot)
        if (enableTree) {
            stageSpaceRoot.addChild(treeReticleRoot)
            stageSpaceRoot.addChild(landingRingEntity)
            stageSpaceRoot.addChild(treeRoot)
        }

        // Pre-allocate floating Cloud Crystal pill pivots under stageSpaceRoot
        introPromptPivot.components.set(TransformComponent())
        introPromptPivot.enabled = false
        stageSpaceRoot.addChild(introPromptPivot)

        reticlePromptPivot.components.set(TransformComponent())
        reticlePromptPivot.enabled = false
        stageSpaceRoot.addChild(reticlePromptPivot)

        showcaseDockPivot.components.set(TransformComponent())
        showcaseDockPivot.enabled = false
        setupDockDragHandle()
        stageSpaceRoot.addChild(showcaseDockPivot)

        sceneRoot.addChild(stageSpaceRoot)

        applySkyThemeMaterials(SkyTheme.NORDIC_EMERALD_AURORA)
        if (enableTree) {
            applyTreeThemeLighting(
                theme = TreeTheme.WARM_CLASSIC_GOLD,
                skyTheme = SkyTheme.NORDIC_EMERALD_AURORA,
                lightsIntensity = 0f,
                foliageScale = 0f,
                ceilingOpen = 0f,
                shimmerIntensity = 0f,
                time = 0f
            )
        }
    }

    /**
     * Staggered asynchronous GLB pre-warmer that mounts authored `.glb` assets from
     * `app/src/main/assets/models/` via [SpatialAssetRenderer] (with graceful procedural fallback
     * if any file is absent) while keeping 90 FPS frame times smooth:
     *
     * - **Stage 0 (Immediate parallel):** `sky_hemisphere.glb` + `aurora_curtain_1..3.glb` in
     *   parallel alongside the active 6K sky dome texture so the sky is 100% ready before the
     *   user slides the ceiling open.
     * - **Stage 1 (Staggered idle pre-warm):** `hero_tree_{base,foliage,decor,star}.glb` with
     *   `120–160 ms` gaps + `yield()` after the sky settles (tightened to `24 ms` once the ceiling
     *   opens `>= 0.25f` or enters `CHOOSE_TREE_LOCATION` / `TREE_BLOOM`).
     *
     * `snowflake_crystal.glb` and all retired GLBs on disk are never loaded at runtime.
     * When [skyOnlyMode] is true, Stage 1 tree meshes remain unspawned.
     */
    suspend fun loadAuthoredAssetsAsync(skyOnlyMode: Boolean = false) {
        if (released || !authoredAssetsLoadStarted.compareAndSet(false, true)) return
        try {
            // Stage 0: Sky dome & 3 curved 3D aurora curtains in parallel (6K texture already queued in buildBaseScene)
            if (skyTextureLoadJob == null) {
                requestSkyDomeTextureAsync(appliedSkyTheme ?: SkyTheme.NORDIC_EMERALD_AURORA)
            }
            coroutineScope {
                launch {
                    val authoredSky = assetRenderer.loadAssetOrNull(SpatialAssetId.SKY_HEMISPHERE)
                    if (authoredSky != null) {
                        mountSkyDome(authoredSky)
                    }
                }
                launch {
                    val authoredClouds = assetRenderer.loadAssetOrNull(SpatialAssetId.SKY_HEMISPHERE)
                    if (authoredClouds != null) {
                        mountNightCloudCanopy(authoredClouds)
                    }
                }
                SpatialAssetCatalog.auroraCurtains.forEachIndexed { idx, assetId ->
                    launch {
                        val authoredCurtain = assetRenderer.loadAssetOrNull(assetId)
                        if (authoredCurtain != null) {
                            mountAuroraCurtain(idx, assetId, authoredCurtain)
                        }
                    }
                }
                for (bIdx in 0 until BALLOON_COUNT) {
                    launch {
                        val authoredBalloon = assetRenderer.loadAssetOrNull(SpatialAssetId.CHRISTMAS_BALLOON)
                        mountBalloonInstance(bIdx, authoredBalloon)
                    }
                }
            }
        } finally {
            skyPrewarmDone.complete(Unit)
        }

        if (released || !currentCoroutineContext().isActive) return
        if (!enableTree || skyOnlyMode) {
            Log.i(TAG, "Tree disabled (sky/snow/balloons mode); skipping hero tree asset preload")
            return
        }

        // Stage 1: Staggered idle pre-warm of the 4 hero tree parts after sky settles
        delay(if (prewarmUrgent) PREWARM_URGENT_STEP_DELAY_MS else PREWARM_BEFORE_TREE_DELAY_MS)
        yield()
        if (!released && currentCoroutineContext().isActive) {
            ensureTreeAssetsLoading()
        }
    }

    private suspend fun mountAssetOrFallback(
        assetId: SpatialAssetId,
        pivot: Entity,
        authored: Entity?,
        logMeshCount: Boolean = true
    ) {
        val callerJob = currentCoroutineContext()[Job]
        val isAuthored = authored != null
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            if (released || callerJob?.isCancelled == true || !mountedAssets.add(assetId)) {
                runCatching { authored?.destroy(true) }
            } else {
                val entity = authored ?: assetRenderer.createProceduralFallback(assetId)
                pivot.addChild(entity)
                val meshNote = if (logMeshCount) ", meshes=${countModelComponents(entity)}" else ""
                Log.i(
                    TAG,
                    "Mounted ${assetId.fileName} (${if (isAuthored) "authored GLB" else "procedural fallback"}$meshNote)"
                )
            }
        }
    }

    private suspend fun mountSkyDome(authoredSkyDome: Entity) {
        val callerJob = currentCoroutineContext()[Job]
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            if (released || callerJob?.isCancelled == true || !mountedAssets.add(SpatialAssetId.SKY_HEMISPHERE)) {
                runCatching { authoredSkyDome.destroy(true) }
            } else {
                val mat = skyDomeMaterial
                if (mat != null) {
                    val boundCount = applyMaterialRecursively(authoredSkyDome, mat)
                    Log.i(TAG, "Bound runtime UnlitMaterial to sky_hemisphere.glb (meshes=$boundCount)")
                }
                authoredSkyDome.components.set(TransformComponent().apply {
                    setPosition(Vector3.ZERO)
                    setEulerAngles(EulerAngles(0f, SKY_HEMISPHERE_YAW_OFFSET_DEG, 0f))
                })
                skyDomePivot.addChild(authoredSkyDome)
                skyDomeFallbackEntity.enabled = false
            }
        }
    }

    private suspend fun mountNightCloudCanopy(authoredCloudDome: Entity) {
        val callerJob = currentCoroutineContext()[Job]
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            if (released || callerJob?.isCancelled == true || nightCloudMounted) {
                runCatching { authoredCloudDome.destroy(true) }
            } else {
                nightCloudMounted = true
                val mat = nightCloudMaterial
                if (mat != null) {
                    val boundCount = applyMaterialRecursively(authoredCloudDome, mat)
                    Log.i(TAG, "Bound wispy night-cloud canopy to 96m dome (meshes=$boundCount)")
                }
                authoredCloudDome.components.set(TransformComponent().apply {
                    setPosition(Vector3.ZERO)
                    setScaleVector(Vector3(NIGHT_CLOUD_DOME_SCALE))
                })
                nightCloudPivot.addChild(authoredCloudDome)
                nightCloudPivot.enabled = true
            }
        }
    }

    private suspend fun mountAuroraCurtain(idx: Int, assetId: SpatialAssetId, authoredCurtain: Entity) {
        val callerJob = currentCoroutineContext()[Job]
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            if (released || callerJob?.isCancelled == true || !mountedAssets.add(assetId)) {
                runCatching { authoredCurtain.destroy(true) }
            } else {
                val mat = auroraMaterials.getOrNull(idx)
                if (mat != null) {
                    val boundCount = applyMaterialRecursively(authoredCurtain, mat)
                    Log.i(
                        TAG,
                        "Bound runtime additive UnlitMaterial to ${assetId.fileName} (meshes=$boundCount)"
                    )
                }
                auroraAuthoredPivots[idx].addChild(authoredCurtain)
                auroraAuthoredPivots[idx].enabled = true
                auroraFallbackEntities[idx].enabled = false
                auroraUsingAuthored[idx] = true
            }
        }
    }

    /**
     * Triggers idempotent, staggered asynchronous loading of the 4 hero tree `.glb` assets
     * (`hero_tree_{base,foliage,decor,star}.glb`). Normally invoked automatically from
     * [loadAuthoredAssetsAsync] after the sky settles; awaits [skyPrewarmDone] so tree loads
     * never contend with Stage 0 startup sky loads.
     */
    fun ensureTreeAssetsLoading() {
        if (!enableTree || released || !treeAssetsLoadStarted.compareAndSet(false, true)) return
        treeAssetLoadJob = sceneScope.launch {
            if (authoredAssetsLoadStarted.get() && !skyPrewarmDone.isCompleted) {
                skyPrewarmDone.await()
            }
            loadTreeAssetsAsync()
        }
    }

    private suspend fun loadTreeAssetsAsync() {
        if (released || !currentCoroutineContext().isActive) return
        val mountPlan = listOf(
            SpatialAssetId.HERO_TREE_BASE to heroTreeBasePivot,
            SpatialAssetId.HERO_TREE_FOLIAGE to heroTreeFoliagePivot,
            SpatialAssetId.HERO_TREE_DECOR to heroTreeDecorPivot,
            SpatialAssetId.HERO_TREE_STAR to heroTreeStarOffset
        )
        mountPlan.forEachIndexed { index, (assetId, pivot) ->
            if (released || !currentCoroutineContext().isActive) return
            if (index > 0) {
                val prevAsset = mountPlan[index - 1].first
                val stepDelay = when {
                    prewarmUrgent -> PREWARM_URGENT_STEP_DELAY_MS
                    prevAsset == SpatialAssetId.HERO_TREE_FOLIAGE -> PREWARM_HEAVY_STEP_DELAY_MS
                    else -> PREWARM_TREE_STEP_DELAY_MS
                }
                delay(stepDelay)
                yield()
                if (released || !currentCoroutineContext().isActive) return
            }
            val authored = assetRenderer.loadAssetOrNull(assetId)
            val logMeshes = assetId == SpatialAssetId.HERO_TREE_FOLIAGE ||
                assetId == SpatialAssetId.HERO_TREE_DECOR
            mountAssetOrFallback(assetId, pivot, authored, logMeshCount = logMeshes)
        }
    }

    /**
     * Synchronizes every ECS entity transform, portal opening width, aurora drift, snowfall
     * sprite kinematics, floor placement reticle, hero Christmas tree bloom, dual-light rig,
     * fairy-light glow halos, and floating Cloud Crystal pills for the current frame.
     */
    fun syncFrame(
        engine: RitualEngine,
        dt: Float,
        headPos: Vec3 = Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f),
        headForwardXZ: Vec3 = Vec3(0f, 0f, -1f),
        uiState: RitualUiState = engine.snapshotUiState()
    ) {
        if (!built || released) return
        val safeDt = if (dt.isFinite()) dt.coerceIn(0f, RitualEngine.MAX_DT_SECONDS) else 0f

        // 0. Keep stageSpaceRoot locked 1:1 to Stage world space inside SpatialView
        syncStageCoordinateFrame()

        val time = engine.elapsedSeconds
        val ceiling = engine.ceilingPlacement
        val floor = engine.floorPlacement
        val open = uiState.ceilingOpenProgress

        // 1. Update theme textures/colors only when changed
        if (appliedSkyTheme != engine.skyTheme) {
            applySkyThemeMaterials(engine.skyTheme)
        }

        // 2. Phase 1 — Full-Ceiling Left-to-Right Portal, Infinite-Distance Sky & Soft Boundary Veils
        //    Keep ceiling interaction always enabled so users can swipe open/close anytime.
        val portalLayout = updateCeilingPortal(
            ceiling = ceiling,
            headPos = headPos,
            open = open,
            time = time,
            constellationsVisible = engine.constellationsEnabled,
            skyTheme = engine.skyTheme,
            interactEnabled = true
        )

        // 3. Two-Stage Sky-to-Room Snowfall Pool (160 sky-origin flakes in portal + 180 room flakes)
        updateSnowfallPool(
            ceiling = ceiling,
            floor = floor,
            layout = portalLayout,
            headPos = headPos,
            ceilingOpen = open,
            snowEnabled = uiState.snowEnabled,
            snowSwell = uiState.snowSwell,
            flurryIntensity = uiState.snowFlurryIntensity,
            dt = safeDt,
            time = time
        )

        // 3b. 5 Festive Christmas Balloons (tap/click to pop one by one -> last pop opens the sky!)
        updateBalloonCluster(
            ceiling = ceiling,
            floor = floor,
            ceilingOpen = open,
            targetCeilingOpen = engine.targetCeilingOpen,
            headPos = headPos,
            headForwardXZ = headForwardXZ,
            dt = safeDt,
            time = time
        )

        // Chinese-only spatial guide sign (launch balloon instructions -> roof-side final batch -> look-up roof opening sign)
        val guideState = currentBalloonGuideState(open, engine.targetCeilingOpen)
        updateIntroPrompt(
            guideStage = if (uiState.hudHidden) BalloonGuideStage.HIDDEN else guideState.stage,
            ceilingOpen = open,
            ceiling = ceiling,
            floor = floor,
            headPos = headPos,
            headForwardXZ = headForwardXZ,
            dt = safeDt,
            time = time
        )

        if (!enableTree || engine.skyOnlyMode) {
            // Sky, snow & balloons mode: keep reticle, ripple, tree & point lights disabled,
            // and show the compact Cloud Crystal dock once the sky is open.
            if (!skyOnlyFinaleSuppressed) {
                skyOnlyFinaleSuppressed = true
                suppressAllFinaleEntities()
            }
            updateSkyOnlyDock(
                visible = open >= 0.5f && !uiState.hudHidden,
                ceiling = ceiling,
                floor = floor,
                headPos = headPos,
                headForwardXZ = headForwardXZ,
                dt = safeDt
            )
            return
        }
        skyOnlyFinaleSuppressed = false

        val phase = uiState.phase
        prewarmUrgent = open >= PREWARM_URGENT_OPEN_THRESHOLD ||
            phase == RitualPhase.CHOOSE_TREE_LOCATION ||
            phase == RitualPhase.TREE_BLOOM
        if (prewarmUrgent) {
            ensureTreeAssetsLoading()
        }

        // 4. Phase 2 — Glowing Floor Tree Placement Reticle & Compact Prompt (smooth overlap reveal)
        updateTreePlacementReticle(
            phase = phase,
            reticleRevealAlpha = uiState.reticleRevealAlpha,
            hudHidden = uiState.hudHidden,
            engine = engine,
            floor = floor,
            headPos = headPos,
            dt = safeDt,
            time = time
        )

        // 5. Phase 3 — 4-Part Hero Nordmann Fir Bloom, Dual PointLight Rig & Fairy-Light Halos
        val heroGrowth = engine.evaluateHeroTreeGrowth()
        val treeScale = updateHeroChristmasTree(
            phase = phase,
            ceiling = ceiling,
            floor = floor,
            growth = heroGrowth,
            treeTheme = engine.treeTheme,
            skyTheme = engine.skyTheme,
            ceilingOpen = open,
            shimmerIntensity = engine.treeShimmerIntensity,
            headPos = headPos,
            time = time
        )

        // 6. Whisper-quiet Cloud Crystal showcase dock (fades in once treeGrowthProgress >= 0.98f)
        updateTreeShowcaseDock(
            visible = uiState.treeShowcaseReady && !uiState.hudHidden,
            treeScale = treeScale,
            ceiling = ceiling,
            floor = floor,
            headPos = headPos,
            dt = safeDt
        )
    }

    fun release() {
        if (released) return
        released = true
        skyPrewarmDone.complete(Unit)
        skyTextureLoadJob?.cancel()
        skyTextureLoadJob = null
        treeAssetLoadJob?.cancel()
        treeAssetLoadJob = null
        ownedScope?.cancel()
        mountedAssets.clear()
        snowflakeSlots.clear()
        skySnowflakeSlots.clear()
        balloonSkyOpenScheduler.cancel()
        burstSlots.clear()
        balloonBodyMaterials.clear()
        fairyHaloSlots.clear()
        constellationStars.clear()
        skyDomeMaterial = null
        nightCloudMaterial = null
        constellationLineMaterial = null
        wallBlendMaterial = null
        ceilingFeatherMaterial = null
        treeReticleRingMaterial = null
        treeReticleDotMaterial = null
        fairyHaloMaterial = null
        topperHaloMaterial = null
        crownPointLight = null
        rimPointLight = null
        skyDirectionalLight = null
        shootingStarMaterials.clear()
        auroraMaterials.clear()
        runCatching { attachedIntroPromptEntity?.removeFromParent() }
        runCatching { attachedReticlePromptEntity?.removeFromParent() }
        runCatching { attachedShowcaseDockEntity?.removeFromParent() }
        attachedIntroPromptEntity = null
        attachedReticlePromptEntity = null
        attachedShowcaseDockEntity = null
        runCatching { sceneRoot.destroy(true) }
        disposableMeshes.forEach { mesh -> runCatching { mesh.close() } }
        disposableMeshes.clear()
        disposableMaterials.forEach { mat -> runCatching { mat.close() } }
        disposableMaterials.clear()
        disposableTextures.forEach { tex -> runCatching { tex.close() } }
        disposableTextures.clear()
        textureGen.closeAll()
    }

    /**
     * Attaches the `SpatialView`-owned floating Cloud Crystal `AttachmentPanel` entities for the
     * closed-ceiling intro pill, floor reticle placement pill, and tree showcase dock under
     * [stageSpaceRoot]'s pre-allocated pivots with exact physical scales.
     *
     * Safe to invoke from both `SpatialView.initial` and `SpatialView.update` — only touches ECS
     * when an entity is newly attached or its computed physical scale changes meaningfully.
     */
    fun attachDiegeticPanels(
        introPromptEntity: Entity?,
        reticlePromptEntity: Entity?,
        showcaseDockEntity: Entity?,
        introPromptScale: Float,
        reticlePromptScale: Float,
        showcaseDockScale: Float
    ) {
        if (released) return
        val safeIntroScale = introPromptScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f
        val safeReticleScale = reticlePromptScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f
        val safeDockScale = showcaseDockScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f

        if (introPromptEntity != null) {
            if (attachedIntroPromptEntity !== introPromptEntity) {
                runCatching { attachedIntroPromptEntity?.removeFromParent() }
                attachPanelEntitySafely(introPromptPivot, introPromptEntity, safeIntroScale)
                attachedIntroPromptEntity = introPromptEntity
                lastAppliedIntroPromptScale = safeIntroScale
            } else if (abs(safeIntroScale - lastAppliedIntroPromptScale) > 0.005f) {
                introPromptEntity.components[TransformComponent::class.java]
                    ?.setScaleVector(Vector3(safeIntroScale, safeIntroScale, safeIntroScale))
                lastAppliedIntroPromptScale = safeIntroScale
            }
        }

        if (reticlePromptEntity != null) {
            if (attachedReticlePromptEntity !== reticlePromptEntity) {
                runCatching { attachedReticlePromptEntity?.removeFromParent() }
                attachPanelEntitySafely(reticlePromptPivot, reticlePromptEntity, safeReticleScale)
                attachedReticlePromptEntity = reticlePromptEntity
                lastAppliedReticlePromptScale = safeReticleScale
            } else if (abs(safeReticleScale - lastAppliedReticlePromptScale) > 0.005f) {
                reticlePromptEntity.components[TransformComponent::class.java]
                    ?.setScaleVector(Vector3(safeReticleScale, safeReticleScale, safeReticleScale))
                lastAppliedReticlePromptScale = safeReticleScale
            }
        }

        if (showcaseDockEntity != null) {
            if (attachedShowcaseDockEntity !== showcaseDockEntity) {
                runCatching { attachedShowcaseDockEntity?.removeFromParent() }
                attachPanelEntitySafely(showcaseDockPivot, showcaseDockEntity, safeDockScale)
                attachedShowcaseDockEntity = showcaseDockEntity
                lastAppliedShowcaseDockScale = safeDockScale
            } else if (abs(safeDockScale - lastAppliedShowcaseDockScale) > 0.005f) {
                showcaseDockEntity.components[TransformComponent::class.java]
                    ?.setScaleVector(Vector3(safeDockScale, safeDockScale, safeDockScale))
                lastAppliedShowcaseDockScale = safeDockScale
            }
        }
    }

    /**
     * Attaches an `AttachmentPanel` entity under [pivot] while temporarily enabled in hierarchy so
     * PICO SDK's legacy `AttachmentPanelLegacyDelegate.onAddToTree` callback always registers
     * `isAddedToTree = true` (it returns early when `isEnabledInHierarchy` is false at `addChild`
     * time), then restores [pivot]'s prior enabled state cleanly.
     */
    private fun attachPanelEntitySafely(pivot: Entity, panelEntity: Entity, scale: Float) {
        val wasEnabled = pivot.selfEnabled
        val tc = panelEntity.components[TransformComponent::class.java]
            ?: TransformComponent().also { panelEntity.components.set(it) }
        tc.setPosition(Vector3.ZERO)
        tc.setQuaternion(Quat.identity())
        tc.setScaleVector(Vector3(scale, scale, scale))
        if (!wasEnabled) pivot.enabled = true
        if (!panelEntity.selfEnabled) panelEntity.enabled = true
        pivot.addChild(panelEntity)
        if (!wasEnabled) {
            pivot.enabled = false
            panelEntity.enabled = false
        }
    }

    /**
     * Converts a 3D drag delta from `SpatialView` local space (`endViewPos - originViewPos` from
     * `SpatialViewContent.convertPosition`) into Stage world meters and moves the 4-button menu
     * smoothly with the user's hand while keeping it fixed at the new spot once released.
     */
    fun moveSkyOnlyDockByViewDelta(
        originViewPos: Vector3,
        endViewPos: Vector3,
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        headPos: Vec3
    ) {
        if (released || !hasSmoothedShowcaseDockPos) return
        val stageOrigin = runCatching { sceneRoot.convertPositionTo(originViewPos, null) }.getOrNull() ?: return
        val stageEnd = runCatching { sceneRoot.convertPositionTo(endViewPos, null) }.getOrNull() ?: return
        val dx = stageEnd.x - stageOrigin.x
        val dy = stageEnd.y - stageOrigin.y
        val dz = stageEnd.z - stageOrigin.z
        if (!dx.isFinite() || !dy.isFinite() || !dz.isFinite()) return

        val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = smoothedShowcaseDockPos.x + dx,
            z = smoothedShowcaseDockPos.z + dz,
            ceiling = ceiling,
            wallMarginMeters = 0.25f
        )
        val minY = floor.yMeters + 0.30f
        val maxY = maxOf(minY, ceiling.heightMeters - 0.30f)
        val nextPos = Vec3(clampedX, (smoothedShowcaseDockPos.y + dy).coerceIn(minY, maxY), clampedZ)
        smoothedShowcaseDockPos = nextPos
        val rot = computeBillboardFacingUser(nextPos, headPos, maxPitchDegrees = 26f)
        fixedSkyOnlyDockRot = rot

        val pivotScale = 0.86f + 0.14f * RitualEngine.smootherstep(showcaseDockReveal)
        applyPanelTransformIfChanged(
            pivot = showcaseDockPivot,
            pos = nextPos,
            rot = rot,
            scale = pivotScale,
            lastPos = lastShowcaseDockPos,
            lastRot = lastShowcaseDockRot,
            lastScale = lastShowcaseDockPivotScale,
            onUpdated = { p, r, s ->
                lastShowcaseDockPos = p
                lastShowcaseDockRot = r
                lastShowcaseDockPivotScale = s
            }
        )
    }

    private fun setupDockDragHandle() {
        val barMesh = trackMesh(MeshResource.createBox(Vector3(0.16f, 0.009f, 0.009f), 0.0045f))
        val barMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                setApplyToneMapping(false)
                setBaseColor(Color4(0.96f, 0.98f, 1.00f, 0.82f))
            }
        )
        dockDragHandleEntity.components.set(ModelComponent(barMesh, barMat))
        dockDragHandleEntity.components.set(InteractableComponent())
        dockDragHandleEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createBox(Vector3(0.46f, 0.072f, 0.08f))),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        dockDragHandleEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, -0.046f, 0.004f))
        })
        showcaseDockPivot.addChild(dockDragHandleEntity)
    }

    /**
     * Returns the ceiling's unit horizontal left-to-right `+U` axis transformed into `SpatialView`
     * local XZ coordinates for projecting direct pinch-drag deltas.
     */
    fun getCeilingRightAxisInViewSpace(ceiling: CeilingPlacement): Pair<Float, Float> {
        val rad = (ceiling.yawDegrees * PI / 180.0).toFloat()
        val stageRight = Vector3(cos(rad), 0f, -sin(rad))
        val viewRight = stageToViewRotation.rotateVector(stageRight)
        val len = hypot(viewRight.x, viewRight.z)
        return if (len.isFinite() && len > 1e-4f) {
            (viewRight.x / len) to (viewRight.z / len)
        } else {
            1f to 0f
        }
    }

    private fun syncStageCoordinateFrame() {
        runCatching {
            val origin = sceneRoot.convertPositionFrom(Vector3.ZERO, null)
            val rotation = sceneRoot.convertRotationFrom(Quat.identity(), null)
            val scale = sceneRoot.convertScaleFrom(Vector3.ONE, null)
            if (origin.x.isFinite() && origin.y.isFinite() && origin.z.isFinite() && rotation.isFinite()) {
                stageToViewRotation = rotation
                val validScale = scale.x.isFinite() && scale.y.isFinite() && scale.z.isFinite() &&
                    scale.x > 0.01f && scale.y > 0.01f && scale.z > 0.01f
                val posChanged = lastStagePos?.let { p ->
                    abs(p.x - origin.x) > 1e-4f || abs(p.y - origin.y) > 1e-4f || abs(p.z - origin.z) > 1e-4f
                } ?: true
                val rotChanged = lastStageRot?.let { r ->
                    abs(r.x * rotation.x + r.y * rotation.y + r.z * rotation.z + r.w * rotation.w) < 0.999999f
                } ?: true
                val scaleChanged = validScale && (lastStageScale?.let { s ->
                    abs(s.x - scale.x) > 1e-4f || abs(s.y - scale.y) > 1e-4f || abs(s.z - scale.z) > 1e-4f
                } ?: true)
                if (posChanged || rotChanged || scaleChanged) {
                    stageSpaceRoot.components[TransformComponent::class.java]?.apply {
                        if (posChanged) {
                            setPosition(origin)
                            lastStagePos = origin
                        }
                        if (rotChanged) {
                            setQuaternion(rotation)
                            lastStageRot = rotation
                        }
                        if (scaleChanged) {
                            setScaleVector(scale)
                            lastStageScale = scale
                        }
                    }
                }
                val prev = lastStageOriginLogged
                if (prev == null ||
                    abs(prev.x - origin.x) > 0.02f ||
                    abs(prev.y - origin.y) > 0.02f ||
                    abs(prev.z - origin.z) > 0.02f
                ) {
                    lastStageOriginLogged = origin
                    Log.i(
                        TAG,
                        String.format(
                            Locale.US,
                            "Stage->SpatialView frame synced: origin=(%.3f,%.3f,%.3f) quat=(%.3f,%.3f,%.3f,%.3f) scale=(%.3f,%.3f,%.3f)",
                            origin.x, origin.y, origin.z,
                            rotation.x, rotation.y, rotation.z, rotation.w,
                            scale.x, scale.y, scale.z
                        )
                    )
                }
            }
        }
    }

    private fun setupLighting() {
        val dirEntity = Entity().apply {
            setName("sky_directional_light")
            val light = DirectionalLightComponent(
                color = Color4(0.84f, 0.93f, 0.98f, 1f),
                intensity = 880f,
                castsShadowEnabled = false
            )
            skyDirectionalLight = light
            components.set(light)
            components.set(TransformComponent().apply {
                setPosition(Vector3(0f, 3.2f, -1.2f))
                setEulerAngles(EulerAngles(-62f, 18f, 0f))
            })
        }
        stageSpaceRoot.addChild(dirEntity)
    }

    private fun setupCeilingSkyPortal() {
        skyWorldEntity.components.set(PortalWorldComponent())
        skyWorldEntity.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
        })

        // Upper-hemisphere infinite-distance sky dome pivot (R = 180 m, stereo vergence < 0.02 deg)
        val domeMesh = trackMesh(MeshResource.createSphere(radius = 180f))
        val domeMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setApplyToneMapping(false)
                setBaseColor(Color4.WHITE)
            }
        )
        skyDomeMaterial = domeMat
        textureGen.installInitialPlaceholderSkyDome(SkyTheme.NORDIC_EMERALD_AURORA) { placeholderTex ->
            bindClampedTexture(domeMat, placeholderTex)
        }
        skyDomePivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
        })
        skyDomeFallbackEntity.components.set(ModelComponent(domeMesh, domeMat))
        skyDomeFallbackEntity.components.set(TransformComponent())
        skyDomePivot.addChild(skyDomeFallbackEntity)
        skyWorldEntity.addChild(skyDomePivot)

        // High-altitude drifting wispy winter night clouds canopy (R = 96 m, strictly inside aurora)
        val cloudMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(Color4(1f, 1f, 1f, NIGHT_CLOUD_BASE_ALPHA))
            }
        )
        nightCloudMaterial = cloudMat
        nightCloudPivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
        })
        nightCloudPivot.enabled = false
        skyWorldEntity.addChild(nightCloudPivot)

        // ~120 pre-allocated pinpoint 3D background stars (R = 10.6 m) for crisp 4K/eye depth parallax
        setupBackgroundStars()
        skyWorldEntity.addChild(backgroundStarsRoot)

        // 2 pre-allocated animated 3D shooting stars (R = 10.2 m) streaking across the open sky
        setupShootingStars()
        skyWorldEntity.addChild(shootingStarsRoot)

        // 3D Winter Night Constellations inside the portal world (only revealed through open ceiling)
        setupConstellations()
        skyWorldEntity.addChild(constellationsRoot)

        // 3 layered additive aurora curtains floating high above the ceiling inside the portal world
        // (replaced seamlessly by curved 3D Blender aurora_curtain_1..3.glb meshes when loaded)
        val auroraFallbackMesh = trackMesh(MeshResource.createPlane(width = 11.5f, height = 3.2f))
        val auroraOffsets = arrayOf(
            Triple(Vector3(0f, 4.2f, -3.4f), EulerAngles(-24f, 0f, 0f), 1.0f),
            Triple(Vector3(-1.4f, 5.1f, -2.0f), EulerAngles(-34f, 22f, 0f), 0.85f),
            Triple(Vector3(1.6f, 5.8f, -4.4f), EulerAngles(-18f, -24f, 0f), 0.78f)
        )
        auroraFallbackEntities.forEachIndexed { idx, fallbackEntity ->
            val mat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4.WHITE)
                }
            )
            auroraMaterials.add(mat)
            fallbackEntity.components.set(ModelComponent(auroraFallbackMesh, mat))
            val (pos, euler, scale) = auroraOffsets[idx]
            fallbackEntity.components.set(TransformComponent().apply {
                setPosition(pos)
                setEulerAngles(euler)
                setScaleVector(Vector3(scale))
            })
            skyWorldEntity.addChild(fallbackEntity)

            auroraAuthoredPivots[idx].components.set(TransformComponent().apply {
                setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
            })
            auroraAuthoredPivots[idx].enabled = false
            skyWorldEntity.addChild(auroraAuthoredPivots[idx])
        }

        // Horizontal ceiling portal plane (unit 1x1m in XY, rotated +90 deg X so it lies flat overhead)
        val portalPlaneMesh = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))
        val portalMat = trackMaterial(PortalMaterial())
        val portalComp = PortalComponent(
            targetEntity = skyWorldEntity,
            enable = false,
            doubleSide = true,
            allowClipping = true,
            allowEntityCrossing = false
        )
        portalComponent = portalComp
        ceilingPortalEntity.components.set(ModelComponent(portalPlaneMesh, portalMat))
        ceilingPortalEntity.components.set(portalComp)
        ceilingPortalEntity.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
            setEulerAngles(EulerAngles(90f, 0f, 0f))
            setScaleVector(Vector3(0.001f, CeilingPlacement.DEFAULT_ROOM_SPAN_METERS, 1f))
        })
        ceilingPortalEntity.enabled = false

        // 4 architectural ceiling boundary rail pivots (completely hidden while closed)
        leftTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 90f, 0f))
        })
        leftTrimPivot.enabled = false
        rightTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 90f, 0f))
        })
        rightTrimPivot.enabled = false
        frontTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 0f, 0f))
        })
        frontTrimPivot.enabled = false
        backTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 0f, 0f))
        })
        backTrimPivot.enabled = false

        // 4 vertical wall-wash gradient curtains + 4 horizontal ceiling-edge feather strips
        // (all share 1 unit plane mesh, strictly disabled while closed)
        setupCeilingEdgeBlendMeshes(portalPlaneMesh)

        // Interactive ceiling hitbox for direct pinch-drag swipe and tap-to-cycle sky mood
        ceilingInteractEntity.components.set(InteractableComponent())
        ceilingInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, -0.04f, 0f))
        })
        updateCeilingColliderIfNeeded(
            CeilingPlacement.DEFAULT_ROOM_SPAN_METERS,
            CeilingPlacement.DEFAULT_ROOM_SPAN_METERS
        )
    }

    /**
     * Pre-allocates the 180-entity 3-tier billboard snowfall pool (27 near bokeh, 81 mid 6-point
     * crystals, 72 far veil specks) sharing 1 unit plane mesh (`360` tris total), 3 procedural
     * textures, and 3 `UnlitMaterial(BlendingMode.TRANSPARENT)` materials (zero per-flake
     * `setBaseColor` calls at runtime).
     */
    /**
     * Pops balloon [index] (`0..9`) with an immediate flash-expansion + radial sparkle explosion.
     * Returns `true` when that pop was the **final remaining balloon** so the caller starts the
     * 5-second countdown before the ceiling sky opens slowly.
     */
    fun popBalloon(index: Int): Boolean {
        if (released || index !in 0 until BALLOON_COUNT) return false
        if (balloonPopped[index]) return false

        balloonPopped[index] = true
        balloonPopFlash[index] = 1f
        setEnabledIfChanged(balloonInteractEntities[index], false)
        triggerBalloonBurstParticles(index, balloonWorldPositions[index])

        val allDone = balloonPopped.all { it }
        if (allDone) {
            balloonsAllPopped = true
        }
        return allDone
    }

    /**
     * Evaluates the discrete Chinese-only spatial guide stage:
     * - Before the first balloon is clicked: show launch guide (`FIND_AND_POP_BALLOONS`).
     * - Immediately after clicking the first balloon: hide (`HIDDEN`) while popping remaining balloons.
     * - Once all balloons are cracked: show directional sign (`LOOK_UP_ROOF_OPENING`) right below
     *   the starting roof opening side until the ceiling opens past `14%`.
     */
    fun currentBalloonGuideState(
        ceilingOpen: Float,
        targetCeilingOpen: Float
    ): BalloonGuideState {
        if (released || ceilingOpen >= ROOF_SIGN_HIDE_OPEN_THRESHOLD) {
            return BalloonGuideState(BalloonGuideStage.HIDDEN, 0)
        }
        if (balloonSkyOpenScheduler.isPending ||
            (balloonsAllPopped && !balloonsAllowWhenSkyOpen && ceilingOpen < ROOF_SIGN_HIDE_OPEN_THRESHOLD)
        ) {
            return BalloonGuideState(BalloonGuideStage.LOOK_UP_ROOF_OPENING, 0)
        }
        if (!balloonsAllPopped &&
            !balloonsAllowWhenSkyOpen &&
            ceilingOpen < 0.04f &&
            targetCeilingOpen < 0.5f &&
            balloonPopped.none { it }
        ) {
            return BalloonGuideState(BalloonGuideStage.FIND_AND_POP_BALLOONS, BALLOON_COUNT)
        }
        return BalloonGuideState(BalloonGuideStage.HIDDEN, 0)
    }

    /** Schedules the ceiling sky to open 5 seconds after the final balloon is cracked. */
    fun scheduleSkyOpenAfterBalloonPop() {
        hasOpenedSkySinceBalloonReset = false
        balloonSkyOpenScheduler.schedule()
    }

    /** Cancels any pending post-balloon sky-open countdown. */
    fun cancelPendingSkyOpenAfterBalloonPop() {
        balloonSkyOpenScheduler.cancel()
    }

    /**
     * Advances the post-balloon sky-open countdown by [dt] seconds.
     * Returns `true` once the 5-second delay completes so the caller opens the ceiling sky.
     */
    fun stepPendingSkyOpenAfterBalloonPop(dt: Float): Boolean {
        if (released) return false
        return balloonSkyOpenScheduler.step(dt)
    }

    /** Hides all balloons cleanly (e.g. if the sky is opened from the showcase dock). */
    fun dismissAllBalloons() {
        balloonSkyOpenScheduler.cancel()
        for (i in 0 until BALLOON_COUNT) {
            balloonPopped[i] = true
            balloonPopFlash[i] = 0f
            setEnabledIfChanged(balloonPivots[i], false)
            setEnabledIfChanged(balloonInteractEntities[i], false)
        }
        balloonsAllPopped = true
        balloonsAllowWhenSkyOpen = false
    }

    /** Respawns all 10 balloons together in a single batch when the sky closes or replays. */
    fun resetBalloonsForClosedSky() {
        balloonSkyOpenScheduler.cancel()
        for (i in 0 until BALLOON_COUNT) {
            balloonPopped[i] = false
            balloonPopFlash[i] = 0f
            balloonRoomAnchors[i] = null
            setEnabledIfChanged(balloonPivots[i], true)
            setEnabledIfChanged(balloonInteractEntities[i], true)
        }
        balloonSpawnRound++
        balloonRoomAnchorsReady = false
        balloonAnchorsLockedToRealRoom = false
        balloonsAllPopped = false
        hasOpenedSkySinceBalloonReset = false
        balloonsAppearProgress = 0f
    }

    /** Respawns all 5 festive balloons scattered across the room under the open snowy sky. */
    fun respawnBalloonsUnderOpenSky() {
        balloonsAllowWhenSkyOpen = true
        resetBalloonsForClosedSky()
    }

    private suspend fun mountBalloonInstance(idx: Int, authored: Entity?) {
        val callerJob = currentCoroutineContext()[Job]
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            if (released || callerJob?.isCancelled == true) {
                runCatching { authored?.destroy(true) }
            } else {
                val entity = authored ?: assetRenderer.createProceduralFallback(SpatialAssetId.CHRISTMAS_BALLOON)
                val bodyMat = balloonBodyMaterials.getOrNull(idx)
                if (bodyMat != null) {
                    applyBalloonBodyMaterial(entity, bodyMat)
                }
                balloonPivots[idx].addChild(entity)
                if (idx == 0) {
                    Log.i(TAG, "Mounted ${BALLOON_COUNT}x christmas_balloon.glb (${if (authored != null) "authored GLB" else "fallback"})")
                }
            }
        }
    }

    private fun applyBalloonBodyMaterial(entity: Entity, bodyMat: PhysicallyBasedMaterial) {
        val name = entity.getName()
        if (name.contains("Balloon_Body", ignoreCase = true) || name.startsWith("fallback_")) {
            entity.components[ModelComponent::class.java]?.let { mc ->
                if (mc.materials.size > 0) {
                    mc.materials[0] = bodyMat
                }
            }
        }
        entity.getChildren().forEach { child ->
            applyBalloonBodyMaterial(child, bodyMat)
        }
    }

    private fun setupBalloonCluster() {
        balloonsRoot.components.set(TransformComponent())
        burstParticlesRoot.components.set(TransformComponent())
        burstParticlesRoot.enabled = false

        val palette = arrayOf(
            Triple(RgbColor(0.86f, 0.10f, 0.16f), 0.18f, 0.14f), // Royal Crimson
            Triple(RgbColor(0.96f, 0.76f, 0.28f), 0.76f, 0.18f), // Champagne Gold
            Triple(RgbColor(0.08f, 0.64f, 0.38f), 0.24f, 0.14f), // Nordic Emerald
            Triple(RgbColor(0.95f, 0.96f, 0.99f), 0.22f, 0.12f), // Pearl Ivory
            Triple(RgbColor(0.92f, 0.34f, 0.48f), 0.44f, 0.15f), // Festive Rose-Gold
            Triple(RgbColor(0.24f, 0.56f, 0.94f), 0.32f, 0.14f), // Frost Sapphire
            Triple(RgbColor(0.94f, 0.54f, 0.18f), 0.58f, 0.16f)  // Warm Copper-Gold
        )
        val particleMesh = trackMesh(MeshResource.createSphere(radius = 1f))

        for (i in 0 until BALLOON_COUNT) {
            val (col, met, rgh) = palette[i % palette.size]
            val pbr = trackMaterial(
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(col.toColor4(1f))
                    setMetallic(met)
                    setRoughness(rgh)
                }
            )
            balloonBodyMaterials.add(pbr)

            val pivot = balloonPivots[i]
            pivot.components.set(TransformComponent())
            pivot.enabled = true
            val hitbox = balloonInteractEntities[i]
            hitbox.components.set(InteractableComponent())
            hitbox.components.set(
                CollisionComponent(
                    collisionShape = listOf(ShapeResource.createBox(Vector3(0.30f, 0.34f, 0.30f))),
                    physicsMaterial = PhysicsMaterialResource()
                )
            )
            hitbox.components.set(TransformComponent())
            hitbox.enabled = true
            pivot.addChild(hitbox)
            balloonsRoot.addChild(pivot)

            // Pre-allocate 12 glowing burst particles per balloon (60 total, 1 shared sphere mesh)
            val burstMat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4(col.r * 0.75f + 0.25f, col.g * 0.75f + 0.25f, col.b * 0.75f + 0.25f, 0.95f))
                }
            )
            for (p in 0 until BURST_PARTICLES_PER_BALLOON) {
                val tc = TransformComponent().apply {
                    setScaleVector(Vector3(MIN_SCALE))
                }
                val pe = Entity().apply {
                    setName("balloon_${i}_burst_$p")
                    components.set(ModelComponent(particleMesh, burstMat))
                    components.set(tc)
                    enabled = false
                }
                burstParticlesRoot.addChild(pe)
                burstSlots.add(BalloonBurstParticle(balloonIdx = i, entity = pe, transform = tc))
            }
        }
        balloonsRoot.enabled = true
    }

    private fun triggerBalloonBurstParticles(balloonIdx: Int, origin: Vec3) {
        val base = balloonIdx * BURST_PARTICLES_PER_BALLOON
        for (k in 0 until BURST_PARTICLES_PER_BALLOON) {
            val slot = burstSlots[base + k]
            val azimuth = k * GOLDEN_ANGLE_RAD + balloonIdx * 0.7f
            val elev = ((k % 5) - 2) * 0.34f
            val speed = 0.72f + (k % 4) * 0.26f
            slot.px = origin.x
            slot.py = origin.y
            slot.pz = origin.z
            slot.vx = cos(azimuth) * cos(elev) * speed
            slot.vy = sin(elev) * speed + 0.28f
            slot.vz = sin(azimuth) * cos(elev) * speed
            slot.age = 0f
            slot.lifetime = 0.46f + (k % 3) * 0.10f
            slot.baseRadius = 0.014f + (k % 3) * 0.006f
            slot.active = true
            slot.entity.enabled = true
        }
        setEnabledIfChanged(burstParticlesRoot, true)
    }

    private fun updateBalloonCluster(
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        ceilingOpen: Float,
        targetCeilingOpen: Float,
        headPos: Vec3,
        headForwardXZ: Vec3,
        dt: Float,
        time: Float
    ) {
        if (ceilingOpen > 0.08f) {
            hasOpenedSkySinceBalloonReset = true
        }
        // Respawn all 5 balloons smoothly ONLY after the sky has opened and later closed again
        // (never during the 5-second post-pop countdown before the roof opens).
        if (ceilingOpen <= 0.02f && targetCeilingOpen <= 0.02f) {
            balloonsAllowWhenSkyOpen = false
            if (balloonsAllPopped && hasOpenedSkySinceBalloonReset && !balloonSkyOpenScheduler.isPending) {
                resetBalloonsForClosedSky()
            }
        }
        // If sky opened externally before the user respawned balloons under the open sky, dismiss them
        if (!balloonsAllowWhenSkyOpen && !balloonsAllPopped && (ceilingOpen > 0.04f || targetCeilingOpen > 0.5f)) {
            dismissAllBalloons()
        }

        // Update any active radial explosion burst particles
        var anyBurstActive = false
        for (i in 0 until burstSlots.size) {
            val s = burstSlots[i]
            if (!s.active) continue
            s.age += dt
            if (s.age >= s.lifetime) {
                s.active = false
                s.entity.enabled = false
                continue
            }
            anyBurstActive = true
            s.px += s.vx * dt
            s.py += s.vy * dt
            s.pz += s.vz * dt
            s.vy -= 1.45f * dt
            val frac = (s.age / s.lifetime).coerceIn(0f, 1f)
            val rad = (s.baseRadius * (1f - frac * frac)).coerceAtLeast(MIN_SCALE)
            s.transform.setPosition(Vector3(s.px, s.py, s.pz))
            s.transform.setScaleVector(Vector3(rad))
        }
        setEnabledIfChanged(burstParticlesRoot, anyBurstActive)

        val anyBalloonVisible = !balloonsAllPopped || balloonPopFlash.any { it > 0.01f }
        setEnabledIfChanged(balloonsRoot, anyBalloonVisible)
        if (!anyBalloonVisible) return

        balloonsAppearProgress = (balloonsAppearProgress + dt / 0.65f).coerceIn(0f, 1f)
        val appearEase = RitualEngine.smootherstep(balloonsAppearProgress)

        // Single batch of 10 balloons: 7 scattered across the room + 3 floating higher near
        // the roof opening side, all visible together right from launch.
        val shouldReseedForRealRoom = ceiling.source.isRealWorldLocked &&
            !balloonAnchorsLockedToRealRoom &&
            balloonPopped.none { it }
        if (!balloonRoomAnchorsReady || shouldReseedForRealRoom) {
            val seed = BALLOON_SCATTER_SEED_BASE + balloonSpawnRound * 7919
            val roomGroup = BalloonSkyOpenScheduler.generateRoomBalloonAnchors(
                count = ROOM_SCATTER_BALLOON_COUNT,
                ceiling = ceiling,
                floor = floor,
                headPos = headPos,
                seed = seed
            )
            val roofSideGroup = BalloonSkyOpenScheduler.generateRoofOpeningSideBalloonAnchors(
                count = ROOF_SIDE_BALLOON_COUNT,
                ceiling = ceiling,
                floor = floor,
                headPos = headPos,
                seed = seed + 3571
            )
            for (i in 0 until ROOM_SCATTER_BALLOON_COUNT) {
                balloonRoomAnchors[i] = roomGroup.getOrNull(i)
            }
            for (i in 0 until ROOF_SIDE_BALLOON_COUNT) {
                balloonRoomAnchors[ROOM_SCATTER_BALLOON_COUNT + i] = roofSideGroup.getOrNull(i)
            }
            balloonRoomAnchorsReady = true
            balloonAnchorsLockedToRealRoom = ceiling.source.isRealWorldLocked
        }

        for (i in 0 until BALLOON_COUNT) {
            if (balloonPopped[i]) {
                if (balloonPopFlash[i] > 0f) {
                    balloonPopFlash[i] = (balloonPopFlash[i] - dt / 0.065f).coerceAtLeast(0f)
                    if (balloonPopFlash[i] > 0f) {
                        val flashScale = 1f + (1f - balloonPopFlash[i]) * 0.45f
                        balloonPivots[i].components[TransformComponent::class.java]
                            ?.setScaleVector(Vector3(flashScale))
                    } else {
                        setEnabledIfChanged(balloonPivots[i], false)
                    }
                } else {
                    setEnabledIfChanged(balloonPivots[i], false)
                }
                continue
            }

            setEnabledIfChanged(balloonPivots[i], true)
            setEnabledIfChanged(balloonInteractEntities[i], true)

            val anchor = balloonRoomAnchors[i] ?: Vec3(ceiling.centerXMeters, headPos.y, ceiling.centerZMeters)
            val (cx, cz) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                x = anchor.x,
                z = anchor.z,
                ceiling = ceiling,
                wallMarginMeters = 0.40f
            )
            val bob = sin(time * (1.35f + (i % 7) * 0.19f) + i * 1.25f) * 0.045f
            val minY = floor.yMeters + 0.95f
            val maxY = maxOf(minY, ceiling.heightMeters - 0.34f)
            val baseY = anchor.y.coerceIn(minY, maxY)
            val y = baseY + bob - (1f - appearEase) * 0.45f
            balloonWorldPositions[i] = Vec3(cx, y, cz)

            val swayZ = sin(time * (1.25f + i * 0.17f) + i * 0.9f) * 4.5f
            val swayX = cos(time * (1.05f + i * 0.15f) + i * 1.6f) * 3.0f
            val sc = appearEase.coerceAtLeast(MIN_SCALE)
            balloonPivots[i].components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(cx, y, cz))
                setEulerAngles(EulerAngles(swayX, (i * 42f + sin(time * 0.6f + i) * 12f), swayZ))
                setScaleVector(Vector3(sc))
            }
        }
    }

    private fun setupSnowfallSpritePool() {
        snowfallRoot.components.set(TransformComponent())
        snowfallRoot.enabled = false

        skySnowfallRoot.components.set(TransformComponent())
        skySnowfallRoot.enabled = false
        skyWorldEntity.addChild(skySnowfallRoot)

        val quadMesh = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))
        val tierTextures = SnowSpriteTextures.createAllTierTextures()
        for (tex in tierTextures) {
            trackTexture(tex)
        }
        val tierMaterials = Array(SnowTier.ALL.size) { tierIdx ->
            val tier = SnowTier.ALL[tierIdx]
            trackMaterial(
                UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    // Fixed per-tier translucency set once at creation; runtime fade uses quad scale.
                    setBaseColor(Color4(1f, 1f, 1f, tier.materialAlpha))
                }
            ).also { mat ->
                bindClampedTexture(mat, tierTextures[tierIdx])
            }
        }

        for (i in 0 until snowfallField.flakeCount) {
            val tierIdx = snowfallField.tierIndices[i]
            val transform = TransformComponent().apply {
                setPosition(Vector3.ZERO)
                setQuaternion(Quat.identity())
                setScaleVector(Vector3(MIN_SCALE, MIN_SCALE, 1f))
            }
            val entity = Entity().apply {
                setName("snowflake_$i")
                components.set(ModelComponent(quadMesh, tierMaterials[tierIdx]))
                components.set(transform)
                enabled = false
            }
            snowfallRoot.addChild(entity)
            snowflakeSlots.add(SnowflakeSpriteSlot(entity = entity, transform = transform))
        }

        for (i in 0 until skySnowfallField.flakeCount) {
            val tierIdx = skySnowfallField.tierIndices[i]
            val transform = TransformComponent().apply {
                setPosition(Vector3.ZERO)
                setQuaternion(Quat.identity())
                setScaleVector(Vector3(MIN_SCALE, MIN_SCALE, 1f))
            }
            val entity = Entity().apply {
                setName("sky_snowflake_$i")
                components.set(ModelComponent(quadMesh, tierMaterials[tierIdx]))
                components.set(transform)
                enabled = false
            }
            skySnowfallRoot.addChild(entity)
            skySnowflakeSlots.add(SnowflakeSpriteSlot(entity = entity, transform = transform))
        }
        val totalFlakes = snowfallField.flakeCount + skySnowfallField.flakeCount
        Log.i(
            TAG,
            "Initialized $totalFlakes-flake two-stage sky-to-room billboard snow pool " +
                "(${skySnowfallField.flakeCount} sky + ${snowfallField.flakeCount} room, " +
                "1 plane mesh = ${totalFlakes * 2} tris, ${tierTextures.size} textures, ${tierMaterials.size} materials)"
        )
    }

    /**
     * Pre-allocates the 4 vertical wall-wash gradient curtains (`y ∈ [-0.36 m, 0]`, facing inward)
     * and 4 horizontal ceiling-edge feather strips (`y ≈ -0.004 m`, extending `~0.26 m` inward into
     * the open sky). All 8 share [unitPlaneMesh] and stay strictly `enabled = false` while closed.
     */
    private fun setupCeilingEdgeBlendMeshes(unitPlaneMesh: MeshResource) {
        val wallTex = textureGen.createWallBlendGradientTexture()
        val wallMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(EdgeBlendProfile.wallTintForTheme(SkyTheme.NORDIC_EMERALD_AURORA).toColor4(0f))
            }
        )
        bindClampedTexture(wallMat, wallTex)
        wallBlendMaterial = wallMat
        lastWallBlendTheme = SkyTheme.NORDIC_EMERALD_AURORA
        lastWallBlendAlpha = 0f

        val featherTex = textureGen.createCeilingEdgeFeatherTexture()
        val featherMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(EdgeBlendProfile.ceilingFeatherTintForTheme(SkyTheme.NORDIC_EMERALD_AURORA).toColor4(0f))
            }
        )
        bindClampedTexture(featherMat, featherTex)
        ceilingFeatherMaterial = featherMat
        lastCeilingFeatherTheme = SkyTheme.NORDIC_EMERALD_AURORA
        lastCeilingFeatherAlpha = 0f

        fun initStrip(entity: Entity, material: UnlitMaterial, rotation: Quat) {
            entity.components.set(ModelComponent(unitPlaneMesh, material))
            entity.components.set(TransformComponent().apply {
                setPosition(Vector3.ZERO)
                setQuaternion(rotation)
                setScaleVector(Vector3(1f, 1f, 1f))
            })
            entity.enabled = false
        }

        initStrip(wallBlendLeftEntity, wallMat, WALL_CURTAIN_ROT_LEFT)
        initStrip(wallBlendRightEntity, wallMat, WALL_CURTAIN_ROT_RIGHT)
        initStrip(wallBlendFrontEntity, wallMat, WALL_CURTAIN_ROT_FRONT)
        initStrip(wallBlendBackEntity, wallMat, WALL_CURTAIN_ROT_BACK)

        initStrip(ceilingFeatherLeftEntity, featherMat, CEILING_FEATHER_ROT_LEFT)
        initStrip(ceilingFeatherRightEntity, featherMat, CEILING_FEATHER_ROT_RIGHT)
        initStrip(ceilingFeatherFrontEntity, featherMat, CEILING_FEATHER_ROT_FRONT)
        initStrip(ceilingFeatherBackEntity, featherMat, CEILING_FEATHER_ROT_BACK)
    }

    /**
     * Pre-allocates ~120 pinpoint 3D background stars across the overhead hemisphere (`R = 10.6 m`)
     * sharing 1 tiny sphere mesh + 3 spectral [UnlitMaterial]s under [backgroundStarsRoot].
     * Rotates in sidereal sync with the sky dome with zero per-star per-frame work.
     */
    private fun setupBackgroundStars() {
        backgroundStarsRoot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
            setScaleVector(Vector3(SKY_WORLD_SCALE))
        })
        backgroundStarsRoot.enabled = false

        val pinpointMesh = trackMesh(MeshResource.createSphere(radius = 1f))
        val spectralMaterials = BackgroundStarSpectralClass.entries.associateWith { spectral ->
            trackMaterial(
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setApplyToneMapping(false)
                    setBaseColor(spectral.color.toColor4(1f))
                }
            )
        }

        BackgroundStarCatalog.stars.forEachIndexed { idx, spec ->
            val mat = spectralMaterials.getValue(spec.spectralClass)
            val starEntity = Entity().apply {
                setName("bg_star_$idx")
                components.set(ModelComponent(pinpointMesh, mat))
                components.set(TransformComponent().apply {
                    setPosition(spec.position.toVector3())
                    setScaleVector(Vector3(spec.radiusMeters))
                })
            }
            backgroundStarsRoot.addChild(starEntity)
        }
    }

    /**
     * Pre-allocates 2 animated 3D shooting stars (`R = 10.2 m`) sharing 1 cylinder mesh inside
     * [skyWorldEntity] so they streak cleanly across the open sky with zero per-frame allocations.
     */
    private fun setupShootingStars() {
        shootingStarsRoot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
            setScaleVector(Vector3(SKY_WORLD_SCALE))
        })
        shootingStarsRoot.enabled = false

        val streakMesh = trackMesh(MeshResource.createCylinder(height = 1f, radius = 1f))
        shootingStarEntities.forEachIndexed { idx, entity ->
            val mat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4(0.92f, 0.96f, 1.00f, 0f))
                }
            )
            shootingStarMaterials.add(mat)
            entity.components.set(ModelComponent(streakMesh, mat))
            entity.components.set(TransformComponent())
            entity.enabled = false
            shootingStarsRoot.addChild(entity)
        }
    }

    /**
     * Pre-allocates all 6 winter constellations (3D glowing star orbs, soft radial glow halos,
     * and luminous connecting vector lines) under [constellationsRoot] inside [skyWorldEntity].
     *
     * All star cores share 1 sphere mesh, all halos share 1 plane mesh + glow texture, and all
     * connecting lines share 1 cylinder mesh + 1 theme-aware [UnlitMaterial] for locked 90 FPS.
     */
    private fun setupConstellations() {
        constellationsRoot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, SKY_CENTER_Y_OFFSET, 0f))
            setScaleVector(Vector3(SKY_WORLD_SCALE))
        })
        constellationsRoot.enabled = false

        val starOrbMesh = trackMesh(MeshResource.createSphere(radius = 1f))
        val starHaloMesh = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))
        val lineCylinderMesh = trackMesh(MeshResource.createCylinder(height = 1f, radius = 1f))
        val glowOrbTex = textureGen.createGlowOrbTexture()

        val initialLineColor = ConstellationCatalog.lineColorForTheme(SkyTheme.NORDIC_EMERALD_AURORA)
        val lineMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(initialLineColor.toColor4())
            }
        )
        constellationLineMaterial = lineMat
        lastConstellationLineTheme = SkyTheme.NORDIC_EMERALD_AURORA
        lastConstellationLineAlpha = initialLineColor.a

        var starGlobalIndex = 0
        ConstellationCatalog.constellations.forEach { spec ->
            val domePositions = spec.stars.map { it.toDomePosition() }

            // 1. Star orbs + radial glow halos
            spec.stars.forEachIndexed { starIdx, star ->
                val pos = domePositions[starIdx]
                val posVec = pos.toVector3()
                val coreRadius = ConstellationCatalog.starCoreRadiusMeters(star.magnitude)
                val haloSize = ConstellationCatalog.starHaloSizeMeters(star.magnitude, star.isHero)
                val baseHaloAlpha = if (star.isHero) 0.82f else 0.48f

                val orbMat = trackMaterial(
                    UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                        setApplyToneMapping(false)
                        setBaseColor(star.color.toColor4(1f))
                    }
                )
                val orbTransform = TransformComponent().apply {
                    setPosition(posVec)
                    setScaleVector(Vector3(coreRadius))
                }
                val orbEntity = Entity().apply {
                    setName("constellation_${spec.id}_star_$starIdx")
                    components.set(ModelComponent(starOrbMesh, orbMat))
                    components.set(orbTransform)
                }
                constellationsRoot.addChild(orbEntity)

                val haloMat = trackMaterial(
                    UnlitMaterial.create(BlendingMode.ADD).apply {
                        setCullingMode(MaterialCullingMode.NONE)
                        setDepthWrite(false)
                        setApplyToneMapping(false)
                        bindClampedTexture(this, glowOrbTex)
                        setBaseColor(star.color.toColor4(baseHaloAlpha))
                    }
                )
                val haloRot = ConstellationCatalog.computeInwardFacingRotation(pos).toQuat()
                val haloTransform = TransformComponent().apply {
                    setPosition(posVec)
                    setQuaternion(haloRot)
                    setScaleVector(Vector3(haloSize, haloSize, 1f))
                }
                val haloEntity = Entity().apply {
                    setName("constellation_${spec.id}_halo_$starIdx")
                    components.set(ModelComponent(starHaloMesh, haloMat))
                    components.set(haloTransform)
                }
                constellationsRoot.addChild(haloEntity)

                constellationStars.add(
                    ConstellationStarSlot(
                        orbTransform = orbTransform,
                        haloTransform = haloTransform,
                        baseCoreRadius = coreRadius,
                        baseHaloSize = haloSize,
                        twinkleSpeed = 1.45f + (starGlobalIndex % 5) * 0.34f,
                        phase = starGlobalIndex * 1.17f
                    )
                )
                starGlobalIndex++
            }

            // 2. Delicate luminous connecting lines between star pairs
            spec.edges.forEachIndexed { edgeIdx, edge ->
                val start = domePositions[edge.fromIndex]
                val end = domePositions[edge.toIndex]
                val seg = ConstellationCatalog.computeSegmentTransform(start, end)
                if (seg.length <= 1e-4f) return@forEachIndexed

                val lineEntity = Entity().apply {
                    setName("constellation_${spec.id}_line_$edgeIdx")
                    components.set(ModelComponent(lineCylinderMesh, lineMat))
                    components.set(TransformComponent().apply {
                        setPosition(seg.midpoint.toVector3())
                        setQuaternion(seg.rotation.toQuat())
                        setScaleVector(
                            Vector3(
                                ConstellationCatalog.CONSTELLATION_LINE_RADIUS_METERS,
                                seg.length,
                                ConstellationCatalog.CONSTELLATION_LINE_RADIUS_METERS
                            )
                        )
                    })
                }
                constellationsRoot.addChild(lineEntity)
            }
        }
    }

    private fun setupReticleAndRipple() {
        val reticleTex = textureGen.createTreeReticleTexture()
        val glowTex = textureGen.createGlowOrbTexture()
        val unitPlane = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))

        val ringMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                bindClampedTexture(this, reticleTex)
                setBaseColor(Color4(1.0f, 0.94f, 0.78f, 0f))
            }
        )
        treeReticleRingMaterial = ringMat
        treeReticleRingEntity.components.set(ModelComponent(unitPlane, ringMat))
        treeReticleRingEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0f, 0f))
            setEulerAngles(EulerAngles(-90f, 0f, 0f))
            setScaleVector(Vector3(RETICLE_RADIUS_METERS * 2f, RETICLE_RADIUS_METERS * 2f, 1f))
        })

        val dotMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(glowTex)
                setBaseColor(Color4(1.0f, 0.90f, 0.56f, 0f))
            }
        )
        treeReticleDotMaterial = dotMat
        treeReticleDotEntity.components.set(ModelComponent(unitPlane, dotMat))
        treeReticleDotEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.002f, 0f))
            setEulerAngles(EulerAngles(-90f, 0f, 0f))
            setScaleVector(Vector3(0.32f, 0.32f, 1f))
        })

        // Generous clickable hitbox covering the entire ~0.85 m radius reticle ring
        reticleInteractEntity.components.set(InteractableComponent())
        reticleInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(
                    ShapeResource.createBox(
                        Vector3(RETICLE_RADIUS_METERS * 2.05f, 0.16f, RETICLE_RADIUS_METERS * 2.05f)
                    )
                ),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        reticleInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.06f, 0f))
        })
        reticleInteractEntity.enabled = false

        treeReticleRoot.components.set(TransformComponent())
        treeReticleRoot.addChild(treeReticleRingEntity)
        treeReticleRoot.addChild(treeReticleDotEntity)
        treeReticleRoot.addChild(reticleInteractEntity)
        treeReticleRoot.enabled = false

        // Horizontal floor ripple ring expanding softly as the hero tree begins sprouting
        val rippleTex = textureGen.createLandingRippleTexture()
        val rippleMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(rippleTex)
                setBaseColor(Color4(1.0f, 0.88f, 0.56f, 0f))
            }
        )
        landingRingMaterial = rippleMat
        landingRingEntity.components.set(ModelComponent(unitPlane, rippleMat))
        landingRingEntity.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(-90f, 0f, 0f))
        })
        landingRingEntity.enabled = false
    }

    private fun setupTreeHierarchy() {
        treeRoot.components.set(TransformComponent().apply {
            setPosition(
                Vector3(
                    0f,
                    FloorPlacement.DEFAULT_FLOOR_Y_METERS,
                    FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS
                )
            )
        })

        // Interactive hitbox wrapping the hero botanical tree for tap-to-cycle lighting + snow flurry
        treeInteractEntity.components.set(InteractableComponent())
        treeInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(
                    ShapeResource.createBox(
                        Vector3(1.64f, HERO_TREE_NOMINAL_HEIGHT_METERS + 0.06f, 1.64f)
                    )
                ),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        treeInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, HERO_TREE_NOMINAL_HEIGHT_METERS * 0.5f, 0f))
        })
        treeInteractEntity.enabled = false
        treeRoot.addChild(treeInteractEntity)

        // 4 modular hero Nordmann Fir pivots (all exported grounded at y = 0 in exact assembly pose)
        heroTreeBasePivot.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
            setScaleVector(Vector3(MIN_SCALE))
        })
        heroTreeBasePivot.enabled = false
        treeRoot.addChild(heroTreeBasePivot)

        heroTreeFoliagePivot.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
            setScaleVector(Vector3(MIN_SCALE))
        })
        heroTreeFoliagePivot.enabled = false
        treeRoot.addChild(heroTreeFoliagePivot)

        heroTreeDecorPivot.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
            setScaleVector(Vector3(MIN_SCALE))
        })
        heroTreeDecorPivot.enabled = false
        treeRoot.addChild(heroTreeDecorPivot)

        // Star wrapper seated at the exact crown pivot; hero_tree_star.glb is centered at local (0, 0, 0)
        heroTreeStarPivot.components.set(TransformComponent().apply {
            setPosition(
                Vector3(
                    HERO_TREE_STAR_PIVOT_X_METERS,
                    HERO_TREE_STAR_PIVOT_Y_METERS,
                    HERO_TREE_STAR_PIVOT_Z_METERS
                )
            )
            setScaleVector(Vector3(MIN_SCALE))
        })
        heroTreeStarOffset.components.set(TransformComponent().apply {
            setPosition(Vector3.ZERO)
        })
        heroTreeStarPivot.addChild(heroTreeStarOffset)

        val orbTex = textureGen.createGlowOrbTexture()
        val unitHaloPlane = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))
        val topperHaloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                bindClampedTexture(this, orbTex)
                setBaseColor(Color4(1.0f, 0.88f, 0.50f, 0.85f))
            }
        )
        topperHaloMaterial = topperHaloMat
        topperHaloEntity.components.set(ModelComponent(unitHaloPlane, topperHaloMat))
        topperHaloEntity.components.set(TransformComponent().apply {
            setPosition(
                Vector3(
                    HERO_TREE_STAR_PIVOT_X_METERS,
                    HERO_TREE_STAR_PIVOT_Y_METERS,
                    HERO_TREE_STAR_PIVOT_Z_METERS
                )
            )
            setScaleVector(Vector3(0.46f, 0.46f, 1f))
        })
        topperHaloEntity.enabled = false
        // Attach topper halo directly to treeRoot so it billboards cleanly instead of rotating edge-on
        treeRoot.addChild(topperHaloEntity)
        heroTreeStarPivot.enabled = false
        treeRoot.addChild(heroTreeStarPivot)

        // 18 soft subtle additive fairy-light glow halos sharing 1 unit plane mesh + 1 shared
        // UnlitMaterial(BlendingMode.ADD) with fixed color (zero per-frame setBaseColor churn).
        val fairyMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                bindClampedTexture(this, orbTex)
                setBaseColor(Color4(1.00f, 0.84f, 0.48f, 0.58f))
            }
        )
        fairyHaloMaterial = fairyMat
        fairyHalosRoot.components.set(TransformComponent())
        fairyHalosRoot.enabled = false
        for (i in 0 until FAIRY_HALO_COUNT) {
            val hFrac = (i + 0.5f) / FAIRY_HALO_COUNT.toFloat()
            val y = 0.36f + hFrac * 1.44f
            val envelopeRadius = (1f - hFrac * 0.82f) * 0.56f
            val depthFactor = when (i % 3) {
                0 -> 0.62f
                1 -> 0.86f
                else -> 0.98f
            }
            val r = envelopeRadius * depthFactor
            val angle = i * GOLDEN_ANGLE_RAD
            val localPos = Vec3(cos(angle) * r, y, sin(angle) * r)
            val baseSize = (0.068f + (1f - hFrac) * 0.032f) * if (i % 3 == 0) 1.22f else 0.88f
            val transform = TransformComponent().apply {
                setPosition(Vector3(localPos.x, localPos.y, localPos.z))
                setScaleVector(Vector3(MIN_SCALE, MIN_SCALE, 1f))
            }
            val entity = Entity().apply {
                setName("tree_fairy_halo_$i")
                components.set(ModelComponent(unitHaloPlane, fairyMat))
                components.set(transform)
                enabled = false
            }
            fairyHalosRoot.addChild(entity)
            fairyHaloSlots.add(
                FairyHaloSlot(
                    entity = entity,
                    transform = transform,
                    localPos = localPos,
                    baseSize = baseSize,
                    twinkleSpeed = 1.6f + (i % 5) * 0.42f,
                    phase = i * 1.37f,
                    heightFrac = hFrac
                )
            )
        }
        treeRoot.addChild(fairyHalosRoot)

        // Dual PointLightComponent rig dedicated to the tree (2 active lights total):
        // Light 1: Warm golden 2700K (#FFD28A) interior/crown fairy-light glow
        val crownLight = PointLightComponent(Color4(1.00f, 0.824f, 0.541f, 1f), 0f, 3.5f)
        crownPointLight = crownLight
        crownPointLightEntity.apply {
            components.set(crownLight)
            components.set(TransformComponent().apply {
                setPosition(Vector3(0.16f, 1.08f, 0.34f))
            })
            enabled = false
        }
        treeRoot.addChild(crownPointLightEntity)

        // Light 2: Soft cool sky/moonlight upper rim-fill (tinted by active SkyTheme aurora/moon)
        val rimLight = PointLightComponent(Color4(0.64f, 0.92f, 0.94f, 1f), 0f, 4.2f)
        rimPointLight = rimLight
        rimPointLightEntity.apply {
            components.set(rimLight)
            components.set(TransformComponent().apply {
                setPosition(Vector3(-0.62f, 2.24f, 0.56f))
            })
            enabled = false
        }
        treeRoot.addChild(rimPointLightEntity)

        treeRoot.enabled = false
    }

    private fun applySkyThemeMaterials(theme: SkyTheme) {
        appliedSkyTheme = theme
        requestSkyDomeTextureAsync(theme)

        val auroraTex = textureGen.getAuroraCurtainTexture(theme)
        val themeMult = auroraBaseAlphaForTheme(theme)
        auroraMaterials.forEachIndexed { idx, mat ->
            val initialAuroraAlpha = (themeMult * AURORA_CURTAIN_WEIGHTS[idx]).coerceIn(AURORA_MIN_ALPHA, 1f)
            bindClampedTexture(mat, auroraTex)
            mat.setBaseColor(Color4(1f, 1f, 1f, initialAuroraAlpha))
            lastAuroraAlpha[idx] = initialAuroraAlpha
        }

        nightCloudMaterial?.let { cloudMat ->
            bindClampedTexture(cloudMat, textureGen.getNightCloudCanopyTexture(theme))
            cloudMat.setBaseColor(Color4(1f, 1f, 1f, NIGHT_CLOUD_BASE_ALPHA))
        }

        val lineTint = ConstellationCatalog.lineColorForTheme(theme)
        constellationLineMaterial?.setBaseColor(lineTint.toColor4())
        lastConstellationLineTheme = theme
        lastConstellationLineAlpha = lineTint.a

        // Harmonize overhead moonlight/starlight directional color with the active 6K sky mood
        skyDirectionalLight?.color = when (theme) {
            SkyTheme.NORDIC_EMERALD_AURORA -> Color4(0.84f, 0.93f, 0.98f, 1f)
            SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> Color4(0.98f, 0.91f, 0.84f, 1f)
            SkyTheme.SILENT_MIDNIGHT_CLEAR -> Color4(0.84f, 0.90f, 1.00f, 1f)
        }
    }

    private fun requestSkyDomeTextureAsync(theme: SkyTheme) {
        if (released) return
        skyTextureLoadJob?.cancel()
        skyTextureLoadJob = sceneScope.launch {
            textureGen.loadAndActivateSkyDomeAsync(theme) { loaded ->
                if (!released) {
                    skyDomeMaterial?.let { mat ->
                        bindClampedTexture(mat, loaded.texture)
                    }
                }
            }
        }
    }

    private fun bindClampedTexture(material: UnlitMaterial, texture: TextureResource) {
        runCatching {
            material.setBaseColorTextureParameter(
                MaterialTextureParameter(texture, clampTrilinearSampler, 0)
            )
        }.onFailure {
            material.setBaseColorTexture(texture)
        }
    }

    /**
     * Traverses a loaded `.glb` [Entity] subtree on the main thread and binds our runtime
     * [UnlitMaterial] to every [ModelComponent] material slot so dynamic textures and additive
     * blending render cleanly on Blender-exported geometry.
     */
    private fun applyMaterialRecursively(entity: Entity, material: Material): Int {
        var applied = 0
        entity.components[ModelComponent::class.java]?.let { modelComp ->
            val slotCount = maxOf(1, modelComp.materials.size)
            for (i in 0 until slotCount) {
                modelComp.materials[i] = material
            }
            applied++
        }
        entity.getChildren().forEach { child ->
            applied += applyMaterialRecursively(child, material)
        }
        return applied
    }

    private fun applyTreeThemeLighting(
        theme: TreeTheme,
        skyTheme: SkyTheme,
        lightsIntensity: Float,
        foliageScale: Float,
        ceilingOpen: Float,
        shimmerIntensity: Float,
        time: Float
    ) {
        val warmBase = (foliageScale * 0.20f + lightsIntensity * 0.80f).coerceIn(0f, 1.15f)
        val breathe = 0.91f + 0.09f * sin(time * 1.45f)
        val shimmerBoost = 1f + 0.28f * shimmerIntensity.coerceIn(0f, 1f)
        val warmIntensity = (TREE_WARM_LIGHT_PEAK_INTENSITY * warmBase * breathe * shimmerBoost).coerceAtLeast(0f)
        setEnabledIfChanged(crownPointLightEntity, warmIntensity > 1f)
        if (lastCrownLightTheme != theme) {
            crownPointLight?.color = warmCoreColorForTheme(theme).toColor4(1f)
            lastCrownLightTheme = theme
        }
        if (abs(warmIntensity - lastCrownLightIntensity) >= LIGHT_INTENSITY_EPSILON ||
            (warmIntensity == 0f && lastCrownLightIntensity != 0f)
        ) {
            crownPointLight?.intensity = warmIntensity
            lastCrownLightIntensity = warmIntensity
        }

        val skyFactor = 0.35f + 0.65f * RitualEngine.smootherstep(ceilingOpen)
        val rimBase = (foliageScale * 0.55f + lightsIntensity * 0.45f).coerceIn(0f, 1f)
        val rimIntensity = (TREE_RIM_LIGHT_PEAK_INTENSITY * rimBase * skyFactor).coerceAtLeast(0f)
        setEnabledIfChanged(rimPointLightEntity, rimIntensity > 1f)
        if (lastRimLightSkyTheme != skyTheme) {
            rimPointLight?.color = coolRimColorForSkyTheme(skyTheme).toColor4(1f)
            lastRimLightSkyTheme = skyTheme
        }
        if (abs(rimIntensity - lastRimLightIntensity) >= LIGHT_INTENSITY_EPSILON ||
            (rimIntensity == 0f && lastRimLightIntensity != 0f)
        ) {
            rimPointLight?.intensity = rimIntensity
            lastRimLightIntensity = rimIntensity
        }

        val top = theme.topperGlowColor
        val topperAlpha = ((0.76f + 0.14f * sin(time * 2.1f) + 0.18f * shimmerIntensity) * lightsIntensity)
            .coerceIn(0f, 1f)
        if (lastTopperHaloTheme != theme || abs(topperAlpha - lastTopperHaloAlpha) >= COLOR_EPSILON) {
            topperHaloMaterial?.setBaseColor(top.toColor4(topperAlpha))
            lastTopperHaloTheme = theme
            lastTopperHaloAlpha = topperAlpha
        }
    }

    private fun warmCoreColorForTheme(theme: TreeTheme): RgbColor = when (theme) {
        TreeTheme.WARM_CLASSIC_GOLD -> RgbColor(1.00f, 0.824f, 0.541f) // ~2700K #FFD28A
        TreeTheme.NORDIC_AURORA_GLOW -> RgbColor(0.76f, 0.90f, 0.72f)
        TreeTheme.FESTIVE_CANDY_ROSE -> RgbColor(1.00f, 0.70f, 0.62f)
    }

    private fun coolRimColorForSkyTheme(skyTheme: SkyTheme): RgbColor = when (skyTheme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> RgbColor(0.64f, 0.92f, 0.94f)
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> RgbColor(0.84f, 0.78f, 0.98f)
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> RgbColor(0.74f, 0.86f, 1.00f)
    }

    private fun updateCeilingColliderIfNeeded(widthMeters: Float, depthMeters: Float) {
        if (abs(widthMeters - lastCeilingColliderWidth) < 0.05f &&
            abs(depthMeters - lastCeilingColliderDepth) < 0.05f
        ) {
            return
        }
        lastCeilingColliderWidth = widthMeters
        lastCeilingColliderDepth = depthMeters
        ceilingInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createBox(Vector3(widthMeters, 0.14f, depthMeters))),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
    }

    private fun updateCeilingPortal(
        ceiling: CeilingPlacement,
        headPos: Vec3,
        open: Float,
        time: Float,
        constellationsVisible: Boolean,
        skyTheme: SkyTheme,
        interactEnabled: Boolean
    ): CeilingPortalLayout {
        val layout = computeCeilingPortalLayout(
            ceiling = ceiling,
            openProgress = open,
            trimDropMeters = TRIM_DROP_METERS,
            boundaryHalfThicknessMeters = CEILING_BOUNDARY_HALF_THICKNESS_METERS * TRIM_SCALE_Z
        )
        val fullW = layout.fullWidthMeters
        val fullD = layout.fullDepthMeters
        val openWidth = layout.openWidthMeters
        val portalActive = layout.showBoundaries

        // Align portalRoot flush with the real room ceiling plane (only write when changed)
        val pc = layout.portalCenter
        if (abs(pc.x - lastPortalCenterX) > 0.0005f ||
            abs(pc.y - lastPortalCenterY) > 0.0005f ||
            abs(pc.z - lastPortalCenterZ) > 0.0005f ||
            abs(layout.yawDegrees - lastPortalYaw) > 0.02f ||
            lastPortalCenterX.isNaN()
        ) {
            portalRoot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(pc.x, pc.y, pc.z))
                setEulerAngles(EulerAngles(0f, layout.yawDegrees, 0f))
            }
            lastPortalCenterX = pc.x
            lastPortalCenterY = pc.y
            lastPortalCenterZ = pc.z
            lastPortalYaw = layout.yawDegrees
        }
        updateCeilingColliderIfNeeded(fullW, fullD)
        setEnabledIfChanged(ceilingInteractEntity, interactEnabled)
        if (interactEnabled && !ceilingInteractableAttached) {
            ceilingInteractEntity.components.set(InteractableComponent())
            ceilingInteractableAttached = true
        } else if (!interactEnabled && ceilingInteractableAttached) {
            ceilingInteractEntity.components.remove(InteractableComponent::class.java)
            ceilingInteractableAttached = false
        }

        val prevLogged = lastLoggedCeiling
        val ceilingMovedEnoughToLog = prevLogged == null ||
            prevLogged.source != ceiling.source ||
            abs(prevLogged.centerXMeters - ceiling.centerXMeters) > 0.05f ||
            abs(prevLogged.heightMeters - ceiling.heightMeters) > 0.05f ||
            abs(prevLogged.centerZMeters - ceiling.centerZMeters) > 0.05f ||
            abs(prevLogged.widthMeters - ceiling.widthMeters) > 0.05f ||
            abs(prevLogged.depthMeters - ceiling.depthMeters) > 0.05f ||
            abs(prevLogged.yawDegrees - ceiling.yawDegrees) > 1.0f
        if (ceilingMovedEnoughToLog) {
            lastLoggedCeiling = ceiling
            Log.i(
                TAG,
                String.format(
                    Locale.US,
                    "Applied ceiling portal [%s]: center=(%.2f,%.2f,%.2f) span=%.2fx%.2fm yaw=%.1fdeg",
                    ceiling.source.name,
                    ceiling.centerXMeters,
                    ceiling.heightMeters,
                    ceiling.centerZMeters,
                    fullW,
                    fullD,
                    ceiling.yawDegrees
                )
            )
        }

        // Expand ceiling portal window left -> right across [-halfW, leadingEdgeLocalX]
        portalComponent?.let { if (it.enable != portalActive) it.enable = portalActive }
        setEnabledIfChanged(ceilingPortalEntity, portalActive)

        // Only animate the sky dome, clouds, background stars, shooting stars, constellations,
        // aurora curtains, and portal while open (zero work & zero material churn when closed!)
        val skyYaw = (time * SKY_SIDEREAL_YAW_DEG_PER_SEC) % 360f
        val cloudYaw = (time * CLOUD_DRIFT_YAW_DEG_PER_SEC) % 360f
        val showAurora = portalActive && skyTheme != SkyTheme.SILENT_MIDNIGHT_CLEAR
        setEnabledIfChanged(backgroundStarsRoot, portalActive)
        setEnabledIfChanged(shootingStarsRoot, portalActive)
        setEnabledIfChanged(nightCloudPivot, portalActive && nightCloudMounted)

        // Transform HMD head XZ into portalRoot-local coordinates so the 180 m sky dome & stars
        // track the user's position 1:1 (exact 0.00 deg translational parallax = optical infinity!),
        // while distant aurora (96%) and high-altitude clouds (90%) retain majestic atmospheric depth.
        val yawRad = (layout.yawDegrees * PI / 180.0).toFloat()
        val cosYaw = cos(yawRad)
        val sinYaw = sin(yawRad)
        val relX = headPos.x - pc.x
        val relZ = headPos.z - pc.z
        val headLocalX = (relX * cosYaw - relZ * sinYaw).takeIf { it.isFinite() } ?: 0f
        val headLocalZ = (relX * sinYaw + relZ * cosYaw).takeIf { it.isFinite() } ?: 0f

        if (portalActive) {
            val infinityPos = Vector3(headLocalX, SKY_CENTER_Y_OFFSET, headLocalZ)
            skyDomePivot.components[TransformComponent::class.java]?.apply {
                setPosition(infinityPos)
                setEulerAngles(EulerAngles(0f, skyYaw, 0f))
            }
            backgroundStarsRoot.components[TransformComponent::class.java]?.apply {
                setPosition(infinityPos)
                setEulerAngles(EulerAngles(0f, skyYaw, 0f))
            }
            shootingStarsRoot.components[TransformComponent::class.java]?.setPosition(infinityPos)
            constellationsRoot.components[TransformComponent::class.java]?.setPosition(infinityPos)

            if (nightCloudMounted) {
                nightCloudPivot.components[TransformComponent::class.java]?.apply {
                    setPosition(
                        Vector3(
                            headLocalX * CLOUD_PARALLAX_LOCK,
                            SKY_CENTER_Y_OFFSET,
                            headLocalZ * CLOUD_PARALLAX_LOCK
                        )
                    )
                    setEulerAngles(EulerAngles(0f, cloudYaw, 0f))
                }
            }

            for (idx in 0 until 3) {
                val themeMult = auroraBaseAlphaForTheme(skyTheme)
                if (auroraUsingAuthored[idx]) {
                    setEnabledIfChanged(auroraAuthoredPivots[idx], showAurora)
                    setEnabledIfChanged(auroraFallbackEntities[idx], false)
                    if (showAurora) {
                        val swayYaw = sin(time * (0.08f + idx * 0.025f) + idx * 1.9f) * (2.4f + idx * 0.5f)
                        val swayPitch = cos(time * (0.07f + idx * 0.02f) + idx * 2.3f) * 0.65f
                        val floatY = SKY_CENTER_Y_OFFSET + sin(time * (0.11f + idx * 0.03f) + idx * 1.4f) * 1.2f
                        auroraAuthoredPivots[idx].components[TransformComponent::class.java]?.apply {
                            setPosition(
                                Vector3(
                                    headLocalX * AURORA_PARALLAX_LOCK,
                                    floatY,
                                    headLocalZ * AURORA_PARALLAX_LOCK
                                )
                            )
                            setEulerAngles(EulerAngles(swayPitch, swayYaw, 0f))
                        }
                    }
                } else {
                    setEnabledIfChanged(auroraFallbackEntities[idx], showAurora)
                    if (showAurora) {
                        val waveX = sin(time * (0.16f + idx * 0.05f) + idx * 1.7f) * 0.55f
                        val basePos = when (idx) {
                            0 -> Vector3(headLocalX + waveX, 4.2f, headLocalZ - 3.4f)
                            1 -> Vector3(headLocalX - 1.4f + waveX * 0.8f, 5.1f, headLocalZ - 2.0f)
                            else -> Vector3(headLocalX + 1.6f - waveX * 0.7f, 5.8f, headLocalZ - 4.4f)
                        }
                        auroraFallbackEntities[idx].components[TransformComponent::class.java]?.setPosition(basePos)
                    }
                }

                if (showAurora) {
                    val pulse = ((0.82f + 0.18f * sin(time * (0.42f + idx * 0.09f) + idx * 2.1f)) *
                        themeMult * AURORA_CURTAIN_WEIGHTS[idx]).coerceIn(AURORA_MIN_ALPHA, 1f)
                    if (abs(pulse - lastAuroraAlpha[idx]) >= AURORA_ALPHA_EPSILON ||
                        (pulse <= AURORA_MIN_ALPHA + 0.002f && lastAuroraAlpha[idx] > AURORA_MIN_ALPHA + 0.002f)
                    ) {
                        auroraMaterials.getOrNull(idx)?.setBaseColor(Color4(1f, 1f, 1f, pulse))
                        lastAuroraAlpha[idx] = pulse
                    }
                }
            }

            updateShootingStars(time)

            if (abs(openWidth - lastPortalOpenWidth) > 0.0005f ||
                abs(fullD - lastPortalFullDepth) > 0.0005f ||
                abs(layout.openCenterLocalX - lastPortalOpenCenterX) > 0.0005f ||
                lastPortalOpenWidth.isNaN()
            ) {
                ceilingPortalEntity.components[TransformComponent::class.java]?.apply {
                    setPosition(Vector3(layout.openCenterLocalX, 0f, 0f))
                    setEulerAngles(EulerAngles(90f, 0f, 0f))
                    setScaleVector(Vector3(openWidth, fullD, 1f))
                }
                lastPortalOpenWidth = openWidth
                lastPortalFullDepth = fullD
                lastPortalOpenCenterX = layout.openCenterLocalX
            }
        }

        updateConstellations(
            portalActive = portalActive,
            constellationsVisible = constellationsVisible,
            skyTheme = skyTheme,
            skyYaw = skyYaw,
            time = time
        )

        // 4 soft-blur vertical wall-wash veils (0.42 m) + 4 inward ceiling-edge blur veils (0.38 m)
        // straddling [-halfW, leadingEdgeLocalX] x [-halfD, +halfD].
        // Solid opaque trim bars stay permanently disabled to guarantee zero hard geometric cutoff.
        // Completely hidden when closed (open <= 0.005f) and faded in smoothly over [0.005 .. 0.14].
        val showBoundaries = layout.showBoundaries
        val edgeFade = (computeCeilingEdgeBlendOpacity(open) * EDGE_BLEND_MAX_ALPHA)
            .coerceIn(0f, EDGE_BLEND_MAX_ALPHA)
        updateCeilingEdgeBlends(
            layout = layout,
            visible = showBoundaries && edgeFade > 0f,
            fadeAlpha = edgeFade,
            skyTheme = skyTheme
        )
        return layout
    }

    private fun updateCeilingEdgeBlends(
        layout: CeilingPortalLayout,
        visible: Boolean,
        fadeAlpha: Float,
        skyTheme: SkyTheme
    ) {
        setEnabledIfChanged(wallBlendLeftEntity, visible)
        setEnabledIfChanged(wallBlendRightEntity, visible)
        setEnabledIfChanged(wallBlendFrontEntity, visible)
        setEnabledIfChanged(wallBlendBackEntity, visible)
        setEnabledIfChanged(ceilingFeatherLeftEntity, visible)
        setEnabledIfChanged(ceilingFeatherRightEntity, visible)
        setEnabledIfChanged(ceilingFeatherFrontEntity, visible)
        setEnabledIfChanged(ceilingFeatherBackEntity, visible)
        if (!visible) return

        // Deduplicated theme-harmonized opacity updates (zero native churn at rest)
        val atEndpoint = fadeAlpha <= 0.001f || fadeAlpha >= EDGE_BLEND_MAX_ALPHA - 0.001f
        if (lastWallBlendTheme != skyTheme ||
            abs(fadeAlpha - lastWallBlendAlpha) >= COLOR_EPSILON ||
            (atEndpoint && abs(fadeAlpha - lastWallBlendAlpha) > 0.001f)
        ) {
            wallBlendMaterial?.setBaseColor(
                EdgeBlendProfile.wallTintForTheme(skyTheme).toColor4(fadeAlpha)
            )
            lastWallBlendTheme = skyTheme
            lastWallBlendAlpha = fadeAlpha
        }
        if (lastCeilingFeatherTheme != skyTheme ||
            abs(fadeAlpha - lastCeilingFeatherAlpha) >= COLOR_EPSILON ||
            (atEndpoint && abs(fadeAlpha - lastCeilingFeatherAlpha) > 0.001f)
        ) {
            ceilingFeatherMaterial?.setBaseColor(
                EdgeBlendProfile.ceilingFeatherTintForTheme(skyTheme).toColor4(fadeAlpha)
            )
            lastCeilingFeatherTheme = skyTheme
            lastCeilingFeatherAlpha = fadeAlpha
        }

        val fullD = layout.fullDepthMeters
        val openW = layout.openWidthMeters
        val leftX = layout.leftEdgeLocalX
        if (abs(openW - lastEdgeBlendOpenW) <= 0.0005f &&
            abs(layout.fullWidthMeters - lastEdgeBlendFullW) <= 0.0005f &&
            abs(fullD - lastEdgeBlendFullD) <= 0.0005f &&
            abs(leftX - lastEdgeBlendLeftX) <= 0.0005f
        ) {
            return
        }
        lastEdgeBlendOpenW = openW
        lastEdgeBlendFullW = layout.fullWidthMeters
        lastEdgeBlendFullD = fullD
        lastEdgeBlendLeftX = leftX

        val halfD = fullD * 0.5f
        val rightX = layout.leadingEdgeLocalX
        val centerX = layout.openCenterLocalX

        val wallInsetX = minOf(WALL_BLEND_INSET_METERS, openW * 0.25f)
        val wallInsetZ = minOf(WALL_BLEND_INSET_METERS, fullD * 0.25f)
        val wallCenterY = -WALL_BLEND_HEIGHT_METERS * 0.5f

        val lrFeatherDepth = minOf(CEILING_FEATHER_DEPTH_METERS, openW * 0.5f).coerceAtLeast(0.001f)
        val fbFeatherDepth = minOf(CEILING_FEATHER_DEPTH_METERS, fullD * 0.5f).coerceAtLeast(0.001f)

        // 4 vertical wall-wash gradient curtains (y = 0 down to y = -0.36 m, facing inward)
        wallBlendLeftEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(leftX + wallInsetX, wallCenterY, 0f))
            setScaleVector(Vector3(fullD, WALL_BLEND_HEIGHT_METERS, 1f))
        }
        wallBlendRightEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(rightX - wallInsetX, wallCenterY, 0f))
            setScaleVector(Vector3(fullD, WALL_BLEND_HEIGHT_METERS, 1f))
        }
        wallBlendFrontEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(centerX, wallCenterY, -halfD + wallInsetZ))
            setScaleVector(Vector3(openW, WALL_BLEND_HEIGHT_METERS, 1f))
        }
        wallBlendBackEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(centerX, wallCenterY, halfD - wallInsetZ))
            setScaleVector(Vector3(openW, WALL_BLEND_HEIGHT_METERS, 1f))
        }

        // 4 horizontal ceiling-edge feather strips (y = -0.004 m, extending ~0.26 m inward into sky)
        ceilingFeatherLeftEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(leftX + lrFeatherDepth * 0.5f, -CEILING_FEATHER_DROP_METERS, 0f))
            setScaleVector(Vector3(fullD, lrFeatherDepth, 1f))
        }
        ceilingFeatherRightEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(rightX - lrFeatherDepth * 0.5f, -CEILING_FEATHER_DROP_METERS, 0f))
            setScaleVector(Vector3(fullD, lrFeatherDepth, 1f))
        }
        ceilingFeatherFrontEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(centerX, -CEILING_FEATHER_CROSS_DROP_METERS, -halfD + fbFeatherDepth * 0.5f))
            setScaleVector(Vector3(openW, fbFeatherDepth, 1f))
        }
        ceilingFeatherBackEntity.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(centerX, -CEILING_FEATHER_CROSS_DROP_METERS, halfD - fbFeatherDepth * 0.5f))
            setScaleVector(Vector3(openW, fbFeatherDepth, 1f))
        }
    }

    private fun updateShootingStars(time: Float) {
        val thickness = ShootingStarCatalog.SHOOTING_STAR_THICKNESS_METERS
        for (idx in 0 until ShootingStarCatalog.SHOOTING_STAR_COUNT) {
            val state = shootingStarStates[idx]
            ShootingStarCatalog.evaluateInto(idx, time, state)
            val entity = shootingStarEntities[idx]
            setEnabledIfChanged(entity, state.visible)
            if (!state.visible) continue

            entity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(state.posX, state.posY, state.posZ))
                setQuaternion(Quat(state.rotX, state.rotY, state.rotZ, state.rotW))
                setScaleVector(Vector3(thickness, state.streakLength, thickness))
            }
            if (abs(state.alpha - lastShootingStarAlpha[idx]) >= COLOR_EPSILON) {
                shootingStarMaterials.getOrNull(idx)?.setBaseColor(
                    Color4(0.92f, 0.96f, 1.00f, state.alpha)
                )
                lastShootingStarAlpha[idx] = state.alpha
            }
        }
    }

    private fun updateConstellations(
        portalActive: Boolean,
        constellationsVisible: Boolean,
        skyTheme: SkyTheme,
        skyYaw: Float,
        time: Float
    ) {
        val visible = portalActive && constellationsVisible
        setEnabledIfChanged(constellationsRoot, visible)
        if (!visible) return

        // Keep constellations locked in sidereal sync with the rotating sky dome
        constellationsRoot.components[TransformComponent::class.java]?.setEulerAngles(
            EulerAngles(0f, skyYaw, 0f)
        )

        // Single shared material update for all connecting lines (quantized to CONSTELLATION_ALPHA_EPSILON)
        val lineBase = ConstellationCatalog.lineColorForTheme(skyTheme)
        val lineAlpha = (lineBase.a * (0.88f + 0.12f * sin(time * 0.75f))).coerceIn(0.16f, 0.42f)
        if (lastConstellationLineTheme != skyTheme ||
            abs(lineAlpha - lastConstellationLineAlpha) >= CONSTELLATION_ALPHA_EPSILON
        ) {
            constellationLineMaterial?.setBaseColor(lineBase.toColor4(lineAlpha))
            lastConstellationLineTheme = skyTheme
            lastConstellationLineAlpha = lineAlpha
        }

        // Pure scale twinkle on cached TransformComponents throttled to ~8 Hz (zero UnlitMaterial::setColor spam)
        if (lastConstellationTwinkleTime >= 0f &&
            (time - lastConstellationTwinkleTime) in 0f..<CONSTELLATION_TWINKLE_INTERVAL_SECONDS
        ) {
            return
        }
        lastConstellationTwinkleTime = time
        for (i in 0 until constellationStars.size) {
            val slot = constellationStars[i]
            val wave = sin(time * slot.twinkleSpeed + slot.phase)
            val coreScale = slot.baseCoreRadius * (0.93f + 0.09f * wave)
            slot.orbTransform.setScaleVector(Vector3(coreScale))
            val haloScale = slot.baseHaloSize * (0.86f + 0.20f * wave)
            slot.haloTransform.setScaleVector(Vector3(haloScale, haloScale, 1f))
        }
    }

    private fun updateSnowfallPool(
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        layout: CeilingPortalLayout,
        headPos: Vec3,
        ceilingOpen: Float,
        snowEnabled: Boolean,
        snowSwell: Float,
        flurryIntensity: Float,
        dt: Float,
        time: Float
    ) {
        // Convert head position into ceiling-local space once per frame for both sky & room billboards
        SnowfallField.worldToCeilingLocalInto(
            worldX = headPos.x,
            worldY = headPos.y,
            worldZ = headPos.z,
            ceilingCenterX = ceiling.centerXMeters,
            ceilingCenterZ = ceiling.centerZMeters,
            ceilingYawDeg = ceiling.yawDegrees,
            outXyz = scratchHeadLocal
        )
        val headLX = scratchHeadLocal[0]
        val headLY = scratchHeadLocal[1]
        val headLZ = scratchHeadLocal[2]
        val quatOut = scratchSnowQuat

        // --- Stage A: Sky-origin snowfall INSIDE skyWorldEntity (y in [0, +16 m] above roof) ---
        val skyVis = if (snowEnabled && ceilingOpen.isFinite() && ceilingOpen > 0.015f) {
            RitualEngine.smootherstep(((ceilingOpen - 0.015f) / 0.18f).coerceIn(0f, 1f))
        } else {
            0f
        }
        if (skyVis <= SnowfallField.MIN_ACTIVE_SWELL) {
            val turnedOffSky = setEnabledIfChanged(skySnowfallRoot, false)
            if (turnedOffSky || skySnowfallField.activeVisibleCount > 0) {
                skySnowfallField.step(
                    fullWidthMeters = layout.fullWidthMeters,
                    fullDepthMeters = layout.fullDepthMeters,
                    snowEnabled = false,
                    skySnowVisibility = 0f,
                    flurryIntensity = 0f,
                    dt = 0f,
                    timeSeconds = time
                )
            }
        } else {
            val skyVisibleCount = skySnowfallField.step(
                fullWidthMeters = layout.fullWidthMeters,
                fullDepthMeters = layout.fullDepthMeters,
                snowEnabled = true,
                skySnowVisibility = skyVis,
                flurryIntensity = flurryIntensity,
                dt = dt,
                timeSeconds = time
            )
            setEnabledIfChanged(skySnowfallRoot, skyVisibleCount > 0)
            if (skyVisibleCount > 0) {
                val headPortalY = headLY - ceiling.heightMeters
                val sPosX = skySnowfallField.posX
                val sPosY = skySnowfallField.posY
                val sPosZ = skySnowfallField.posZ
                val sRollDeg = skySnowfallField.rollDegrees
                val sScales = skySnowfallField.scaleMeters
                val sSimVisible = skySnowfallField.visible
                val sSlots = skySnowflakeSlots
                val sCount = sSlots.size

                for (i in 0 until sCount) {
                    val slot = sSlots[i]
                    val wantVisible = sSimVisible[i]
                    val visibilityChanged = slot.lastEnabled != wantVisible
                    if (visibilityChanged) {
                        slot.entity.enabled = wantVisible
                        slot.lastEnabled = wantVisible
                    }
                    if (!wantVisible) continue

                    val fx = sPosX[i]
                    val fy = sPosY[i]
                    val fz = sPosZ[i]
                    val renderScale = sScales[i]

                    SnowfallField.computeBillboardWithRollInto(
                        fromX = fx,
                        fromY = fy,
                        fromZ = fz,
                        targetX = headLX,
                        targetY = headPortalY,
                        targetZ = headLZ,
                        rollDegrees = sRollDeg[i],
                        outXyzw = quatOut
                    )
                    val tc = slot.transform
                    tc.setPosition(Vector3(fx, fy, fz))
                    tc.setQuaternion(Quat(quatOut[0], quatOut[1], quatOut[2], quatOut[3]))
                    if (visibilityChanged || abs(renderScale - slot.lastScale) > SNOW_SCALE_EPSILON) {
                        tc.setScaleVector(Vector3(renderScale, renderScale, 1f))
                        slot.lastScale = renderScale
                    }
                }
            }
        }

        // --- Stage B: Room-side snowfall descending from the ceiling opening down to the floor ---
        if (!snowEnabled || !ceilingOpen.isFinite() || ceilingOpen <= 0.04f) {
            roomSnowFrontY = ceiling.heightMeters
            roomSnowFrontInitialized = true
        } else {
            if (!roomSnowFrontInitialized || !roomSnowFrontY.isFinite()) {
                roomSnowFrontY = ceiling.heightMeters
                roomSnowFrontInitialized = true
            }
            val frontFloorTarget = floor.yMeters - SnowfallField.ARRIVAL_FRONT_FADE_BAND_METERS - 0.10f
            if (roomSnowFrontY > frontFloorTarget) {
                val safeFlurry = if (flurryIntensity.isFinite()) flurryIntensity.coerceIn(0f, 1f) else 0f
                val frontSpeed = ROOM_SNOW_FRONT_SPEED_MPS * (1f + safeFlurry * 0.35f)
                roomSnowFrontY = (roomSnowFrontY - frontSpeed * dt).coerceAtLeast(frontFloorTarget)
            }
        }

        val active = snowEnabled && snowSwell.isFinite() && snowSwell > SnowfallField.MIN_ACTIVE_SWELL
        if (!active) {
            val turnedOff = setEnabledIfChanged(snowfallRoot, false)
            if (turnedOff || snowfallField.activeVisibleCount > 0) {
                snowfallField.step(
                    ceilingY = ceiling.heightMeters,
                    floorY = floor.yMeters,
                    fullWidthMeters = layout.fullWidthMeters,
                    fullDepthMeters = layout.fullDepthMeters,
                    openRightLocalX = layout.leadingEdgeLocalX,
                    snowEnabled = false,
                    snowSwell = 0f,
                    flurryIntensity = 0f,
                    dt = 0f,
                    timeSeconds = time,
                    minVisibleY = roomSnowFrontY
                )
            }
            return
        }

        val visibleCount = snowfallField.step(
            ceilingY = ceiling.heightMeters,
            floorY = floor.yMeters,
            fullWidthMeters = layout.fullWidthMeters,
            fullDepthMeters = layout.fullDepthMeters,
            openRightLocalX = layout.leadingEdgeLocalX,
            snowEnabled = true,
            snowSwell = snowSwell,
            flurryIntensity = flurryIntensity,
            dt = dt,
            timeSeconds = time,
            minVisibleY = roomSnowFrontY
        )
        setEnabledIfChanged(snowfallRoot, visibleCount > 0)
        if (visibleCount == 0) return

        // Align snowfall volume directly beneath the room ceiling footprint (only write when changed)
        if (abs(ceiling.centerXMeters - lastSnowRootX) > 0.001f ||
            abs(ceiling.centerZMeters - lastSnowRootZ) > 0.001f ||
            abs(ceiling.yawDegrees - lastSnowRootYaw) > 0.02f ||
            lastSnowRootX.isNaN()
        ) {
            snowfallRoot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(ceiling.centerXMeters, 0f, ceiling.centerZMeters))
                setEulerAngles(EulerAngles(0f, ceiling.yawDegrees, 0f))
            }
            lastSnowRootX = ceiling.centerXMeters
            lastSnowRootZ = ceiling.centerZMeters
            lastSnowRootYaw = ceiling.yawDegrees
        }

        val posX = snowfallField.posX
        val posY = snowfallField.posY
        val posZ = snowfallField.posZ
        val rollDeg = snowfallField.rollDegrees
        val scales = snowfallField.scaleMeters
        val simVisible = snowfallField.visible
        val slots = snowflakeSlots
        val count = slots.size

        for (i in 0 until count) {
            val slot = slots[i]
            var wantVisible = simVisible[i]
            var renderScale = 0f
            var fx = 0f
            var fy = 0f
            var fz = 0f

            if (wantVisible) {
                fx = posX[i]
                fy = posY[i]
                fz = posZ[i]
                renderScale = scales[i] * SnowfallField.computeNearEyeFade(headLX - fx, headLY - fy, headLZ - fz)
                if (renderScale < SnowfallField.MIN_VISIBLE_SCALE_METERS) {
                    wantVisible = false
                }
            }

            val visibilityChanged = slot.lastEnabled != wantVisible
            if (visibilityChanged) {
                slot.entity.enabled = wantVisible
                slot.lastEnabled = wantVisible
            }
            if (!wantVisible) continue

            SnowfallField.computeBillboardWithRollInto(
                fromX = fx,
                fromY = fy,
                fromZ = fz,
                targetX = headLX,
                targetY = headLY,
                targetZ = headLZ,
                rollDegrees = rollDeg[i],
                outXyzw = quatOut
            )
            val tc = slot.transform
            tc.setPosition(Vector3(fx, fy, fz))
            tc.setQuaternion(Quat(quatOut[0], quatOut[1], quatOut[2], quatOut[3]))
            if (visibilityChanged || abs(renderScale - slot.lastScale) > SNOW_SCALE_EPSILON) {
                tc.setScaleVector(Vector3(renderScale, renderScale, 1f))
                slot.lastScale = renderScale
            }
        }
    }

    private fun suppressAllFinaleEntities() {
        treeReticleRoot.enabled = false
        reticleInteractEntity.enabled = false
        reticlePromptPivot.enabled = false
        attachedReticlePromptEntity?.let { setEnabledIfChanged(it, false) }
        landingRingEntity.enabled = false
        treeRoot.enabled = false
        treeInteractEntity.enabled = false
        topperHaloEntity.enabled = false
        fairyHalosRoot.enabled = false
        lastFairyHaloUpdateTime = -1f
        showcaseDockPivot.enabled = false
        attachedShowcaseDockEntity?.let { setEnabledIfChanged(it, false) }
        showcaseDockReveal = 0f
        hasSmoothedShowcaseDockPos = false
        wasReticleVisuallyVisible = false
        lastReticlePromptPivotScale = -1f
        if (lastReticleRingAlpha > 0f) {
            treeReticleRingMaterial?.setBaseColor(Color4(1.0f, 0.94f, 0.78f, 0f))
            lastReticleRingAlpha = 0f
        }
        if (lastReticleDotAlpha > 0f) {
            treeReticleDotMaterial?.setBaseColor(Color4(1.0f, 0.90f, 0.56f, 0f))
            lastReticleDotAlpha = 0f
        }
        setEnabledIfChanged(crownPointLightEntity, false)
        setEnabledIfChanged(rimPointLightEntity, false)
        crownPointLight?.intensity = 0f
        rimPointLight?.intensity = 0f
        lastCrownLightIntensity = 0f
        lastRimLightIntensity = 0f
    }

    private fun updateIntroPrompt(
        guideStage: BalloonGuideStage,
        ceilingOpen: Float,
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        headPos: Vec3,
        headForwardXZ: Vec3,
        dt: Float,
        time: Float
    ) {
        val visible = guideStage != BalloonGuideStage.HIDDEN
        setEnabledIfChanged(introPromptPivot, visible)
        attachedIntroPromptEntity?.let { setEnabledIfChanged(it, visible) }
        if (!visible) {
            introPromptAnchorFwdXZ = null
            hasSmoothedIntroPromptPos = false
            lastIntroPromptPivotScale = -1f
            return
        }

        val targetPos = when (guideStage) {
            BalloonGuideStage.LOOK_UP_ROOF_OPENING -> {
                BalloonSkyOpenScheduler.computeRoofOpeningSignAnchor(
                    ceiling = ceiling,
                    floor = floor,
                    headPos = headPos,
                    dropBelowCeilingMeters = 0.46f
                )
            }

            else -> {
                val fwdLen = hypot(headForwardXZ.x, headForwardXZ.z)
                val curFwd = if (fwdLen.isFinite() && fwdLen > 0.1f) {
                    Vec3(headForwardXZ.x / fwdLen, 0f, headForwardXZ.z / fwdLen)
                } else {
                    Vec3(0f, 0f, -1f)
                }
                val prevFwd = introPromptAnchorFwdXZ
                val anchorFwd = if (prevFwd == null || (prevFwd.x * curFwd.x + prevFwd.z * curFwd.z) < INTRO_RECENTER_COS) {
                    introPromptAnchorFwdXZ = curFwd
                    curFwd
                } else {
                    prevFwd
                }
                val rawX = headPos.x + anchorFwd.x * INTRO_PROMPT_DISTANCE_METERS
                val rawZ = headPos.z + anchorFwd.z * INTRO_PROMPT_DISTANCE_METERS
                val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                    x = rawX,
                    z = rawZ,
                    ceiling = ceiling,
                    wallMarginMeters = 0.42f
                )
                val minY = floor.yMeters + 0.95f
                val maxY = maxOf(minY, ceiling.heightMeters - 0.34f)
                Vec3(clampedX, (headPos.y + INTRO_PROMPT_EYE_OFFSET_Y_METERS).coerceIn(minY, maxY), clampedZ)
            }
        }

        if (!hasSmoothedIntroPromptPos) {
            hasSmoothedIntroPromptPos = true
            smoothedIntroPromptPos = targetPos
        } else {
            val alpha = (1f - exp(-dt * CARD_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedIntroPromptPos = Vec3(
                x = smoothedIntroPromptPos.x + (targetPos.x - smoothedIntroPromptPos.x) * alpha,
                y = smoothedIntroPromptPos.y + (targetPos.y - smoothedIntroPromptPos.y) * alpha,
                z = smoothedIntroPromptPos.z + (targetPos.z - smoothedIntroPromptPos.z) * alpha
            )
        }

        val maxPitch = if (guideStage == BalloonGuideStage.LOOK_UP_ROOF_OPENING) 42f else 26f
        val rot = computeBillboardFacingUser(smoothedIntroPromptPos, headPos, maxPitchDegrees = maxPitch)
        val pivotScale = if (guideStage == BalloonGuideStage.LOOK_UP_ROOF_OPENING) {
            val fadeOut = (ceilingOpen / ROOF_SIGN_HIDE_OPEN_THRESHOLD).coerceIn(0f, 1f)
            val pulse = 1.0f + 0.025f * sin(time * 2.8f)
            (pulse * (1f - 0.14f * RitualEngine.smootherstep(fadeOut))).coerceIn(0.82f, 1.05f)
        } else {
            1.0f
        }
        applyPanelTransformIfChanged(
            pivot = introPromptPivot,
            pos = smoothedIntroPromptPos,
            rot = rot,
            scale = pivotScale,
            lastPos = lastIntroPromptPos,
            lastRot = lastIntroPromptRot,
            lastScale = lastIntroPromptPivotScale,
            onUpdated = { p, r, s ->
                lastIntroPromptPos = p
                lastIntroPromptRot = r
                lastIntroPromptPivotScale = s
            }
        )
    }

    private fun updateTreePlacementReticle(
        phase: RitualPhase,
        reticleRevealAlpha: Float,
        hudHidden: Boolean,
        engine: RitualEngine,
        floor: FloorPlacement,
        headPos: Vec3,
        dt: Float,
        time: Float
    ) {
        val reveal = if (reticleRevealAlpha.isFinite()) reticleRevealAlpha.coerceIn(0f, 1f) else 0f
        val visualVisible = reveal > RETICLE_MIN_VISIBLE_ALPHA
        val interactive = phase == RitualPhase.CHOOSE_TREE_LOCATION && visualVisible
        val promptVisible = interactive && !hudHidden

        setEnabledIfChanged(treeReticleRoot, visualVisible)
        setEnabledIfChanged(reticleInteractEntity, interactive)
        setEnabledIfChanged(reticlePromptPivot, promptVisible)
        attachedReticlePromptEntity?.let { setEnabledIfChanged(it, promptVisible) }
        if (!visualVisible) {
            if (lastReticleRingAlpha > 0f) {
                treeReticleRingMaterial?.setBaseColor(Color4(1.0f, 0.94f, 0.78f, 0f))
                lastReticleRingAlpha = 0f
            }
            if (lastReticleDotAlpha > 0f) {
                treeReticleDotMaterial?.setBaseColor(Color4(1.0f, 0.90f, 0.56f, 0f))
                lastReticleDotAlpha = 0f
            }
            wasReticleVisuallyVisible = false
            lastReticlePromptPivotScale = -1f
            return
        }

        val targetX = engine.reticleTargetX
        val targetZ = engine.reticleTargetZ
        val sessionId = engine.reticleSessionId
        if (sessionId != lastReticleSessionId) {
            lastReticleSessionId = sessionId
        }
        if (!wasReticleVisuallyVisible) {
            // Snap cleanly while emerging from invisible so there is never a mid-fade teleport.
            smoothedReticleX = targetX
            smoothedReticleZ = targetZ
            wasReticleVisuallyVisible = true
        } else {
            val alpha = (1f - exp(-dt * RETICLE_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedReticleX += (targetX - smoothedReticleX) * alpha
            smoothedReticleZ += (targetZ - smoothedReticleZ) * alpha
        }

        val reticleY = floor.yMeters + RETICLE_FLOOR_OFFSET_METERS
        treeReticleRoot.components[TransformComponent::class.java]?.setPosition(
            Vector3(smoothedReticleX, reticleY, smoothedReticleZ)
        )

        val revealScale = 0.72f + 0.28f * reveal
        val atEndpoint = reveal <= 0.01f || reveal >= 0.995f
        val pulse = 0.5f + 0.5f * sin(time * 2.4f)
        val ringScale = RETICLE_RADIUS_METERS * 2f * (0.975f + 0.035f * pulse) * revealScale
        val ringSpin = Quat4.multiply(
            Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), (time * 9f) % 360f),
            RETICLE_PITCH_UP
        )
        treeReticleRingEntity.components[TransformComponent::class.java]?.apply {
            setQuaternion(Quat(ringSpin.x, ringSpin.y, ringSpin.z, ringSpin.w))
            setScaleVector(Vector3(ringScale, ringScale, 1f))
        }
        val ringAlpha = ((0.72f + 0.24f * pulse) * reveal).coerceIn(0f, 1f)
        if (abs(ringAlpha - lastReticleRingAlpha) >= RETICLE_ALPHA_EPSILON ||
            (atEndpoint && abs(ringAlpha - lastReticleRingAlpha) > 0.002f)
        ) {
            treeReticleRingMaterial?.setBaseColor(Color4(1.0f, 0.94f, 0.78f, ringAlpha))
            lastReticleRingAlpha = ringAlpha
        }

        val dotPulse = 0.5f + 0.5f * sin(time * 3.1f + 0.9f)
        val dotSize = (0.28f + 0.08f * dotPulse) * revealScale
        treeReticleDotEntity.components[TransformComponent::class.java]?.setScaleVector(
            Vector3(dotSize, dotSize, 1f)
        )
        val dotAlpha = ((0.68f + 0.28f * dotPulse) * reveal).coerceIn(0f, 1f)
        if (abs(dotAlpha - lastReticleDotAlpha) >= RETICLE_ALPHA_EPSILON ||
            (atEndpoint && abs(dotAlpha - lastReticleDotAlpha) > 0.002f)
        ) {
            treeReticleDotMaterial?.setBaseColor(Color4(1.0f, 0.90f, 0.56f, dotAlpha))
            lastReticleDotAlpha = dotAlpha
        }

        if (!promptVisible) return

        val promptPos = Vec3(
            smoothedReticleX,
            floor.yMeters + 0.36f + sin(time * 1.9f) * 0.014f,
            smoothedReticleZ
        )
        val promptRot = computeBillboardFacingUser(promptPos, headPos, maxPitchDegrees = 24f)
        val promptScale = 0.88f + 0.12f * reveal
        val posChanged = lastReticlePromptPos?.let { prev ->
            abs(prev.x - promptPos.x) > PANEL_POS_EPSILON ||
                abs(prev.y - promptPos.y) > PANEL_POS_EPSILON ||
                abs(prev.z - promptPos.z) > PANEL_POS_EPSILON
        } ?: true
        val rotChanged = lastReticlePromptRot?.let { prev ->
            abs(prev.x * promptRot.x + prev.y * promptRot.y + prev.z * promptRot.z + prev.w * promptRot.w) <
                PANEL_QUAT_DOT_THRESHOLD
        } ?: true
        val scaleChanged = abs(promptScale - lastReticlePromptPivotScale) > 0.002f
        if (posChanged || rotChanged || scaleChanged) {
            reticlePromptPivot.components[TransformComponent::class.java]?.apply {
                if (posChanged) {
                    setPosition(Vector3(promptPos.x, promptPos.y, promptPos.z))
                    lastReticlePromptPos = promptPos
                }
                if (rotChanged) {
                    setQuaternion(Quat(promptRot.x, promptRot.y, promptRot.z, promptRot.w))
                    lastReticlePromptRot = promptRot
                }
                if (scaleChanged) {
                    setScaleVector(Vector3(promptScale, promptScale, promptScale))
                    lastReticlePromptPivotScale = promptScale
                }
            }
        }
    }

    private fun updateHeroChristmasTree(
        phase: RitualPhase,
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        growth: HeroTreeGrowthSnapshot,
        treeTheme: TreeTheme,
        skyTheme: SkyTheme,
        ceilingOpen: Float,
        shimmerIntensity: Float,
        headPos: Vec3,
        time: Float
    ): Float {
        val visible = phase == RitualPhase.TREE_BLOOM
        val treeScale = computeHeroTreeScale(
            ceilingY = ceiling.heightMeters,
            floorY = floor.yMeters,
            nominalTreeHeightMeters = HERO_TREE_NOMINAL_HEIGHT_METERS
        )
        setEnabledIfChanged(treeRoot, visible)
        setEnabledIfChanged(treeInteractEntity, visible && growth.foliageScale > 0.35f)

        val ringT = growth.seedImpactRingProgress
        val showRing = visible && ringT in 0.001f..0.999f
        setEnabledIfChanged(landingRingEntity, showRing)
        if (showRing) {
            val diameter = 0.35f + ringT * 1.95f
            val alpha = (1f - ringT) * 0.85f
            landingRingEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(floor.xMeters, floor.yMeters + 0.015f, floor.zMeters))
                setScaleVector(Vector3(diameter, diameter, 1f))
            }
            if (abs(alpha - lastLandingRingAlpha) >= COLOR_EPSILON ||
                (alpha <= 0.01f && lastLandingRingAlpha > 0.01f)
            ) {
                landingRingMaterial?.setBaseColor(treeTheme.auraColor.toColor4(alpha))
                lastLandingRingAlpha = alpha
            }
        }

        if (!visible) {
            setEnabledIfChanged(heroTreeBasePivot, false)
            setEnabledIfChanged(heroTreeFoliagePivot, false)
            setEnabledIfChanged(heroTreeDecorPivot, false)
            setEnabledIfChanged(heroTreeStarPivot, false)
            setEnabledIfChanged(topperHaloEntity, false)
            setEnabledIfChanged(fairyHalosRoot, false)
            lastFairyHaloUpdateTime = -1f
            setEnabledIfChanged(crownPointLightEntity, false)
            setEnabledIfChanged(rimPointLightEntity, false)
            if (lastCrownLightIntensity != 0f) {
                crownPointLight?.intensity = 0f
                lastCrownLightIntensity = 0f
            }
            if (lastRimLightIntensity != 0f) {
                rimPointLight?.intensity = 0f
                lastRimLightIntensity = 0f
            }
            return treeScale
        }

        if (abs(floor.xMeters - lastTreeRootX) > 0.001f ||
            abs(floor.yMeters - lastTreeRootY) > 0.001f ||
            abs(floor.zMeters - lastTreeRootZ) > 0.001f ||
            abs(treeScale - lastTreeRootScale) > 0.0005f ||
            lastTreeRootX.isNaN()
        ) {
            treeRoot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(floor.xMeters, floor.yMeters, floor.zMeters))
                setScaleVector(Vector3(treeScale))
            }
            lastTreeRootX = floor.xMeters
            lastTreeRootY = floor.yMeters
            lastTreeRootZ = floor.zMeters
            lastTreeRootScale = treeScale
        }

        val baseActive = growth.baseScale > 0.005f
        setEnabledIfChanged(heroTreeBasePivot, baseActive)
        if (baseActive) {
            val s = growth.baseScale.coerceAtLeast(MIN_SCALE)
            if (abs(s - lastHeroBaseScale) > 0.0005f || lastHeroBaseScale.isNaN()) {
                heroTreeBasePivot.components[TransformComponent::class.java]?.setScaleVector(Vector3(s))
                lastHeroBaseScale = s
            }
        }

        val foliageActive = growth.foliageScale > 0.005f
        setEnabledIfChanged(heroTreeFoliagePivot, foliageActive)
        if (foliageActive) {
            val s = growth.foliageScale.coerceAtLeast(MIN_SCALE)
            if (abs(s - lastHeroFoliageScale) > 0.0005f || lastHeroFoliageScale.isNaN()) {
                heroTreeFoliagePivot.components[TransformComponent::class.java]?.setScaleVector(Vector3(s))
                lastHeroFoliageScale = s
            }
        }

        val decorActive = growth.decorScale > 0.005f
        setEnabledIfChanged(heroTreeDecorPivot, decorActive)
        if (decorActive) {
            val s = growth.decorScale.coerceAtLeast(MIN_SCALE)
            if (abs(s - lastHeroDecorScale) > 0.0005f || lastHeroDecorScale.isNaN()) {
                heroTreeDecorPivot.components[TransformComponent::class.java]?.setScaleVector(Vector3(s))
                lastHeroDecorScale = s
            }
        }

        val safeScale = treeScale.coerceAtLeast(0.1f)
        val headLocal = Vec3(
            (headPos.x - floor.xMeters) / safeScale,
            (headPos.y - floor.yMeters) / safeScale,
            (headPos.z - floor.zMeters) / safeScale
        )

        val starActive = growth.starScale > 0.005f
        setEnabledIfChanged(heroTreeStarPivot, starActive)
        setEnabledIfChanged(topperHaloEntity, starActive)
        if (starActive) {
            val s = growth.starScale.coerceAtLeast(MIN_SCALE)
            val bob = sin(time * 2.1f) * 0.008f * growth.starScale
            val starY = HERO_TREE_STAR_PIVOT_Y_METERS + bob
            heroTreeStarPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(HERO_TREE_STAR_PIVOT_X_METERS, starY, HERO_TREE_STAR_PIVOT_Z_METERS))
                setEulerAngles(EulerAngles(0f, (time * 18f) % 360f, 0f))
                if (abs(s - lastHeroStarScale) > 0.0005f || lastHeroStarScale.isNaN()) {
                    setScaleVector(Vector3(s))
                    lastHeroStarScale = s
                }
            }
            val haloPos = Vec3(HERO_TREE_STAR_PIVOT_X_METERS, starY, HERO_TREE_STAR_PIVOT_Z_METERS)
            val haloRot = computeBillboardFacingUser(haloPos, headLocal, maxPitchDegrees = 40f)
            val haloScale = (0.44f + 0.05f * sin(time * 2.3f) + 0.14f * shimmerIntensity) * s
            topperHaloEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(haloPos.x, haloPos.y, haloPos.z))
                setQuaternion(Quat(haloRot.x, haloRot.y, haloRot.z, haloRot.w))
                setScaleVector(Vector3(haloScale, haloScale, 1f))
            }
        }

        updateFairyLightHalos(
            decorScale = growth.decorScale,
            lightsIntensity = growth.lightsIntensity,
            shimmerIntensity = shimmerIntensity,
            headLocal = headLocal,
            time = time
        )

        applyTreeThemeLighting(
            theme = treeTheme,
            skyTheme = skyTheme,
            lightsIntensity = growth.lightsIntensity,
            foliageScale = growth.foliageScale,
            ceilingOpen = ceilingOpen,
            shimmerIntensity = shimmerIntensity,
            time = time
        )
        return treeScale
    }

    private fun updateFairyLightHalos(
        decorScale: Float,
        lightsIntensity: Float,
        shimmerIntensity: Float,
        headLocal: Vec3,
        time: Float
    ) {
        val active = decorScale > 0.05f && lightsIntensity > 0.02f
        val turnedOn = setEnabledIfChanged(fairyHalosRoot, active)
        if (!active) {
            lastFairyHaloUpdateTime = -1f
            return
        }
        val interval = if (shimmerIntensity > 0.01f || decorScale < 0.99f) {
            FAIRY_HALO_ACTIVE_INTERVAL_SECONDS
        } else {
            FAIRY_HALO_IDLE_INTERVAL_SECONDS
        }
        if (!turnedOn && lastFairyHaloUpdateTime >= 0f &&
            (time - lastFairyHaloUpdateTime) in 0f..<interval
        ) {
            return
        }
        lastFairyHaloUpdateTime = time

        val clampedLights = lightsIntensity.coerceIn(0f, 1.15f)
        val clampedShimmer = shimmerIntensity.coerceIn(0f, 1f)
        val waveCenter = 1f - clampedShimmer
        for (i in 0 until fairyHaloSlots.size) {
            val slot = fairyHaloSlots[i]
            val reveal = RitualEngine.smootherstep(
                RitualEngine.segmentProgress(decorScale, slot.heightFrac * 0.45f, 0.55f + slot.heightFrac * 0.45f)
            )
            val twinkle = 0.72f + 0.28f * sin(time * slot.twinkleSpeed + slot.phase)
            val waveBoost = if (clampedShimmer > 0.01f) {
                val dist = abs(slot.heightFrac - waveCenter)
                (1f - (dist / 0.26f).coerceIn(0f, 1f)) * clampedShimmer * 0.70f
            } else {
                0f
            }
            val scale = slot.baseSize * reveal * (0.45f + 0.55f * clampedLights) * twinkle * (1f + waveBoost)
            val wantVisible = scale > 0.002f
            if (slot.lastEnabled != wantVisible) {
                slot.entity.enabled = wantVisible
                slot.lastEnabled = wantVisible
            }
            if (!wantVisible) continue
            val rot = computeBillboardFacingUser(slot.localPos, headLocal, maxPitchDegrees = 45f)
            slot.transform.setQuaternion(Quat(rot.x, rot.y, rot.z, rot.w))
            if (abs(scale - slot.lastScale) > 0.0005f || slot.lastScale < 0f) {
                slot.transform.setScaleVector(Vector3(scale, scale, 1f))
                slot.lastScale = scale
            }
        }
    }

    private fun updateSkyOnlyDock(
        visible: Boolean,
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        headPos: Vec3,
        headForwardXZ: Vec3,
        dt: Float
    ) {
        if (!visible) {
            setEnabledIfChanged(showcaseDockPivot, false)
            attachedShowcaseDockEntity?.let { setEnabledIfChanged(it, false) }
            showcaseDockReveal = 0f
            hasSmoothedShowcaseDockPos = false
            fixedSkyOnlyDockRot = null
            lastShowcaseDockPivotScale = -1f
            return
        }
        showcaseDockReveal = (showcaseDockReveal + dt / SHOWCASE_DOCK_REVEAL_SECONDS).coerceIn(0f, 1f)
        setEnabledIfChanged(showcaseDockPivot, true)
        attachedShowcaseDockEntity?.let { setEnabledIfChanged(it, true) }

        // Anchor position and orientation once in world space so the 4-button menu stays fixed
        // in the room and never follows the user's head or gaze.
        if (!hasSmoothedShowcaseDockPos || fixedSkyOnlyDockRot == null) {
            val fwdLen = hypot(headForwardXZ.x, headForwardXZ.z)
            val fx = if (fwdLen.isFinite() && fwdLen > 0.1f) headForwardXZ.x / fwdLen else 0f
            val fz = if (fwdLen.isFinite() && fwdLen > 0.1f) headForwardXZ.z / fwdLen else -1f
            val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
                x = headPos.x + fx * 1.20f,
                z = headPos.z + fz * 1.20f,
                ceiling = ceiling,
                wallMarginMeters = 0.36f
            )
            val minY = floor.yMeters + 0.45f
            val maxY = maxOf(minY, ceiling.heightMeters - 0.55f)
            val anchoredPos = Vec3(clampedX, (headPos.y - 0.36f).coerceIn(minY, maxY), clampedZ)
            smoothedShowcaseDockPos = anchoredPos
            fixedSkyOnlyDockRot = computeBillboardFacingUser(anchoredPos, headPos, maxPitchDegrees = 20f)
            hasSmoothedShowcaseDockPos = true
        }

        val rot = fixedSkyOnlyDockRot ?: Quat4(0f, 0f, 0f, 1f)
        val pivotScale = 0.86f + 0.14f * RitualEngine.smootherstep(showcaseDockReveal)
        applyPanelTransformIfChanged(
            pivot = showcaseDockPivot,
            pos = smoothedShowcaseDockPos,
            rot = rot,
            scale = pivotScale,
            lastPos = lastShowcaseDockPos,
            lastRot = lastShowcaseDockRot,
            lastScale = lastShowcaseDockPivotScale,
            onUpdated = { p, r, s ->
                lastShowcaseDockPos = p
                lastShowcaseDockRot = r
                lastShowcaseDockPivotScale = s
            }
        )
    }

    private fun updateTreeShowcaseDock(
        visible: Boolean,
        treeScale: Float,
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        headPos: Vec3,
        dt: Float
    ) {
        if (!visible) {
            setEnabledIfChanged(showcaseDockPivot, false)
            attachedShowcaseDockEntity?.let { setEnabledIfChanged(it, false) }
            showcaseDockReveal = 0f
            hasSmoothedShowcaseDockPos = false
            lastShowcaseDockPivotScale = -1f
            return
        }
        showcaseDockReveal = (showcaseDockReveal + dt / SHOWCASE_DOCK_REVEAL_SECONDS).coerceIn(0f, 1f)
        setEnabledIfChanged(showcaseDockPivot, true)
        attachedShowcaseDockEntity?.let { setEnabledIfChanged(it, true) }

        val dx = headPos.x - floor.xMeters
        val dz = headPos.z - floor.zMeters
        val horiz = hypot(dx, dz)
        val ux = if (horiz.isFinite() && horiz > 0.05f) dx / horiz else 0f
        val uz = if (horiz.isFinite() && horiz > 0.05f) dz / horiz else 1f
        val forwardDist = (0.92f * treeScale).coerceIn(0.74f, 1.04f)
        val (clampedX, clampedZ) = DefaultRoomSurfaceProvider.clampPointInsideCeilingFootprint(
            x = floor.xMeters + ux * forwardDist,
            z = floor.zMeters + uz * forwardDist,
            ceiling = ceiling,
            wallMarginMeters = 0.32f
        )
        val minY = floor.yMeters + 0.16f
        val maxY = maxOf(minY, headPos.y - 0.55f)
        val targetPos = Vec3(clampedX, (floor.yMeters + 0.24f).coerceIn(minY, maxY), clampedZ)

        if (!hasSmoothedShowcaseDockPos) {
            hasSmoothedShowcaseDockPos = true
            smoothedShowcaseDockPos = targetPos
        } else {
            val alpha = (1f - exp(-dt * CARD_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedShowcaseDockPos = Vec3(
                x = smoothedShowcaseDockPos.x + (targetPos.x - smoothedShowcaseDockPos.x) * alpha,
                y = smoothedShowcaseDockPos.y + (targetPos.y - smoothedShowcaseDockPos.y) * alpha,
                z = smoothedShowcaseDockPos.z + (targetPos.z - smoothedShowcaseDockPos.z) * alpha
            )
        }

        val rot = computeBillboardFacingUser(smoothedShowcaseDockPos, headPos, maxPitchDegrees = 32f)
        val pivotScale = 0.86f + 0.14f * RitualEngine.smootherstep(showcaseDockReveal)
        applyPanelTransformIfChanged(
            pivot = showcaseDockPivot,
            pos = smoothedShowcaseDockPos,
            rot = rot,
            scale = pivotScale,
            lastPos = lastShowcaseDockPos,
            lastRot = lastShowcaseDockRot,
            lastScale = lastShowcaseDockPivotScale,
            onUpdated = { p, r, s ->
                lastShowcaseDockPos = p
                lastShowcaseDockRot = r
                lastShowcaseDockPivotScale = s
            }
        )
    }

    private inline fun applyPanelTransformIfChanged(
        pivot: Entity,
        pos: Vec3,
        rot: Quat4,
        scale: Float,
        lastPos: Vec3?,
        lastRot: Quat4?,
        lastScale: Float,
        onUpdated: (Vec3, Quat4, Float) -> Unit
    ) {
        val pChanged = lastPos?.let { prev ->
            abs(prev.x - pos.x) > PANEL_POS_EPSILON ||
                abs(prev.y - pos.y) > PANEL_POS_EPSILON ||
                abs(prev.z - pos.z) > PANEL_POS_EPSILON
        } ?: true
        val rChanged = lastRot?.let { prev ->
            abs(prev.x * rot.x + prev.y * rot.y + prev.z * rot.z + prev.w * rot.w) <
                PANEL_QUAT_DOT_THRESHOLD
        } ?: true
        val sChanged = abs(scale - lastScale) > 0.002f
        if (pChanged || rChanged || sChanged) {
            pivot.components[TransformComponent::class.java]?.apply {
                if (pChanged) setPosition(Vector3(pos.x, pos.y, pos.z))
                if (rChanged) setQuaternion(Quat(rot.x, rot.y, rot.z, rot.w))
                if (sChanged) setScaleVector(Vector3(scale, scale, scale))
            }
            onUpdated(pos, rot, scale)
        }
    }

    private fun auroraBaseAlphaForTheme(theme: SkyTheme): Float = when (theme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> AURORA_ALPHA_NORDIC
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> AURORA_ALPHA_CHRISTMAS
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> AURORA_ALPHA_MIDNIGHT
    }

    private fun setEnabledIfChanged(entity: Entity, enabled: Boolean): Boolean {
        if (entity.selfEnabled == enabled) return false
        entity.enabled = enabled
        return true
    }

    private fun countModelComponents(entity: Entity): Int {
        var count = if (entity.components[ModelComponent::class.java] != null) 1 else 0
        entity.getChildren().forEach { child -> count += countModelComponents(child) }
        return count
    }

    private fun trackMesh(mesh: MeshResource): MeshResource {
        disposableMeshes.add(mesh)
        return mesh
    }

    private fun trackTexture(texture: TextureResource): TextureResource {
        disposableTextures.add(texture)
        return texture
    }

    private fun <T : com.pico.spatial.core.ecs.resource.Material> trackMaterial(material: T): T {
        disposableMaterials.add(material)
        return material
    }

    private fun RgbColor.toColor4(alphaOverride: Float = a): Color4 {
        return Color4(r, g, b, alphaOverride.coerceIn(0f, 1f))
    }

    private fun Vec3f.toVector3(): Vector3 = Vector3(x, y, z)

    private fun Quatf.toQuat(): Quat = Quat(x, y, z, w)

    private data class ConstellationStarSlot(
        val orbTransform: TransformComponent,
        val haloTransform: TransformComponent,
        val baseCoreRadius: Float,
        val baseHaloSize: Float,
        val twinkleSpeed: Float,
        val phase: Float
    )

    private class SnowflakeSpriteSlot(
        val entity: Entity,
        val transform: TransformComponent,
        var lastEnabled: Boolean = false,
        var lastScale: Float = -1f
    )

    private class FairyHaloSlot(
        val entity: Entity,
        val transform: TransformComponent,
        val localPos: Vec3,
        val baseSize: Float,
        val twinkleSpeed: Float,
        val phase: Float,
        val heightFrac: Float,
        var lastEnabled: Boolean = false,
        var lastScale: Float = -1f
    )

    private class BalloonBurstParticle(
        val balloonIdx: Int,
        val entity: Entity,
        val transform: TransformComponent,
        var active: Boolean = false,
        var px: Float = 0f,
        var py: Float = 0f,
        var pz: Float = 0f,
        var vx: Float = 0f,
        var vy: Float = 0f,
        var vz: Float = 0f,
        var age: Float = 0f,
        var lifetime: Float = 0.5f,
        var baseRadius: Float = 0.016f
    )

    companion object {
        private const val TAG = "ChristmasSceneCtrl"
        const val ENTITY_CEILING_INTERACT = "ceiling_interact_hitbox"
        const val ENTITY_BALLOON_PREFIX = "sky_balloon_"
        const val ENTITY_DOCK_DRAG_HANDLE = "sky_dock_drag_handle"
        const val ENTITY_RETICLE_INTERACT = "tree_reticle_interact_hitbox"
        const val ENTITY_TREE_INTERACT = "tree_interact_hitbox"

        const val ROOM_SCATTER_BALLOON_COUNT = 7
        const val ROOF_SIDE_BALLOON_COUNT = 3
        const val BALLOON_COUNT = ROOM_SCATTER_BALLOON_COUNT + ROOF_SIDE_BALLOON_COUNT
        private const val BURST_PARTICLES_PER_BALLOON = 10
        private const val BALLOON_SCATTER_SEED_BASE = 20261225
        private const val ROOF_SIGN_HIDE_OPEN_THRESHOLD = 0.14f
        private const val ROOM_SNOW_FRONT_SPEED_MPS = 0.48f

        // Hero Christmas tree GLB calibration constants (synced with @tree-quality exporter report)
        const val HERO_TREE_NOMINAL_HEIGHT_METERS = 2.073f
        const val HERO_TREE_STAR_PIVOT_X_METERS = 0.0f
        const val HERO_TREE_STAR_PIVOT_Y_METERS = 1.965f
        const val HERO_TREE_STAR_PIVOT_Z_METERS = 0.0f

        const val RETICLE_RADIUS_METERS = 0.85f
        private const val RETICLE_FLOOR_OFFSET_METERS = 0.008f
        private const val RETICLE_SMOOTH_RATE = 10f
        private const val RETICLE_MIN_VISIBLE_ALPHA = 0.005f
        private const val RETICLE_ALPHA_EPSILON = 0.025f
        private const val CARD_SMOOTH_RATE = 7f
        private const val INTRO_PROMPT_DISTANCE_METERS = 1.25f
        private const val INTRO_PROMPT_EYE_OFFSET_Y_METERS = 0.05f
        private const val INTRO_RECENTER_COS = 0.743f // ~42 deg
        private const val SHOWCASE_DOCK_REVEAL_SECONDS = 0.45f

        // Staggered pre-warm delays (Stage 0 sky runs in parallel immediately; Stage 1 tree is staggered)
        private const val PREWARM_BEFORE_TREE_DELAY_MS = 140L
        private const val PREWARM_TREE_STEP_DELAY_MS = 120L
        private const val PREWARM_HEAVY_STEP_DELAY_MS = 160L
        private const val PREWARM_URGENT_STEP_DELAY_MS = 24L
        private const val PREWARM_URGENT_OPEN_THRESHOLD = 0.25f
        private const val SNOW_SCALE_EPSILON = 0.00015f

        // Dual PointLightComponent rig & additive fairy-light glow halos
        private const val TREE_WARM_LIGHT_PEAK_INTENSITY = 360f
        private const val TREE_RIM_LIGHT_PEAK_INTENSITY = 155f
        private const val FAIRY_HALO_COUNT = 18
        private const val FAIRY_HALO_IDLE_INTERVAL_SECONDS = 0.10f
        private const val FAIRY_HALO_ACTIVE_INTERVAL_SECONDS = 0.05f
        private const val GOLDEN_ANGLE_RAD = 2.3999632f

        // Infinite-distance real sky, high-altitude aurora, clouds & edge-blend tuning
        private const val SKY_WORLD_SCALE = 15.0f // 12m -> 180m optical infinity (vergence < 0.02 deg)
        private const val NIGHT_CLOUD_DOME_SCALE = 96.0f / 180.0f // 96m wispy cirrus canopy inside aurora
        private const val NIGHT_CLOUD_BASE_ALPHA = 0.88f
        private const val AURORA_PARALLAX_LOCK = 0.96f
        private const val CLOUD_PARALLAX_LOCK = 0.90f
        private const val SKY_SIDEREAL_YAW_DEG_PER_SEC = 0.0f // Rock-steady real sky & Moon
        private const val CLOUD_DRIFT_YAW_DEG_PER_SEC = 0.24f // Gentle real-world high-altitude cloud drift
        private const val AURORA_ALPHA_NORDIC = 0.82f
        private const val AURORA_ALPHA_CHRISTMAS = 0.76f
        private const val AURORA_ALPHA_MIDNIGHT = 0.0f
        private const val AURORA_MIN_ALPHA = 0.04f
        private const val AURORA_ALPHA_EPSILON = 0.015f
        private val AURORA_CURTAIN_WEIGHTS = floatArrayOf(0.92f, 0.72f, 0.78f)
        private const val EDGE_BLEND_MAX_ALPHA = 0.60f

        private const val MIN_SCALE = 0.0005f
        private const val COLOR_EPSILON = 0.06f
        private const val CONSTELLATION_ALPHA_EPSILON = 0.02f
        private const val LIGHT_INTENSITY_EPSILON = 6f
        private const val CONSTELLATION_TWINKLE_INTERVAL_SECONDS = 0.125f
        private const val PANEL_POS_EPSILON = 0.0005f
        private const val PANEL_QUAT_DOT_THRESHOLD = 0.99998f
        // Dreamy, peaceful winter snowfall kinematics (peak lateral drift ≈ 0.04..0.09 m/s)
        internal const val SNOW_FALL_SPEED_MIN_MPS = SnowfallField.FALL_SPEED_MIN_MPS
        internal const val SNOW_FALL_SPEED_MAX_MPS = SnowfallField.FALL_SPEED_MAX_MPS
        internal const val SNOW_SWAY_AMP_MIN_METERS = 0.11f
        internal const val SNOW_SWAY_AMP_MAX_METERS = 0.17f
        internal const val SNOW_SWAY_FREQ_MIN_RAD_S = 0.37f
        internal const val SNOW_SWAY_FREQ_MAX_RAD_S = 0.52f
        internal const val SNOW_SPIN_SPEED_MIN_DEG_S = 12f
        internal const val SNOW_SPIN_SPEED_MAX_DEG_S = 32f
        internal const val SNOW_FLURRY_SPEED_BOOST_FACTOR = SnowfallField.FLURRY_SPEED_BOOST_FACTOR
        internal const val SNOW_FLURRY_SCALE_BOOST_FACTOR = SnowfallField.FLURRY_SCALE_BOOST_FACTOR
        private const val TRIM_DROP_METERS = 0.008f
        private const val TRIM_SCALE_Z = 0.45f
        private const val SKY_CENTER_Y_OFFSET = 0.4f
        private const val SKY_HEMISPHERE_YAW_OFFSET_DEG = 0f

        private val WALL_CURTAIN_ROT_LEFT = Quat4.fromAxisAngleDegrees(
            com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), 90f
        ).let { Quat(it.x, it.y, it.z, it.w) }
        private val WALL_CURTAIN_ROT_RIGHT = Quat4.fromAxisAngleDegrees(
            com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), -90f
        ).let { Quat(it.x, it.y, it.z, it.w) }
        private val WALL_CURTAIN_ROT_FRONT = Quat.identity()
        private val WALL_CURTAIN_ROT_BACK = Quat4.fromAxisAngleDegrees(
            com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), 180f
        ).let { Quat(it.x, it.y, it.z, it.w) }

        private val FEATHER_PITCH_DOWN = Quat4.fromAxisAngleDegrees(
            com.merrychristmas.spatial.spatial.Vec3(1f, 0f, 0f), 90f
        )
        private val CEILING_FEATHER_ROT_LEFT = Quat4.multiply(
            Quat4.fromAxisAngleDegrees(com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), -90f),
            FEATHER_PITCH_DOWN
        ).let { Quat(it.x, it.y, it.z, it.w) }
        private val CEILING_FEATHER_ROT_RIGHT = Quat4.multiply(
            Quat4.fromAxisAngleDegrees(com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), 90f),
            FEATHER_PITCH_DOWN
        ).let { Quat(it.x, it.y, it.z, it.w) }
        private val CEILING_FEATHER_ROT_FRONT = Quat4.multiply(
            Quat4.fromAxisAngleDegrees(com.merrychristmas.spatial.spatial.Vec3(0f, 1f, 0f), 180f),
            FEATHER_PITCH_DOWN
        ).let { Quat(it.x, it.y, it.z, it.w) }
        private val RETICLE_PITCH_UP = Quat4.fromAxisAngleDegrees(Vec3(1f, 0f, 0f), -90f)
        private val CEILING_FEATHER_ROT_BACK = FEATHER_PITCH_DOWN.let { Quat(it.x, it.y, it.z, it.w) }
    }
}
