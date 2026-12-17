package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.util.Log
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.GiftRevealSnapshot
import com.merrychristmas.spatial.model.HeroTreeGrowthSnapshot
import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.SantaAnimationSnapshot
import com.merrychristmas.spatial.model.SantaHatSnapshot
import com.merrychristmas.spatial.model.SantaHatState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.spatial.CEILING_BOUNDARY_HALF_THICKNESS_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_CROSS_DROP_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_DEPTH_METERS
import com.merrychristmas.spatial.spatial.CEILING_FEATHER_DROP_METERS
import com.merrychristmas.spatial.spatial.CeilingPortalLayout
import com.merrychristmas.spatial.spatial.GiftHoverPose
import com.merrychristmas.spatial.spatial.MINI_SANTA_SCALE
import com.merrychristmas.spatial.spatial.Quat4
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_X_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_Y_METERS
import com.merrychristmas.spatial.spatial.SANTA_HAT_SNAP_Z_METERS
import com.merrychristmas.spatial.spatial.SantaHoverPose
import com.merrychristmas.spatial.spatial.Vec3
import com.merrychristmas.spatial.spatial.WALL_BLEND_HEIGHT_METERS
import com.merrychristmas.spatial.spatial.WALL_BLEND_INSET_METERS
import com.merrychristmas.spatial.spatial.computeBillboardFacingUser
import com.merrychristmas.spatial.spatial.computeCeilingEdgeBlendOpacity
import com.merrychristmas.spatial.spatial.computeCeilingPortalLayout
import com.merrychristmas.spatial.spatial.computeHeroTreeScale
import com.merrychristmas.spatial.spatial.computeYawFacingUserDegrees
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.DirectionalLightComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.HoverEffectComponent
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.OpacityControllerComponent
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
import kotlin.random.Random
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Owns the pre-allocated PICO Spatial ECS scene graph for the 3-Act Mixed Reality Christmas ritual:
 *
 * - **Act 1:** Full-ceiling `PortalComponent` + `PortalWorldComponent` revealing a panoramic winter
 *   night sky dome, flowing additive aurora curtains, and crescent moon while closed ceiling areas
 *   remain 100% clean real VST passthrough, framed by 4 architectural `ceiling_trim_panel.glb`
 *   boundary rails (Left, Right/Leading, Front, Back) once opened.
 * - **Act 2:** A 36-crystal pre-allocated `snowflake_crystal.glb` snowfall pool, and a glowing
 *   descending `star_topper.glb` star-seed with an expanding floor/table landing ripple.
 * - **Act 3:** Modular Blender Christmas tree (`tree_trunk.glb`, `tree_tier_1..4.glb`,
 *   `tree_ornaments.glb`, `star_topper.glb`) unfolding in spring-eased beats with dynamic themed
 *   lighting and twinkling fairy-light aura orbs.
 */
class ChristmasSceneController(
    private val assetRenderer: SpatialAssetRenderer,
    assetManager: AssetManager? = null,
    externalScope: CoroutineScope? = null
) {
    val sceneRoot: Entity = Entity().apply { setName("merry_christmas_root") }
    val santaHatInteractEntity: Entity = Entity().apply { setName(ENTITY_SANTA_HAT_INTERACT) }
    val ceilingInteractEntity: Entity = Entity().apply { setName(ENTITY_CEILING_INTERACT) }
    val reticleInteractEntity: Entity = Entity().apply { setName(ENTITY_RETICLE_INTERACT) }
    val treeInteractEntity: Entity = Entity().apply { setName(ENTITY_TREE_INTERACT) }
    val giftInteractEntity: Entity = Entity().apply { setName(ENTITY_GIFT_INTERACT) }
    val headsetInteractEntity: Entity = Entity().apply { setName(ENTITY_HEADSET_INTERACT) }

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
    private var finaleAssetLoadJob: Job? = null
    private val finaleAssetsLoadStarted = AtomicBoolean(false)

    private val disposableMeshes = mutableListOf<MeshResource>()
    private val disposableMaterials = mutableListOf<Material>()

    private val clampTrilinearSampler = MaterialTextureSampler().apply {
        sWrapMode = SamplerWrapMode.CLAMP_TO_EDGE
        tWrapMode = SamplerWrapMode.CLAMP_TO_EDGE
        magFilter = SamplerMagFilter.LINEAR
        minFilter = SamplerMinFilter.LINEAR_MIPMAP_LINEAR
    }

    // Act 1: Portal World, 6K Blender Sky Dome, 3D Curved Aurora Curtains, Constellations & Stars
    private val skyWorldEntity = Entity().apply { setName("sky_portal_world") }
    private val skyDomePivot = Entity().apply { setName("winter_sky_dome_pivot") }
    private val skyDomeFallbackEntity = Entity().apply { setName("winter_sky_dome_fallback") }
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

    // Beat 2: Snowfall Pool, Tree Placement Reticle & Sprout Landing Ripple
    private val snowfallRoot = Entity().apply { setName("snowfall_pool_root") }
    private val snowflakes = mutableListOf<SnowflakeSlot>()

    private val treeReticleRoot = Entity().apply { setName("tree_placement_reticle_root") }
    private val treeReticleRingEntity = Entity().apply { setName("tree_placement_reticle_ring") }
    private val treeReticleDotEntity = Entity().apply { setName("tree_placement_reticle_dot") }
    private var treeReticleRingMaterial: UnlitMaterial? = null
    private var treeReticleDotMaterial: UnlitMaterial? = null
    private var lastReticleRingAlpha: Float = -1f
    private var lastReticleDotAlpha: Float = -1f
    private var lastReticleSessionId: Int = -1
    private var smoothedReticleX: Float = 0f
    private var smoothedReticleZ: Float = FloorPlacement.DEFAULT_TREE_DISTANCE_Z_METERS

    private val landingRingEntity = Entity().apply { setName("star_landing_ripple") }
    private var landingRingMaterial: UnlitMaterial? = null

    // Beat 3: 4-Part Real Botanical Hero Christmas Tree & Dynamic Themed Lights
    private val treeRoot = Entity().apply { setName("christmas_tree_root") }
    private val heroTreeBasePivot = Entity().apply { setName("hero_tree_base_pivot") }
    private val heroTreeFoliagePivot = Entity().apply { setName("hero_tree_foliage_pivot") }
    private val heroTreeDecorPivot = Entity().apply { setName("hero_tree_decor_pivot") }
    private val heroTreeStarPivot = Entity().apply { setName("hero_tree_star_pivot") }
    private val heroTreeStarOffset = Entity().apply { setName("hero_tree_star_offset") }
    private val topperHaloEntity = Entity().apply { setName("tree_topper_halo") }
    private var topperHaloMaterial: UnlitMaterial? = null

    private val crownPointLightEntity = Entity().apply { setName("tree_crown_light") }
    private var crownPointLight: PointLightComponent? = null
    private var lastCrownLightTheme: TreeTheme? = null
    private var lastCrownLightIntensity: Float = -1f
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

    // Continuous Santa Claus (mini hatless -> snaps hat -> scales up beside planted tree)
    private val santaRoot = Entity().apply { setName("hero_santa_root") }
    private val santaModelPivot = Entity().apply { setName("hero_santa_model_pivot") }
    private val santaHatDockPivot = Entity().apply { setName("hero_santa_hat_dock_pivot") }
    private val santaHaloEntity = Entity().apply { setName("hero_santa_halo") }
    private var santaHaloMaterial: UnlitMaterial? = null
    private val santaKeyLightEntity = Entity().apply { setName("hero_santa_key_light") }
    private var santaKeyLight: PointLightComponent? = null
    private var lastSantaLightIntensity: Float = -1f
    private var lastSantaHaloAlpha: Float = -1f
    private var lastSantaPos: Vec3? = null
    private var lastSantaYaw: Float = Float.NaN
    private var lastSantaScale: Float = Float.NaN

    // Tactile floating Santa hat, pulsing head target halo & snap sparkle burst
    private val santaHatFloatingRoot = Entity().apply { setName("santa_hat_floating_root") }
    private val santaHatModelPivot = Entity().apply { setName("santa_hat_model_pivot") }
    private val santaHatHaloEntity = Entity().apply { setName("santa_hat_shimmer_halo") }
    private var santaHatHaloMaterial: UnlitMaterial? = null
    private val santaHeadTargetHaloEntity = Entity().apply { setName("santa_head_target_halo") }
    private var santaHeadTargetHaloMaterial: UnlitMaterial? = null
    private val santaHeadTargetOrbEntity = Entity().apply { setName("santa_head_target_orb") }
    private var santaHeadTargetOrbMaterial: UnlitMaterial? = null
    private var isHatModelDocked: Boolean = false
    private var hatInteractableAttached: Boolean = false
    private var ceilingInteractableAttached: Boolean = true
    private var lastHatDockBounceScale: Float = -1f
    private var lastHatHaloAlpha: Float = -1f
    private var lastHeadTargetAlpha: Float = -1f
    private var lastHeadTargetProximity: Float = -1f
    private val hatSparkleBurstRoot = Entity().apply { setName("hat_snap_sparkle_burst_root") }
    private val hatSparkleSlots = mutableListOf<SparkleBurstSlot>()
    private var lastHatSparkleAlpha: Float = -1f
    private var sharedSparkleMesh: MeshResource? = null

    // Beat 4: Floating Mystery Gift Box, PICO Space Pro Showcase & Sparkle Burst
    private val giftRoot = Entity().apply { setName("mystery_gift_root") }
    private val giftBoxSpinPivot = Entity().apply { setName("mystery_gift_spin_pivot") }
    private val giftBasePivot = Entity().apply { setName("mystery_gift_base_pivot") }
    private val giftLidPivot = Entity().apply { setName("mystery_gift_lid_pivot") }
    private val giftLidOffset = Entity().apply { setName("mystery_gift_lid_offset") }
    private val giftLidOpacity = OpacityControllerComponent(1f)
    private var lastAppliedLidOpacity: Float = -1f
    private var lastSealedGiftBoxYaw: Float = 0f
    private val giftHaloEntity = Entity().apply { setName("mystery_gift_halo") }
    private var giftHaloMaterial: UnlitMaterial? = null
    private var lastGiftHaloAlpha: Float = -1f

    private val headsetRevealPivot = Entity().apply { setName("pico_headset_reveal_pivot") }
    private val headsetModelPivot = Entity().apply { setName("pico_headset_model_pivot") }
    private val headsetShowcaseLightEntity = Entity().apply { setName("pico_headset_showcase_light") }
    private var headsetShowcaseLight: PointLightComponent? = null
    private var lastHeadsetLightIntensity: Float = -1f
    private var lastHeadsetLightX: Float = Float.NaN
    private var lastHeadsetLightZ: Float = Float.NaN
    private var lastAppliedGiftBoxYaw: Float = Float.NaN

    private val sparkleBurstRoot = Entity().apply { setName("gift_sparkle_burst_root") }
    private val sparkleSlots = mutableListOf<SparkleBurstSlot>()
    private var sparkleGoldMaterial: UnlitMaterial? = null
    private var sparkleWhiteMaterial: UnlitMaterial? = null
    private var lastSparkleAlpha: Float = -1f

    // Floating Cloud Crystal diegetic AttachmentPanels (NO OpacityControllerComponent on
    // AttachmentPanel pivots — use enabled on both pivot & child + subtle scale easing).
    private val hatPromptPivot = Entity().apply { setName("hat_prompt_panel_pivot") }
    private var attachedHatPromptEntity: Entity? = null
    private var lastAppliedHatPromptScale: Float = -1f
    private var lastHatPromptPos: Vec3? = null
    private var lastHatPromptRot: Quat4? = null

    private val reticlePromptPivot = Entity().apply { setName("reticle_prompt_panel_pivot") }
    private var attachedReticlePromptEntity: Entity? = null
    private var lastAppliedReticlePromptScale: Float = -1f
    private var lastReticlePromptPos: Vec3? = null
    private var lastReticlePromptRot: Quat4? = null

    private val blessingCardPivot = Entity().apply { setName("gift_blessing_card_pivot") }
    private var attachedBlessingCardEntity: Entity? = null
    private var lastAppliedBlessingCardScale: Float = -1f
    private var lastBlessingCardPivotScale: Float = -1f
    private var lastBlessingCardPos: Vec3? = null
    private var lastBlessingCardRot: Quat4? = null
    private var hasSmoothedBlessingCardPos: Boolean = false
    private var smoothedBlessingCardPos: Vec3 = Vec3()

    private var appliedSkyTheme: SkyTheme? = null
    private var appliedTreeTheme: TreeTheme? = null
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
    private var lastAppliedFlurryScaleBoost: Float = -1f
    private var built: Boolean = false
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
        setupReticleAndRipple()
        setupTreeHierarchy()
        setupSantaHierarchy()
        setupGiftAndHeadsetHierarchy()
        setupSantaHatHierarchy()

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
        stageSpaceRoot.addChild(snowfallRoot)
        stageSpaceRoot.addChild(treeReticleRoot)
        stageSpaceRoot.addChild(landingRingEntity)
        stageSpaceRoot.addChild(treeRoot)
        stageSpaceRoot.addChild(santaRoot)
        stageSpaceRoot.addChild(santaHatFloatingRoot)
        stageSpaceRoot.addChild(santaHeadTargetHaloEntity)
        stageSpaceRoot.addChild(santaHeadTargetOrbEntity)
        stageSpaceRoot.addChild(hatSparkleBurstRoot)
        stageSpaceRoot.addChild(giftRoot)

        // Pre-allocate floating Cloud Crystal card pivots under stageSpaceRoot
        hatPromptPivot.components.set(TransformComponent())
        hatPromptPivot.enabled = false
        stageSpaceRoot.addChild(hatPromptPivot)

        reticlePromptPivot.components.set(TransformComponent())
        reticlePromptPivot.enabled = false
        stageSpaceRoot.addChild(reticlePromptPivot)

        blessingCardPivot.components.set(TransformComponent())
        blessingCardPivot.enabled = false
        stageSpaceRoot.addChild(blessingCardPivot)

        sceneRoot.addChild(stageSpaceRoot)

        applySkyThemeMaterials(SkyTheme.NORDIC_EMERALD_AURORA)
        applyTreeThemeLighting(TreeTheme.WARM_CLASSIC_GOLD, 0f)
    }

    /**
     * Asynchronously loads authored `.glb` assets from `app/src/main/assets/models/` via
     * [SpatialAssetRenderer] (with graceful procedural fallback if any file is absent) and
     * mounts them into the pre-allocated scene pivots.
     *
     * When [skyOnlyMode] is true, tree and star-seed meshes remain unspawned to keep memory and
     * startup overhead minimal while preserving full Act 2/3 loading support for later.
     */
    suspend fun loadAuthoredAssetsAsync(skyOnlyMode: Boolean = false) {
        if (released) return

        // 0. Load miniature hatless Santa & floating Santa hat FIRST in parallel so the opening
        //    3D tactile ritual appears right away on launch alongside the sky preload.
        if (!skyOnlyMode) {
            coroutineScope {
                val santaDeferred = async { assetRenderer.loadAssetOrNull(SpatialAssetId.HERO_SANTA_HATLESS) }
                val hatDeferred = async { assetRenderer.loadAssetOrNull(SpatialAssetId.SANTA_HAT) }
                val skyDeferred = async { assetRenderer.loadAssetOrNull(SpatialAssetId.SKY_HEMISPHERE) }

                mountIntroAsset(SpatialAssetId.HERO_SANTA_HATLESS, santaModelPivot, santaDeferred.await())
                mountIntroAsset(SpatialAssetId.SANTA_HAT, santaHatModelPivot, hatDeferred.await())
                skyDeferred.await()?.let { mountSkyDome(it) }
            }
        } else {
            assetRenderer.loadAssetOrNull(SpatialAssetId.SKY_HEMISPHERE)?.let { mountSkyDome(it) }
        }

        // 2. Load 3 curved 3D Blender aurora curtain meshes (aurora_curtain_1..3.glb)
        SpatialAssetCatalog.auroraCurtains.forEachIndexed { idx, assetId ->
            val authoredCurtain = assetRenderer.loadAssetOrNull(assetId)
            if (authoredCurtain != null) {
                withContext(Dispatchers.Main.immediate) {
                    if (released) {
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
        }

        // 3. Opaque solid ceiling trim bars are intentionally omitted so the 4 open-sky edges
        //    use only soft blurred gradient veils (wallBlend* + ceilingFeather*) with zero hard line.

        // Pre-allocated 36-entity 3D snowflake pool cloned from one loaded template
        val snowflakeTemplate = assetRenderer.loadOrCreateFallback(SpatialAssetId.SNOWFLAKE_CRYSTAL)
        if (!released) {
            withContext(Dispatchers.Main.immediate) {
                if (!released) {
                    populateSnowflakePool(snowflakeTemplate)
                } else {
                    runCatching { snowflakeTemplate.destroy(true) }
                }
            }
        } else {
            runCatching { snowflakeTemplate.destroy(true) }
        }

        // Note: Hero finale .glb assets (real tree, Santa, mystery gift, PICO Space Pro) are loaded
        // lazily via ensureFinaleAssetsLoading() as soon as the ceiling begins opening so startup
        // stays instant even in full 4-beat mode.
        if (skyOnlyMode) {
            Log.i(TAG, "Sky-only mode active; skipping hero finale asset preload")
        }
    }

    private suspend fun mountIntroAsset(assetId: SpatialAssetId, pivot: Entity, authored: Entity?) {
        if (released) {
            runCatching { authored?.destroy(true) }
            return
        }
        val isAuthored = authored != null
        val entity = authored ?: assetRenderer.createProceduralFallback(assetId)
        withContext(Dispatchers.Main.immediate) {
            if (released) {
                runCatching { entity.destroy(true) }
            } else {
                pivot.addChild(entity)
                Log.i(
                    TAG,
                    "Mounted ${assetId.fileName} (${if (isAuthored) "authored GLB" else "procedural fallback"}, meshes=${countModelComponents(entity)})"
                )
            }
        }
    }

    private suspend fun mountSkyDome(authoredSkyDome: Entity) {
        withContext(Dispatchers.Main.immediate) {
            if (released) {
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

    /**
     * Triggers lazy asynchronous loading of the deferred finale `.glb` assets (`hero_tree_*`,
     * `mystery_gift_*`, `pico_space_pro`) once the opening hat ritual completes or the ceiling
     * starts opening (hatless Santa & hat are already loaded eagerly at startup).
     */
    fun ensureFinaleAssetsLoading() {
        if (released || !finaleAssetsLoadStarted.compareAndSet(false, true)) return
        finaleAssetLoadJob = sceneScope.launch {
            loadFinaleAssetsAsync()
        }
    }

    private suspend fun loadFinaleAssetsAsync() {
        if (released) return
        val mountPlan = listOf(
            SpatialAssetId.HERO_TREE_BASE to heroTreeBasePivot,
            SpatialAssetId.HERO_TREE_FOLIAGE to heroTreeFoliagePivot,
            SpatialAssetId.HERO_TREE_DECOR to heroTreeDecorPivot,
            SpatialAssetId.HERO_TREE_STAR to heroTreeStarOffset,
            SpatialAssetId.MYSTERY_GIFT_BASE to giftBasePivot,
            SpatialAssetId.MYSTERY_GIFT_LID to giftLidOffset,
            SpatialAssetId.PICO_SPACE_PRO to headsetModelPivot
        )
        for ((assetId, pivot) in mountPlan) {
            if (released) return
            val authored = assetRenderer.loadAssetOrNull(assetId)
            val isAuthored = authored != null
            val entity = authored ?: assetRenderer.createProceduralFallback(assetId)
            withContext(Dispatchers.Main.immediate) {
                if (released) {
                    runCatching { entity.destroy(true) }
                } else {
                    pivot.addChild(entity)
                    val meshNote = if (assetId == SpatialAssetId.HERO_TREE_FOLIAGE ||
                        assetId == SpatialAssetId.PICO_SPACE_PRO
                    ) {
                        ", meshes=${countModelComponents(entity)}"
                    } else {
                        ""
                    }
                    Log.i(
                        TAG,
                        "Mounted ${assetId.fileName} (${if (isAuthored) "authored GLB" else "procedural fallback"}$meshNote)"
                    )
                }
            }
        }
    }

    /**
     * Synchronizes every ECS entity transform, portal opening width, aurora drift, snowfall
     * crystal kinematics, floor placement reticle, hovering Santa, real botanical tree growth,
     * mystery gift box, and PICO Space Pro showcase for the current frame.
     */
    fun syncFrame(
        engine: RitualEngine,
        dt: Float,
        headPos: Vec3 = Vec3(0f, CeilingPlacement.DEFAULT_HEAD_Y_METERS, 0f)
    ) {
        if (!built || released) return

        // 0. Keep stageSpaceRoot locked 1:1 to Stage world space inside SpatialView
        syncStageCoordinateFrame()

        val time = engine.elapsedSeconds
        val ceiling = engine.ceilingPlacement
        val floor = engine.floorPlacement
        val open = engine.ceilingOpen

        // 1. Update theme textures/colors only when changed
        if (appliedSkyTheme != engine.skyTheme) {
            applySkyThemeMaterials(engine.skyTheme)
        }
        if (appliedTreeTheme != engine.treeTheme) {
            appliedTreeTheme = engine.treeTheme
        }

        // 2. Act 1 — Full-Ceiling Left-to-Right Portal, Constellations & 4 Boundary Veils
        val portalLayout = updateCeilingPortal(
            ceiling = ceiling,
            open = open,
            time = time,
            constellationsVisible = engine.constellationsEnabled,
            skyTheme = engine.skyTheme,
            interactEnabled = engine.skyOnlyMode || open >= CEILING_INTERACT_MIN_OPEN
        )

        // 3. Snowfall Pool (scoped to the currently open left->right span)
        updateSnowfallPool(
            ceiling = ceiling,
            floor = floor,
            layout = portalLayout,
            open = open,
            snowEnabled = engine.snowEnabled,
            flurryIntensity = engine.snowFlurryIntensity,
            dt = dt,
            time = time
        )

        if (engine.skyOnlyMode) {
            // Sky-only mode: guarantee reticle, ripple, tree, Santa, gift, and cards stay disabled
            if (!skyOnlyFinaleSuppressed) {
                skyOnlyFinaleSuppressed = true
                suppressAllFinaleEntities()
            }
            return
        }
        skyOnlyFinaleSuppressed = false

        val phase = engine.phase
        if (open >= FINALE_PRELOAD_OPEN_THRESHOLD || phase != RitualPhase.PUT_ON_SANTA_HAT) {
            ensureFinaleAssetsLoading()
        }

        // 4. Beat 2 — Glowing Floor Tree Placement Reticle & Floating Prompt
        updateTreePlacementReticle(
            phase = phase,
            engine = engine,
            floor = floor,
            headPos = headPos,
            dt = dt,
            time = time
        )

        // 5. Beat 3 — 4-Part Real Botanical Christmas Tree Growth & Dynamic Lights
        val heroGrowth = engine.evaluateHeroTreeGrowth()
        updateHeroChristmasTree(
            phase = phase,
            ceiling = ceiling,
            floor = floor,
            growth = heroGrowth,
            treeTheme = engine.treeTheme,
            time = time
        )

        // 7. Beat 4 — Floating Mystery Gift Box, Lid Reveal, Sparkles & PICO Space Pro Showcase
        val giftReveal = engine.evaluateGiftReveal(baseRimYMeters = GIFT_BASE_RIM_Y_METERS)
        val giftPose = if (giftReveal.giftVisible) engine.evaluateGiftHoverPose() else null
        val showcaseLightTakesAccentSlot = giftPose != null &&
            giftReveal.headsetVisible &&
            giftReveal.showcaseLightIntensity > 0.05f

        // 6. Beat 3/4 — Hovering Santa Claus (yields accent PointLight slot when headset showcase is active
        //    so total simultaneous PointLightComponents never exceeds 2)
        val santaAnim = engine.evaluateSantaAnimation()
        val santaPose = if (santaAnim.visible) {
            engine.evaluateSantaHoverPose(
                forwardAxisYawOffsetDegrees = 0f,
                nominalSantaHeightMeters = HERO_SANTA_NOMINAL_HEIGHT_METERS
            )
        } else {
            null
        }
        updateSantaClaus(
            anim = santaAnim,
            pose = santaPose,
            time = time,
            allowKeyLight = !showcaseLightTakesAccentSlot
        )

        // 6b. Tactile Floating / Docked Santa Hat, Pulsing Head Target Halo & Snap Sparkles
        val hatSnap = engine.evaluateSantaHat(forwardAxisYawOffsetDegrees = HERO_SANTA_FORWARD_YAW_OFFSET_DEG)
        updateSantaHat(
            phase = phase,
            hat = hatSnap,
            miniSantaAnchorPos = engine.getMiniSantaAnchorPosition(),
            floorY = floor.yMeters,
            headPos = headPos,
            time = time
        )

        updateMysteryGiftAndHeadset(
            phase = phase,
            reveal = giftReveal,
            pose = giftPose,
            headsetBaseYawDegrees = engine.headsetRevealBaseYawDegrees,
            headPos = headPos,
            time = time,
            allowShowcaseLight = showcaseLightTakesAccentSlot
        )

        // 8. Floating Cloud Crystal Blessing / Gift Reveal Card
        updateBlessingAndGiftCard(
            phase = phase,
            santaAnim = santaAnim,
            santaPose = santaPose,
            giftPose = giftPose,
            floorY = floor.yMeters,
            headPos = headPos,
            dt = dt
        )
    }

    fun release() {
        if (released) return
        released = true
        skyTextureLoadJob?.cancel()
        skyTextureLoadJob = null
        finaleAssetLoadJob?.cancel()
        finaleAssetLoadJob = null
        ownedScope?.cancel()
        snowflakes.clear()
        sparkleSlots.clear()
        hatSparkleSlots.clear()
        constellationStars.clear()
        constellationLineMaterial = null
        wallBlendMaterial = null
        ceilingFeatherMaterial = null
        treeReticleRingMaterial = null
        treeReticleDotMaterial = null
        santaHaloMaterial = null
        santaHatHaloMaterial = null
        santaHeadTargetHaloMaterial = null
        santaHeadTargetOrbMaterial = null
        giftHaloMaterial = null
        sparkleGoldMaterial = null
        sparkleWhiteMaterial = null
        sharedSparkleMesh = null
        shootingStarMaterials.clear()
        auroraMaterials.clear()
        runCatching { attachedHatPromptEntity?.removeFromParent() }
        runCatching { attachedReticlePromptEntity?.removeFromParent() }
        runCatching { attachedBlessingCardEntity?.removeFromParent() }
        attachedHatPromptEntity = null
        attachedReticlePromptEntity = null
        attachedBlessingCardEntity = null
        runCatching { sceneRoot.destroy(true) }
        disposableMeshes.forEach { mesh -> runCatching { mesh.close() } }
        disposableMeshes.clear()
        disposableMaterials.forEach { mat -> runCatching { mat.close() } }
        disposableMaterials.clear()
        textureGen.closeAll()
    }

    /**
     * Attaches the `SpatialView`-owned floating Cloud Crystal `AttachmentPanel` entities for the
     * opening hat prompt, floor reticle placement prompt, and Santa's blessing / PICO Space Pro
     * gift reveal card under [stageSpaceRoot]'s pre-allocated pivots with exact physical scales.
     *
     * Safe to invoke from both `SpatialView.initial` and `SpatialView.update` — only touches ECS
     * when an entity is newly attached or its computed physical scale changes meaningfully.
     */
    fun attachDiegeticPanels(
        hatPromptEntity: Entity?,
        reticlePromptEntity: Entity?,
        blessingCardEntity: Entity?,
        hatPromptScale: Float,
        reticlePromptScale: Float,
        blessingCardScale: Float
    ) {
        if (released) return
        val safeHatScale = hatPromptScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f
        val safeReticleScale = reticlePromptScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f
        val safeCardScale = blessingCardScale.takeIf { it.isFinite() }?.coerceIn(0.05f, 4.0f) ?: 1f

        if (hatPromptEntity != null) {
            if (attachedHatPromptEntity !== hatPromptEntity) {
                runCatching { attachedHatPromptEntity?.removeFromParent() }
                attachPanelEntitySafely(hatPromptPivot, hatPromptEntity, safeHatScale)
                attachedHatPromptEntity = hatPromptEntity
                lastAppliedHatPromptScale = safeHatScale
            } else if (abs(safeHatScale - lastAppliedHatPromptScale) > 0.005f) {
                hatPromptEntity.components[TransformComponent::class.java]
                    ?.setScaleVector(Vector3(safeHatScale, safeHatScale, safeHatScale))
                lastAppliedHatPromptScale = safeHatScale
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

        if (blessingCardEntity != null) {
            if (attachedBlessingCardEntity !== blessingCardEntity) {
                runCatching { attachedBlessingCardEntity?.removeFromParent() }
                attachPanelEntitySafely(blessingCardPivot, blessingCardEntity, safeCardScale)
                attachedBlessingCardEntity = blessingCardEntity
                lastAppliedBlessingCardScale = safeCardScale
            } else if (abs(safeCardScale - lastAppliedBlessingCardScale) > 0.005f) {
                blessingCardEntity.components[TransformComponent::class.java]
                    ?.setScaleVector(Vector3(safeCardScale, safeCardScale, safeCardScale))
                lastAppliedBlessingCardScale = safeCardScale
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
     * Converts a 3D meter delta vector from `SpatialView` local spatial space ([sceneRoot]) into
     * Stage world meters (`null`), subtracting converted endpoints so origin offset cancels cleanly.
     */
    fun convertViewDeltaToStage(viewDeltaMeters: Vector3): Vec3 {
        if (!viewDeltaMeters.x.isFinite() || !viewDeltaMeters.y.isFinite() || !viewDeltaMeters.z.isFinite()) {
            return Vec3()
        }
        return runCatching {
            val origin = sceneRoot.convertPositionTo(Vector3.ZERO, null)
            val end = sceneRoot.convertPositionTo(viewDeltaMeters, null)
            Vec3(end.x - origin.x, end.y - origin.y, end.z - origin.z)
        }.getOrElse {
            val r = stageToViewRotation
            val inv = Quat4(-r.x, -r.y, -r.z, r.w)
            inv.rotate(Vec3(viewDeltaMeters.x, viewDeltaMeters.y, viewDeltaMeters.z))
        }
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
                color = Color4(0.92f, 0.94f, 0.98f, 1f),
                intensity = 1050f,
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

        // Upper-hemisphere sky dome pivot inside the portal world (hosts sky_hemisphere.glb once
        // loaded asynchronously, with an immediate procedural sphere fallback for frame 1).
        val domeMesh = trackMesh(MeshResource.createSphere(radius = 12f))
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

        snowfallRoot.components.set(TransformComponent())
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
                val baseHaloAlpha = if (star.isHero) 0.90f else 0.56f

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
                        setBaseColorTexture(glowOrbTex)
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
                setBaseColor(Color4(1.0f, 0.94f, 0.78f, 0.85f))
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
                setBaseColor(Color4(1.0f, 0.90f, 0.56f, 0.92f))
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

        // Pivot-compensated star wrapper so hero_tree_star.glb scales & rotates right around the crown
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
            setPosition(
                Vector3(
                    -HERO_TREE_STAR_PIVOT_X_METERS,
                    -HERO_TREE_STAR_PIVOT_Y_METERS,
                    -HERO_TREE_STAR_PIVOT_Z_METERS
                )
            )
        })
        heroTreeStarPivot.addChild(heroTreeStarOffset)

        val orbTex = textureGen.createGlowOrbTexture()
        val topperHaloMesh = trackMesh(MeshResource.createPlane(width = 0.48f, height = 0.48f))
        val topperHaloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(orbTex)
                setBaseColor(Color4(1.0f, 0.88f, 0.50f, 0.85f))
            }
        )
        topperHaloMaterial = topperHaloMat
        topperHaloEntity.components.set(ModelComponent(topperHaloMesh, topperHaloMat))
        topperHaloEntity.components.set(TransformComponent())
        heroTreeStarPivot.addChild(topperHaloEntity)
        heroTreeStarPivot.enabled = false
        treeRoot.addChild(heroTreeStarPivot)

        // Single broad warm PointLight for the botanical foliage, baubles & star (keeps total active
        // PointLightComponents <= 2 across the entire scene alongside 1 shared Santa/headset accent light)
        val crownLight = PointLightComponent(Color4(1f, 0.88f, 0.52f, 1f), 0f, 3.8f)
        crownPointLight = crownLight
        crownPointLightEntity.apply {
            components.set(crownLight)
            components.set(TransformComponent().apply {
                setPosition(Vector3(0.30f, 1.38f, 0.72f))
            })
            enabled = false
        }
        treeRoot.addChild(crownPointLightEntity)

        treeRoot.enabled = false
    }

    private fun setupSantaHierarchy() {
        santaRoot.components.set(TransformComponent())

        // Applies hero_santa_hatless.glb's forward-axis calibration so santaRoot local +Z faces user
        santaModelPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, HERO_SANTA_FORWARD_YAW_OFFSET_DEG, 0f))
        })
        // Exact snap anchor for santa_hat.glb (glTF Y-up meters at 1.0x scale)
        santaHatDockPivot.components.set(TransformComponent().apply {
            setPosition(
                Vector3(
                    HERO_SANTA_HAT_SNAP_X_METERS,
                    HERO_SANTA_HAT_SNAP_Y_METERS,
                    HERO_SANTA_HAT_SNAP_Z_METERS
                )
            )
        })
        santaModelPivot.addChild(santaHatDockPivot)
        santaRoot.addChild(santaModelPivot)

        // Soft warm glowing cloud/snow-halo disc beneath Santa while hovering
        val glowTex = textureGen.createGlowOrbTexture()
        val haloMesh = trackMesh(MeshResource.createPlane(width = 0.96f, height = 0.96f))
        val haloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(glowTex)
                setBaseColor(Color4(1.0f, 0.94f, 0.80f, 0.34f))
            }
        )
        santaHaloMaterial = haloMat
        santaHaloEntity.components.set(ModelComponent(haloMesh, haloMat))
        santaHaloEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.04f, 0f))
            setEulerAngles(EulerAngles(-90f, 0f, 0f))
        })
        santaRoot.addChild(santaHaloEntity)

        // Warm portrait key light positioned in Santa's user-facing local +Z frame (shares the 2nd
        // PointLight slot with headsetShowcaseLightEntity so active PointLights never exceed 2)
        val keyLight = PointLightComponent(
            color = Color4(1.0f, 0.94f, 0.86f, 1f),
            intensity = 0f,
            attenuationRadius = 2.8f
        )
        santaKeyLight = keyLight
        santaKeyLightEntity.apply {
            components.set(keyLight)
            components.set(TransformComponent().apply {
                setPosition(Vector3(0.26f, 1.58f, 0.95f))
            })
            enabled = false
        }
        santaRoot.addChild(santaKeyLightEntity)

        santaRoot.enabled = false
    }

    private fun setupGiftAndHeadsetHierarchy() {
        giftRoot.components.set(TransformComponent())

        giftBoxSpinPivot.components.set(TransformComponent())
        giftBasePivot.components.set(TransformComponent())
        giftBoxSpinPivot.addChild(giftBasePivot)

        // Pivot-compensated lid wrapper so the 32 deg tilt rotates cleanly around the lid body
        giftLidPivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, GIFT_LID_PIVOT_Y_METERS, 0f))
        })
        giftLidPivot.components.set(giftLidOpacity)
        giftLidOffset.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, -GIFT_LID_PIVOT_Y_METERS + GIFT_LID_REST_Y_OFFSET_METERS, 0f))
        })
        giftLidPivot.addChild(giftLidOffset)
        giftBoxSpinPivot.addChild(giftLidPivot)
        giftRoot.addChild(giftBoxSpinPivot)

        // Subtle warm golden halo behind the floating mysterious gift box
        val glowTex = textureGen.createGlowOrbTexture()
        val giftHaloMesh = trackMesh(MeshResource.createPlane(width = 0.70f, height = 0.70f))
        val giftHaloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(glowTex)
                setBaseColor(Color4(1.0f, 0.86f, 0.48f, 0.42f))
            }
        )
        giftHaloMaterial = giftHaloMat
        giftHaloEntity.components.set(ModelComponent(giftHaloMesh, giftHaloMat))
        giftHaloEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.12f, 0f))
        })
        giftRoot.addChild(giftHaloEntity)

        // Direct tap/pinch hitbox for opening the mysterious gift box
        giftInteractEntity.components.set(InteractableComponent())
        giftInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createBox(Vector3(0.42f, 0.34f, 0.42f))),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        giftInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.15f, 0f))
        })
        giftInteractEntity.enabled = false
        giftRoot.addChild(giftInteractEntity)

        // Rising PICO Space Pro headset reveal pivot (independent of box spin so visor faces user)
        headsetRevealPivot.components.set(TransformComponent())
        headsetModelPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, PICO_HEADSET_FORWARD_YAW_OFFSET_DEG, 0f))
        })
        headsetRevealPivot.addChild(headsetModelPivot)

        headsetInteractEntity.components.set(InteractableComponent())
        headsetInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createSphere(0.18f)),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        headsetInteractEntity.components.set(TransformComponent())
        headsetInteractEntity.enabled = false
        headsetRevealPivot.addChild(headsetInteractEntity)
        headsetRevealPivot.enabled = false
        giftRoot.addChild(headsetRevealPivot)

        // Dedicated soft warm showcase point light illuminating the rising PICO Space Pro
        val showcaseLight = PointLightComponent(
            color = Color4(1.0f, 0.96f, 0.90f, 1f),
            intensity = 0f,
            attenuationRadius = 2.2f
        )
        headsetShowcaseLight = showcaseLight
        headsetShowcaseLightEntity.components.set(showcaseLight)
        headsetShowcaseLightEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0.20f, GIFT_BASE_RIM_Y_METERS + 0.56f, 0.48f))
        })
        headsetShowcaseLightEntity.enabled = false
        giftRoot.addChild(headsetShowcaseLightEntity)

        // Pre-allocated 24-orb celebratory golden sparkle burst (zero per-frame allocations)
        sparkleBurstRoot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, GIFT_BASE_RIM_Y_METERS, 0f))
        })
        val sparkleMesh = trackMesh(MeshResource.createSphere(radius = 0.012f))
        sharedSparkleMesh = sparkleMesh
        val goldMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(Color4(1.0f, 0.86f, 0.40f, 0f))
            }
        )
        val whiteMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(Color4(1.0f, 0.97f, 0.88f, 0f))
            }
        )
        sparkleGoldMaterial = goldMat
        sparkleWhiteMaterial = whiteMat

        val rng = Random(20261224)
        for (i in 0 until SPARKLE_BURST_COUNT) {
            val angle = (i.toFloat() / SPARKLE_BURST_COUNT) * (2f * PI.toFloat()) + rng.nextFloat() * 0.25f
            val horizSpeed = 0.18f + rng.nextFloat() * 0.34f
            val upSpeed = 0.48f + rng.nextFloat() * 0.48f
            val entity = Entity().apply {
                setName("gift_sparkle_$i")
                components.set(ModelComponent(sparkleMesh, if (i % 3 == 0) whiteMat else goldMat))
                components.set(TransformComponent())
            }
            sparkleBurstRoot.addChild(entity)
            sparkleSlots.add(
                SparkleBurstSlot(
                    entity = entity,
                    vx = cos(angle) * horizSpeed,
                    vy = upSpeed,
                    vz = sin(angle) * horizSpeed,
                    baseScale = 0.65f + rng.nextFloat() * 0.90f,
                    phase = rng.nextFloat() * (2f * PI.toFloat())
                )
            )
        }
        sparkleBurstRoot.enabled = false
        giftRoot.addChild(sparkleBurstRoot)

        giftRoot.enabled = false
    }

    private fun setupSantaHatHierarchy() {
        // Keep santaHatFloatingRoot at identity scale so santaHatInteractEntity's 0.24 m sphere
        // collider is an exact 0.24 m in Stage world meters (only santaHatModelPivot scales to 0.36x).
        santaHatFloatingRoot.components.set(TransformComponent())
        santaHatModelPivot.components.set(TransformComponent().apply {
            setScaleVector(Vector3(MINI_SANTA_SCALE))
        })
        santaHatFloatingRoot.addChild(santaHatModelPivot)
        isHatModelDocked = false

        val glowTex = textureGen.createGlowOrbTexture()
        val rippleTex = textureGen.createLandingRippleTexture()
        val unitPlane = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))

        // Soft warm golden shimmer halo around the floating hat
        val hatHaloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(glowTex)
                setBaseColor(Color4(1.0f, 0.86f, 0.44f, 0.46f))
            }
        )
        santaHatHaloMaterial = hatHaloMat
        santaHatHaloEntity.components.set(ModelComponent(unitPlane, hatHaloMat))
        santaHatHaloEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.025f, 0f))
            setScaleVector(Vector3(0.28f, 0.28f, 1f))
        })
        santaHatFloatingRoot.addChild(santaHatHaloEntity)

        // Generous 0.24 m sphere collider for eye-pinch-drag, ray-drag, controller-drag & tap
        santaHatInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createSphere(SANTA_HAT_COLLIDER_RADIUS_METERS)),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        santaHatInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.025f, 0f))
        })
        santaHatInteractEntity.enabled = false
        hatInteractableAttached = false
        santaHatFloatingRoot.addChild(santaHatInteractEntity)
        santaHatFloatingRoot.enabled = false

        // Pulsing golden target halo ring hovering directly at mini Santa's bare head top
        val targetRingMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(rippleTex)
                setBaseColor(Color4(1.0f, 0.88f, 0.40f, 0.56f))
            }
        )
        santaHeadTargetHaloMaterial = targetRingMat
        santaHeadTargetHaloEntity.components.set(ModelComponent(unitPlane, targetRingMat))
        santaHeadTargetHaloEntity.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(-90f, 0f, 0f))
            setScaleVector(Vector3(0.20f, 0.20f, 1f))
        })
        santaHeadTargetHaloEntity.enabled = false

        // Subtle billboarded warm golden core orb so the head target reads cleanly at eye level
        val targetOrbMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(glowTex)
                setBaseColor(Color4(1.0f, 0.90f, 0.48f, 0.34f))
            }
        )
        santaHeadTargetOrbMaterial = targetOrbMat
        santaHeadTargetOrbEntity.components.set(ModelComponent(unitPlane, targetOrbMat))
        santaHeadTargetOrbEntity.components.set(TransformComponent().apply {
            setScaleVector(Vector3(0.11f, 0.11f, 1f))
        })
        santaHeadTargetOrbEntity.enabled = false

        // Pre-allocated 16-orb golden sparkle burst sharing the gift sparkle mesh & materials
        hatSparkleBurstRoot.components.set(TransformComponent())
        val sMesh = sharedSparkleMesh ?: trackMesh(MeshResource.createSphere(radius = 0.012f))
        val goldMat = sparkleGoldMaterial
        val whiteMat = sparkleWhiteMaterial
        if (goldMat != null && whiteMat != null) {
            val rng = Random(20261223)
            for (i in 0 until HAT_SPARKLE_BURST_COUNT) {
                val angle = (i.toFloat() / HAT_SPARKLE_BURST_COUNT) * (2f * PI.toFloat()) + rng.nextFloat() * 0.28f
                val horizSpeed = 0.14f + rng.nextFloat() * 0.24f
                val upSpeed = 0.18f + rng.nextFloat() * 0.34f
                val entity = Entity().apply {
                    setName("hat_sparkle_$i")
                    components.set(ModelComponent(sMesh, if (i % 3 == 0) whiteMat else goldMat))
                    components.set(TransformComponent())
                }
                hatSparkleBurstRoot.addChild(entity)
                hatSparkleSlots.add(
                    SparkleBurstSlot(
                        entity = entity,
                        vx = cos(angle) * horizSpeed,
                        vy = upSpeed,
                        vz = sin(angle) * horizSpeed,
                        baseScale = 0.50f + rng.nextFloat() * 0.65f,
                        phase = rng.nextFloat() * (2f * PI.toFloat())
                    )
                )
            }
        }
        hatSparkleBurstRoot.enabled = false
    }

    private fun populateSnowflakePool(template: Entity) {
        val rng = Random(20261225)
        for (i in 0 until SNOWFLAKE_POOL_SIZE) {
            val entity = if (i == 0) template else (template.clone() ?: continue)
            entity.setName("snowflake_$i")
            entity.enabled = false
            snowfallRoot.addChild(entity)
            snowflakes.add(
                SnowflakeSlot(
                    entity = entity,
                    // Normalized [-1..+1] coordinates inside the real room ceiling footprint
                    normU = rng.nextFloat() * 2f - 1f,
                    normW = rng.nextFloat() * 2f - 1f,
                    yNormalized = rng.nextFloat(),
                    fallSpeed = SNOW_FALL_SPEED_MIN_MPS +
                        rng.nextFloat() * (SNOW_FALL_SPEED_MAX_MPS - SNOW_FALL_SPEED_MIN_MPS),
                    swayAmp = SNOW_SWAY_AMP_MIN_METERS +
                        rng.nextFloat() * (SNOW_SWAY_AMP_MAX_METERS - SNOW_SWAY_AMP_MIN_METERS),
                    swayFreq = SNOW_SWAY_FREQ_MIN_RAD_S +
                        rng.nextFloat() * (SNOW_SWAY_FREQ_MAX_RAD_S - SNOW_SWAY_FREQ_MIN_RAD_S),
                    spinSpeed = SNOW_SPIN_SPEED_MIN_DEG_S +
                        rng.nextFloat() * (SNOW_SPIN_SPEED_MAX_DEG_S - SNOW_SPIN_SPEED_MIN_DEG_S),
                    scale = 0.65f + rng.nextFloat() * 0.85f,
                    phase = rng.nextFloat() * (2f * PI.toFloat())
                )
            )
        }
    }

    private fun applySkyThemeMaterials(theme: SkyTheme) {
        appliedSkyTheme = theme
        requestSkyDomeTextureAsync(theme)

        val auroraTex = textureGen.getAuroraCurtainTexture(theme)
        auroraMaterials.forEachIndexed { idx, mat ->
            bindClampedTexture(mat, auroraTex)
            mat.setBaseColor(Color4(1f, 1f, 1f, theme.auroraVisibility))
            lastAuroraAlpha[idx] = theme.auroraVisibility
        }

        val lineTint = ConstellationCatalog.lineColorForTheme(theme)
        constellationLineMaterial?.setBaseColor(lineTint.toColor4())
        lastConstellationLineTheme = theme
        lastConstellationLineAlpha = lineTint.a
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

    private fun applyTreeThemeLighting(theme: TreeTheme, intensity: Float) {
        val top = theme.topperGlowColor
        val targetIntensity = (340f * intensity).coerceAtLeast(0f)
        val lightActive = targetIntensity > 1f
        setEnabledIfChanged(crownPointLightEntity, lightActive)
        if (lastCrownLightTheme != theme) {
            crownPointLight?.color = top.toColor4(1f)
            lastCrownLightTheme = theme
        }
        if (abs(targetIntensity - lastCrownLightIntensity) >= LIGHT_INTENSITY_EPSILON ||
            (targetIntensity == 0f && lastCrownLightIntensity != 0f)
        ) {
            crownPointLight?.intensity = targetIntensity
            lastCrownLightIntensity = targetIntensity
        }

        val topperAlpha = (0.86f * intensity).coerceIn(0f, 1f)
        if (lastTopperHaloTheme != theme || abs(topperAlpha - lastTopperHaloAlpha) >= COLOR_EPSILON) {
            topperHaloMaterial?.setBaseColor(top.toColor4(topperAlpha))
            lastTopperHaloTheme = theme
            lastTopperHaloAlpha = topperAlpha
        }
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

        // Only animate the sky dome, background stars, shooting stars, constellations, aurora
        // curtains, and portal while open (zero work & zero material churn when closed!)
        val skyYaw = (time * 0.55f) % 360f
        setEnabledIfChanged(backgroundStarsRoot, portalActive)
        setEnabledIfChanged(shootingStarsRoot, portalActive)
        if (portalActive) {
            skyDomePivot.components[TransformComponent::class.java]?.setEulerAngles(
                EulerAngles(0f, skyYaw, 0f)
            )
            backgroundStarsRoot.components[TransformComponent::class.java]?.setEulerAngles(
                EulerAngles(0f, skyYaw, 0f)
            )

            for (idx in 0 until 3) {
                if (auroraUsingAuthored[idx]) {
                    val swayYaw = sin(time * (0.18f + idx * 0.05f) + idx * 1.9f) * (3.6f + idx * 0.8f)
                    val swayPitch = cos(time * (0.14f + idx * 0.04f) + idx * 2.3f) * 1.1f
                    val floatY = SKY_CENTER_Y_OFFSET + sin(time * (0.22f + idx * 0.06f) + idx * 1.4f) * 0.14f
                    auroraAuthoredPivots[idx].components[TransformComponent::class.java]?.apply {
                        setPosition(Vector3(0f, floatY, 0f))
                        setEulerAngles(EulerAngles(swayPitch, swayYaw, 0f))
                    }
                } else {
                    val waveX = sin(time * (0.28f + idx * 0.09f) + idx * 1.7f) * 0.65f
                    val basePos = when (idx) {
                        0 -> Vector3(waveX, 4.2f, -3.4f)
                        1 -> Vector3(-1.4f + waveX * 0.8f, 5.1f, -2.0f)
                        else -> Vector3(1.6f - waveX * 0.7f, 5.8f, -4.4f)
                    }
                    auroraFallbackEntities[idx].components[TransformComponent::class.java]?.setPosition(basePos)
                }

                val pulse = ((0.76f + 0.24f * sin(time * (0.68f + idx * 0.16f) + idx * 2.1f)) * skyTheme.auroraVisibility)
                    .coerceIn(0.12f, 1f)
                if (abs(pulse - lastAuroraAlpha[idx]) >= COLOR_EPSILON) {
                    auroraMaterials.getOrNull(idx)?.setBaseColor(Color4(1f, 1f, 1f, pulse))
                    lastAuroraAlpha[idx] = pulse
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
        val edgeFade = computeCeilingEdgeBlendOpacity(open)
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
        val atEndpoint = fadeAlpha <= 0.001f || fadeAlpha >= 0.999f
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
            entity.enabled = state.visible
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

        // Single shared material update for all connecting lines (quantized to COLOR_EPSILON = 0.06f)
        val lineBase = ConstellationCatalog.lineColorForTheme(skyTheme)
        val lineAlpha = (lineBase.a * (0.88f + 0.12f * sin(time * 0.75f))).coerceIn(0.18f, 0.72f)
        if (lastConstellationLineTheme != skyTheme ||
            abs(lineAlpha - lastConstellationLineAlpha) >= COLOR_EPSILON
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
        open: Float,
        snowEnabled: Boolean,
        flurryIntensity: Float,
        dt: Float,
        time: Float
    ) {
        val activeFraction = when {
            !snowEnabled -> 0f
            flurryIntensity > 0.05f -> maxOf(open, flurryIntensity)
            else -> ((open - 0.12f) / 0.60f).coerceIn(0f, 1f)
        }
        val activeCount = (snowflakes.size * activeFraction).toInt().coerceIn(0, snowflakes.size)
        setEnabledIfChanged(snowfallRoot, activeCount > 0)
        if (activeCount == 0) return

        // Align snowfall volume directly beneath the currently open left -> right ceiling window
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

        val topY = ceiling.heightMeters - 0.06f
        val bottomY = floor.yMeters + 0.04f
        val spanY = (topY - bottomY).coerceAtLeast(1.0f)
        val speedBoost = 1f + flurryIntensity * SNOW_FLURRY_SPEED_BOOST_FACTOR
        val flurryScaleBoost = 1f + flurryIntensity * SNOW_FLURRY_SCALE_BOOST_FACTOR
        val openSpanX = (layout.fullWidthMeters * maxOf(open, 0.15f)).coerceAtLeast(0.40f)
        val openCenterLocalX = layout.leftEdgeLocalX + openSpanX * 0.5f
        val halfOpenX = openSpanX * 0.5f * 0.92f
        val halfDepthZ = (layout.fullDepthMeters * 0.5f * 0.90f).coerceAtLeast(0.45f)

        val updateFlakeScale = abs(flurryScaleBoost - lastAppliedFlurryScaleBoost) > 0.005f
        if (updateFlakeScale) {
            lastAppliedFlurryScaleBoost = flurryScaleBoost
        }
        snowflakes.forEachIndexed { idx, flake ->
            if (idx >= activeCount) {
                setEnabledIfChanged(flake.entity, false)
                return@forEachIndexed
            }
            val newlyEnabled = setEnabledIfChanged(flake.entity, true)
            flake.yNormalized -= (flake.fallSpeed * speedBoost * dt) / spanY
            if (flake.yNormalized < 0f) {
                flake.yNormalized += 1f
            }

            val y = bottomY + flake.yNormalized * spanY
            val x = openCenterLocalX + flake.normU * halfOpenX +
                sin(time * flake.swayFreq + flake.phase) * flake.swayAmp
            val z = flake.normW * halfDepthZ + cos(time * flake.swayFreq * 0.78f + flake.phase) * flake.swayAmp
            val spin = (time * flake.spinSpeed + flake.phase * 57f) % 360f

            flake.entity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(x, y, z))
                setEulerAngles(EulerAngles(spin * 0.6f, spin, spin * 0.4f))
                if (updateFlakeScale || newlyEnabled) {
                    setScaleVector(Vector3(flake.scale * flurryScaleBoost))
                }
            }
        }
    }

    private fun suppressAllFinaleEntities() {
        treeReticleRoot.enabled = false
        reticleInteractEntity.enabled = false
        reticlePromptPivot.enabled = false
        attachedReticlePromptEntity?.let { setEnabledIfChanged(it, false) }
        hatPromptPivot.enabled = false
        attachedHatPromptEntity?.let { setEnabledIfChanged(it, false) }
        landingRingEntity.enabled = false
        treeRoot.enabled = false
        treeInteractEntity.enabled = false
        santaRoot.enabled = false
        santaHatFloatingRoot.enabled = false
        setHatInteractable(false)
        santaHeadTargetHaloEntity.enabled = false
        santaHeadTargetOrbEntity.enabled = false
        hatSparkleBurstRoot.enabled = false
        giftRoot.enabled = false
        giftInteractEntity.enabled = false
        headsetRevealPivot.enabled = false
        headsetInteractEntity.enabled = false
        sparkleBurstRoot.enabled = false
        blessingCardPivot.enabled = false
        attachedBlessingCardEntity?.let { setEnabledIfChanged(it, false) }
        hasSmoothedBlessingCardPos = false
        setEnabledIfChanged(crownPointLightEntity, false)
        setEnabledIfChanged(santaKeyLightEntity, false)
        setEnabledIfChanged(headsetShowcaseLightEntity, false)
        crownPointLight?.intensity = 0f
        santaKeyLight?.intensity = 0f
        headsetShowcaseLight?.intensity = 0f
        lastCrownLightIntensity = 0f
        lastSantaLightIntensity = 0f
        lastHeadsetLightIntensity = 0f
    }

    private fun updateTreePlacementReticle(
        phase: RitualPhase,
        engine: RitualEngine,
        floor: FloorPlacement,
        headPos: Vec3,
        dt: Float,
        time: Float
    ) {
        val visible = phase == RitualPhase.CHOOSE_TREE_LOCATION
        setEnabledIfChanged(treeReticleRoot, visible)
        setEnabledIfChanged(reticleInteractEntity, visible)
        setEnabledIfChanged(reticlePromptPivot, visible)
        attachedReticlePromptEntity?.let { setEnabledIfChanged(it, visible) }
        if (!visible) {
            return
        }

        val targetX = engine.reticleTargetX
        val targetZ = engine.reticleTargetZ
        val sessionId = engine.reticleSessionId
        if (sessionId != lastReticleSessionId) {
            lastReticleSessionId = sessionId
            smoothedReticleX = targetX
            smoothedReticleZ = targetZ
        } else {
            val alpha = (1f - exp(-dt * RETICLE_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedReticleX += (targetX - smoothedReticleX) * alpha
            smoothedReticleZ += (targetZ - smoothedReticleZ) * alpha
        }

        val reticleY = floor.yMeters + RETICLE_FLOOR_OFFSET_METERS
        treeReticleRoot.components[TransformComponent::class.java]?.setPosition(
            Vector3(smoothedReticleX, reticleY, smoothedReticleZ)
        )

        val pulse = 0.5f + 0.5f * sin(time * 2.4f)
        val ringScale = RETICLE_RADIUS_METERS * 2f * (0.975f + 0.035f * pulse)
        val ringSpin = Quat4.multiply(
            Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), (time * 9f) % 360f),
            RETICLE_PITCH_UP
        )
        treeReticleRingEntity.components[TransformComponent::class.java]?.apply {
            setQuaternion(Quat(ringSpin.x, ringSpin.y, ringSpin.z, ringSpin.w))
            setScaleVector(Vector3(ringScale, ringScale, 1f))
        }
        val ringAlpha = (0.72f + 0.24f * pulse).coerceIn(0f, 1f)
        if (abs(ringAlpha - lastReticleRingAlpha) >= COLOR_EPSILON) {
            treeReticleRingMaterial?.setBaseColor(Color4(1.0f, 0.94f, 0.78f, ringAlpha))
            lastReticleRingAlpha = ringAlpha
        }

        val dotPulse = 0.5f + 0.5f * sin(time * 3.1f + 0.9f)
        val dotSize = 0.28f + 0.08f * dotPulse
        treeReticleDotEntity.components[TransformComponent::class.java]?.setScaleVector(
            Vector3(dotSize, dotSize, 1f)
        )
        val dotAlpha = (0.68f + 0.28f * dotPulse).coerceIn(0f, 1f)
        if (abs(dotAlpha - lastReticleDotAlpha) >= COLOR_EPSILON) {
            treeReticleDotMaterial?.setBaseColor(Color4(1.0f, 0.90f, 0.56f, dotAlpha))
            lastReticleDotAlpha = dotAlpha
        }

        val promptPos = Vec3(
            smoothedReticleX,
            floor.yMeters + 0.36f + sin(time * 1.9f) * 0.014f,
            smoothedReticleZ
        )
        val promptRot = computeBillboardFacingUser(promptPos, headPos, maxPitchDegrees = 24f)
        val posChanged = lastReticlePromptPos?.let { prev ->
            abs(prev.x - promptPos.x) > PANEL_POS_EPSILON ||
                abs(prev.y - promptPos.y) > PANEL_POS_EPSILON ||
                abs(prev.z - promptPos.z) > PANEL_POS_EPSILON
        } ?: true
        val rotChanged = lastReticlePromptRot?.let { prev ->
            abs(prev.x * promptRot.x + prev.y * promptRot.y + prev.z * promptRot.z + prev.w * promptRot.w) <
                PANEL_QUAT_DOT_THRESHOLD
        } ?: true
        if (posChanged || rotChanged) {
            reticlePromptPivot.components[TransformComponent::class.java]?.apply {
                if (posChanged) {
                    setPosition(Vector3(promptPos.x, promptPos.y, promptPos.z))
                    lastReticlePromptPos = promptPos
                }
                if (rotChanged) {
                    setQuaternion(Quat(promptRot.x, promptRot.y, promptRot.z, promptRot.w))
                    lastReticlePromptRot = promptRot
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
        time: Float
    ) {
        val visible = phase == RitualPhase.SANTA_HOVER_TREE_GROW ||
            phase == RitualPhase.MYSTERY_GIFT_READY ||
            phase == RitualPhase.GIFT_OPENED_PICO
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
            if (abs(alpha - lastLandingRingAlpha) >= COLOR_EPSILON || alpha <= 0.01f) {
                landingRingMaterial?.setBaseColor(treeTheme.auraColor.toColor4(alpha))
                lastLandingRingAlpha = alpha
            }
        }

        if (!visible) {
            setEnabledIfChanged(heroTreeBasePivot, false)
            setEnabledIfChanged(heroTreeFoliagePivot, false)
            setEnabledIfChanged(heroTreeDecorPivot, false)
            setEnabledIfChanged(heroTreeStarPivot, false)
            setEnabledIfChanged(crownPointLightEntity, false)
            if (lastCrownLightIntensity != 0f) {
                crownPointLight?.intensity = 0f
                lastCrownLightIntensity = 0f
            }
            return
        }

        val treeScale = computeHeroTreeScale(
            ceilingY = ceiling.heightMeters,
            floorY = floor.yMeters,
            nominalTreeHeightMeters = HERO_TREE_NOMINAL_HEIGHT_METERS
        )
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

        val starActive = growth.starScale > 0.005f
        setEnabledIfChanged(heroTreeStarPivot, starActive)
        if (starActive) {
            val s = growth.starScale.coerceAtLeast(MIN_SCALE)
            val bob = sin(time * 2.1f) * 0.008f * growth.starScale
            heroTreeStarPivot.components[TransformComponent::class.java]?.apply {
                setPosition(
                    Vector3(
                        HERO_TREE_STAR_PIVOT_X_METERS,
                        HERO_TREE_STAR_PIVOT_Y_METERS + bob,
                        HERO_TREE_STAR_PIVOT_Z_METERS
                    )
                )
                setEulerAngles(EulerAngles(0f, (time * 18f) % 360f, 0f))
                if (abs(s - lastHeroStarScale) > 0.0005f || lastHeroStarScale.isNaN()) {
                    setScaleVector(Vector3(s))
                    lastHeroStarScale = s
                }
            }
        }

        // Bring subtle ambient illumination up as soon as the base & foliage sprout so PBR needles read clearly
        val sproutLight = (growth.foliageScale * 0.28f + growth.lightsIntensity * 0.72f).coerceIn(0f, 1.15f)
        applyTreeThemeLighting(treeTheme, sproutLight)
    }

    private fun updateSantaClaus(
        anim: SantaAnimationSnapshot,
        pose: SantaHoverPose?,
        time: Float,
        allowKeyLight: Boolean
    ) {
        val activePose = if (anim.visible) pose else null
        setEnabledIfChanged(santaRoot, activePose != null)
        if (activePose == null) {
            setEnabledIfChanged(santaKeyLightEntity, false)
            if (lastSantaLightIntensity != 0f) {
                santaKeyLight?.intensity = 0f
                lastSantaLightIntensity = 0f
            }
            return
        }

        val s = activePose.scale.coerceAtLeast(MIN_SCALE)
        val posChanged = lastSantaPos?.let { prev ->
            abs(prev.x - activePose.position.x) > 0.0005f ||
                abs(prev.y - activePose.position.y) > 0.0005f ||
                abs(prev.z - activePose.position.z) > 0.0005f
        } ?: true
        val yawChanged = lastSantaYaw.isNaN() || abs(activePose.yawDegrees - lastSantaYaw) > 0.02f
        val scaleChanged = lastSantaScale.isNaN() || abs(s - lastSantaScale) > 0.0005f
        if (posChanged || yawChanged || scaleChanged) {
            santaRoot.components[TransformComponent::class.java]?.apply {
                if (posChanged) {
                    setPosition(Vector3(activePose.position.x, activePose.position.y, activePose.position.z))
                    lastSantaPos = activePose.position
                }
                if (yawChanged) {
                    setEulerAngles(EulerAngles(0f, activePose.yawDegrees, 0f))
                    lastSantaYaw = activePose.yawDegrees
                }
                if (scaleChanged) {
                    setScaleVector(Vector3(s))
                    lastSantaScale = s
                }
            }
        }
        val targetLight = if (allowKeyLight) 240f * anim.keyLightFactor.coerceIn(0f, 1f) else 0f
        setEnabledIfChanged(santaKeyLightEntity, targetLight > 1f)
        if (abs(targetLight - lastSantaLightIntensity) >= LIGHT_INTENSITY_EPSILON ||
            (targetLight == 0f && lastSantaLightIntensity != 0f)
        ) {
            santaKeyLight?.intensity = targetLight
            lastSantaLightIntensity = targetLight
        }

        val haloAlpha = (0.28f + 0.09f * sin(time * 2.2f)) * anim.haloIntensity.coerceIn(0f, 1f)
        if (abs(haloAlpha - lastSantaHaloAlpha) >= COLOR_EPSILON) {
            santaHaloMaterial?.setBaseColor(Color4(1.0f, 0.94f, 0.80f, haloAlpha))
            lastSantaHaloAlpha = haloAlpha
        }
    }

    private fun setHatInteractable(enabled: Boolean) {
        setEnabledIfChanged(santaHatInteractEntity, enabled)
        if (enabled && !hatInteractableAttached) {
            santaHatInteractEntity.components.set(InteractableComponent())
            santaHatInteractEntity.components.set(HoverEffectComponent())
            hatInteractableAttached = true
        } else if (!enabled && hatInteractableAttached) {
            santaHatInteractEntity.components.remove(HoverEffectComponent::class.java)
            santaHatInteractEntity.components.remove(InteractableComponent::class.java)
            hatInteractableAttached = false
        }
    }

    private fun updateSantaHat(
        phase: RitualPhase,
        hat: SantaHatSnapshot,
        miniSantaAnchorPos: Vec3,
        floorY: Float,
        headPos: Vec3,
        time: Float
    ) {
        val wantDocked = hat.visible && hat.state == SantaHatState.SNAPPED
        if (wantDocked != isHatModelDocked) {
            isHatModelDocked = wantDocked
            if (wantDocked) {
                runCatching { santaHatModelPivot.removeFromParent() }
                santaHatModelPivot.components[TransformComponent::class.java]?.apply {
                    setPosition(Vector3.ZERO)
                    setQuaternion(Quat.identity())
                    setScaleVector(Vector3.ONE)
                }
                setEnabledIfChanged(santaHatDockPivot, true)
                setEnabledIfChanged(santaHatModelPivot, true)
                santaHatDockPivot.addChild(santaHatModelPivot)
                lastHatDockBounceScale = -1f
                Log.i(TAG, "Santa hat docked flush onto hero_santa_hatless snap anchor")
            } else {
                runCatching { santaHatModelPivot.removeFromParent() }
                if (hat.visible) setEnabledIfChanged(santaHatFloatingRoot, true)
                setEnabledIfChanged(santaHatModelPivot, true)
                santaHatFloatingRoot.addChild(santaHatModelPivot)
            }
        }

        val showFloating = hat.visible && !wantDocked
        setEnabledIfChanged(santaHatFloatingRoot, showFloating)
        setEnabledIfChanged(santaHatDockPivot, hat.visible && wantDocked)
        val interactive = showFloating &&
            phase == RitualPhase.PUT_ON_SANTA_HAT &&
            (hat.state == SantaHatState.FLOATING_REST ||
                hat.state == SantaHatState.DRAGGING ||
                hat.state == SantaHatState.RETURNING)
        setHatInteractable(interactive)

        if (wantDocked) {
            val bs = hat.dockBounceScale.coerceAtLeast(MIN_SCALE)
            if (abs(bs - lastHatDockBounceScale) > 0.001f || lastHatDockBounceScale < 0f) {
                santaHatDockPivot.components[TransformComponent::class.java]?.setScaleVector(Vector3(bs))
                lastHatDockBounceScale = bs
            }
        } else if (showFloating) {
            val wp = hat.worldPosition
            santaHatFloatingRoot.components[TransformComponent::class.java]?.setPosition(
                Vector3(wp.x, wp.y, wp.z)
            )
            val rot = Quat4.multiply(
                Quat4.fromAxisAngleDegrees(Vec3(0f, 1f, 0f), hat.yawDegrees),
                Quat4.fromAxisAngleDegrees(Vec3(0f, 0f, 1f), hat.tiltZDegrees)
            )
            val hs = hat.scale.coerceAtLeast(MIN_SCALE)
            santaHatModelPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3.ZERO)
                setQuaternion(Quat(rot.x, rot.y, rot.z, rot.w))
                setScaleVector(Vector3(hs))
            }

            setEnabledIfChanged(santaHatHaloEntity, hat.showHatHalo)
            if (hat.showHatHalo) {
                val haloRot = computeBillboardFacingUser(wp, headPos, maxPitchDegrees = 28f)
                val pulse = 0.5f + 0.5f * sin(time * 3.0f)
                val haloSize = if (hat.state == SantaHatState.DRAGGING) 0.32f else 0.25f + 0.04f * pulse
                santaHatHaloEntity.components[TransformComponent::class.java]?.apply {
                    setQuaternion(Quat(haloRot.x, haloRot.y, haloRot.z, haloRot.w))
                    setScaleVector(Vector3(haloSize, haloSize, 1f))
                }
                val haloAlpha = if (hat.state == SantaHatState.DRAGGING) {
                    0.66f
                } else {
                    0.38f + 0.16f * pulse
                }
                if (abs(haloAlpha - lastHatHaloAlpha) >= COLOR_EPSILON) {
                    santaHatHaloMaterial?.setBaseColor(Color4(1.0f, 0.86f, 0.44f, haloAlpha))
                    lastHatHaloAlpha = haloAlpha
                }
            }
        }

        // Pulsing golden target halo hovering directly at mini Santa's bare head top
        setEnabledIfChanged(santaHeadTargetHaloEntity, hat.showTargetHalo)
        setEnabledIfChanged(santaHeadTargetOrbEntity, hat.showTargetHalo)
        if (hat.showTargetHalo) {
            val tp = hat.targetHeadWorldPos
            val prox = hat.proximityToHead.coerceIn(0f, 1f)
            val pulse = 0.5f + 0.5f * sin(time * (3.2f + prox * 2.4f))
            val ringDiam = (0.18f + 0.03f * pulse) * (1f + 0.18f * prox)
            // Bare white hair-crown apex sits at local y = 1.6575 m (0.0915 m above snapY = 1.566 m,
            // i.e. ~0.033 m at 0.36x scale), so lift the pulsing halo ring ~0.042 m above tp.y.
            val haloY = tp.y + 0.042f
            santaHeadTargetHaloEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(tp.x, haloY, tp.z))
                setScaleVector(Vector3(ringDiam, ringDiam, 1f))
            }
            val orbRot = computeBillboardFacingUser(tp, headPos, maxPitchDegrees = 30f)
            val orbDiam = (0.09f + 0.02f * pulse) * (1f + 0.28f * prox)
            santaHeadTargetOrbEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(tp.x, haloY, tp.z))
                setQuaternion(Quat(orbRot.x, orbRot.y, orbRot.z, orbRot.w))
                setScaleVector(Vector3(orbDiam, orbDiam, 1f))
            }
            val ringAlpha = (0.48f + 0.18f * pulse + 0.34f * prox).coerceIn(0f, 1f)
            if (abs(ringAlpha - lastHeadTargetAlpha) >= COLOR_EPSILON ||
                abs(prox - lastHeadTargetProximity) >= 0.12f
            ) {
                val g = 0.86f + 0.10f * prox
                val b = 0.38f + 0.32f * prox
                santaHeadTargetHaloMaterial?.setBaseColor(Color4(1.0f, g, b, ringAlpha))
                santaHeadTargetOrbMaterial?.setBaseColor(Color4(1.0f, g, b, (ringAlpha * 0.62f).coerceIn(0f, 0.9f)))
                lastHeadTargetAlpha = ringAlpha
                lastHeadTargetProximity = prox
            }
        }

        // Golden sparkle burst around mini Santa's head right when the hat snaps on
        val spT = hat.snapSparkleProgress
        val showHatSparkles = spT in 0.001f..0.999f
        setEnabledIfChanged(hatSparkleBurstRoot, showHatSparkles)
        if (showHatSparkles) {
            val origin = hat.snapSparkleOrigin
            hatSparkleBurstRoot.components[TransformComponent::class.java]?.setPosition(
                Vector3(origin.x, origin.y, origin.z)
            )
            val elapsed = spT * RitualEngine.HAT_SNAP_SPARKLE_DURATION_SECONDS
            val fade = ((1f - spT) * (1f - spT)).coerceIn(0f, 1f)
            if (abs(fade - lastHatSparkleAlpha) >= COLOR_EPSILON) {
                sparkleGoldMaterial?.setBaseColor(Color4(1.0f, 0.86f, 0.40f, fade))
                sparkleWhiteMaterial?.setBaseColor(Color4(1.0f, 0.97f, 0.88f, fade))
                lastHatSparkleAlpha = fade
                lastSparkleAlpha = fade
            }
            for (slot in hatSparkleSlots) {
                val drag = 1f - 0.32f * spT
                val sx = slot.vx * elapsed * drag
                val sy = slot.vy * elapsed - 0.36f * elapsed * elapsed
                val sz = slot.vz * elapsed * drag
                val twinkle = 0.65f + 0.35f * sin(time * 10.5f + slot.phase)
                val sc = (slot.baseScale * (1f - 0.68f * spT) * twinkle).coerceAtLeast(MIN_SCALE)
                slot.entity.components[TransformComponent::class.java]?.apply {
                    setPosition(Vector3(sx, sy, sz))
                    setScaleVector(Vector3(sc))
                }
            }
        }

        // Compact diegetic Cloud Crystal pill neatly below mini Santa (hides the instant hat snaps)
        val showPrompt = hat.visible && phase == RitualPhase.PUT_ON_SANTA_HAT && !wantDocked
        setEnabledIfChanged(hatPromptPivot, showPrompt)
        attachedHatPromptEntity?.let { setEnabledIfChanged(it, showPrompt) }
        if (showPrompt) {
            val dx = headPos.x - miniSantaAnchorPos.x
            val dz = headPos.z - miniSantaAnchorPos.z
            val len = hypot(dx, dz).coerceAtLeast(1e-4f)
            val promptPos = Vec3(
                x = miniSantaAnchorPos.x + (dx / len) * 0.08f,
                y = maxOf(floorY + 0.16f, miniSantaAnchorPos.y - 0.10f),
                z = miniSantaAnchorPos.z + (dz / len) * 0.08f
            )
            val promptRot = computeBillboardFacingUser(promptPos, headPos, maxPitchDegrees = 20f)
            val pChanged = lastHatPromptPos?.let { prev ->
                abs(prev.x - promptPos.x) > PANEL_POS_EPSILON ||
                    abs(prev.y - promptPos.y) > PANEL_POS_EPSILON ||
                    abs(prev.z - promptPos.z) > PANEL_POS_EPSILON
            } ?: true
            val rChanged = lastHatPromptRot?.let { prev ->
                abs(prev.x * promptRot.x + prev.y * promptRot.y + prev.z * promptRot.z + prev.w * promptRot.w) <
                    PANEL_QUAT_DOT_THRESHOLD
            } ?: true
            if (pChanged || rChanged) {
                hatPromptPivot.components[TransformComponent::class.java]?.apply {
                    if (pChanged) {
                        setPosition(Vector3(promptPos.x, promptPos.y, promptPos.z))
                        lastHatPromptPos = promptPos
                    }
                    if (rChanged) {
                        setQuaternion(Quat(promptRot.x, promptRot.y, promptRot.z, promptRot.w))
                        lastHatPromptRot = promptRot
                    }
                }
            }
        }
    }

    private fun updateMysteryGiftAndHeadset(
        phase: RitualPhase,
        reveal: GiftRevealSnapshot,
        pose: GiftHoverPose?,
        headsetBaseYawDegrees: Float,
        headPos: Vec3,
        time: Float,
        allowShowcaseLight: Boolean
    ) {
        val activePose = if (reveal.giftVisible) pose else null
        val visible = activePose != null
        setEnabledIfChanged(giftRoot, visible)
        setEnabledIfChanged(giftInteractEntity, visible && phase == RitualPhase.MYSTERY_GIFT_READY)
        if (activePose == null) {
            setEnabledIfChanged(headsetRevealPivot, false)
            setEnabledIfChanged(headsetInteractEntity, false)
            setEnabledIfChanged(sparkleBurstRoot, false)
            setEnabledIfChanged(headsetShowcaseLightEntity, false)
            if (lastHeadsetLightIntensity != 0f) {
                lastHeadsetLightIntensity = 0f
                headsetShowcaseLight?.intensity = 0f
            }
            return
        }

        giftRoot.components[TransformComponent::class.java]?.setPosition(
            Vector3(activePose.position.x, activePose.position.y, activePose.position.z)
        )
        val boxYaw = if (phase == RitualPhase.MYSTERY_GIFT_READY) {
            lastSealedGiftBoxYaw = activePose.yawDegrees
            activePose.yawDegrees
        } else {
            lastSealedGiftBoxYaw
        }
        if (abs(boxYaw - lastAppliedGiftBoxYaw) > 0.05f || lastAppliedGiftBoxYaw.isNaN()) {
            giftBoxSpinPivot.components[TransformComponent::class.java]?.setEulerAngles(
                EulerAngles(0f, boxYaw, 0f)
            )
            lastAppliedGiftBoxYaw = boxYaw
        }

        // Subtle warm golden halo gently facing the user behind the hovering box
        val haloRot = computeBillboardFacingUser(activePose.position, headPos, maxPitchDegrees = 25f)
        giftHaloEntity.components[TransformComponent::class.java]?.setQuaternion(
            Quat(haloRot.x, haloRot.y, haloRot.z, haloRot.w)
        )
        val haloPulse = if (phase == RitualPhase.MYSTERY_GIFT_READY) {
            0.34f + 0.14f * sin(time * 2.6f)
        } else {
            0.22f + 0.08f * sin(time * 1.8f)
        }
        if (abs(haloPulse - lastGiftHaloAlpha) >= COLOR_EPSILON) {
            giftHaloMaterial?.setBaseColor(Color4(1.0f, 0.86f, 0.48f, haloPulse))
            lastGiftHaloAlpha = haloPulse
        }

        // Lift, tilt sideways, and fade out mystery_gift_lid.glb over ~1.4 s
        giftLidPivot.enabled = reveal.lidVisible
        if (reveal.lidVisible) {
            val fadeScale = if (reveal.lidOpacity < 0.35f) {
                0.72f + 0.28f * (reveal.lidOpacity / 0.35f)
            } else {
                1f
            }
            giftLidPivot.components[TransformComponent::class.java]?.apply {
                setPosition(
                    Vector3(
                        reveal.lidSideOffsetMeters,
                        GIFT_LID_PIVOT_Y_METERS + reveal.lidLiftMeters,
                        0f
                    )
                )
                setEulerAngles(EulerAngles(0f, 0f, -reveal.lidTiltDegrees))
                setScaleVector(Vector3(fadeScale))
            }
            if (abs(reveal.lidOpacity - lastAppliedLidOpacity) > 0.005f) {
                lastAppliedLidOpacity = reveal.lidOpacity
                giftLidOpacity.opacity = reveal.lidOpacity
            }
        }

        // Rising PICO Space Pro headset showcase (visor faces user on reveal, then rotates ~22 deg/s)
        headsetRevealPivot.enabled = reveal.headsetVisible
        headsetInteractEntity.enabled = reveal.headsetVisible && reveal.openProgress >= 0.30f
        if (reveal.headsetVisible) {
            val bob = if (reveal.openProgress >= 0.99f) sin(time * 1.9f) * 0.014f else 0f
            val finalYaw = headsetBaseYawDegrees + reveal.headsetSpinAngleDegrees
            val finalScale = (reveal.headsetScale * PICO_HEADSET_BASE_SCALE_MULTIPLIER)
                .coerceAtLeast(MIN_SCALE)
            headsetRevealPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(0f, reveal.headsetRiseMeters + bob, 0f))
                setEulerAngles(EulerAngles(0f, finalYaw, 0f))
                setScaleVector(Vector3(finalScale))
            }
        }

        // Soft warm showcase light positioned gently on the user-facing side of the rising headset
        val targetLight = if (allowShowcaseLight) 380f * reveal.showcaseLightIntensity else 0f
        setEnabledIfChanged(headsetShowcaseLightEntity, targetLight > 1f)
        if (abs(targetLight - lastHeadsetLightIntensity) >= LIGHT_INTENSITY_EPSILON ||
            (targetLight == 0f && lastHeadsetLightIntensity != 0f)
        ) {
            lastHeadsetLightIntensity = targetLight
            headsetShowcaseLight?.intensity = targetLight
        }
        if (targetLight > 1f) {
            val yawToUserRad = Math.toRadians(
                computeYawFacingUserDegrees(activePose.position, headPos, 0f).toDouble()
            ).toFloat()
            val toUserX = sin(yawToUserRad)
            val toUserZ = cos(yawToUserRad)
            val rightX = cos(yawToUserRad)
            val rightZ = -sin(yawToUserRad)
            val lx = toUserX * 0.48f + rightX * 0.22f
            val lz = toUserZ * 0.48f + rightZ * 0.22f
            if (abs(lx - lastHeadsetLightX) > 0.02f || abs(lz - lastHeadsetLightZ) > 0.02f || lastHeadsetLightX.isNaN()) {
                headsetShowcaseLightEntity.components[TransformComponent::class.java]?.setPosition(
                    Vector3(lx, GIFT_BASE_RIM_Y_METERS + 0.56f, lz)
                )
                lastHeadsetLightX = lx
                lastHeadsetLightZ = lz
            }
        }

        // Celebratory sparkle burst fountain
        val sparkleT = reveal.sparkleBurstProgress
        val showSparkles = phase == RitualPhase.GIFT_OPENED_PICO && sparkleT in 0.001f..0.999f
        sparkleBurstRoot.enabled = showSparkles
        if (showSparkles) {
            val elapsed = sparkleT * RitualEngine.SPARKLE_BURST_DURATION_SECONDS
            val fade = ((1f - sparkleT) * (1f - sparkleT)).coerceIn(0f, 1f)
            if (abs(fade - lastSparkleAlpha) >= COLOR_EPSILON) {
                sparkleGoldMaterial?.setBaseColor(Color4(1.0f, 0.86f, 0.40f, fade))
                sparkleWhiteMaterial?.setBaseColor(Color4(1.0f, 0.97f, 0.88f, fade))
                lastSparkleAlpha = fade
            }
            for (slot in sparkleSlots) {
                val drag = 1f - 0.35f * sparkleT
                val sx = slot.vx * elapsed * drag
                val sy = (slot.vy * elapsed - 0.42f * elapsed * elapsed).coerceAtLeast(0f)
                val sz = slot.vz * elapsed * drag
                val twinkle = 0.65f + 0.35f * sin(time * 9.5f + slot.phase)
                val sc = (slot.baseScale * (1f - 0.65f * sparkleT) * twinkle).coerceAtLeast(MIN_SCALE)
                slot.entity.components[TransformComponent::class.java]?.apply {
                    setPosition(Vector3(sx, sy, sz))
                    setScaleVector(Vector3(sc))
                }
            }
        }
    }

    private fun updateBlessingAndGiftCard(
        phase: RitualPhase,
        santaAnim: SantaAnimationSnapshot,
        santaPose: SantaHoverPose?,
        giftPose: GiftHoverPose?,
        floorY: Float,
        headPos: Vec3,
        dt: Float
    ) {
        val targetOpacity = when (phase) {
            RitualPhase.SANTA_HOVER_TREE_GROW -> santaAnim.blessingOpacity
            RitualPhase.MYSTERY_GIFT_READY,
            RitualPhase.GIFT_OPENED_PICO -> 1f
            else -> 0f
        }
        val visible = targetOpacity > 0.01f
        setEnabledIfChanged(blessingCardPivot, visible)
        attachedBlessingCardEntity?.let { setEnabledIfChanged(it, visible) }
        if (!visible) {
            hasSmoothedBlessingCardPos = false
            return
        }

        val targetPos = when (phase) {
            RitualPhase.MYSTERY_GIFT_READY,
            RitualPhase.GIFT_OPENED_PICO -> {
                val gp = giftPose?.position ?: Vec3(headPos.x, headPos.y - 0.16f, headPos.z - 1.05f)
                Vec3(gp.x, maxOf(floorY + 0.32f, gp.y - 0.19f), gp.z)
            }

            else -> {
                val sp = santaPose?.position ?: Vec3(0.95f, floorY + 0.78f, -1.85f)
                val dx = headPos.x - sp.x
                val dz = headPos.z - sp.z
                val len = hypot(dx, dz).coerceAtLeast(1e-4f)
                Vec3(
                    x = sp.x + (dx / len) * 0.42f,
                    y = maxOf(floorY + 0.45f, sp.y + 0.12f),
                    z = sp.z + (dz / len) * 0.42f
                )
            }
        }

        if (!hasSmoothedBlessingCardPos) {
            hasSmoothedBlessingCardPos = true
            smoothedBlessingCardPos = targetPos
        } else {
            val alpha = (1f - exp(-dt * CARD_SMOOTH_RATE)).coerceIn(0f, 1f)
            smoothedBlessingCardPos = Vec3(
                x = smoothedBlessingCardPos.x + (targetPos.x - smoothedBlessingCardPos.x) * alpha,
                y = smoothedBlessingCardPos.y + (targetPos.y - smoothedBlessingCardPos.y) * alpha,
                z = smoothedBlessingCardPos.z + (targetPos.z - smoothedBlessingCardPos.z) * alpha
            )
        }

        val rot = computeBillboardFacingUser(smoothedBlessingCardPos, headPos, maxPitchDegrees = 22f)
        val pivotScale = 0.88f + 0.12f * targetOpacity.coerceIn(0f, 1f)
        val pChanged = lastBlessingCardPos?.let { prev ->
            abs(prev.x - smoothedBlessingCardPos.x) > PANEL_POS_EPSILON ||
                abs(prev.y - smoothedBlessingCardPos.y) > PANEL_POS_EPSILON ||
                abs(prev.z - smoothedBlessingCardPos.z) > PANEL_POS_EPSILON
        } ?: true
        val rChanged = lastBlessingCardRot?.let { prev ->
            abs(prev.x * rot.x + prev.y * rot.y + prev.z * rot.z + prev.w * rot.w) <
                PANEL_QUAT_DOT_THRESHOLD
        } ?: true
        val sChanged = abs(pivotScale - lastBlessingCardPivotScale) > 0.002f
        if (pChanged || rChanged || sChanged) {
            blessingCardPivot.components[TransformComponent::class.java]?.apply {
                if (pChanged) {
                    setPosition(Vector3(smoothedBlessingCardPos.x, smoothedBlessingCardPos.y, smoothedBlessingCardPos.z))
                    lastBlessingCardPos = smoothedBlessingCardPos
                }
                if (rChanged) {
                    setQuaternion(Quat(rot.x, rot.y, rot.z, rot.w))
                    lastBlessingCardRot = rot
                }
                if (sChanged) {
                    setScaleVector(Vector3(pivotScale, pivotScale, pivotScale))
                    lastBlessingCardPivotScale = pivotScale
                }
            }
        }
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

    private data class SnowflakeSlot(
        val entity: Entity,
        val normU: Float,
        val normW: Float,
        var yNormalized: Float,
        val fallSpeed: Float,
        val swayAmp: Float,
        val swayFreq: Float,
        val spinSpeed: Float,
        val scale: Float,
        val phase: Float
    )

    private data class SparkleBurstSlot(
        val entity: Entity,
        val vx: Float,
        val vy: Float,
        val vz: Float,
        val baseScale: Float,
        val phase: Float
    )

    companion object {
        private const val TAG = "ChristmasSceneCtrl"
        const val ENTITY_SANTA_HAT_INTERACT = "santa_hat_interact_hitbox"
        const val ENTITY_CEILING_INTERACT = "ceiling_interact_hitbox"
        const val ENTITY_RETICLE_INTERACT = "tree_reticle_interact_hitbox"
        const val ENTITY_TREE_INTERACT = "tree_interact_hitbox"
        const val ENTITY_GIFT_INTERACT = "mystery_gift_interact_hitbox"
        const val ENTITY_HEADSET_INTERACT = "pico_headset_interact_hitbox"

        // Hero finale GLB calibration constants (aligned with Phase 2 exporter reports)
        const val HERO_TREE_NOMINAL_HEIGHT_METERS = 2.148f
        const val HERO_TREE_STAR_PIVOT_X_METERS = -0.0051f
        const val HERO_TREE_STAR_PIVOT_Y_METERS = 2.020f
        const val HERO_TREE_STAR_PIVOT_Z_METERS = 0.0062f
        const val HERO_SANTA_NOMINAL_HEIGHT_METERS = 1.750f
        const val HERO_SANTA_FORWARD_YAW_OFFSET_DEG = 0f
        const val HERO_SANTA_HAT_SNAP_X_METERS = SANTA_HAT_SNAP_X_METERS
        const val HERO_SANTA_HAT_SNAP_Y_METERS = SANTA_HAT_SNAP_Y_METERS
        const val HERO_SANTA_HAT_SNAP_Z_METERS = SANTA_HAT_SNAP_Z_METERS
        const val SANTA_HAT_COLLIDER_RADIUS_METERS = 0.24f
        const val PICO_HEADSET_FORWARD_YAW_OFFSET_DEG = 0f
        const val PICO_HEADSET_BASE_SCALE_MULTIPLIER = 1.0f
        const val GIFT_BASE_RIM_Y_METERS = 0.1905f
        const val GIFT_LID_PIVOT_Y_METERS = 0.195f
        const val GIFT_LID_REST_Y_OFFSET_METERS = 0.0f

        const val RETICLE_RADIUS_METERS = 0.85f
        private const val RETICLE_FLOOR_OFFSET_METERS = 0.008f
        private const val RETICLE_SMOOTH_RATE = 10f
        private const val CARD_SMOOTH_RATE = 8f
        private const val FINALE_PRELOAD_OPEN_THRESHOLD = 0.15f
        private const val CEILING_INTERACT_MIN_OPEN = 0.15f
        private const val SPARKLE_BURST_COUNT = 24
        private const val HAT_SPARKLE_BURST_COUNT = 16

        private const val MIN_SCALE = 0.0005f
        private const val COLOR_EPSILON = 0.06f
        private const val LIGHT_INTENSITY_EPSILON = 6f
        private const val CONSTELLATION_TWINKLE_INTERVAL_SECONDS = 0.125f
        private const val PANEL_POS_EPSILON = 0.0005f
        private const val PANEL_QUAT_DOT_THRESHOLD = 0.99998f
        private const val SNOWFLAKE_POOL_SIZE = 36
        // Dreamy, peaceful winter snowfall kinematics (peak lateral drift = swayAmp * swayFreq ≈ 0.04..0.09 m/s)
        internal const val SNOW_FALL_SPEED_MIN_MPS = 0.11f
        internal const val SNOW_FALL_SPEED_MAX_MPS = 0.22f
        internal const val SNOW_SWAY_AMP_MIN_METERS = 0.11f
        internal const val SNOW_SWAY_AMP_MAX_METERS = 0.17f
        internal const val SNOW_SWAY_FREQ_MIN_RAD_S = 0.37f
        internal const val SNOW_SWAY_FREQ_MAX_RAD_S = 0.52f
        internal const val SNOW_SPIN_SPEED_MIN_DEG_S = 12f
        internal const val SNOW_SPIN_SPEED_MAX_DEG_S = 32f
        internal const val SNOW_FLURRY_SPEED_BOOST_FACTOR = 0.25f
        internal const val SNOW_FLURRY_SCALE_BOOST_FACTOR = 0.16f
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
