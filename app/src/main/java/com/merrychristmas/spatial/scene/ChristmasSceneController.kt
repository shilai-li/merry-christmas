package com.merrychristmas.spatial.scene

import android.util.Log
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.RgbColor
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualEngine
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.StarDescentPose
import com.merrychristmas.spatial.model.TreeGrowthSnapshot
import com.merrychristmas.spatial.model.TreeTheme
import com.merrychristmas.spatial.spatial.computeCeilingPortalLayout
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
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.PortalMaterial
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

/**
 * Owns the pre-allocated PICO Spatial ECS scene graph for the 3-Act Mixed Reality Christmas ritual:
 *
 * - **Act 1:** Full-ceiling `PortalComponent` + `PortalWorldComponent` revealing a panoramic winter
 *   night sky dome, flowing additive aurora curtains, and crescent moon while closed ceiling areas
 *   remain 100% real VST passthrough, framed by sliding `ceiling_trim_panel.glb` accents and a
 *   diegetic golden center seam guide.
 * - **Act 2:** Crossed volumetric additive starlight shafts spilling down into the room, a
 *   36-crystal pre-allocated `snowflake_crystal.glb` snowfall pool, and a glowing descending
 *   `star_topper.glb` star-seed with an expanding floor/table landing ripple.
 * - **Act 3:** Modular Blender Christmas tree (`tree_trunk.glb`, `tree_tier_1..4.glb`,
 *   `tree_ornaments.glb`, `star_topper.glb`) unfolding in spring-eased beats with dynamic themed
 *   lighting and twinkling fairy-light aura orbs.
 */
class ChristmasSceneController(
    private val assetRenderer: SpatialAssetRenderer
) {
    val sceneRoot: Entity = Entity().apply { setName("merry_christmas_root") }
    val ceilingInteractEntity: Entity = Entity().apply { setName(ENTITY_CEILING_INTERACT) }
    val treeInteractEntity: Entity = Entity().apply { setName(ENTITY_TREE_INTERACT) }

    // Bridges SpatialView local origin -> exact Stage world coordinate space (meters, Y-up, ground=0)
    // via sceneRoot.convertPositionFrom/convertRotationFrom/convertScaleFrom(..., null).
    private val stageSpaceRoot = Entity().apply { setName("stage_space_root") }

    // Oriented room-ceiling frame positioned at (centerX, heightY, centerZ) with room yawDegrees
    private val portalRoot = Entity().apply { setName("ceiling_portal_root") }

    private val textureGen = SkyTextureGenerator()
    private val disposableMeshes = mutableListOf<MeshResource>()
    private val disposableMaterials = mutableListOf<com.pico.spatial.core.ecs.resource.Material>()

    // Act 1: Portal World & Ceiling Opening
    private val skyWorldEntity = Entity().apply { setName("sky_portal_world") }
    private val skyDomeEntity = Entity().apply { setName("winter_sky_dome") }
    private val auroraEntities = Array(3) { idx -> Entity().apply { setName("aurora_curtain_$idx") } }
    private val ceilingPortalEntity = Entity().apply { setName("ceiling_sky_portal") }
    private val leftTrimPivot = Entity().apply { setName("ceiling_trim_left") }
    private val rightTrimPivot = Entity().apply { setName("ceiling_trim_right") }
    private val seamGlowEntity = Entity().apply { setName("ceiling_seam_glow") }

    private var skyDomeMaterial: UnlitMaterial? = null
    private val auroraMaterials = mutableListOf<UnlitMaterial>()
    private var seamGlowMaterial: UnlitMaterial? = null
    private var portalComponent: PortalComponent? = null

    // Act 2: Starlight Shafts, Snowfall Pool & Descending Star-Seed
    private val starlightRoot = Entity().apply { setName("starlight_shafts_root") }
    private val starlightPlanes = Array(4) { idx -> Entity().apply { setName("starlight_shaft_$idx") } }
    private val starlightMaterials = mutableListOf<UnlitMaterial>()

    private val snowfallRoot = Entity().apply { setName("snowfall_pool_root") }
    private val snowflakes = mutableListOf<SnowflakeSlot>()

    private val starSeedRoot = Entity().apply { setName("descending_star_seed") }
    private val starSeedHaloEntity = Entity().apply { setName("star_seed_halo") }
    private var starSeedLight: PointLightComponent? = null
    private var starSeedHaloMaterial: UnlitMaterial? = null

    private val landingRingEntity = Entity().apply { setName("star_landing_ripple") }
    private var landingRingMaterial: UnlitMaterial? = null

    // Act 3: Modular Growing Christmas Tree & Themed Fairy Lights
    private val treeRoot = Entity().apply { setName("christmas_tree_root") }
    private val trunkPivot = Entity().apply { setName("tree_trunk_pivot") }
    private val tierPivots = Array(4) { idx -> Entity().apply { setName("tree_tier_${idx + 1}_pivot") } }
    private val ornamentsPivot = Entity().apply { setName("tree_ornaments_pivot") }
    private val topperPivot = Entity().apply { setName("tree_topper_pivot") }
    private val topperHaloEntity = Entity().apply { setName("tree_topper_halo") }
    private var topperHaloMaterial: UnlitMaterial? = null

    private val fairyOrbNodes = mutableListOf<FairyOrbSlot>()
    private var crownPointLight: PointLightComponent? = null
    private var midPointLight: PointLightComponent? = null
    private var warmBaseLight: PointLightComponent? = null
    private var skyDirectionalLight: DirectionalLightComponent? = null

    private var appliedSkyTheme: SkyTheme? = null
    private var appliedTreeTheme: TreeTheme? = null
    private val lastAuroraAlpha = FloatArray(3) { -1f }
    private var lastSeamAlpha: Float = -1f
    private val lastShaftColor = Array(4) { FloatArray(4) { -1f } }
    private var lastTopperHaloAlpha: Float = -1f
    private var lastTopperHaloTheme: TreeTheme? = null
    private val lastFairyAlpha = FloatArray(FAIRY_ORB_COUNT) { -1f }
    private var lastFairyTheme: TreeTheme? = null
    private var lastStageOriginLogged: Vector3? = null
    private var lastLoggedCeiling: CeilingPlacement? = null
    private var lastCeilingColliderWidth: Float = -1f
    private var lastCeilingColliderDepth: Float = -1f
    private var built: Boolean = false
    private var released: Boolean = false

    /**
     * Synchronously creates the lightweight procedural structural hierarchy (portal, sky dome,
     * aurora curtains, starlight shafts, lights, interaction hitboxes) so the Stage renders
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
        setupStarlightShafts()
        setupStarSeedAndRipple()
        setupTreeHierarchy()

        // Portal & its sibling PortalWorld live under portalRoot so they align flush with the
        // captured room ceiling's exact 3D center, yaw, and wall-to-wall dimensions.
        portalRoot.addChild(skyWorldEntity)
        portalRoot.addChild(ceilingPortalEntity)
        portalRoot.addChild(leftTrimPivot)
        portalRoot.addChild(rightTrimPivot)
        portalRoot.addChild(seamGlowEntity)
        portalRoot.addChild(ceilingInteractEntity)

        stageSpaceRoot.addChild(portalRoot)
        stageSpaceRoot.addChild(starlightRoot)
        stageSpaceRoot.addChild(snowfallRoot)
        stageSpaceRoot.addChild(starSeedRoot)
        stageSpaceRoot.addChild(landingRingEntity)
        stageSpaceRoot.addChild(treeRoot)
        sceneRoot.addChild(stageSpaceRoot)

        applySkyThemeMaterials(SkyTheme.NORDIC_EMERALD_AURORA)
        applyTreeThemeLighting(TreeTheme.WARM_CLASSIC_GOLD, 0f, 0f)
    }

    /**
     * Asynchronously loads all 9 authored `.glb` assets from `app/src/main/assets/models/`
     * via [SpatialAssetRenderer] (with graceful procedural fallback if any file is absent) and
     * mounts them into the pre-allocated scene pivots.
     */
    suspend fun loadAuthoredAssetsAsync() {
        if (released) return

        // Ceiling edge trims (left & right sliding halves)
        val leftTrimModel = assetRenderer.loadOrCreateFallback(SpatialAssetId.CEILING_TRIM_PANEL)
        val rightTrimModel = leftTrimModel.clone()
            ?: assetRenderer.loadOrCreateFallback(SpatialAssetId.CEILING_TRIM_PANEL)
        if (!released) {
            leftTrimPivot.addChild(leftTrimModel)
            rightTrimPivot.addChild(rightTrimModel)
        }

        // Descending star-seed & topper star
        val topperStarModel = assetRenderer.loadOrCreateFallback(SpatialAssetId.STAR_TOPPER)
        val seedStarModel = topperStarModel.clone()
            ?: assetRenderer.loadOrCreateFallback(SpatialAssetId.STAR_TOPPER)
        if (!released) {
            topperPivot.addChild(topperStarModel)
            starSeedRoot.addChild(seedStarModel)
        }

        // Modular Christmas tree parts (exact metric assembly heights from Blender export)
        val trunkModel = assetRenderer.loadOrCreateFallback(SpatialAssetId.TREE_TRUNK)
        val tierModels = SpatialAssetCatalog.treeFoliageTiers.map { id ->
            assetRenderer.loadOrCreateFallback(id)
        }
        val ornamentsModel = assetRenderer.loadOrCreateFallback(SpatialAssetId.TREE_ORNAMENTS)

        if (!released) {
            trunkPivot.addChild(trunkModel)
            tierModels.forEachIndexed { idx, model ->
                tierPivots[idx].addChild(model)
            }
            ornamentsPivot.addChild(ornamentsModel)
        }

        // Pre-allocated 36-entity 3D snowflake pool cloned from one loaded template
        val snowflakeTemplate = assetRenderer.loadOrCreateFallback(SpatialAssetId.SNOWFLAKE_CRYSTAL)
        if (!released) {
            populateSnowflakePool(snowflakeTemplate)
        }
    }

    /**
     * Synchronizes every ECS entity transform, portal opening width, aurora drift, snowfall
     * crystal kinematics, star-seed descent, and staged Christmas tree growth for the current frame.
     */
    fun syncFrame(engine: RitualEngine, dt: Float) {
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

        // 2. Act 1 — Full-Ceiling Wall-to-Wall Portal & Sliding Trim Halves
        updateCeilingPortal(ceiling, open, time, engine.seamGuideVisible, engine.skyTheme)

        // 3. Act 2 — Volumetric Starlight Shafts & Snowfall Pool
        updateStarlightShafts(
            ceiling = ceiling,
            floor = floor,
            open = open,
            enabled = engine.starlightShaftsEnabled,
            skyTheme = engine.skyTheme,
            time = time
        )
        updateSnowfallPool(
            ceiling = ceiling,
            floor = floor,
            open = open,
            snowEnabled = engine.snowEnabled,
            flurryIntensity = engine.snowFlurryIntensity,
            dt = dt,
            time = time
        )

        // 4. Act 2 — Descending Star-Seed
        val starPose = engine.evaluateStarDescentPose()
        updateStarSeed(starPose)

        // 5. Act 3 — Staged Spring-Eased Christmas Tree Growth & Dynamic Lights
        val growth = engine.evaluateTreeGrowth()
        updateChristmasTree(
            act = engine.act,
            floor = floor,
            growth = growth,
            treeTheme = engine.treeTheme,
            time = time
        )
    }

    fun release() {
        if (released) return
        released = true
        snowflakes.clear()
        fairyOrbNodes.clear()
        auroraMaterials.clear()
        starlightMaterials.clear()
        runCatching { sceneRoot.destroy(true) }
        disposableMeshes.forEach { mesh -> runCatching { mesh.close() } }
        disposableMeshes.clear()
        disposableMaterials.forEach { mat -> runCatching { mat.close() } }
        disposableMaterials.clear()
        textureGen.closeAll()
    }

    private fun syncStageCoordinateFrame() {
        runCatching {
            val origin = sceneRoot.convertPositionFrom(Vector3.ZERO, null)
            val rotation = sceneRoot.convertRotationFrom(Quat.identity(), null)
            val scale = sceneRoot.convertScaleFrom(Vector3.ONE, null)
            if (origin.x.isFinite() && origin.y.isFinite() && origin.z.isFinite() && rotation.isFinite()) {
                stageSpaceRoot.components[TransformComponent::class.java]?.apply {
                    setPosition(origin)
                    setQuaternion(rotation)
                    if (scale.x.isFinite() && scale.y.isFinite() && scale.z.isFinite() &&
                        scale.x > 0.01f && scale.y > 0.01f && scale.z > 0.01f
                    ) {
                        setScaleVector(scale)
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
                color = Color4(0.82f, 0.92f, 1.0f, 1f),
                intensity = 900f,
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

        // Inverted sky dome sphere inside the portal world
        val domeMesh = trackMesh(MeshResource.createSphere(radius = 12f))
        val domeMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                setCullingMode(MaterialCullingMode.FRONT)
                setApplyToneMapping(false)
                setBaseColor(Color4.WHITE)
            }
        )
        skyDomeMaterial = domeMat
        skyDomeEntity.components.set(ModelComponent(domeMesh, domeMat))
        skyDomeEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.4f, 0f))
        })
        skyWorldEntity.addChild(skyDomeEntity)

        // 3 layered additive aurora curtains floating high above the ceiling inside the portal world
        val auroraMesh = trackMesh(MeshResource.createPlane(width = 11.5f, height = 3.2f))
        val auroraOffsets = arrayOf(
            Triple(Vector3(0f, 4.2f, -3.4f), EulerAngles(-24f, 0f, 0f), 1.0f),
            Triple(Vector3(-1.4f, 5.1f, -2.0f), EulerAngles(-34f, 22f, 0f), 0.85f),
            Triple(Vector3(1.6f, 5.8f, -4.4f), EulerAngles(-18f, -24f, 0f), 0.78f)
        )
        auroraEntities.forEachIndexed { idx, entity ->
            val mat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4.WHITE)
                }
            )
            auroraMaterials.add(mat)
            entity.components.set(ModelComponent(auroraMesh, mat))
            val (pos, euler, scale) = auroraOffsets[idx]
            entity.components.set(TransformComponent().apply {
                setPosition(pos)
                setEulerAngles(euler)
                setScaleVector(Vector3(scale))
            })
            skyWorldEntity.addChild(entity)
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

        // Left & Right sliding architectural ceiling trim pivots (rotated 90 deg Y to span room Z)
        leftTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 90f, 0f))
        })
        rightTrimPivot.components.set(TransformComponent().apply {
            setEulerAngles(EulerAngles(0f, 90f, 0f))
        })

        // Diegetic warm-gold hairline seam along center of room ceiling
        val seamMesh = trackMesh(MeshResource.createPlane(width = 0.045f, height = 1f))
        val seamMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColor(Color4(1.0f, 0.88f, 0.54f, 0.82f))
            }
        )
        seamGlowMaterial = seamMat
        seamGlowEntity.components.set(ModelComponent(seamMesh, seamMat))
        seamGlowEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, -SEAM_DROP_METERS, 0f))
            setEulerAngles(EulerAngles(90f, 0f, 0f))
        })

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

    private fun setupStarlightShafts() {
        val shaftTex = textureGen.createStarlightShaftTexture()
        val shaftMesh = trackMesh(MeshResource.createPlane(width = 1.65f, height = 1f))
        val yawAngles = floatArrayOf(0f, 45f, 90f, 135f)

        starlightPlanes.forEachIndexed { idx, entity ->
            val mat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColorTexture(shaftTex)
                    setBaseColor(Color4(0.65f, 0.94f, 0.88f, 0f))
                }
            )
            starlightMaterials.add(mat)
            entity.components.set(ModelComponent(shaftMesh, mat))
            entity.components.set(TransformComponent().apply {
                setEulerAngles(EulerAngles(0f, yawAngles[idx], 0f))
            })
            entity.enabled = false
            starlightRoot.addChild(entity)
        }
    }

    private fun setupStarSeedAndRipple() {
        val haloTex = textureGen.createGlowOrbTexture()
        val haloMesh = trackMesh(MeshResource.createPlane(width = 0.42f, height = 0.42f))
        val haloMat = trackMaterial(
            UnlitMaterial.create(BlendingMode.ADD).apply {
                setCullingMode(MaterialCullingMode.NONE)
                setDepthWrite(false)
                setApplyToneMapping(false)
                setBaseColorTexture(haloTex)
                setBaseColor(Color4(1.0f, 0.88f, 0.48f, 0.92f))
            }
        )
        starSeedHaloMaterial = haloMat
        starSeedHaloEntity.components.set(ModelComponent(haloMesh, haloMat))
        starSeedHaloEntity.components.set(TransformComponent())

        val light = PointLightComponent(
            color = Color4(1.0f, 0.88f, 0.50f, 1f),
            intensity = 180f,
            attenuationRadius = 2.6f
        )
        starSeedLight = light
        starSeedRoot.components.set(light)
        starSeedRoot.components.set(TransformComponent())
        starSeedRoot.addChild(starSeedHaloEntity)
        starSeedRoot.enabled = false

        // Horizontal floor/table ripple ring triggered when star-seed lands
        val rippleTex = textureGen.createLandingRippleTexture()
        val rippleMesh = trackMesh(MeshResource.createPlane(width = 1f, height = 1f))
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
        landingRingEntity.components.set(ModelComponent(rippleMesh, rippleMat))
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

        // Interactive hitbox wrapping the full 1.76m tall tree for tap-to-cycle lighting + snow flurry
        treeInteractEntity.components.set(InteractableComponent())
        treeInteractEntity.components.set(
            CollisionComponent(
                collisionShape = listOf(ShapeResource.createBox(Vector3(1.36f, 1.82f, 1.36f))),
                physicsMaterial = PhysicsMaterialResource()
            )
        )
        treeInteractEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0.90f, 0f))
        })
        treeRoot.addChild(treeInteractEntity)

        // Assemble pivots at exact metric heights matching Blender exports
        trunkPivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, TRUNK_Y_OFFSET, 0f))
            setScaleVector(Vector3(MIN_SCALE))
        })
        treeRoot.addChild(trunkPivot)

        tierPivots.forEachIndexed { idx, pivot ->
            pivot.components.set(TransformComponent().apply {
                setPosition(Vector3(0f, TIER_Y_OFFSETS[idx], 0f))
                setScaleVector(Vector3(MIN_SCALE))
            })
            treeRoot.addChild(pivot)
        }

        ornamentsPivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, 0f, 0f))
            setScaleVector(Vector3(MIN_SCALE))
        })
        treeRoot.addChild(ornamentsPivot)

        topperPivot.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, TOPPER_Y_OFFSET, 0f))
            setScaleVector(Vector3(MIN_SCALE))
        })

        // Topper star additive bloom halo
        val orbTex = textureGen.createGlowOrbTexture()
        val topperHaloMesh = trackMesh(MeshResource.createPlane(width = 0.44f, height = 0.44f))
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
        topperPivot.addChild(topperHaloEntity)
        treeRoot.addChild(topperPivot)

        // 3 Dynamic PointLights for vivid themed illumination of the foliage & glossy baubles
        val crownLight = PointLightComponent(Color4(1f, 0.88f, 0.52f, 1f), 0f, 2.8f)
        crownPointLight = crownLight
        treeRoot.addChild(Entity().apply {
            setName("tree_crown_light")
            components.set(crownLight)
            components.set(TransformComponent().apply { setPosition(Vector3(0f, 1.72f, 0.10f)) })
        })

        val midLight = PointLightComponent(Color4(1f, 0.78f, 0.42f, 1f), 0f, 2.2f)
        midPointLight = midLight
        treeRoot.addChild(Entity().apply {
            setName("tree_mid_light")
            components.set(midLight)
            components.set(TransformComponent().apply { setPosition(Vector3(0.32f, 0.96f, 0.36f)) })
        })

        val baseLight = PointLightComponent(Color4(1f, 0.55f, 0.32f, 1f), 0f, 2.0f)
        warmBaseLight = baseLight
        treeRoot.addChild(Entity().apply {
            setName("tree_base_light")
            components.set(baseLight)
            components.set(TransformComponent().apply { setPosition(Vector3(-0.34f, 0.54f, 0.38f)) })
        })

        // 12 twinkling fairy-light aura orbs distributed spirally across the 4 foliage tiers
        val fairyMesh = trackMesh(MeshResource.createSphere(radius = 0.022f))
        for (i in 0 until FAIRY_ORB_COUNT) {
            val frac = i.toFloat() / (FAIRY_ORB_COUNT - 1)
            val y = 0.42f + frac * 1.08f
            val radius = (0.64f * (1f - frac * 0.68f))
            val angle = i * 1.92f
            val mat = trackMaterial(
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4(1f, 0.88f, 0.52f, 0.92f))
                }
            )
            val entity = Entity().apply {
                setName("fairy_orb_$i")
                components.set(ModelComponent(fairyMesh, mat))
                components.set(TransformComponent().apply {
                    setPosition(Vector3(cos(angle) * radius, y, sin(angle) * radius))
                    setScaleVector(Vector3(MIN_SCALE))
                })
                enabled = false
            }
            treeRoot.addChild(entity)
            fairyOrbNodes.add(
                FairyOrbSlot(
                    entity = entity,
                    material = mat,
                    phase = i * 0.85f,
                    useSecondary = i % 2 == 1
                )
            )
        }

        treeRoot.enabled = false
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
                    fallSpeed = 0.24f + rng.nextFloat() * 0.28f,
                    swayAmp = 0.08f + rng.nextFloat() * 0.14f,
                    swayFreq = 0.7f + rng.nextFloat() * 0.9f,
                    spinSpeed = 28f + rng.nextFloat() * 62f,
                    scale = 0.65f + rng.nextFloat() * 0.85f,
                    phase = rng.nextFloat() * (2f * PI.toFloat())
                )
            )
        }
    }

    private fun applySkyThemeMaterials(theme: SkyTheme) {
        appliedSkyTheme = theme
        val domeTex = textureGen.getSkyDomeTexture(theme)
        skyDomeMaterial?.setBaseColorTexture(domeTex)

        val auroraTex = textureGen.getAuroraCurtainTexture(theme)
        auroraMaterials.forEachIndexed { idx, mat ->
            mat.setBaseColorTexture(auroraTex)
            mat.setBaseColor(Color4(1f, 1f, 1f, theme.auroraVisibility))
            lastAuroraAlpha[idx] = theme.auroraVisibility
        }
    }

    private fun applyTreeThemeLighting(theme: TreeTheme, intensity: Float, time: Float) {
        val p = theme.primaryLightColor
        val s = theme.secondaryLightColor
        val top = theme.topperGlowColor

        crownPointLight?.apply {
            color = top.toColor4(1f)
            this.intensity = 280f * intensity
        }
        midPointLight?.apply {
            color = p.toColor4(1f)
            this.intensity = 190f * intensity
        }
        warmBaseLight?.apply {
            color = s.toColor4(1f)
            this.intensity = 150f * intensity
        }

        val topperAlpha = (0.88f * intensity).coerceIn(0f, 1f)
        if (lastTopperHaloTheme != theme || abs(topperAlpha - lastTopperHaloAlpha) >= COLOR_EPSILON) {
            topperHaloMaterial?.setBaseColor(top.toColor4(topperAlpha))
            lastTopperHaloTheme = theme
            lastTopperHaloAlpha = topperAlpha
        }

        val themeChanged = lastFairyTheme != theme
        fairyOrbNodes.forEachIndexed { idx, slot ->
            if (!slot.entity.selfEnabled) return@forEachIndexed
            val twinkle = 0.55f + 0.45f * sin(time * 3.4f + slot.phase)
            val alpha = (twinkle * intensity).coerceIn(0f, 1f)
            if (themeChanged || abs(alpha - lastFairyAlpha[idx]) >= COLOR_EPSILON) {
                val base = if (slot.useSecondary) s else p
                slot.material.setBaseColor(base.toColor4(alpha))
                lastFairyAlpha[idx] = alpha
            }
        }
        if (themeChanged) {
            lastFairyTheme = theme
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
        seamGuideVisible: Boolean,
        skyTheme: SkyTheme
    ) {
        val layout = computeCeilingPortalLayout(
            ceiling = ceiling,
            openProgress = open,
            trimDropMeters = TRIM_DROP_METERS,
            seamDropMeters = SEAM_DROP_METERS
        )
        val fullW = layout.fullWidthMeters
        val fullD = layout.fullDepthMeters
        val openWidth = layout.openWidthMeters
        val portalActive = open > 0.004f

        // Align portalRoot flush with the real room ceiling plane (exact 3D center & room yaw)
        portalRoot.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(layout.portalCenter.x, layout.portalCenter.y, layout.portalCenter.z))
            setEulerAngles(EulerAngles(0f, layout.yawDegrees, 0f))
        }
        updateCeilingColliderIfNeeded(fullW, fullD)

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

        // Expand ceiling portal window wall-to-wall symmetrically from center seam
        portalComponent?.enable = portalActive
        ceilingPortalEntity.enabled = portalActive

        // Only animate the sky dome, aurora curtains, and portal transforms while the portal is open
        if (portalActive) {
            skyDomeEntity.components[TransformComponent::class.java]?.setEulerAngles(
                EulerAngles(0f, (time * 0.55f) % 360f, 0f)
            )
            auroraEntities.forEachIndexed { idx, entity ->
                val waveX = sin(time * (0.28f + idx * 0.09f) + idx * 1.7f) * 0.65f
                val basePos = when (idx) {
                    0 -> Vector3(waveX, 4.2f, -3.4f)
                    1 -> Vector3(-1.4f + waveX * 0.8f, 5.1f, -2.0f)
                    else -> Vector3(1.6f - waveX * 0.7f, 5.8f, -4.4f)
                }
                entity.components[TransformComponent::class.java]?.setPosition(basePos)
                val pulse = ((0.78f + 0.22f * sin(time * 0.9f + idx * 2.1f)) * skyTheme.auroraVisibility)
                    .coerceIn(0.15f, 1f)
                if (abs(pulse - lastAuroraAlpha[idx]) >= COLOR_EPSILON) {
                    auroraMaterials.getOrNull(idx)?.setBaseColor(Color4(1f, 1f, 1f, pulse))
                    lastAuroraAlpha[idx] = pulse
                }
            }

            ceilingPortalEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3.ZERO)
                setEulerAngles(EulerAngles(90f, 0f, 0f))
                setScaleVector(Vector3(openWidth, fullD, 1f))
            }
        }

        // Slide left & right architectural ceiling rim accents outward along portalRoot ±X
        val halfOpenX = layout.halfOpenOffsetMeters
        val showTrims = open > 0.004f && open < 0.992f
        leftTrimPivot.enabled = showTrims
        rightTrimPivot.enabled = showTrims
        if (showTrims) {
            leftTrimPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(-halfOpenX, -TRIM_DROP_METERS, 0f))
                setEulerAngles(EulerAngles(0f, 90f, 0f))
                setScaleVector(Vector3(fullD, 1f, 1f))
            }
            rightTrimPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(halfOpenX, -TRIM_DROP_METERS, 0f))
                setEulerAngles(EulerAngles(0f, 90f, 0f))
                setScaleVector(Vector3(fullD, 1f, 1f))
            }
        }

        // Diegetic golden center seam guide pulses gently when closed, fades as ceiling opens
        val seamFade = (1f - (open / 0.14f)).coerceIn(0f, 1f)
        val showSeam = seamGuideVisible && seamFade > 0.02f
        seamGlowEntity.enabled = showSeam
        if (showSeam) {
            val breathe = 0.55f + 0.45f * sin(time * 2.4f)
            seamGlowEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(0f, -SEAM_DROP_METERS, 0f))
                setEulerAngles(EulerAngles(90f, 0f, 0f))
                setScaleVector(Vector3(1f + 0.35f * breathe, fullD * 0.96f, 1f))
            }
            val seamAlpha = (seamFade * (0.45f + 0.45f * breathe)).coerceIn(0f, 1f)
            if (abs(seamAlpha - lastSeamAlpha) >= COLOR_EPSILON) {
                seamGlowMaterial?.setBaseColor(Color4(1.0f, 0.88f, 0.54f, seamAlpha))
                lastSeamAlpha = seamAlpha
            }
        }

        // Interactive ceiling hitbox stays centered under portalRoot flush with real ceiling
        ceilingInteractEntity.components[TransformComponent::class.java]?.setPosition(
            Vector3(0f, -0.04f, 0f)
        )
    }

    private fun updateStarlightShafts(
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
        open: Float,
        enabled: Boolean,
        skyTheme: SkyTheme,
        time: Float
    ) {
        val visible = enabled && open > 0.08f
        starlightRoot.enabled = visible
        if (!visible) {
            starlightPlanes.forEach { it.enabled = false }
            return
        }

        val beamHeight = (ceiling.heightMeters - floor.yMeters).coerceIn(1.2f, 3.8f)
        val midY = floor.yMeters + beamHeight * 0.5f
        val openStrength = ((open - 0.08f) / 0.72f).coerceIn(0f, 1f)
        val tint = skyTheme.starlightShaftColor

        starlightPlanes.forEachIndexed { idx, plane ->
            plane.enabled = true
            val swayYaw = idx * 45f + sin(time * 0.35f + idx) * 6f
            val widthScale = 0.42f + 0.78f * openStrength
            plane.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(floor.xMeters, midY, floor.zMeters))
                setEulerAngles(EulerAngles(0f, swayYaw, 0f))
                setScaleVector(Vector3(widthScale, beamHeight, 1f))
            }
            val shimmer = 0.82f + 0.18f * sin(time * 1.4f + idx * 1.3f)
            val alpha = (tint.a * openStrength * shimmer * 0.65f).coerceIn(0f, 0.65f)
            val prev = lastShaftColor[idx]
            if (abs(tint.r - prev[0]) >= COLOR_EPSILON ||
                abs(tint.g - prev[1]) >= COLOR_EPSILON ||
                abs(tint.b - prev[2]) >= COLOR_EPSILON ||
                abs(alpha - prev[3]) >= COLOR_EPSILON
            ) {
                starlightMaterials.getOrNull(idx)?.setBaseColor(tint.toColor4(alpha))
                prev[0] = tint.r
                prev[1] = tint.g
                prev[2] = tint.b
                prev[3] = alpha
            }
        }
    }

    private fun updateSnowfallPool(
        ceiling: CeilingPlacement,
        floor: FloorPlacement,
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
        snowfallRoot.enabled = activeCount > 0
        if (activeCount == 0) return

        // Align snowfall volume directly beneath the real captured room ceiling (center + yaw)
        snowfallRoot.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(ceiling.centerXMeters, 0f, ceiling.centerZMeters))
            setEulerAngles(EulerAngles(0f, ceiling.yawDegrees, 0f))
        }

        val topY = ceiling.heightMeters - 0.06f
        val bottomY = floor.yMeters + 0.04f
        val spanY = (topY - bottomY).coerceAtLeast(1.0f)
        val speedBoost = 1f + flurryIntensity * 1.35f
        val halfOpenX = (ceiling.widthMeters * 0.5f * maxOf(open, 0.30f) * 0.92f).coerceAtLeast(0.45f)
        val halfDepthZ = (ceiling.depthMeters * 0.5f * 0.90f).coerceAtLeast(0.45f)

        snowflakes.forEachIndexed { idx, flake ->
            if (idx >= activeCount) {
                flake.entity.enabled = false
                return@forEachIndexed
            }
            flake.entity.enabled = true
            flake.yNormalized -= (flake.fallSpeed * speedBoost * dt) / spanY
            if (flake.yNormalized < 0f) {
                flake.yNormalized += 1f
            }

            val y = bottomY + flake.yNormalized * spanY
            val x = flake.normU * halfOpenX + sin(time * flake.swayFreq + flake.phase) * flake.swayAmp
            val z = flake.normW * halfDepthZ + cos(time * flake.swayFreq * 0.8f + flake.phase) * flake.swayAmp
            val spin = (time * flake.spinSpeed + flake.phase * 57f) % 360f

            flake.entity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(x, y, z))
                setEulerAngles(EulerAngles(spin * 0.6f, spin, spin * 0.4f))
                setScaleVector(Vector3(flake.scale))
            }
        }
    }

    private fun updateStarSeed(pose: StarDescentPose) {
        starSeedRoot.enabled = pose.visible
        if (!pose.visible) return

        starSeedRoot.components[TransformComponent::class.java]?.apply {
            setPosition(Vector3(pose.xMeters, pose.yMeters, pose.zMeters))
            setEulerAngles(EulerAngles(0f, pose.yawDegrees, 0f))
            setScaleVector(Vector3(pose.scale))
        }
        starSeedLight?.intensity = 220f * pose.glowIntensity
        starSeedHaloMaterial?.setBaseColor(Color4(1.0f, 0.90f, 0.52f, pose.glowIntensity))
    }

    private fun updateChristmasTree(
        act: RitualAct,
        floor: FloorPlacement,
        growth: TreeGrowthSnapshot,
        treeTheme: TreeTheme,
        time: Float
    ) {
        val visible = act == RitualAct.ACT3_TREE_BLOOM
        treeRoot.enabled = visible

        // Landing ripple expands & fades during the first beat of Act 3
        val ringT = growth.seedImpactRingProgress
        val showRing = visible && ringT in 0.001f..0.999f
        landingRingEntity.enabled = showRing
        if (showRing) {
            val radius = 0.25f + ringT * 1.45f
            val alpha = (1f - ringT) * 0.85f
            landingRingEntity.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(floor.xMeters, floor.yMeters + 0.015f, floor.zMeters))
                setScaleVector(Vector3(radius, radius, 1f))
            }
            landingRingMaterial?.setBaseColor(treeTheme.auraColor.toColor4(alpha))
        }

        if (!visible) {
            crownPointLight?.intensity = 0f
            midPointLight?.intensity = 0f
            warmBaseLight?.intensity = 0f
            return
        }

        treeRoot.components[TransformComponent::class.java]?.setPosition(
            Vector3(floor.xMeters, floor.yMeters, floor.zMeters)
        )

        // Beat 1: Trunk rises from base
        val trunkScale = growth.trunkScale
        val trunkActive = trunkScale > 0.005f
        trunkPivot.enabled = trunkActive
        if (trunkActive) {
            trunkPivot.components[TransformComponent::class.java]?.setScaleVector(
                Vector3(trunkScale.coerceAtLeast(MIN_SCALE))
            )
        }

        // Beat 2: 4 foliage tiers unfold bottom-to-top with spring easing & joyful twist
        val tierScales = growth.tierScales
        val tierTwists = growth.tierTwists
        tierPivots.forEachIndexed { idx, pivot ->
            val s = tierScales[idx]
            val tierActive = s > 0.005f
            pivot.enabled = tierActive
            if (tierActive) {
                pivot.components[TransformComponent::class.java]?.apply {
                    setScaleVector(Vector3(s.coerceAtLeast(MIN_SCALE)))
                    setEulerAngles(EulerAngles(0f, tierTwists[idx], 0f))
                }
            }
        }

        // Beat 3: Festive ornaments & warm fairy-light garlands pop in
        val ornScale = growth.ornamentsScale
        val ornActive = ornScale > 0.005f
        ornamentsPivot.enabled = ornActive
        if (ornActive) {
            ornamentsPivot.components[TransformComponent::class.java]?.setScaleVector(
                Vector3(ornScale.coerceAtLeast(MIN_SCALE))
            )
        }

        // Twinkling fairy-light orbs scale in with ornaments
        fairyOrbNodes.forEach { slot ->
            val active = ornScale > 0.08f
            slot.entity.enabled = active
            if (active) {
                val pulseScale = ornScale * (0.85f + 0.25f * sin(time * 3.1f + slot.phase))
                slot.entity.components[TransformComponent::class.java]?.setScaleVector(
                    Vector3(pulseScale.coerceAtLeast(MIN_SCALE))
                )
            }
        }

        // Beat 4: Faceted golden topper star rises & illuminates with gentle continuous spin
        val topScale = growth.topperScale
        val topActive = topScale > 0.005f
        topperPivot.enabled = topActive
        if (topActive) {
            val bob = sin(time * 2.2f) * 0.012f * topScale
            topperPivot.components[TransformComponent::class.java]?.apply {
                setPosition(Vector3(0f, TOPPER_Y_OFFSET + bob, 0f))
                setEulerAngles(EulerAngles(0f, (time * 26f) % 360f, 0f))
                setScaleVector(Vector3(topScale.coerceAtLeast(MIN_SCALE)))
            }
        }

        // Apply themed tree lights & pulsing glow
        applyTreeThemeLighting(treeTheme, growth.lightsIntensity, time)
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

    private data class FairyOrbSlot(
        val entity: Entity,
        val material: UnlitMaterial,
        val phase: Float,
        val useSecondary: Boolean
    )

    companion object {
        private const val TAG = "ChristmasSceneCtrl"
        const val ENTITY_CEILING_INTERACT = "ceiling_interact_hitbox"
        const val ENTITY_TREE_INTERACT = "tree_interact_hitbox"

        private const val MIN_SCALE = 0.0005f
        private const val COLOR_EPSILON = 0.015f
        private const val SNOWFLAKE_POOL_SIZE = 36
        private const val FAIRY_ORB_COUNT = 12
        private const val TRIM_DROP_METERS = 0.008f
        private const val SEAM_DROP_METERS = 0.010f

        // Exact metric assembly offsets verified against Blender exports in app/src/main/assets/models/
        private const val TRUNK_Y_OFFSET = 0.00f
        private val TIER_Y_OFFSETS = floatArrayOf(0.32f, 0.67f, 0.99f, 1.26f)
        private const val TOPPER_Y_OFFSET = 1.68f
    }
}
