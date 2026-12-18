package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.util.Log
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.PhysicallyBasedMaterial
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.CancellationException

/**
 * Swappable 3D asset boundary between Blender-exported `.glb` models and procedural fallbacks.
 *
 * Keeping all mesh loading behind this interface lets stage, gesture, and anchor logic stay
 * completely decoupled from whether a given mesh comes from `app/src/main/assets/models/<name>.glb`
 * or a procedural ECS placeholder.
 */
interface SpatialAssetRenderer {
    /** Returns true if the authored `.glb` asset is packaged and ready to load. */
    fun hasAuthoredAsset(assetId: SpatialAssetId): Boolean

    /**
     * Loads the `.glb` root [Entity] for [assetId] via PICO Spatial SDK, or returns null when the
     * asset is missing or fails to load.
     */
    suspend fun loadAssetOrNull(assetId: SpatialAssetId): Entity?

    /**
     * Loads the authored `.glb` for [assetId], or builds a clean procedural ECS fallback [Entity]
     * at matching metric scale so the 3-Act scene never fails even if an asset is absent.
     */
    suspend fun loadOrCreateFallback(assetId: SpatialAssetId): Entity {
        return loadAssetOrNull(assetId) ?: createProceduralFallback(assetId)
    }

    fun createProceduralFallback(assetId: SpatialAssetId): Entity
}

/**
 * Default [SpatialAssetRenderer] backed by [SpatialAssetCatalog], `Entity.loadSuspend`, and
 * metric-accurate procedural ECS fallback meshes.
 */
class GlbSpatialAssetRenderer(
    private val assetManager: AssetManager
) : SpatialAssetRenderer {

    private val availableModelFiles: Set<String> by lazy {
        runCatching { assetManager.list(SpatialAssetCatalog.MODELS_DIR)?.toSet().orEmpty() }
            .getOrDefault(emptySet())
    }

    override fun hasAuthoredAsset(assetId: SpatialAssetId): Boolean {
        return assetId.fileName in availableModelFiles
    }

    override suspend fun loadAssetOrNull(assetId: SpatialAssetId): Entity? {
        if (!hasAuthoredAsset(assetId)) return null
        return try {
            Entity.loadSuspend(assetId.assetUri)
        } catch (ce: CancellationException) {
            throw ce
        } catch (error: Throwable) {
            Log.w(TAG, "Failed to load ${assetId.assetUri}; using procedural fallback: ${error.message}")
            null
        }
    }

    override fun createProceduralFallback(assetId: SpatialAssetId): Entity {
        val root = Entity().apply { setName("fallback_${assetId.name.lowercase()}") }
        val meshEntity = Entity()
        val (mesh, material, yOffset) = when (assetId) {
            SpatialAssetId.TREE_TRUNK -> Triple(
                MeshResource.createCylinder(height = 0.36f, radius = 0.08f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.36f, 0.22f, 0.12f, 1f))
                },
                0.18f
            )

            SpatialAssetId.TREE_TIER_1 -> Triple(
                MeshResource.createCone(height = 0.50f, radius = 0.70f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.08f, 0.34f, 0.18f, 1f))
                },
                0.25f
            )

            SpatialAssetId.TREE_TIER_2 -> Triple(
                MeshResource.createCone(height = 0.44f, radius = 0.55f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.10f, 0.38f, 0.20f, 1f))
                },
                0.22f
            )

            SpatialAssetId.TREE_TIER_3 -> Triple(
                MeshResource.createCone(height = 0.39f, radius = 0.40f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.12f, 0.42f, 0.22f, 1f))
                },
                0.195f
            )

            SpatialAssetId.TREE_TIER_4 -> Triple(
                MeshResource.createCone(height = 0.36f, radius = 0.25f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.16f, 0.46f, 0.26f, 1f))
                },
                0.18f
            )

            SpatialAssetId.TREE_ORNAMENTS -> Triple(
                MeshResource.createSphere(radius = 0.04f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.96f, 0.80f, 0.34f, 1f))
                },
                0.90f
            )

            SpatialAssetId.STAR_TOPPER -> Triple(
                MeshResource.createSphere(radius = 0.075f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(1.0f, 0.88f, 0.46f, 1f))
                },
                0f
            )

            SpatialAssetId.SNOWFLAKE_CRYSTAL -> Triple(
                MeshResource.createSphere(radius = 0.024f),
                UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
                    setBaseColor(Color4(0.92f, 0.97f, 1.0f, 0.85f))
                },
                0f
            )

            SpatialAssetId.CEILING_TRIM_PANEL -> Triple(
                MeshResource.createBox(Vector3(1.00f, 0.08f, 0.06f), 0.01f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.95f, 0.84f, 0.56f, 1f))
                },
                0.04f
            )

            SpatialAssetId.SKY_HEMISPHERE -> Triple(
                MeshResource.createSphere(radius = 12.0f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setApplyToneMapping(false)
                    setBaseColor(Color4.WHITE)
                },
                0f
            )

            SpatialAssetId.AURORA_CURTAIN_1,
            SpatialAssetId.AURORA_CURTAIN_2,
            SpatialAssetId.AURORA_CURTAIN_3 -> Triple(
                MeshResource.createPlane(width = 11.5f, height = 3.2f),
                UnlitMaterial.create(BlendingMode.ADD).apply {
                    setCullingMode(MaterialCullingMode.NONE)
                    setDepthWrite(false)
                    setApplyToneMapping(false)
                    setBaseColor(Color4.WHITE)
                },
                0f
            )

            SpatialAssetId.HERO_TREE_BASE -> Triple(
                MeshResource.createCylinder(height = 0.42f, radius = 0.14f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.38f, 0.24f, 0.14f, 1f))
                },
                0.21f
            )

            SpatialAssetId.HERO_TREE_FOLIAGE -> Triple(
                MeshResource.createCone(height = 1.85f, radius = 0.68f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.08f, 0.30f, 0.16f, 1f))
                },
                1.12f
            )

            SpatialAssetId.HERO_TREE_DECOR -> Triple(
                MeshResource.createSphere(radius = 0.045f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.96f, 0.78f, 0.32f, 1f))
                },
                1.05f
            )

            SpatialAssetId.HERO_TREE_STAR -> Triple(
                MeshResource.createSphere(radius = 0.09f),
                UnlitMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(1.0f, 0.88f, 0.46f, 1f))
                },
                0f
            )

            SpatialAssetId.CHRISTMAS_BALLOON -> Triple(
                MeshResource.createSphere(radius = 0.11f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.86f, 0.14f, 0.18f, 1f))
                },
                0f
            )
        }

        meshEntity.components.set(ModelComponent(mesh, material))
        meshEntity.components.set(TransformComponent().apply {
            setPosition(Vector3(0f, yOffset, 0f))
        })
        root.addChild(meshEntity)
        mesh.close()
        material.close()
        return root
    }

    companion object {
        private const val TAG = "GlbSpatialAssetRenderer"
    }
}
