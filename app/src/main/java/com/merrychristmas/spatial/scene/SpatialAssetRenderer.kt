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

    override fun hasAuthoredAsset(assetId: SpatialAssetId): Boolean {
        return SpatialAssetCatalog.isAssetAvailable(assetManager, assetId)
    }

    override suspend fun loadAssetOrNull(assetId: SpatialAssetId): Entity? {
        if (!hasAuthoredAsset(assetId)) return null
        return runCatching {
            Entity.loadSuspend(assetId.assetUri)
        }.onFailure { error ->
            Log.w(TAG, "Failed to load ${assetId.assetUri}; using procedural fallback: ${error.message}")
        }.getOrNull()
    }

    override fun createProceduralFallback(assetId: SpatialAssetId): Entity {
        if (assetId == SpatialAssetId.HERO_SANTA_HATLESS) {
            return createHatlessSantaFallback()
        }
        if (assetId == SpatialAssetId.SANTA_HAT) {
            return createSantaHatFallback()
        }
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
                ChristmasSceneController.HERO_TREE_STAR_PIVOT_Y_METERS
            )

            SpatialAssetId.HERO_SANTA -> Triple(
                MeshResource.createCylinder(height = 1.50f, radius = 0.26f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.58f, 0.08f, 0.12f, 1f))
                },
                0.75f
            )

            SpatialAssetId.HERO_SANTA_HATLESS -> error("Handled by createHatlessSantaFallback")

            SpatialAssetId.SANTA_HAT -> error("Handled by createSantaHatFallback")

            SpatialAssetId.MYSTERY_GIFT_BASE -> Triple(
                MeshResource.createBox(Vector3(0.30f, 0.19f, 0.30f), 0.014f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.42f, 0.06f, 0.12f, 1f))
                },
                0.095f
            )

            SpatialAssetId.MYSTERY_GIFT_LID -> Triple(
                MeshResource.createBox(Vector3(0.314f, 0.055f, 0.314f), 0.014f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.86f, 0.72f, 0.40f, 1f))
                },
                0.195f
            )

            SpatialAssetId.PICO_SPACE_PRO -> Triple(
                MeshResource.createBox(Vector3(0.18f, 0.085f, 0.11f), 0.03f),
                PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                    setBaseColor(Color4(0.14f, 0.16f, 0.20f, 1f))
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

    private fun createHatlessSantaFallback(): Entity {
        val root = Entity().apply { setName("fallback_hero_santa_hatless") }
        val coatMesh = MeshResource.createCylinder(height = 1.24f, radius = 0.25f)
        val coatMat = PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
            setBaseColor(Color4(0.62f, 0.09f, 0.12f, 1f))
        }
        val headMesh = MeshResource.createSphere(radius = 0.145f)
        val skinMat = PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
            setBaseColor(Color4(0.95f, 0.78f, 0.66f, 1f))
        }
        val hairMesh = MeshResource.createSphere(radius = 0.138f)
        val beardMesh = MeshResource.createSphere(radius = 0.115f)
        val whiteMat = PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
            setBaseColor(Color4(0.95f, 0.95f, 0.96f, 1f))
        }
        fun addPart(name: String, mesh: MeshResource, mat: PhysicallyBasedMaterial, pos: Vector3) {
            root.addChild(Entity().apply {
                setName(name)
                components.set(ModelComponent(mesh, mat))
                components.set(TransformComponent().apply { setPosition(pos) })
            })
        }
        addPart("fallback_santa_coat", coatMesh, coatMat, Vector3(0f, 0.62f, 0f))
        addPart("fallback_santa_head", headMesh, skinMat, Vector3(0f, 1.38f, 0f))
        addPart("fallback_santa_hair", hairMesh, whiteMat, Vector3(0f, 1.44f, -0.02f))
        addPart("fallback_santa_beard", beardMesh, whiteMat, Vector3(0f, 1.29f, 0.085f))
        coatMesh.close()
        headMesh.close()
        hairMesh.close()
        beardMesh.close()
        coatMat.close()
        skinMat.close()
        whiteMat.close()
        return root
    }

    private fun createSantaHatFallback(): Entity {
        // Local origin (0, 0, 0) matches the center of the lower fur-brim opening, +Z forward
        val root = Entity().apply { setName("fallback_santa_hat") }
        val brimMesh = MeshResource.createCylinder(height = 0.065f, radius = 0.155f)
        val capMesh = MeshResource.createCone(height = 0.25f, radius = 0.135f)
        val pomMesh = MeshResource.createSphere(radius = 0.042f)
        val whiteMat = PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
            setBaseColor(Color4(0.96f, 0.96f, 0.97f, 1f))
        }
        val redMat = PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
            setBaseColor(Color4(0.68f, 0.08f, 0.12f, 1f))
        }
        fun addPart(name: String, mesh: MeshResource, mat: PhysicallyBasedMaterial, pos: Vector3) {
            root.addChild(Entity().apply {
                setName(name)
                components.set(ModelComponent(mesh, mat))
                components.set(TransformComponent().apply { setPosition(pos) })
            })
        }
        addPart("fallback_hat_brim", brimMesh, whiteMat, Vector3(0f, 0.032f, 0f))
        addPart("fallback_hat_cap", capMesh, redMat, Vector3(0f, 0.175f, 0f))
        addPart("fallback_hat_pom", pomMesh, whiteMat, Vector3(0f, 0.305f, 0f))
        brimMesh.close()
        capMesh.close()
        pomMesh.close()
        whiteMat.close()
        redMat.close()
        return root
    }

    companion object {
        private const val TAG = "GlbSpatialAssetRenderer"
    }
}
