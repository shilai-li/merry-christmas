package com.merrychristmas.spatial.scene

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.util.Log
import com.merrychristmas.spatial.model.SkyTheme
import com.pico.spatial.core.ecs.resource.TextureColorSpace
import com.pico.spatial.core.ecs.resource.TextureCreateOption
import com.pico.spatial.core.ecs.resource.TextureEncoding
import com.pico.spatial.core.ecs.resource.TextureMipmapMode
import com.pico.spatial.core.ecs.resource.TextureResource
import java.io.FileNotFoundException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/**
 * Canonical asset paths for the Blender-rendered `6144x6144` upper-hemisphere azimuthal winter
 * night sky dome textures packaged uncompressed under `app/src/main/assets/sky/`.
 */
object SkyDomeAssetPaths {
    const val SKY_ASSETS_DIR: String = "sky"
    const val TARGET_SKY_DOME_SIZE_PX: Int = 6144
    const val FALLBACK_SAMPLE_SIZE: Int = 2

    fun fileNameForTheme(theme: SkyTheme): String = when (theme) {
        SkyTheme.NORDIC_EMERALD_AURORA -> "sky_nordic_6k.webp"
        SkyTheme.CHRISTMAS_STARLIGHT_VEIL -> "sky_christmas_6k.webp"
        SkyTheme.SILENT_MIDNIGHT_CLEAR -> "sky_midnight_6k.webp"
    }

    fun assetPathForTheme(theme: SkyTheme): String = "$SKY_ASSETS_DIR/${fileNameForTheme(theme)}"

    val allAssetPaths: List<String> = SkyTheme.entries.map(::assetPathForTheme)
}

/** Resolution/source tier actually loaded into GPU memory for the active sky dome. */
enum class SkyDecodeTier {
    FULL_6K,
    FALLBACK_HALF_RES,
    PROCEDURAL_FALLBACK
}

/** Decoded pixel buffer dimensions paired with its payload prior to GPU upload. */
data class DecodedBitmapPayload<R>(
    val bitmap: R,
    val width: Int,
    val height: Int
)

/** Uploaded GPU texture handle along with its verified source dimensions and decode tier. */
data class LoadedSkyTexture<T>(
    val theme: SkyTheme,
    val texture: T,
    val width: Int,
    val height: Int,
    val tier: SkyDecodeTier
)

/**
 * Pure-Kotlin decode & upload pipeline with deterministic OOM / native-upload fallback:
 *
 * 1. Attempt full-resolution decode (`inSampleSize = 1`, `6144x6144`) -> upload -> immediate recycle.
 * 2. On `OutOfMemoryError` or upload failure, retry cleanly with `inSampleSize = 2` (`3072x3072`)
 *    -> upload -> immediate recycle.
 * 3. If the asset file is missing or both attempts fail, generate and upload a procedural sky dome.
 *
 * Extracted as pure Kotlin so JVM unit tests can deterministically exercise every error/eviction path.
 */
object SkyDomeLoadPipeline {
    fun <R, T> loadWithOomFallback(
        theme: SkyTheme,
        decodeAtSampleSize: (sampleSize: Int) -> DecodedBitmapPayload<R>?,
        upload: (R) -> T,
        recycle: (R) -> Unit,
        createProceduralFallback: (SkyTheme) -> DecodedBitmapPayload<R>,
        isStale: () -> Boolean = { false },
        onWarning: (String) -> Unit = {}
    ): LoadedSkyTexture<T>? {
        if (isStale()) return null
        var assetMissing = false

        // Attempt 1: Native 6144x6144 full resolution
        try {
            val fullDecoded = decodeAtSampleSize(1)
            if (fullDecoded == null) {
                assetMissing = true
            } else {
                val uploaded = try {
                    if (isStale()) return null
                    upload(fullDecoded.bitmap)
                } finally {
                    recycle(fullDecoded.bitmap)
                }
                return LoadedSkyTexture(
                    theme = theme,
                    texture = uploaded,
                    width = fullDecoded.width,
                    height = fullDecoded.height,
                    tier = SkyDecodeTier.FULL_6K
                )
            }
        } catch (oom: OutOfMemoryError) {
            onWarning("6K sky dome decode/upload OOM for ${theme.name}; retrying at inSampleSize=2: ${oom.message}")
        } catch (err: Exception) {
            onWarning("6K sky dome decode/upload failed for ${theme.name}; retrying at inSampleSize=2: ${err.message}")
        }

        if (isStale()) return null

        // Attempt 2: Half-resolution safety fallback (3072x3072) unless asset is absent
        if (!assetMissing) {
            try {
                val halfDecoded = decodeAtSampleSize(SkyDomeAssetPaths.FALLBACK_SAMPLE_SIZE)
                if (halfDecoded != null) {
                    val uploaded = try {
                        if (isStale()) return null
                        upload(halfDecoded.bitmap)
                    } finally {
                        recycle(halfDecoded.bitmap)
                    }
                    return LoadedSkyTexture(
                        theme = theme,
                        texture = uploaded,
                        width = halfDecoded.width,
                        height = halfDecoded.height,
                        tier = SkyDecodeTier.FALLBACK_HALF_RES
                    )
                }
            } catch (oom: OutOfMemoryError) {
                onWarning("Half-res sky dome OOM for ${theme.name}; using procedural fallback: ${oom.message}")
            } catch (err: Exception) {
                onWarning("Half-res sky dome failed for ${theme.name}; using procedural fallback: ${err.message}")
            }
        }

        if (isStale()) return null

        // Attempt 3: Guaranteed procedural sky fallback
        val procedural = createProceduralFallback(theme)
        val uploaded = try {
            if (isStale()) return null
            upload(procedural.bitmap)
        } finally {
            recycle(procedural.bitmap)
        }
        return LoadedSkyTexture(
            theme = theme,
            texture = uploaded,
            width = procedural.width,
            height = procedural.height,
            tier = SkyDecodeTier.PROCEDURAL_FALLBACK
        )
    }
}

/**
 * Enforces the **single-active-theme GPU texture policy**:
 * - Tracks a volatile monotonic request generation so an out-of-order or cancelled async decode
 *   can bail out early on [Dispatchers.IO] and never overwrite a newer sky theme selection (any
 *   already-uploaded stale texture is immediately closed).
 * - Whenever a new sky texture is committed, the previous GPU texture is immediately closed so at
 *   most **ONE** `6144x6144` texture is resident in GPU VRAM at any moment.
 */
class SingleActiveSkyTextureStore<T : Any> {
    private var active: LoadedSkyTexture<T>? = null
    @Volatile
    private var generation: Long = 0L
    @Volatile
    private var closed: Boolean = false

    val activeEntry: LoadedSkyTexture<T>?
        get() = active

    val currentGeneration: Long
        get() = generation

    val isClosed: Boolean
        get() = closed

    /** Thread-safe check readable from [Dispatchers.IO] to bail out before decode or GPU upload. */
    fun isStale(requestGeneration: Long): Boolean = closed || requestGeneration != generation

    /** Reserves the next monotonic request token before starting an async IO decode. */
    fun beginRequest(): Long {
        generation += 1L
        return generation
    }

    /**
     * Commits [loaded] if [requestGeneration] is still the latest active request and the store is
     * open. Applies [loaded] via [onApply] BEFORE closing the previous texture via [onClose] so the
     * material never samples a closed GPU handle.
     *
     * Returns true when [loaded] became active, or false if it was stale/closed and disposed.
     */
    fun commitLoaded(
        requestGeneration: Long,
        loaded: LoadedSkyTexture<T>,
        onApply: (LoadedSkyTexture<T>) -> Unit,
        onClose: (T) -> Unit
    ): Boolean {
        if (closed || requestGeneration != generation) {
            onClose(loaded.texture)
            return false
        }
        val previous = active
        onApply(loaded)
        active = loaded
        if (previous != null && previous.texture !== loaded.texture) {
            onClose(previous.texture)
        }
        return true
    }

    /** Installs an immediate placeholder (e.g., frame-1 procedural texture) using the same eviction rules. */
    fun installImmediate(
        loaded: LoadedSkyTexture<T>,
        onApply: (LoadedSkyTexture<T>) -> Unit,
        onClose: (T) -> Unit
    ): Boolean {
        val token = beginRequest()
        return commitLoaded(token, loaded, onApply, onClose)
    }

    /** Permanently closes the store and releases the currently resident GPU texture if any. */
    fun close(onClose: (T) -> Unit) {
        if (closed) return
        closed = true
        generation += 1L
        val current = active
        active = null
        if (current != null) {
            onClose(current.texture)
        }
    }
}

/**
 * Android/PICO async loader that decodes `6144x6144` WebP sky domes on [Dispatchers.IO], uploads
 * them to PICO Spatial SDK [TextureResource], and recycles the CPU [Bitmap] immediately.
 */
class SkyDomeAssetLoader(
    private val assetManager: AssetManager?,
    private val proceduralBitmapFactory: (SkyTheme) -> Bitmap
) {
    /**
     * Decodes and uploads the active sky dome texture for [theme] completely off the main thread.
     *
     * Runs inside [NonCancellable] + [Dispatchers.IO] while checking [isStale] before decode and
     * before GPU upload so:
     * 1. Superseded requests bail out early and recycle any decoded CPU [Bitmap] without uploading.
     * 2. If a GPU [TextureResource] has already been allocated when cancellation arrives, this
     *    call STILL returns it rather than throwing `CancellationException` on dispatcher exit so
     *    the caller is 100% guaranteed to close it cleanly with zero VRAM leak.
     */
    suspend fun loadSkyDomeTextureAsync(
        theme: SkyTheme,
        isStale: () -> Boolean = { false }
    ): LoadedSkyTexture<TextureResource>? =
        withContext(NonCancellable + Dispatchers.IO) {
            val loaded = SkyDomeLoadPipeline.loadWithOomFallback(
                theme = theme,
                decodeAtSampleSize = { sampleSize -> decodeAssetBitmap(theme, sampleSize) },
                upload = { bitmap ->
                    val option = TextureCreateOption().apply {
                        name = "sky_dome_${theme.name.lowercase()}"
                        textureEncoding = TextureEncoding.SRGB
                        colorSpace = TextureColorSpace.SRGB
                        mipmapMode = TextureMipmapMode.GENERATE_ALL
                    }
                    TextureResource.create(bitmap, option)
                },
                recycle = { bitmap ->
                    if (!bitmap.isRecycled) {
                        bitmap.recycle()
                    }
                },
                createProceduralFallback = { fallbackTheme ->
                    val bmp = proceduralBitmapFactory(fallbackTheme)
                    DecodedBitmapPayload(bmp, bmp.width, bmp.height)
                },
                isStale = isStale,
                onWarning = { message -> Log.w(TAG, message) }
            )
            if (loaded != null) {
                Log.i(
                    TAG,
                    "Loaded 6K sky dome [${theme.name}]: ${loaded.width}x${loaded.height} (tier=${loaded.tier.name})"
                )
            }
            loaded
        }

    private fun decodeAssetBitmap(theme: SkyTheme, sampleSize: Int): DecodedBitmapPayload<Bitmap>? {
        val manager = assetManager ?: return null
        val assetPath = SkyDomeAssetPaths.assetPathForTheme(theme)
        val options = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
            inScaled = false
            inSampleSize = sampleSize
        }
        val bitmap = try {
            manager.open(assetPath).use { stream ->
                BitmapFactory.decodeStream(stream, null, options)
            }
        } catch (_: FileNotFoundException) {
            return null
        }
        if (bitmap == null) {
            return null
        }
        return DecodedBitmapPayload(
            bitmap = bitmap,
            width = bitmap.width,
            height = bitmap.height
        )
    }

    companion object {
        private const val TAG = "SkyDomeAssetLoader"
    }
}
