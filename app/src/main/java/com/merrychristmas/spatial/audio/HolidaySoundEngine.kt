package com.merrychristmas.spatial.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import android.os.SystemClock
import android.util.Log
import com.merrychristmas.spatial.model.RitualAudioCue
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

/**
 * Discrete massive-stone architectural ceiling cues (soft breakaway heave & deep cushioned settle).
 */
enum class StoneCeilingCue {
    /** Soft hairline breakaway + initial heavy heave as the ceiling panels begin parting. */
    CEILING_SLIDE_START,

    /** Deep cushioned architectural settle when the ceiling reaches full open. */
    CEILING_OPENED,

    /** Deep cushioned architectural settle when the ceiling closes shut. */
    CEILING_CLOSED
}

/**
 * Pure modulation parameters for the continuous moving-stone ceiling loop.
 */
data class StoneSlideAudioParams(
    val volume: Float,
    val playbackRate: Float,
    val isActive: Boolean
)

/**
 * Spatial ritual sound engine backed by a single persistent [SoundPool].
 *
 * - Loads curated 44.1 kHz 16-bit stereo PCM stone-gate WAV assets directly from uncompressed
 *   APK assets (`assets/audio/stone_gate_*.wav`) via `context.assets.openFd(...)` with zero
 *   cache copying.
 * - Keeps procedural celesta / bell ritual chimes available for Act 2 & Act 3 cues.
 */
class HolidaySoundEngine(
    private val context: Context,
    scope: CoroutineScope
) {
    private val soundPool: SoundPool = SoundPool.Builder()
        .setMaxStreams(8)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
        )
        .build()

    private val soundIds = ConcurrentHashMap<RitualAudioCue, Int>()
    private val stoneCueSoundIds = ConcurrentHashMap<StoneCeilingCue, Int>()
    private val loadedSoundIds: MutableSet<Int> = Collections.newSetFromMap(ConcurrentHashMap())
    private val lastStoneCuePlayMs = ConcurrentHashMap<StoneCeilingCue, Long>()
    private val loopLock = Any()

    @Volatile
    private var stoneLoopSoundId: Int = 0
    private var stoneLoopStreamId: Int = 0
    private var stoneLoopPaused: Boolean = false
    private var smoothedStoneVolume: Float = 0f
    private var smoothedStoneRate: Float = MIN_STONE_PLAYBACK_RATE
    private var lastAppliedVolume: Float = -1f
    private var lastAppliedRate: Float = -1f
    private var lastMotionTickNanos: Long = 0L
    private var lastJniUpdateNanos: Long = 0L

    @Volatile
    private var released: Boolean = false

    @Volatile
    var enabled: Boolean = true

    init {
        soundPool.setOnLoadCompleteListener { _, sampleId, status ->
            if (status == 0 && sampleId > 0) {
                loadedSoundIds.add(sampleId)
            }
        }
        scope.launch(Dispatchers.IO) {
            prepareAudioAssets()
        }
    }

    fun play(cue: RitualAudioCue) {
        if (!enabled || released) return
        if (cue == RitualAudioCue.SEAL_BREAK) {
            playStoneCue(StoneCeilingCue.CEILING_SLIDE_START)
            return
        }
        val soundId = soundIds[cue] ?: return
        if (!loadedSoundIds.contains(soundId)) return
        val volume = when (cue) {
            RitualAudioCue.GIFT_OPENED -> 0.88f
            RitualAudioCue.TOPPER_FINALE -> 0.85f
            RitualAudioCue.HAT_SNAP_CHIME -> 0.84f
            RitualAudioCue.STAR_LANDED,
            RitualAudioCue.TREE_PLACED,
            RitualAudioCue.SANTA_BLESSING -> 0.78f
            RitualAudioCue.GIFT_APPEARED -> 0.72f
            RitualAudioCue.RETICLE_READY,
            RitualAudioCue.HEADSET_SPIN_CHIME -> 0.56f
            RitualAudioCue.SNOW_FLURRY_WHOOSH -> 0.45f
            else -> 0.65f
        }
        runCatching {
            soundPool.play(soundId, volume, volume, ONE_SHOT_PRIORITY, 0, 1.0f)
        }
    }

    /**
     * Plays a discrete heavy stone ceiling cue ([StoneCeilingCue.CEILING_SLIDE_START],
     * [StoneCeilingCue.CEILING_OPENED], or [StoneCeilingCue.CEILING_CLOSED]) with debounce so
     * overlapping gestures never double-trigger.
     */
    fun playStoneCue(cue: StoneCeilingCue) {
        if (!enabled || released) return
        val nowMs = SystemClock.elapsedRealtime()
        val prevMs = lastStoneCuePlayMs[cue] ?: 0L
        if (nowMs - prevMs < STONE_CUE_DEBOUNCE_MS) return

        val soundId = stoneCueSoundIds[cue] ?: return
        if (!loadedSoundIds.contains(soundId)) return
        lastStoneCuePlayMs[cue] = nowMs

        val volume = when (cue) {
            StoneCeilingCue.CEILING_SLIDE_START -> 0.90f
            StoneCeilingCue.CEILING_OPENED -> 0.88f
            StoneCeilingCue.CEILING_CLOSED -> 0.90f
        }
        runCatching {
            soundPool.play(soundId, volume, volume, STONE_THUD_PRIORITY, 0, 1.0f)
        }
    }

    /**
     * Continuously modulates the looping moving-stone ceiling stream from the 60 Hz simulation
     * loop. Smoothly tracks both slide speed and ceiling opening progress, keeps playback rate
     * tight (`0.90f..1.06f`) to preserve the deep 60 Hz monumental timbre, pauses cleanly when
     * stationary or muted, and throttles `SoundPool` JNI calls.
     */
    fun updateCeilingSlideMotion(openProgress: Float, slideSpeed: Float, enabled: Boolean) {
        synchronized(loopLock) {
            val nowNanos = System.nanoTime()
            val dtSec = if (lastMotionTickNanos == 0L) {
                NOMINAL_FRAME_DT_SECONDS
            } else {
                ((nowNanos - lastMotionTickNanos) / 1_000_000_000.0).toFloat()
                    .coerceIn(0.004f, 0.10f)
            }
            lastMotionTickNanos = nowNanos

            val effectiveEnabled = enabled && this.enabled && !released
            if (!effectiveEnabled) {
                smoothedStoneVolume = 0f
                pauseLoopLocked()
                return
            }

            val target = computeStoneSlideAudioParams(openProgress, slideSpeed, true)
            val volTau = if (target.volume > smoothedStoneVolume) {
                STONE_ATTACK_TAU_SECONDS
            } else {
                STONE_RELEASE_TAU_SECONDS
            }
            val volAlpha = (1f - exp((-dtSec / volTau).toDouble()).toFloat()).coerceIn(0f, 1f)
            smoothedStoneVolume += (target.volume - smoothedStoneVolume) * volAlpha

            if (target.isActive) {
                val rateAlpha = (1f - exp((-dtSec / STONE_RATE_TAU_SECONDS).toDouble()).toFloat())
                    .coerceIn(0f, 1f)
                smoothedStoneRate += (target.playbackRate - smoothedStoneRate) * rateAlpha
            }

            if (smoothedStoneVolume < SILENCE_VOLUME_EPSILON) {
                smoothedStoneVolume = 0f
                pauseLoopLocked()
                return
            }

            val loopId = stoneLoopSoundId
            if (loopId <= 0 || !loadedSoundIds.contains(loopId)) {
                return
            }

            val clampedVol = smoothedStoneVolume.coerceIn(0f, 1f)
            val clampedRate = smoothedStoneRate.coerceIn(
                MIN_STONE_PLAYBACK_RATE,
                MAX_STONE_PLAYBACK_RATE
            )

            if (stoneLoopStreamId == 0) {
                val streamId = runCatching {
                    soundPool.play(
                        loopId,
                        clampedVol,
                        clampedVol,
                        STONE_LOOP_PRIORITY,
                        -1,
                        clampedRate
                    )
                }.getOrDefault(0)
                if (streamId != 0) {
                    stoneLoopStreamId = streamId
                    stoneLoopPaused = false
                    lastAppliedVolume = clampedVol
                    lastAppliedRate = clampedRate
                    lastJniUpdateNanos = nowNanos
                }
                return
            }

            if (stoneLoopPaused) {
                runCatching {
                    soundPool.setVolume(stoneLoopStreamId, clampedVol, clampedVol)
                    soundPool.setRate(stoneLoopStreamId, clampedRate)
                    soundPool.resume(stoneLoopStreamId)
                }
                stoneLoopPaused = false
                lastAppliedVolume = clampedVol
                lastAppliedRate = clampedRate
                lastJniUpdateNanos = nowNanos
                return
            }

            if (nowNanos - lastJniUpdateNanos < JNI_UPDATE_MIN_INTERVAL_NANOS) {
                return
            }

            var updated = false
            if (abs(clampedVol - lastAppliedVolume) >= VOLUME_UPDATE_DELTA_THRESHOLD) {
                runCatching {
                    soundPool.setVolume(stoneLoopStreamId, clampedVol, clampedVol)
                }
                lastAppliedVolume = clampedVol
                updated = true
            }
            if (abs(clampedRate - lastAppliedRate) >= RATE_UPDATE_DELTA_THRESHOLD) {
                runCatching {
                    soundPool.setRate(stoneLoopStreamId, clampedRate)
                }
                lastAppliedRate = clampedRate
                updated = true
            }
            if (updated) {
                lastJniUpdateNanos = nowNanos
            }
        }
    }

    fun release() {
        synchronized(loopLock) {
            if (released) return
            released = true
            val streamId = stoneLoopStreamId
            stoneLoopStreamId = 0
            stoneLoopPaused = false
            smoothedStoneVolume = 0f
            stoneLoopSoundId = 0
            if (streamId != 0) {
                runCatching {
                    soundPool.setVolume(streamId, 0f, 0f)
                    soundPool.stop(streamId)
                }
            }
        }
        soundIds.clear()
        stoneCueSoundIds.clear()
        loadedSoundIds.clear()
        lastStoneCuePlayMs.clear()
        runCatching { soundPool.release() }
    }

    private fun pauseLoopLocked() {
        val streamId = stoneLoopStreamId
        if (streamId != 0 && !stoneLoopPaused) {
            runCatching {
                soundPool.setVolume(streamId, 0f, 0f)
                soundPool.pause(streamId)
            }
            stoneLoopPaused = true
            lastAppliedVolume = 0f
        }
    }

    private fun prepareAudioAssets() {
        // Delete obsolete cached procedural stone directories from previous builds
        LEGACY_CACHE_DIR_NAMES.forEach { legacyName ->
            runCatching {
                val legacyDir = File(context.cacheDir, legacyName)
                if (legacyDir.exists()) {
                    legacyDir.deleteRecursively()
                }
            }
        }

        // 1. Load bundled uncompressed stone-gate WAV assets directly via AssetFileDescriptor
        loadBundledAsset(ASSET_STONE_GATE_SLIDE_LOOP)?.let { id ->
            stoneLoopSoundId = id
        }

        loadBundledAsset(ASSET_STONE_GATE_START)?.let { id ->
            stoneCueSoundIds[StoneCeilingCue.CEILING_SLIDE_START] = id
            soundIds[RitualAudioCue.SEAL_BREAK] = id
        }

        loadBundledAsset(ASSET_STONE_GATE_SETTLE)?.let { id ->
            stoneCueSoundIds[StoneCeilingCue.CEILING_OPENED] = id
            stoneCueSoundIds[StoneCeilingCue.CEILING_CLOSED] = id
        }

        // 2. Keep festive celesta / bell ritual chimes intact for Act 2 & Act 3
        val chimeDir = File(context.cacheDir, CHIME_CACHE_DIR_NAME).apply { mkdirs() }
        val cueSpecs = mapOf(
            RitualAudioCue.HAT_SNAP_CHIME to listOf(
                NoteSpec(523.25, 0.00, 0.55, 0.28),
                NoteSpec(659.25, 0.06, 0.60, 0.28),
                NoteSpec(783.99, 0.12, 0.72, 0.28),
                NoteSpec(1046.50, 0.18, 0.95, 0.30),
                NoteSpec(1318.51, 0.26, 1.10, 0.24)
            ),
            RitualAudioCue.SKY_THEME_CHIME to listOf(
                NoteSpec(523.25, 0.0, 0.65, 0.32),
                NoteSpec(659.25, 0.07, 0.75, 0.28),
                NoteSpec(987.77, 0.14, 0.9, 0.22)
            ),
            RitualAudioCue.STAR_DESCENT_START to listOf(
                NoteSpec(783.99, 0.0, 0.6, 0.26),
                NoteSpec(1046.50, 0.10, 0.8, 0.26),
                NoteSpec(1318.51, 0.22, 1.0, 0.24)
            ),
            RitualAudioCue.STAR_LANDED to listOf(
                NoteSpec(261.63, 0.0, 1.1, 0.38),
                NoteSpec(523.25, 0.0, 1.0, 0.34),
                NoteSpec(783.99, 0.05, 1.1, 0.30)
            ),
            RitualAudioCue.TRUNK_SPROUT to listOf(
                NoteSpec(329.63, 0.0, 0.55, 0.32),
                NoteSpec(493.88, 0.06, 0.65, 0.26)
            ),
            RitualAudioCue.TIER_UNFOLD to listOf(
                NoteSpec(587.33, 0.0, 0.50, 0.28),
                NoteSpec(880.0, 0.06, 0.60, 0.24)
            ),
            RitualAudioCue.ORNAMENTS_SPARKLE to listOf(
                NoteSpec(1046.50, 0.0, 0.45, 0.22),
                NoteSpec(1318.51, 0.06, 0.50, 0.22),
                NoteSpec(1567.98, 0.12, 0.65, 0.20)
            ),
            RitualAudioCue.TOPPER_FINALE to listOf(
                NoteSpec(523.25, 0.0, 1.4, 0.30),
                NoteSpec(659.25, 0.08, 1.4, 0.28),
                NoteSpec(783.99, 0.16, 1.5, 0.28),
                NoteSpec(1046.50, 0.24, 1.7, 0.32),
                NoteSpec(1567.98, 0.34, 1.8, 0.22)
            ),
            RitualAudioCue.TREE_THEME_CHIME to listOf(
                NoteSpec(659.25, 0.0, 0.55, 0.28),
                NoteSpec(987.77, 0.08, 0.70, 0.26)
            ),
            RitualAudioCue.SNOW_FLURRY_WHOOSH to listOf(
                NoteSpec(1174.66, 0.0, 0.45, 0.18),
                NoteSpec(1479.98, 0.08, 0.55, 0.16),
                NoteSpec(1760.00, 0.16, 0.65, 0.14)
            ),
            RitualAudioCue.RETICLE_READY to listOf(
                NoteSpec(659.25, 0.0, 0.55, 0.24),
                NoteSpec(987.77, 0.10, 0.72, 0.24),
                NoteSpec(1318.51, 0.20, 0.85, 0.18)
            ),
            RitualAudioCue.TREE_PLACED to listOf(
                NoteSpec(392.00, 0.0, 0.75, 0.30),
                NoteSpec(523.25, 0.06, 0.85, 0.28),
                NoteSpec(783.99, 0.13, 0.95, 0.26)
            ),
            RitualAudioCue.SANTA_BLESSING to listOf(
                NoteSpec(523.25, 0.0, 0.90, 0.26),
                NoteSpec(659.25, 0.11, 0.95, 0.26),
                NoteSpec(783.99, 0.22, 1.05, 0.24),
                NoteSpec(987.77, 0.34, 1.25, 0.22)
            ),
            RitualAudioCue.GIFT_APPEARED to listOf(
                NoteSpec(880.00, 0.0, 0.50, 0.24),
                NoteSpec(1174.66, 0.09, 0.62, 0.24),
                NoteSpec(1318.51, 0.18, 0.78, 0.22),
                NoteSpec(1760.00, 0.28, 0.95, 0.18)
            ),
            RitualAudioCue.GIFT_OPENED to listOf(
                NoteSpec(523.25, 0.0, 1.35, 0.30),
                NoteSpec(659.25, 0.07, 1.35, 0.28),
                NoteSpec(783.99, 0.14, 1.45, 0.28),
                NoteSpec(1046.50, 0.22, 1.60, 0.32),
                NoteSpec(1318.51, 0.30, 1.70, 0.26),
                NoteSpec(1567.98, 0.40, 1.90, 0.24)
            ),
            RitualAudioCue.HEADSET_SPIN_CHIME to listOf(
                NoteSpec(1046.50, 0.0, 0.35, 0.22),
                NoteSpec(1567.98, 0.06, 0.48, 0.20)
            )
        )

        cueSpecs.forEach { (cue, notes) ->
            if (released) return
            runCatching {
                val wavFile = File(chimeDir, "${cue.name.lowercase()}.wav")
                if (!wavFile.exists() || wavFile.length() < MIN_VALID_WAV_BYTES) {
                    val pcm = synthesizeCelestaPcm(notes, CHIME_SAMPLE_RATE)
                    writeMonoPcm16Wav(wavFile, pcm, CHIME_SAMPLE_RATE)
                }
                val id = soundPool.load(wavFile.absolutePath, 1)
                if (id > 0) {
                    soundIds[cue] = id
                }
            }.onFailure { error ->
                Log.w(TAG, "Skipping audio cue $cue: ${error.message}")
            }
        }
    }

    private fun loadBundledAsset(assetPath: String): Int? {
        if (released) return null
        return runCatching {
            context.assets.openFd(assetPath).use { afd ->
                soundPool.load(afd, 1)
            }
        }.onFailure { error ->
            Log.w(TAG, "Failed to load bundled audio asset $assetPath: ${error.message}")
        }.getOrNull()?.takeIf { it > 0 }
    }

    private data class NoteSpec(
        val freqHz: Double,
        val startSec: Double,
        val durationSec: Double,
        val gain: Double
    )

    companion object {
        private const val TAG = "HolidaySoundEngine"
        private const val CHIME_CACHE_DIR_NAME = "holiday_sfx_chimes_v1"
        private const val MIN_VALID_WAV_BYTES = 128L

        val LEGACY_CACHE_DIR_NAMES: List<String> = listOf(
            "holiday_sfx_v2_stone",
            "holiday_sfx_v3_stone_gate"
        )

        const val ASSET_STONE_GATE_SLIDE_LOOP = "audio/stone_gate_slide_loop.wav"
        const val ASSET_STONE_GATE_START = "audio/stone_gate_start.wav"
        const val ASSET_STONE_GATE_SETTLE = "audio/stone_gate_settle.wav"

        const val STONE_SAMPLE_RATE = 44100
        const val STONE_CHANNEL_COUNT = 2
        const val STONE_BITS_PER_SAMPLE = 16
        private const val CHIME_SAMPLE_RATE = 22050

        const val STATIONARY_SPEED_THRESHOLD = 0.005f
        const val MIN_STONE_PLAYBACK_RATE = 0.90f
        const val MAX_STONE_PLAYBACK_RATE = 1.06f
        private const val MIN_ACTIVE_STONE_VOLUME = 0.10f
        private const val MAX_ACTIVE_STONE_VOLUME = 0.95f
        private const val SILENCE_VOLUME_EPSILON = 0.004f

        private const val NOMINAL_FRAME_DT_SECONDS = 1f / 60f
        private const val STONE_ATTACK_TAU_SECONDS = 0.045f
        private const val STONE_RELEASE_TAU_SECONDS = 0.095f
        private const val STONE_RATE_TAU_SECONDS = 0.08f
        private const val JNI_UPDATE_MIN_INTERVAL_NANOS = 30_000_000L
        private const val VOLUME_UPDATE_DELTA_THRESHOLD = 0.015f
        private const val RATE_UPDATE_DELTA_THRESHOLD = 0.01f
        private const val STONE_CUE_DEBOUNCE_MS = 400L

        private const val ONE_SHOT_PRIORITY = 1
        private const val STONE_THUD_PRIORITY = 2
        private const val STONE_LOOP_PRIORITY = 3

        /**
         * Pure modulation mapping from real-time ceiling opening progress and slide speed
         * (normalized ceiling units per second) to looping stone stream volume and playback rate.
         *
         * - Stationary (`slideSpeed < 0.005f`) or disabled -> `volume = 0f`, `isActive = false`.
         * - Active sliding -> volume rises monotonically with slide speed and gently swells as
         *   the ceiling opens wider, while playback rate stays tightly bounded in `0.90f..1.06f`
         *   so the deep 60 Hz monumental timbre stays rich without pitch warping.
         */
        fun computeStoneSlideAudioParams(
            openProgress: Float,
            slideSpeed: Float,
            enabled: Boolean
        ): StoneSlideAudioParams {
            if (!enabled || !slideSpeed.isFinite() || !openProgress.isFinite()) {
                return StoneSlideAudioParams(
                    volume = 0f,
                    playbackRate = MIN_STONE_PLAYBACK_RATE,
                    isActive = false
                )
            }
            val speed = abs(slideSpeed)
            if (speed < STATIONARY_SPEED_THRESHOLD) {
                return StoneSlideAudioParams(
                    volume = 0f,
                    playbackRate = MIN_STONE_PLAYBACK_RATE,
                    isActive = false
                )
            }

            val open = openProgress.coerceIn(0f, 1f)
            val effectiveSpeed = (speed - STATIONARY_SPEED_THRESHOLD).coerceAtLeast(0f)
            // Strictly monotonic compressive curve: gentle drags carry tangible weight immediately
            val speedCurve = (effectiveSpeed / (effectiveSpeed + 0.22f))
                .toDouble()
                .pow(0.62)
                .toFloat()
                .coerceIn(0f, 1f)

            val openSwell = 0.78f + 0.22f * open
            val baseVolume = MIN_ACTIVE_STONE_VOLUME +
                (MAX_ACTIVE_STONE_VOLUME - MIN_ACTIVE_STONE_VOLUME) * speedCurve
            val volume = (baseVolume * openSwell).coerceIn(0f, MAX_ACTIVE_STONE_VOLUME)

            val rateBlend = (0.80f * speedCurve + 0.20f * open).coerceIn(0f, 1f)
            val playbackRate = (
                MIN_STONE_PLAYBACK_RATE +
                    (MAX_STONE_PLAYBACK_RATE - MIN_STONE_PLAYBACK_RATE) * rateBlend
                ).coerceIn(MIN_STONE_PLAYBACK_RATE, MAX_STONE_PLAYBACK_RATE)

            return StoneSlideAudioParams(
                volume = volume,
                playbackRate = playbackRate,
                isActive = true
            )
        }

        private fun synthesizeCelestaPcm(notes: List<NoteSpec>, sampleRate: Int): ShortArray {
            val totalSeconds = notes.maxOf { it.startSec + it.durationSec } + 0.08
            val sampleCount = (totalSeconds * sampleRate).toInt().coerceAtLeast(1)
            val pcm = ShortArray(sampleCount)

            for (i in 0 until sampleCount) {
                val t = i.toDouble() / sampleRate
                var mix = 0.0
                for (note in notes) {
                    val localT = t - note.startSec
                    if (localT >= 0.0 && localT <= note.durationSec) {
                        val attack = (localT / 0.012).coerceAtMost(1.0)
                        val decay = exp(-localT * (4.2 / note.durationSec))
                        val env = attack * decay
                        val f = note.freqHz
                        val wave = sin(2.0 * PI * f * localT) +
                            0.32 * sin(2.0 * PI * f * 2.0 * localT) * exp(-localT * 3.0) +
                            0.12 * sin(2.0 * PI * f * 3.0 * localT) * exp(-localT * 5.0)
                        mix += wave * env * note.gain
                    }
                }
                val clamped = mix.coerceIn(-0.95, 0.95)
                pcm[i] = (clamped * Short.MAX_VALUE).toInt().toShort()
            }
            return pcm
        }

        private fun writeMonoPcm16Wav(file: File, pcm: ShortArray, sampleRate: Int) {
            val dataBytes = pcm.size * 2
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
                put("RIFF".toByteArray(Charsets.US_ASCII))
                putInt(36 + dataBytes)
                put("WAVE".toByteArray(Charsets.US_ASCII))
                put("fmt ".toByteArray(Charsets.US_ASCII))
                putInt(16)
                putShort(1) // PCM
                putShort(1) // Mono
                putInt(sampleRate)
                putInt(sampleRate * 2)
                putShort(2)
                putShort(16)
                put("data".toByteArray(Charsets.US_ASCII))
                putInt(dataBytes)
            }.array()

            val body = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
            pcm.forEach { body.putShort(it) }

            FileOutputStream(file).use { out ->
                out.write(header)
                out.write(body.array())
            }
        }
    }
}
