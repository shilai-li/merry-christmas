package com.merrychristmas.spatial.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.SoundPool
import android.util.Log
import com.merrychristmas.spatial.model.RitualAudioCue
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

/**
 * Lightweight, zero-external-asset festive chime engine backed by a single persistent [SoundPool].
 *
 * Using [SoundPool] for short musical cues avoids per-event native `AudioTrack` lifecycle stalls
 * on PICO OS 6 (keeping frame pacing smooth at 72/90 Hz). All harmonic bell / celesta tones are
 * synthesized once off the main thread into app cache WAV files.
 */
class HolidaySoundEngine(
    private val context: Context,
    scope: CoroutineScope
) {
    private val soundPool: SoundPool = SoundPool.Builder()
        .setMaxStreams(6)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
        )
        .build()

    private val soundIds = ConcurrentHashMap<RitualAudioCue, Int>()
    @Volatile
    private var released: Boolean = false
    @Volatile
    var enabled: Boolean = true

    init {
        scope.launch(Dispatchers.IO) {
            prepareSynthesizedCues()
        }
    }

    fun play(cue: RitualAudioCue) {
        if (!enabled || released) return
        val soundId = soundIds[cue] ?: return
        val volume = when (cue) {
            RitualAudioCue.TOPPER_FINALE -> 0.85f
            RitualAudioCue.STAR_LANDED -> 0.78f
            RitualAudioCue.SEAL_BREAK -> 0.60f
            RitualAudioCue.SNOW_FLURRY_WHOOSH -> 0.45f
            else -> 0.65f
        }
        runCatching {
            soundPool.play(soundId, volume, volume, 1, 0, 1.0f)
        }
    }

    fun release() {
        if (released) return
        released = true
        soundIds.clear()
        runCatching { soundPool.release() }
    }

    private fun prepareSynthesizedCues() {
        val dir = File(context.cacheDir, "holiday_sfx").apply { mkdirs() }
        val cueSpecs = mapOf(
            RitualAudioCue.SEAL_BREAK to listOf(NoteSpec(392.0, 0.0, 0.7, 0.35), NoteSpec(587.33, 0.08, 0.9, 0.28)),
            RitualAudioCue.SKY_THEME_CHIME to listOf(NoteSpec(523.25, 0.0, 0.65, 0.32), NoteSpec(659.25, 0.07, 0.75, 0.28), NoteSpec(987.77, 0.14, 0.9, 0.22)),
            RitualAudioCue.STAR_DESCENT_START to listOf(NoteSpec(783.99, 0.0, 0.6, 0.26), NoteSpec(1046.50, 0.10, 0.8, 0.26), NoteSpec(1318.51, 0.22, 1.0, 0.24)),
            RitualAudioCue.STAR_LANDED to listOf(NoteSpec(261.63, 0.0, 1.1, 0.38), NoteSpec(523.25, 0.0, 1.0, 0.34), NoteSpec(783.99, 0.05, 1.1, 0.30)),
            RitualAudioCue.TRUNK_SPROUT to listOf(NoteSpec(329.63, 0.0, 0.55, 0.32), NoteSpec(493.88, 0.06, 0.65, 0.26)),
            RitualAudioCue.TIER_UNFOLD to listOf(NoteSpec(587.33, 0.0, 0.50, 0.28), NoteSpec(880.0, 0.06, 0.60, 0.24)),
            RitualAudioCue.ORNAMENTS_SPARKLE to listOf(NoteSpec(1046.50, 0.0, 0.45, 0.22), NoteSpec(1318.51, 0.06, 0.50, 0.22), NoteSpec(1567.98, 0.12, 0.65, 0.20)),
            RitualAudioCue.TOPPER_FINALE to listOf(
                NoteSpec(523.25, 0.0, 1.4, 0.30),
                NoteSpec(659.25, 0.08, 1.4, 0.28),
                NoteSpec(783.99, 0.16, 1.5, 0.28),
                NoteSpec(1046.50, 0.24, 1.7, 0.32),
                NoteSpec(1567.98, 0.34, 1.8, 0.22)
            ),
            RitualAudioCue.TREE_THEME_CHIME to listOf(NoteSpec(659.25, 0.0, 0.55, 0.28), NoteSpec(987.77, 0.08, 0.70, 0.26)),
            RitualAudioCue.SNOW_FLURRY_WHOOSH to listOf(NoteSpec(1174.66, 0.0, 0.45, 0.18), NoteSpec(1479.98, 0.08, 0.55, 0.16), NoteSpec(1760.00, 0.16, 0.65, 0.14))
        )

        cueSpecs.forEach { (cue, notes) ->
            if (released) return
            runCatching {
                val wavFile = File(dir, "${cue.name.lowercase()}.wav")
                if (!wavFile.exists() || wavFile.length() < 128L) {
                    writeCelestaWav(wavFile, notes)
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

    private fun writeCelestaWav(file: File, notes: List<NoteSpec>) {
        val sampleRate = 22050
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
                    // Warm celesta/bell harmonic stack (fundamental + 2nd + soft 3rd shimmer)
                    val wave = sin(2.0 * PI * f * localT) +
                        0.32 * sin(2.0 * PI * f * 2.0 * localT) * exp(-localT * 3.0) +
                        0.12 * sin(2.0 * PI * f * 3.0 * localT) * exp(-localT * 5.0)
                    mix += wave * env * note.gain
                }
            }
            val clamped = mix.coerceIn(-0.95, 0.95)
            pcm[i] = (clamped * Short.MAX_VALUE).toInt().toShort()
        }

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

    private data class NoteSpec(
        val freqHz: Double,
        val startSec: Double,
        val durationSec: Double,
        val gain: Double
    )

    companion object {
        private const val TAG = "HolidaySoundEngine"
    }
}
