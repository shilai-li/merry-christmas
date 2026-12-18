package com.merrychristmas.spatial

import com.merrychristmas.spatial.audio.HolidaySoundEngine
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HolidaySoundEngineTest {

    private data class ParsedWav(
        val audioFormat: Int,
        val channels: Int,
        val sampleRate: Int,
        val bitsPerSample: Int,
        val frames: Int,
        val interleavedPcm: ShortArray
    ) {
        val durationSeconds: Double get() = frames.toDouble() / sampleRate.toDouble()

        fun monoDownmix(): ShortArray {
            if (channels == 1) return interleavedPcm
            return ShortArray(frames) { frame ->
                var sum = 0
                val base = frame * channels
                for (ch in 0 until channels) {
                    sum += interleavedPcm[base + ch].toInt()
                }
                (sum / channels).toShort()
            }
        }
    }

    @Test
    fun bundledStoneGateWavAssets_existParseCleanlyHaveMonumentalSub160HzEnergyAndZeroClipping() {
        val assetPaths = listOf(
            HolidaySoundEngine.ASSET_STONE_GATE_SLIDE_LOOP,
            HolidaySoundEngine.ASSET_STONE_GATE_START,
            HolidaySoundEngine.ASSET_STONE_GATE_SETTLE
        )

        for (assetPath in assetPaths) {
            val file = resolveAssetFile(assetPath)
            assertTrue("Expected runtime WAV asset to exist: ${file.absolutePath}", file.isFile)
            assertTrue("WAV asset must stay well under SoundPool 1 MB buffer limit", file.length() < 950_000L)

            val wav = parsePcm16Wav(file)
            assertEquals("WAV $assetPath must be uncompressed PCM (format 1)", 1, wav.audioFormat)
            assertEquals("WAV $assetPath must be 44.1 kHz", HolidaySoundEngine.STONE_SAMPLE_RATE, wav.sampleRate)
            assertEquals("WAV $assetPath must be stereo", HolidaySoundEngine.STONE_CHANNEL_COUNT, wav.channels)
            assertEquals("WAV $assetPath must be 16-bit", HolidaySoundEngine.STONE_BITS_PER_SAMPLE, wav.bitsPerSample)
            assertTrue("WAV $assetPath must be non-empty", wav.frames > 0)

            // Zero hard clipping across all stereo samples
            val peak = peakNormalized(wav.interleavedPcm)
            assertTrue("WAV $assetPath must not clip (peak=$peak)", peak in 0.12..0.95)
            assertTrue(
                "WAV $assetPath must not hit Short.MAX_VALUE / Short.MIN_VALUE",
                wav.interleavedPcm.none { it == Short.MAX_VALUE || it == Short.MIN_VALUE }
            )

            // Strong monumental sub-160 Hz energy matching candidate 08_pillow_match_deeper.wav
            val mono = wav.monoDownmix()
            val psd = computeWelchPsd(mono, fftSize = 4096)
            val binHz = wav.sampleRate.toDouble() / 4096.0
            val totalEnergy = bandEnergy(psd, binHz, 20.0, 20000.0)
            val sub160Share = bandEnergy(psd, binHz, 20.0, 160.0) / totalEnergy
            assertTrue(
                "WAV $assetPath must preserve candidate 08 deep sub-160 Hz energy (> 80%), got ${sub160Share * 100}%",
                sub160Share > 0.80
            )
        }
    }

    @Test
    fun stoneGateSlideLoopWav_hasSeamlessClickFreeLoopBoundaryAndEvenSustain() {
        val wav = parsePcm16Wav(resolveAssetFile(HolidaySoundEngine.ASSET_STONE_GATE_SLIDE_LOOP))
        assertTrue(
            "Loop duration should be ~2.8 s (2.4..3.2 s), got ${wav.durationSeconds}s",
            wav.durationSeconds in 2.4..3.2
        )

        // Check per-channel wrap continuity between last frame and first frame (zero-click seam)
        var maxSeamJump = 0.0
        val lastBase = (wav.frames - 1) * wav.channels
        for (ch in 0 until wav.channels) {
            val firstSample = wav.interleavedPcm[ch].toInt()
            val lastSample = wav.interleavedPcm[lastBase + ch].toInt()
            val jump = abs(firstSample - lastSample) / Short.MAX_VALUE.toDouble()
            if (jump > maxSeamJump) maxSeamJump = jump
        }
        assertTrue("Loop wrap seam jump must be tiny (< 0.02), got $maxSeamJump", maxSeamJump < 0.02)

        // Check even loudness across crossfade head, middle, and tail (no loudness dip)
        val mono = wav.monoDownmix()
        val windowLen = (0.35 * wav.sampleRate).toInt()
        val headRms = rmsNormalized(mono, 0, windowLen)
        val midRms = rmsNormalized(mono, mono.size / 2 - windowLen / 2, mono.size / 2 + windowLen / 2)
        val tailRms = rmsNormalized(mono, mono.size - windowLen, mono.size)
        assertTrue("Head crossfade RMS ($headRms) must stay substantial", headRms > 0.10)
        assertTrue("Mid sustain RMS ($midRms) must stay substantial", midRms > 0.12)
        assertTrue("Tail RMS ($tailRms) must stay substantial", tailRms > 0.12)
    }

    @Test
    fun stoneGateStartAndSettleWavs_haveCleanFadeBoundariesAndNaturalDecay() {
        val startWav = parsePcm16Wav(resolveAssetFile(HolidaySoundEngine.ASSET_STONE_GATE_START))
        assertTrue(
            "Start cue duration should be ~0.85 s (0.70..1.00 s), got ${startWav.durationSeconds}s",
            startWav.durationSeconds in 0.70..1.00
        )
        assertZeroBoundarySamples(startWav, "stone_gate_start.wav")
        val startMono = startWav.monoDownmix()
        val startBodyRms = rmsNormalized(startMono, (0.20 * startWav.sampleRate).toInt(), (0.60 * startWav.sampleRate).toInt())
        val startTailRms = rmsNormalized(startMono, startMono.size - (0.06 * startWav.sampleRate).toInt(), startMono.size)
        assertTrue("Start body RMS ($startBodyRms) must exceed faded tail ($startTailRms)", startBodyRms > startTailRms * 3.0)
        assertTrue("Start tail must fade smoothly near zero ($startTailRms)", startTailRms < 0.015)

        val settleWav = parsePcm16Wav(resolveAssetFile(HolidaySoundEngine.ASSET_STONE_GATE_SETTLE))
        assertTrue(
            "Settle cue duration should be ~1.25 s (1.05..1.40 s), got ${settleWav.durationSeconds}s",
            settleWav.durationSeconds in 1.05..1.40
        )
        assertZeroBoundarySamples(settleWav, "stone_gate_settle.wav")
        val settleMono = settleWav.monoDownmix()
        val settleImpactRms = rmsNormalized(settleMono, (0.10 * settleWav.sampleRate).toInt(), (0.55 * settleWav.sampleRate).toInt())
        val settleTailRms = rmsNormalized(settleMono, settleMono.size - (0.12 * settleWav.sampleRate).toInt(), settleMono.size)
        assertTrue("Settle body RMS ($settleImpactRms) must exceed decayed tail ($settleTailRms)", settleImpactRms > settleTailRms * 5.0)
        assertTrue("Settle tail must decay smoothly near silence ($settleTailRms)", settleTailRms < 0.015)
    }

    @Test
    fun balloonPopWav_existsParsesCleanlyHasCrispPopTransientAndDecaysCleanly() {
        val file = resolveAssetFile(HolidaySoundEngine.ASSET_BALLOON_POP)
        assertTrue("Expected balloon_pop.wav to exist: ${file.absolutePath}", file.isFile)
        assertTrue("balloon_pop.wav must stay well under SoundPool 1 MB limit", file.length() < 250_000L)

        val wav = parsePcm16Wav(file)
        assertEquals(1, wav.audioFormat)
        assertEquals(HolidaySoundEngine.STONE_SAMPLE_RATE, wav.sampleRate)
        assertEquals(HolidaySoundEngine.STONE_CHANNEL_COUNT, wav.channels)
        assertEquals(HolidaySoundEngine.STONE_BITS_PER_SAMPLE, wav.bitsPerSample)
        assertTrue("Expected crisp pop duration (0.25..0.60 s), got ${wav.durationSeconds}s", wav.durationSeconds in 0.25..0.60)
        assertZeroBoundarySamples(wav, "balloon_pop.wav")

        val peak = peakNormalized(wav.interleavedPcm)
        assertTrue("balloon_pop.wav must be punchy without clipping (peak=$peak)", peak in 0.65..0.95)
        assertTrue(wav.interleavedPcm.none { it == Short.MAX_VALUE || it == Short.MIN_VALUE })

        val mono = wav.monoDownmix()
        val burstRms = rmsNormalized(mono, 0, (0.030 * wav.sampleRate).toInt())
        val tailRms = rmsNormalized(mono, mono.size - (0.050 * wav.sampleRate).toInt(), mono.size)
        assertTrue("Pop burst RMS ($burstRms) must far exceed tail ($tailRms)", burstRms > tailRms * 15.0)
        assertTrue("Pop tail must decay smoothly near silence ($tailRms)", tailRms < 0.01)
    }

    @Test
    fun computeStoneSlideAudioParams_zeroWhenStationaryOrDisabled() {
        val disabled = HolidaySoundEngine.computeStoneSlideAudioParams(
            openProgress = 0.5f,
            slideSpeed = 0.65f,
            enabled = false
        )
        assertEquals(0f, disabled.volume, 0.0001f)
        assertFalse(disabled.isActive)

        val stationaryZero = HolidaySoundEngine.computeStoneSlideAudioParams(
            openProgress = 0.4f,
            slideSpeed = 0f,
            enabled = true
        )
        assertEquals(0f, stationaryZero.volume, 0.0001f)
        assertFalse(stationaryZero.isActive)

        val belowThreshold = HolidaySoundEngine.computeStoneSlideAudioParams(
            openProgress = 0.4f,
            slideSpeed = 0.0049f,
            enabled = true
        )
        assertEquals(0f, belowThreshold.volume, 0.0001f)
        assertFalse(belowThreshold.isActive)

        val negativeBelowThreshold = HolidaySoundEngine.computeStoneSlideAudioParams(
            openProgress = 0.4f,
            slideSpeed = -0.0049f,
            enabled = true
        )
        assertEquals(0f, negativeBelowThreshold.volume, 0.0001f)
        assertFalse(negativeBelowThreshold.isActive)

        val nanSpeed = HolidaySoundEngine.computeStoneSlideAudioParams(
            openProgress = 0.4f,
            slideSpeed = Float.NaN,
            enabled = true
        )
        assertEquals(0f, nanSpeed.volume, 0.0001f)
        assertFalse(nanSpeed.isActive)
    }

    @Test
    fun computeStoneSlideAudioParams_monotonicallyRisesWithSpeedAndRespectsTightRateRange() {
        assertEquals(0.90f, HolidaySoundEngine.MIN_STONE_PLAYBACK_RATE, 0.0001f)
        assertEquals(1.06f, HolidaySoundEngine.MAX_STONE_PLAYBACK_RATE, 0.0001f)
        assertTrue(HolidaySoundEngine.LEGACY_CACHE_DIR_NAMES.contains("holiday_sfx_v2_stone"))
        assertTrue(HolidaySoundEngine.LEGACY_CACHE_DIR_NAMES.contains("holiday_sfx_v3_stone_gate"))

        val speeds = listOf(0.01f, 0.05f, 0.15f, 0.35f, 0.70f, 1.40f)
        var prevVolume = 0f
        var prevRate = 0f

        for (speed in speeds) {
            val params = HolidaySoundEngine.computeStoneSlideAudioParams(
                openProgress = 0.45f,
                slideSpeed = speed,
                enabled = true
            )
            assertTrue("Expected active params for speed=$speed", params.isActive)
            assertTrue(
                "Volume should strictly increase with speed ($speed): ${params.volume} > $prevVolume",
                params.volume > prevVolume
            )
            assertTrue(
                "Playback rate should strictly increase with speed ($speed): ${params.playbackRate} > $prevRate",
                params.playbackRate > prevRate
            )
            assertTrue(
                "Playback rate must stay in [0.90, 1.06], got ${params.playbackRate}",
                params.playbackRate in HolidaySoundEngine.MIN_STONE_PLAYBACK_RATE..HolidaySoundEngine.MAX_STONE_PLAYBACK_RATE
            )
            assertTrue("Volume must stay in (0, 1], got ${params.volume}", params.volume in 0.01f..1.0f)

            // Closing velocity (negative) must produce symmetric acoustic energy and rate
            val closingParams = HolidaySoundEngine.computeStoneSlideAudioParams(
                openProgress = 0.45f,
                slideSpeed = -speed,
                enabled = true
            )
            assertEquals(params.volume, closingParams.volume, 0.0001f)
            assertEquals(params.playbackRate, closingParams.playbackRate, 0.0001f)

            prevVolume = params.volume
            prevRate = params.playbackRate
        }

        // Wider ceiling opening gently swells both gain and playback rate while staying clamped to [0.90, 1.06]
        val closedEdge = HolidaySoundEngine.computeStoneSlideAudioParams(0.05f, 0.25f, true)
        val openEdge = HolidaySoundEngine.computeStoneSlideAudioParams(0.95f, 0.25f, true)
        assertTrue(openEdge.volume > closedEdge.volume)
        assertTrue(openEdge.playbackRate > closedEdge.playbackRate)
        assertTrue(openEdge.playbackRate <= HolidaySoundEngine.MAX_STONE_PLAYBACK_RATE)
    }

    private fun resolveAssetFile(assetPath: String): File {
        val candidates = listOf(
            File("src/main/assets", assetPath),
            File("app/src/main/assets", assetPath)
        )
        return candidates.firstOrNull { it.isFile } ?: candidates.first()
    }

    private fun parsePcm16Wav(file: File): ParsedWav {
        val bytes = file.readBytes()
        assertTrue("WAV too short: ${bytes.size} bytes", bytes.size >= 44)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("RIFF", String(bytes, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(bytes, 8, 4, Charsets.US_ASCII))

        var audioFormat = -1
        var channels = -1
        var sampleRate = -1
        var bitsPerSample = -1
        var dataOffset = -1
        var dataSize = -1

        var offset = 12
        while (offset + 8 <= bytes.size) {
            val chunkId = String(bytes, offset, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(offset + 4)
            val chunkDataStart = offset + 8
            if (chunkId == "fmt ") {
                audioFormat = buf.getShort(chunkDataStart).toInt() and 0xFFFF
                channels = buf.getShort(chunkDataStart + 2).toInt() and 0xFFFF
                sampleRate = buf.getInt(chunkDataStart + 4)
                bitsPerSample = buf.getShort(chunkDataStart + 14).toInt() and 0xFFFF
            } else if (chunkId == "data") {
                dataOffset = chunkDataStart
                dataSize = chunkSize
            }
            offset = chunkDataStart + chunkSize + (chunkSize and 1)
        }

        assertTrue("Missing fmt chunk in ${file.name}", audioFormat > 0 && channels > 0 && sampleRate > 0)
        assertTrue("Missing data chunk in ${file.name}", dataOffset > 0 && dataSize > 0)
        assertTrue("Data chunk exceeds file size in ${file.name}", dataOffset + dataSize <= bytes.size)

        val totalSamples = dataSize / 2
        val pcm = ShortArray(totalSamples)
        val dataBuf = ByteBuffer.wrap(bytes, dataOffset, dataSize).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until totalSamples) {
            pcm[i] = dataBuf.short
        }
        return ParsedWav(
            audioFormat = audioFormat,
            channels = channels,
            sampleRate = sampleRate,
            bitsPerSample = bitsPerSample,
            frames = totalSamples / channels,
            interleavedPcm = pcm
        )
    }

    private fun assertZeroBoundarySamples(wav: ParsedWav, name: String) {
        val lastBase = (wav.frames - 1) * wav.channels
        for (ch in 0 until wav.channels) {
            assertTrue(
                "$name channel $ch must start smoothly near zero",
                abs(wav.interleavedPcm[ch].toInt()) < 32
            )
            assertTrue(
                "$name channel $ch must end smoothly near zero",
                abs(wav.interleavedPcm[lastBase + ch].toInt()) < 32
            )
        }
    }

    private fun peakNormalized(pcm: ShortArray): Double {
        var maxSample = 0
        for (s in pcm) {
            val a = abs(s.toInt())
            if (a > maxSample) maxSample = a
        }
        return maxSample / Short.MAX_VALUE.toDouble()
    }

    private fun rmsNormalized(pcm: ShortArray, start: Int, endExclusive: Int): Double {
        val from = start.coerceIn(0, pcm.size)
        val to = endExclusive.coerceIn(from, pcm.size)
        if (to <= from) return 0.0
        var sumSq = 0.0
        val invMax = 1.0 / Short.MAX_VALUE.toDouble()
        for (i in from until to) {
            val v = pcm[i] * invMax
            sumSq += v * v
        }
        return sqrt(sumSq / (to - from).toDouble())
    }

    private fun computeWelchPsd(pcm: ShortArray, fftSize: Int): DoubleArray {
        val hop = fftSize / 2
        val bins = fftSize / 2 + 1
        val psd = DoubleArray(bins)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        val invMax = 1.0 / Short.MAX_VALUE.toDouble()
        val window = DoubleArray(fftSize) { n ->
            0.5 * (1.0 - cos(2.0 * PI * n / (fftSize - 1).toDouble()))
        }

        var frames = 0
        var offset = 0
        while (offset + fftSize <= pcm.size) {
            for (n in 0 until fftSize) {
                re[n] = pcm[offset + n] * invMax * window[n]
                im[n] = 0.0
            }
            fftInPlace(re, im)
            for (k in 0 until bins) {
                psd[k] += re[k] * re[k] + im[k] * im[k]
            }
            frames++
            offset += hop
        }

        if (frames == 0) {
            re.fill(0.0)
            im.fill(0.0)
            val len = minOf(pcm.size, fftSize)
            for (n in 0 until len) {
                re[n] = pcm[n] * invMax * window[n]
            }
            fftInPlace(re, im)
            for (k in 0 until bins) {
                psd[k] = re[k] * re[k] + im[k] * im[k]
            }
        } else {
            val invFrames = 1.0 / frames.toDouble()
            for (k in 0 until bins) {
                psd[k] *= invFrames
            }
        }
        return psd
    }

    private fun fftInPlace(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]
                re[i] = re[j]
                re[j] = tr
                val ti = im[i]
                im[i] = im[j]
                im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len.toDouble()
            val wLenRe = cos(ang)
            val wLenIm = sin(ang)
            var i = 0
            while (i < n) {
                var wRe = 1.0
                var wIm = 0.0
                val half = len shr 1
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nextWRe = wRe * wLenRe - wIm * wLenIm
                    wIm = wRe * wLenIm + wIm * wLenRe
                    wRe = nextWRe
                }
                i += len
            }
            len = len shl 1
        }
    }

    private fun bandEnergy(psd: DoubleArray, binHz: Double, lowHz: Double, highHz: Double): Double {
        val lo = (lowHz / binHz).toInt().coerceIn(1, psd.lastIndex)
        val hi = (highHz / binHz).toInt().coerceIn(lo, psd.lastIndex)
        var sum = 0.0
        for (k in lo..hi) {
            sum += psd[k]
        }
        return sum
    }
}
