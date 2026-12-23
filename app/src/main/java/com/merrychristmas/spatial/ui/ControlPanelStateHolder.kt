package com.merrychristmas.spatial.ui

import com.merrychristmas.spatial.model.BalloonGuideStage
import com.merrychristmas.spatial.model.BalloonGuideState
import com.merrychristmas.spatial.model.RitualUiState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Discrete state bridge between `DefaultStage` (`HomeStage`) and the floating Cloud Crystal
 * diegetic `AttachmentPanel` composables (`IntroPromptPanel`, `ReticlePromptPanel`, and
 * `TreeShowcaseDockPanel`).
 *
 * Only emits when discrete phase/visibility fields actually change, preventing per-frame Compose
 * recomposition during 60/90 Hz animations.
 */
object ControlPanelStateHolder {
    private val _uiState = MutableStateFlow(RitualUiState())
    val uiState: StateFlow<RitualUiState> = _uiState.asStateFlow()

    private val _guideState = MutableStateFlow(BalloonGuideState())
    val guideState: StateFlow<BalloonGuideState> = _guideState.asStateFlow()

    @Volatile
    var callbacks: RitualControlCallbacks? = null

    fun publish(state: RitualUiState) {
        val current = _uiState.value
        if (hasDiscretePanelChange(current, state)) {
            _uiState.value = state
        }
    }

    fun publishGuide(stage: BalloonGuideStage, remainingInBatch: Int) {
        val safeRemaining = remainingInBatch.coerceAtLeast(0)
        val current = _guideState.value
        if (current.stage != stage || current.remainingInBatch != safeRemaining) {
            _guideState.value = BalloonGuideState(
                stage = stage,
                remainingInBatch = safeRemaining
            )
        }
    }

    /**
     * Ignores high-frequency continuous animation floats (`snowSwell`, `reticleRevealAlpha`,
     * `ceilingOpenProgress`, `treeGrowthProgress`, `starDescentProgress`, `snowFlurryIntensity`)
     * so 60/90 Hz updates never trigger redundant Compose panel recompositions.
     */
    internal fun hasDiscretePanelChange(current: RitualUiState, next: RitualUiState): Boolean {
        return current.skyOnlyMode != next.skyOnlyMode ||
            current.phase != next.phase ||
            current.act != next.act ||
            current.introPromptVisible != next.introPromptVisible ||
            (current.ceilingOpenProgress >= 0.5f) != (next.ceilingOpenProgress >= 0.5f) ||
            current.skyTheme != next.skyTheme ||
            current.treeTheme != next.treeTheme ||
            current.treePlaced != next.treePlaced ||
            current.treeShowcaseReady != next.treeShowcaseReady ||
            current.constellationsEnabled != next.constellationsEnabled ||
            current.snowEnabled != next.snowEnabled ||
            current.audioEnabled != next.audioEnabled ||
            current.hudHidden != next.hudHidden ||
            current.spatialDataPermissionGranted != next.spatialDataPermissionGranted
    }

    fun clearCallbacks(owner: RitualControlCallbacks) {
        if (callbacks === owner) {
            callbacks = null
        }
    }
}
