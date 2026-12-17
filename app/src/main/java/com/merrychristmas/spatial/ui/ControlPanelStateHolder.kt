package com.merrychristmas.spatial.ui

import com.merrychristmas.spatial.model.RitualUiState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Discrete state bridge between `DefaultStage` (`HomeStage`) and the floating Cloud Crystal
 * diegetic `AttachmentPanel` composables (`HatPromptPanel`, `ReticlePromptPanel`, and
 * `GiftBlessingCardPanel`).
 *
 * Only emits when discrete phase/reveal fields actually change, preventing per-frame Compose
 * recomposition during 60/90 Hz animations.
 */
object ControlPanelStateHolder {
    private val _uiState = MutableStateFlow(RitualUiState())
    val uiState: StateFlow<RitualUiState> = _uiState.asStateFlow()

    @Volatile
    var callbacks: RitualControlCallbacks? = null

    fun publish(state: RitualUiState) {
        if (_uiState.value != state) {
            _uiState.value = state
        }
    }

    fun clearCallbacks(owner: RitualControlCallbacks) {
        if (callbacks === owner) {
            callbacks = null
        }
    }
}
