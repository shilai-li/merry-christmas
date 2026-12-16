package com.merrychristmas.spatial.ui

import com.merrychristmas.spatial.model.RitualUiState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Process-scoped state bridge between `DefaultStage` (`HomeStage`) and the hideable `Form.Planar`
 * control `WindowContainer` (`ControlPanelView`).
 */
object ControlPanelStateHolder {
    const val CONTROL_PANEL_WINDOW_ID: String = "MerryChristmasControlPanel"
    const val CONTROL_PANEL_WINDOW_TAG: String = "merry_christmas_controls"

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
