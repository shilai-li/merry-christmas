package com.merrychristmas.spatial.ui

import com.merrychristmas.spatial.model.RitualUiState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.TreeTheme

/**
 * User actions emitted by the compact hideable 2D SpatialUI (`Planar`) control panel.
 *
 * All 2D UI in this package must use PICO SpatialUI (`com.pico.spatial.ui.design.*`) inside
 * `PicoTheme` — never Android Material/Material3.
 */
interface RitualControlCallbacks {
    fun onCeilingOpenChanged(progress: Float)
    fun onSelectSkyTheme(theme: SkyTheme)
    fun onSelectTreeTheme(theme: TreeTheme)
    fun onCeilingHeightOverrideChanged(heightMeters: Float)
    fun onRefreshRoomCapture()
    fun onTreeDistanceChanged(distanceMeters: Float)
    fun onToggleSnow(enabled: Boolean)
    fun onToggleStarlightShafts(enabled: Boolean)
    fun onToggleSeamGuide(visible: Boolean)
    fun onToggleAudio(enabled: Boolean)
    fun onToggleHudHidden(hidden: Boolean)
    fun onTriggerSnowFlurry()
    fun onReplayTreeGrowth()
    fun onReplayRitual()
}

/**
 * Snapshot + callbacks bundle passed into the SpatialUI control panel Composable.
 */
data class ControlPanelBindings(
    val state: RitualUiState,
    val callbacks: RitualControlCallbacks
)
