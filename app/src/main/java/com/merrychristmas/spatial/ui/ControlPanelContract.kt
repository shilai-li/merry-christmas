package com.merrychristmas.spatial.ui

/**
 * User actions emitted by the compact floating PICO OS 6.3 Cloud Crystal diegetic pills
 * (intro prompt, floor reticle prompt, and tree showcase dock).
 *
 * All UI in this package uses PICO SpatialUI (`com.pico.spatial.ui.design.*`) inside
 * `PicoTheme` — never Android Material/Material3.
 */
interface RitualControlCallbacks {
    fun onOpenSky()
    fun onCloseSky()
    fun onConfirmTreePlacement()
    fun onCycleSkyTheme()
    fun onTriggerSnowFlurry()
    fun onRespawnBalloons()
    fun onReplayRitual()
}
