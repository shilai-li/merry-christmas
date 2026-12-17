package com.merrychristmas.spatial.ui

/**
 * User actions emitted by the compact floating PICO OS 6.3 Cloud Crystal diegetic prompt and
 * blessing/reveal cards.
 *
 * All UI in this package uses PICO SpatialUI (`com.pico.spatial.ui.design.*`) inside
 * `PicoTheme` — never Android Material/Material3.
 */
interface RitualControlCallbacks {
    fun onConfirmTreePlacement()
    fun onOpenMysteryGift()
    fun onMoveTree()
    fun onReplayRitual()
}
