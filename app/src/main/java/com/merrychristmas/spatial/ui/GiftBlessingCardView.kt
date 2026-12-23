package com.merrychristmas.spatial.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text

/**
 * Authored Compose panel dimensions for the gentle closed-ceiling Cloud Crystal intro pill
 * visible while `ceilingOpenProgress <= 0.02f`.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object IntroPromptMetrics {
    val PanelWidthDp = 220.dp
    val PanelHeightDp = 58.dp
    val CornerRadiusDp = 29.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.28f
    const val PANEL_ID: String = "merry_christmas_intro_prompt"
}

/**
 * Authored Compose panel dimensions for the compact floating Cloud Crystal reticle placement pill.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object ReticlePromptMetrics {
    val PanelWidthDp = 310.dp
    val PanelHeightDp = 56.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.36f
    const val PANEL_ID: String = "merry_christmas_reticle_prompt"
}

/**
 * Authored Compose panel dimensions for the whisper-quiet Cloud Crystal showcase dock tucked
 * low in front of the completed Christmas tree once `treeGrowthProgress >= 0.98f`.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object TreeShowcaseDockMetrics {
    val PanelWidthDp = 510.dp
    val PanelHeightDp = 56.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.52f
    const val PANEL_ID: String = "merry_christmas_tree_showcase_dock"
}

/**
 * Gentle closed-ceiling Cloud Crystal intro pill floating ahead of the user with a subtle swipe
 * cue and an eye-focus-only `Open Sky` action.
 */
@Composable
fun IntroPromptPanel() {
    // Physical 3D hanging lamp pull-cord switch owns the closed-ceiling state cleanly with zero 2D clutter
    Box(modifier = Modifier.fillMaxSize().background(Color.Transparent))
}

@Composable
fun IntroPromptView(
    callbacks: RitualControlCallbacks?,
    visible: Boolean = true,
    modifier: Modifier = Modifier
) {
    if (!visible) {
        Box(modifier = modifier.fillMaxSize().background(Color.Transparent))
        return
    }
    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(IntroPromptMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        CloudCrystalActionButton(
            label = "Open Sky",
            active = true,
            fontSize = 14.5.sp,
            contentPadding = PaddingValues(horizontal = 22.dp, vertical = 8.dp),
            icon = { tint -> SparkleGlyph(tint = tint, size = 14.dp) },
            onClick = { callbacks?.onOpenSky() }
        )
    }
}

/**
 * Compact floating Cloud Crystal prompt anchored cleanly near the floor Tree Placement Reticle.
 * Users can tap anywhere on the glowing floor reticle OR tap the eye-focus-only `Plant Tree` button.
 */
@Composable
fun ReticlePromptPanel() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    val callbacks = ControlPanelStateHolder.callbacks
    PicoTheme {
        ReticlePromptView(
            visible = !state.skyOnlyMode &&
                state.phase == RitualPhase.CHOOSE_TREE_LOCATION &&
                !state.hudHidden,
            callbacks = callbacks
        )
    }
}

@Composable
fun ReticlePromptView(
    callbacks: RitualControlCallbacks?,
    visible: Boolean = true,
    modifier: Modifier = Modifier
) {
    if (!visible) {
        Box(modifier = modifier.fillMaxSize().background(Color.Transparent))
        return
    }
    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(ReticlePromptMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            CloudCrystalActionButton(
                label = "Plant Tree",
                active = true,
                fontSize = 14.sp,
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                icon = { tint -> TreeGlyph(tint = tint, size = 15.dp) },
                onClick = { callbacks?.onConfirmTreePlacement() }
            )
            Box(
                modifier = Modifier
                    .width(1.dp)
                    .height(22.dp)
                    .background(CloudCrystalTokens.InkHairline)
            )
            CloudCrystalActionButton(
                label = "Close Sky",
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                onClick = { callbacks?.onCloseSky() }
            )
        }
    }
}

/**
 * Whisper-quiet single translucent Cloud Crystal dock tucked low in front of the completed tree
 * with 3 crisp eye-focus-only actions: `Next Sky`, `Snow Flurry`, and `Replay`.
 */
@Composable
fun TreeShowcaseDockPanel() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    val callbacks = ControlPanelStateHolder.callbacks
    PicoTheme {
        TreeShowcaseDockView(state = state, callbacks = callbacks)
    }
}

@Composable
fun TreeShowcaseDockView(
    state: RitualUiState,
    callbacks: RitualControlCallbacks?,
    modifier: Modifier = Modifier
) {
    val skyIsOpen = state.ceilingOpenProgress >= 0.5f
    val showDock = if (state.skyOnlyMode) {
        skyIsOpen && !state.hudHidden
    } else {
        state.treeShowcaseReady && !state.hudHidden
    }
    if (!showDock) {
        Box(modifier = modifier.fillMaxSize().background(Color.Transparent))
        return
    }
    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(TreeShowcaseDockMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            CloudCrystalActionButton(
                label = if (skyIsOpen) "Close Sky" else "Open Sky",
                active = !skyIsOpen,
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                icon = { tint -> SparkleGlyph(tint = tint, size = 13.dp) },
                onClick = {
                    if (skyIsOpen) callbacks?.onCloseSky() else callbacks?.onOpenSky()
                }
            )
            CloudCrystalActionButton(
                label = "Next Sky",
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                onClick = { callbacks?.onCycleSkyTheme() }
            )
            CloudCrystalActionButton(
                label = "Snow Flurry",
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                icon = { tint -> SnowflakeGlyph(tint = tint, size = 13.dp) },
                onClick = { callbacks?.onTriggerSnowFlurry() }
            )
            if (state.skyOnlyMode) {
                CloudCrystalActionButton(
                    label = "Balloons",
                    fontSize = 13.sp,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                    icon = { tint -> RefreshGlyph(tint = tint, size = 13.dp) },
                    onClick = { callbacks?.onRespawnBalloons() }
                )
            } else {
                CloudCrystalActionButton(
                    label = "Replay",
                    fontSize = 13.sp,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                    icon = { tint -> RefreshGlyph(tint = tint, size = 13.dp) },
                    onClick = { callbacks?.onReplayRitual() }
                )
            }
        }
    }
}
