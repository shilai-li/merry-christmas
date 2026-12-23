package com.merrychristmas.spatial.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import com.merrychristmas.spatial.model.BalloonGuideStage
import com.merrychristmas.spatial.model.BalloonGuideState
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text

/**
 * Authored Compose panel dimensions for the Chinese-only Cloud Crystal balloon guide and
 * roof-opening directional sign.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object IntroPromptMetrics {
    val PanelWidthDp = 380.dp
    val PanelHeightDp = 78.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.44f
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
 * Chinese-only Cloud Crystal guide sign:
 * 1. On launch: instructs the user to look at the balloons around the room and pinch-click with their finger.
 * 2. Final batch: guides the user up toward the roof opening side where the last balloons appear.
 * 3. After all balloons are cracked: points directly up to the starting roof opening side so the user sees the full sky reveal.
 */
@Composable
fun IntroPromptPanel() {
    val guideState by ControlPanelStateHolder.guideState.collectAsState()
    val uiState by ControlPanelStateHolder.uiState.collectAsState()
    PicoTheme {
        IntroPromptView(
            guideState = guideState,
            visible = guideState.stage != BalloonGuideStage.HIDDEN && !uiState.hudHidden
        )
    }
}

@Composable
fun IntroPromptView(
    guideState: BalloonGuideState,
    visible: Boolean = true,
    modifier: Modifier = Modifier
) {
    if (!visible || guideState.stage == BalloonGuideStage.HIDDEN) {
        Box(modifier = modifier.fillMaxSize().background(Color.Transparent))
        return
    }

    val isRoofSign = guideState.stage == BalloonGuideStage.LOOK_UP_ROOF_OPENING

    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(IntroPromptMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        if (isRoofSign) {
            Row(
                modifier = Modifier.padding(horizontal = 24.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                ArrowUpGlyph(
                    tint = CloudCrystalTokens.PicoBlue,
                    size = 26.dp
                )
                Text(
                    text = "看这里",
                    color = CloudCrystalTokens.PicoBlue,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1
                )
            }
        } else {
            Row(
                modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                SparkleGlyph(
                    tint = CloudCrystalTokens.PicoBlue,
                    size = 20.dp
                )
                Column(
                    verticalArrangement = Arrangement.spacedBy(2.dp),
                    horizontalAlignment = Alignment.Start
                ) {
                    Text(
                        text = "注视气球，用手指捏合点击戳破",
                        color = CloudCrystalTokens.InkPrimary,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1
                    )
                    Text(
                        text = "环顾房间，戳破全部圣诞气球开启星空",
                        color = CloudCrystalTokens.InkSecondary,
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1
                    )
                }
            }
        }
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
                label = if (skyIsOpen) "关闭星空" else "开启星空",
                active = !skyIsOpen,
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                icon = { tint -> SparkleGlyph(tint = tint, size = 13.dp) },
                onClick = {
                    if (skyIsOpen) callbacks?.onCloseSky() else callbacks?.onOpenSky()
                }
            )
            CloudCrystalActionButton(
                label = "切换星空",
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                onClick = { callbacks?.onCycleSkyTheme() }
            )
            CloudCrystalActionButton(
                label = "漫天飞雪",
                fontSize = 13.sp,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                icon = { tint -> SnowflakeGlyph(tint = tint, size = 13.dp) },
                onClick = { callbacks?.onTriggerSnowFlurry() }
            )
            if (state.skyOnlyMode) {
                CloudCrystalActionButton(
                    label = "再来气球",
                    fontSize = 13.sp,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                    icon = { tint -> RefreshGlyph(tint = tint, size = 13.dp) },
                    onClick = { callbacks?.onRespawnBalloons() }
                )
            } else {
                CloudCrystalActionButton(
                    label = "重播体验",
                    fontSize = 13.sp,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 7.dp),
                    icon = { tint -> RefreshGlyph(tint = tint, size = 13.dp) },
                    onClick = { callbacks?.onReplayRitual() }
                )
            }
        }
    }
}
