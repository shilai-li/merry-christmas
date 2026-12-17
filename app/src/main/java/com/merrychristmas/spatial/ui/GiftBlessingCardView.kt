package com.merrychristmas.spatial.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.merrychristmas.spatial.model.RitualPhase
import com.merrychristmas.spatial.model.RitualUiState
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text

/**
 * Authored Compose panel dimensions for the tiny floating Cloud Crystal pill beneath mini Santa
 * during [RitualPhase.PUT_ON_SANTA_HAT].
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object HatPromptMetrics {
    val PanelWidthDp = 408.dp
    val PanelHeightDp = 56.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.42f
    const val PANEL_ID: String = "merry_christmas_hat_prompt"
}

/**
 * Authored Compose panel dimensions for the compact floating Cloud Crystal reticle placement pill.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object ReticlePromptMetrics {
    val PanelWidthDp = 428.dp
    val PanelHeightDp = 96.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.48f
    const val PANEL_ID: String = "merry_christmas_reticle_prompt"
}

/**
 * Authored Compose panel dimensions for the floating Cloud Crystal Santa blessing & PICO Space Pro
 * mystery gift reveal card.
 * Scaled on the ECS entity via `LocalPhysicalLengthConverter` to [PHYSICAL_WIDTH_METERS].
 */
object GiftBlessingCardMetrics {
    val PanelWidthDp = 420.dp
    val PanelHeightDp = 148.dp
    val CornerRadiusDp = 28.dp
    const val PHYSICAL_WIDTH_METERS: Float = 0.48f
    const val PANEL_ID: String = "merry_christmas_gift_blessing_card"
}

/**
 * Compact diegetic Cloud Crystal hint pill floating neatly below mini Santa until the hat snaps on.
 */
@Composable
fun HatPromptPanel() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    PicoTheme {
        HatPromptView(visible = state.phase == RitualPhase.PUT_ON_SANTA_HAT && !state.santaHatSnapped)
    }
}

@Composable
fun HatPromptView(
    visible: Boolean = true,
    modifier: Modifier = Modifier
) {
    if (!visible) {
        Box(modifier = modifier.fillMaxSize())
        return
    }
    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(HatPromptMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            SparkleGlyph(tint = CloudCrystalTokens.PicoBlue, size = 15.dp)
            Text(
                text = "Put the hat on Santa · 给圣诞老人戴上帽子",
                color = CloudCrystalTokens.InkPrimary,
                fontSize = 13.5.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1
            )
        }
    }
}

/**
 * Compact floating Cloud Crystal prompt anchored cleanly above the floor Tree Placement Reticle.
 * Users can tap anywhere on the glowing floor reticle OR tap the eye-focus-only `Plant Here` button.
 */
@Composable
fun ReticlePromptPanel() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    val callbacks = ControlPanelStateHolder.callbacks
    PicoTheme {
        ReticlePromptView(
            visible = state.phase == RitualPhase.CHOOSE_TREE_LOCATION,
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
        Box(modifier = modifier.fillMaxSize())
        return
    }
    CloudCrystalGlassSurface(
        shape = RoundedCornerShape(ReticlePromptMetrics.CornerRadiusDp),
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 18.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(
                text = "Tap to plant a Christmas tree · 点击地面种下圣诞树",
                color = CloudCrystalTokens.InkPrimary,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.Medium,
                textAlign = TextAlign.Center,
                maxLines = 1
            )
            Box(modifier = Modifier.padding(top = 6.dp)) {
                CloudCrystalActionButton(
                    label = "Plant Here",
                    active = true,
                    fontSize = 14.sp,
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 7.dp),
                    icon = { tint -> TreeGlyph(tint = tint, size = 14.dp) },
                    onClick = { callbacks?.onConfirmTreePlacement() }
                )
            }
        }
    }
}

/**
 * Floating PICO OS 6.3 Cloud Crystal card displaying:
 * - Santa's warm bilingual blessing during [RitualPhase.SANTA_HOVER_TREE_GROW]
 * - The interactive `Open Mystery Gift` prompt during [RitualPhase.MYSTERY_GIFT_READY]
 * - The `PICO Space Pro · Merry Christmas!` reveal caption during [RitualPhase.GIFT_OPENED_PICO]
 */
@Composable
fun GiftBlessingCardPanel() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    val callbacks = ControlPanelStateHolder.callbacks
    PicoTheme {
        GiftBlessingCardView(state = state, callbacks = callbacks)
    }
}

@Composable
fun GiftBlessingCardView(
    state: RitualUiState,
    callbacks: RitualControlCallbacks?,
    modifier: Modifier = Modifier
) {
    if (state.phase != RitualPhase.SANTA_HOVER_TREE_GROW &&
        state.phase != RitualPhase.MYSTERY_GIFT_READY &&
        state.phase != RitualPhase.GIFT_OPENED_PICO
    ) {
        Box(modifier = modifier.fillMaxSize())
        return
    }

    CloudCrystalGlassSurface(
        shape = CloudCrystalTokens.DrawerCornerShape,
        modifier = modifier.fillMaxSize(),
        contentAlignment = Alignment.Center,
        useHostMaterial = true
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 22.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            when (state.phase) {
                RitualPhase.SANTA_HOVER_TREE_GROW -> {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        SparkleGlyph(tint = CloudCrystalTokens.PicoBlue, size = 18.dp)
                        Text(
                            text = "Ho Ho Ho! Merry Christmas!",
                            color = CloudCrystalTokens.InkPrimary,
                            fontSize = 17.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1
                        )
                    }
                    Box(modifier = Modifier.padding(top = 8.dp)) {
                        Text(
                            text = "圣诞快乐！愿星光与温暖常伴你和家人左右。",
                            color = CloudCrystalTokens.InkSecondary,
                            fontSize = 13.5.sp,
                            fontWeight = FontWeight.Medium,
                            textAlign = TextAlign.Center,
                            maxLines = 2
                        )
                    }
                }

                RitualPhase.MYSTERY_GIFT_READY -> {
                    Text(
                        text = "Ho Ho Ho! Merry Christmas!",
                        color = CloudCrystalTokens.InkPrimary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1
                    )
                    Text(
                        text = "圣诞快乐！愿星光与温暖常伴你和家人左右。",
                        color = CloudCrystalTokens.InkSecondary,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Medium,
                        textAlign = TextAlign.Center,
                        maxLines = 1,
                        modifier = Modifier.padding(top = 3.dp, bottom = 10.dp)
                    )
                    CloudCrystalDivider(modifier = Modifier.fillMaxWidth())
                    Box(modifier = Modifier.padding(top = 8.dp)) {
                        CloudCrystalActionButton(
                            label = "Open Mystery Gift",
                            active = true,
                            fontSize = 14.5.sp,
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                            icon = { tint -> GiftGlyph(tint = tint, size = 15.dp) },
                            onClick = { callbacks?.onOpenMysteryGift() }
                        )
                    }
                }

                RitualPhase.GIFT_OPENED_PICO -> {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        SparkleGlyph(tint = CloudCrystalTokens.PicoBlue, size = 17.dp)
                        Text(
                            text = "PICO Space Pro · Merry Christmas!",
                            color = CloudCrystalTokens.InkPrimary,
                            fontSize = 15.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1
                        )
                    }
                    Text(
                        text = "Tap the headset to spin · 圣诞快乐！",
                        color = CloudCrystalTokens.InkSecondary,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        modifier = Modifier.padding(top = 3.dp, bottom = 10.dp)
                    )
                    CloudCrystalDivider(modifier = Modifier.fillMaxWidth())
                    Row(
                        modifier = Modifier.padding(top = 6.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        CloudCrystalActionButton(
                            label = "Move Tree",
                            muted = true,
                            fontSize = 12.sp,
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            icon = { tint -> TargetReticleGlyph(tint = tint, size = 12.dp) },
                            onClick = { callbacks?.onMoveTree() }
                        )
                        CloudCrystalActionButton(
                            label = "Replay Story",
                            active = true,
                            fontSize = 12.sp,
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            icon = { tint -> RefreshGlyph(tint = tint, size = 12.dp) },
                            onClick = { callbacks?.onReplayRitual() }
                        )
                    }
                }

                else -> Unit
            }
        }
    }
}
