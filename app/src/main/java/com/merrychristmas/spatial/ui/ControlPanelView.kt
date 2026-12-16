package com.merrychristmas.spatial.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.merrychristmas.spatial.model.CeilingPlacement
import com.merrychristmas.spatial.model.FloorPlacement
import com.merrychristmas.spatial.model.RitualAct
import com.merrychristmas.spatial.model.RitualUiState
import com.merrychristmas.spatial.model.SkyTheme
import com.merrychristmas.spatial.model.SurfaceSource
import com.merrychristmas.spatial.model.TreeTheme
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.ButtonDefaults
import com.pico.spatial.ui.design.Divider
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Slider
import com.pico.spatial.ui.design.Switch
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.design.ToggleButton
import com.pico.spatial.ui.design.ToggleButtonDefaults
import java.util.Locale
import kotlin.math.roundToInt

private val GlassCardBg = Color(0xCC0D1322)
private val SectionCardBg = Color(0x88182238)
private val SubtleBorder = Color(0x33FFFFFF)
private val AccentGold = Color(0xFFF5D38C)
private val AccentAurora = Color(0xFF63F0C8)
private val TextPrimary = Color(0xFFF5F8FF)
private val TextSecondary = Color(0xB8C8D8F0)
private val ButtonNeutralBg = Color(0xB3273552)
private val ToggleCheckedSkyBg = Color(0xFF1E6A60)
private val ToggleCheckedTreeBg = Color(0xFF7A5620)
private val ToggleCheckedBorder = Color(0x9963F0C8)
private val ToggleCheckedGoldBorder = Color(0x99F5D38C)

/**
 * Compact, cleanly hideable 2D PICO SpatialUI (`Form.Planar`) control panel.
 *
 * Designed to stay out of the way during MR immersion and vanish completely via "Hide UI"
 * for unobstructed video recording.
 */
@Composable
fun ControlPanelWindow() {
    val state by ControlPanelStateHolder.uiState.collectAsState()
    val callbacks = ControlPanelStateHolder.callbacks

    PicoTheme {
        ControlPanelContent(
            state = state,
            callbacks = callbacks
        )
    }
}

@Composable
fun ControlPanelContent(
    state: RitualUiState,
    callbacks: RitualControlCallbacks?,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(GlassCardBg, RoundedCornerShape(24.dp))
            .border(1.dp, SubtleBorder, RoundedCornerShape(24.dp))
            .padding(18.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Header: Ritual Act badge + Hide UI button for clean recording
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = "Merry Christmas MR",
                    color = TextPrimary,
                    fontSize = 18.sp
                )
                Text(
                    text = formatActStatus(state),
                    color = AccentAurora,
                    fontSize = 12.sp
                )
            }
            Button(
                onClick = { callbacks?.onToggleHudHidden(true) },
                colors = ButtonDefaults.buttonColors(
                    containerColor = Color(0x5522304A),
                    contentColor = TextPrimary
                )
            ) {
                Text("Hide UI", fontSize = 13.sp)
            }
        }

        Divider(thickness = 1.dp)

        // Section 1: Act 1 — Full-Ceiling Sky Opening
        SectionBlock(
            title = "1. Ceiling Sky Opening",
            badge = "${(state.ceilingOpenProgress * 100f).roundToInt()}%"
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onCeilingOpenChanged(0f) }
                ) {
                    Text("Close", fontSize = 13.sp)
                }
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onCeilingOpenChanged(0.45f) }
                ) {
                    Text("Peek 45%", fontSize = 13.sp)
                }
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onCeilingOpenChanged(1f) },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF1E5D55),
                        contentColor = Color(0xFFE8FFF8)
                    )
                ) {
                    Text("Open Sky", fontSize = 13.sp)
                }
            }
            Slider(
                value = state.ceilingOpenProgress,
                valueRange = 0f..1f,
                onValueChange = { callbacks?.onCeilingOpenChanged(it) },
                modifier = Modifier.fillMaxWidth()
            )
            Text(
                text = "Raise both hands & push apart, or pinch-drag ceiling",
                color = TextSecondary,
                fontSize = 11.sp
            )
        }

        // Section 2: Winter Sky Mood
        SectionBlock(title = "2. Winter Sky Mood") {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                val skyToggleColors = ToggleButtonDefaults.toggleButtonColors(
                    checkedContainerColor = ToggleCheckedSkyBg,
                    checkedContentColor = Color.White,
                    uncheckedContainerColor = ButtonNeutralBg,
                    uncheckedContentColor = TextPrimary
                )
                SkyTheme.entries.forEach { theme ->
                    val selected = state.skyTheme == theme
                    ToggleButton(
                        checked = selected,
                        onCheckedChange = { callbacks?.onSelectSkyTheme(theme) },
                        colors = skyToggleColors,
                        modifier = Modifier
                            .fillMaxWidth()
                            .border(
                                width = 1.dp,
                                color = if (selected) ToggleCheckedBorder else SubtleBorder,
                                shape = RoundedCornerShape(999.dp)
                            )
                    ) {
                        Text(
                            text = if (selected) "✦ ${theme.displayName}" else theme.displayName,
                            color = if (selected) Color.White else TextPrimary,
                            fontSize = 13.sp
                        )
                    }
                }
            }
        }

        // Section 3: Act 3 Christmas Tree Lighting & Replay
        SectionBlock(title = "3. Tree Lights & Ritual") {
            val treeToggleColors = ToggleButtonDefaults.toggleButtonColors(
                checkedContainerColor = ToggleCheckedTreeBg,
                checkedContentColor = Color.White,
                uncheckedContainerColor = ButtonNeutralBg,
                uncheckedContentColor = TextPrimary
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                TreeTheme.entries.forEach { theme ->
                    val selected = state.treeTheme == theme
                    val shortLabel = when (theme) {
                        TreeTheme.WARM_CLASSIC_GOLD -> "Gold"
                        TreeTheme.NORDIC_AURORA_GLOW -> "Aurora"
                        TreeTheme.FESTIVE_CANDY_ROSE -> "Rose"
                    }
                    ToggleButton(
                        checked = selected,
                        onCheckedChange = { callbacks?.onSelectTreeTheme(theme) },
                        colors = treeToggleColors,
                        modifier = Modifier
                            .weight(1f)
                            .border(
                                width = 1.dp,
                                color = if (selected) ToggleCheckedGoldBorder else SubtleBorder,
                                shape = RoundedCornerShape(999.dp)
                            )
                    ) {
                        Text(
                            text = shortLabel,
                            color = if (selected) Color.White else TextPrimary,
                            fontSize = 13.sp
                        )
                    }
                }
            }
            Spacer(modifier = Modifier.height(2.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onTriggerSnowFlurry() }
                ) {
                    Text("Snow Flurry", fontSize = 12.sp)
                }
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onReplayTreeGrowth() }
                ) {
                    Text("Regrow Tree", fontSize = 12.sp)
                }
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onReplayRitual() }
                ) {
                    Text("Reset Act 1", fontSize = 12.sp)
                }
            }
        }

        // Section 4: Room Capture Alignment & Atmosphere
        val surfaceTag = when (state.ceilingPlacement.source) {
            SurfaceSource.ROOM_CAPTURE_CEILING -> "Room Capture"
            SurfaceSource.ROOM_CAPTURE_WALLS -> "Room Walls"
            SurfaceSource.ROOM_CAPTURE_MESH -> "Room Mesh"
            SurfaceSource.PLANE_TRACKING -> "Plane Lock"
            SurfaceSource.MANUAL_FALLBACK -> "Manual"
        }
        val roomSpanText = String.format(
            Locale.US,
            "%.1f×%.1f m",
            state.ceilingPlacement.widthMeters,
            state.ceilingPlacement.depthMeters
        )
        val floorY = state.floorPlacement.yMeters
        val ceilingY = state.ceilingPlacement.heightMeters
        val ceilingClearanceAboveFloor = (ceilingY - floorY).coerceAtLeast(0.50f)
        val ceilingSliderMin = minOf(floorY + 1.85f, ceilingY - 0.15f)
        val ceilingSliderMax = maxOf(floorY + 4.80f, ceilingY + 0.35f)
        SectionBlock(
            title = "4. Room & Atmosphere",
            badge = "$surfaceTag · $roomSpanText · ${formatMeters(ceilingClearanceAboveFloor)}"
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    onClick = { callbacks?.onRefreshRoomCapture() },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xFF1F425E),
                        contentColor = TextPrimary
                    )
                ) {
                    Text(
                        text = if (state.ceilingPlacement.source == SurfaceSource.MANUAL_FALLBACK) {
                            "Snap to Room Capture"
                        } else {
                            "Refresh Room Capture"
                        },
                        fontSize = 12.sp
                    )
                }
            }
            LabeledMetricSlider(
                label = "Ceiling Height (Fine-Tune)",
                valueText = formatMeters(ceilingClearanceAboveFloor),
                value = ceilingY.coerceIn(ceilingSliderMin, ceilingSliderMax),
                valueRange = ceilingSliderMin..ceilingSliderMax,
                onValueChange = { callbacks?.onCeilingHeightOverrideChanged(it) }
            )
            val treeDist = state.treeDistanceMeters.coerceIn(
                FloorPlacement.MIN_TREE_DISTANCE_METERS,
                FloorPlacement.MAX_TREE_DISTANCE_METERS
            )
            LabeledMetricSlider(
                label = "Tree Distance",
                valueText = formatMeters(treeDist),
                value = treeDist,
                valueRange = FloorPlacement.MIN_TREE_DISTANCE_METERS..FloorPlacement.MAX_TREE_DISTANCE_METERS,
                onValueChange = { callbacks?.onTreeDistanceChanged(it) }
            )

            ToggleRow("First Snowfall", state.snowEnabled) { callbacks?.onToggleSnow(it) }
            ToggleRow("Starlight Shafts", state.starlightShaftsEnabled) {
                callbacks?.onToggleStarlightShafts(it)
            }
            ToggleRow("Ceiling Seam Guide", state.seamGuideVisible) {
                callbacks?.onToggleSeamGuide(it)
            }
            ToggleRow("Spatial Chimes", state.audioEnabled) { callbacks?.onToggleAudio(it) }
        }
    }
}

@Composable
private fun SectionBlock(
    title: String,
    badge: String? = null,
    content: @Composable () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(SectionCardBg, RoundedCornerShape(14.dp))
            .border(1.dp, SubtleBorder, RoundedCornerShape(14.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = title, color = TextSecondary, fontSize = 12.sp)
            if (badge != null) {
                Text(text = badge, color = AccentGold, fontSize = 12.sp)
            }
        }
        content()
    }
}

@Composable
private fun LabeledMetricSlider(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(text = label, color = TextPrimary, fontSize = 12.sp)
            Text(text = valueText, color = AccentGold, fontSize = 12.sp)
        }
        Slider(
            value = value,
            valueRange = valueRange,
            onValueChange = onValueChange,
            modifier = Modifier.fillMaxWidth()
        )
    }
}

@Composable
private fun ToggleRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(text = label, color = TextPrimary, fontSize = 13.sp)
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

private fun formatActStatus(state: RitualUiState): String {
    return when (state.act) {
        RitualAct.ACT1_CEILING_SKY -> "Act 1 · Slide Ceiling Open"
        RitualAct.ACT2_STAR_DESCENT -> "Act 2 · Star-Seed Descending"
        RitualAct.ACT3_TREE_BLOOM -> {
            if (state.treeGrowthProgress < 0.99f) {
                "Act 3 · Tree Growing (${(state.treeGrowthProgress * 100f).roundToInt()}%)"
            } else {
                "Act 3 · Tap Sky or Tree"
            }
        }
    }
}

private fun formatMeters(meters: Float): String {
    return String.format(Locale.US, "%.2f m", meters)
}
