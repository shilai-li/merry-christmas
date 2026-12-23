package com.merrychristmas.spatial.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Slider
import com.pico.spatial.ui.design.SliderDefaults
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.hover.SpatialHoverEffectGroup
import com.pico.spatial.ui.foundation.hover.disableSpatialHoverEffect
import com.pico.spatial.ui.foundation.hover.spatialHoverEffect
import com.pico.spatial.ui.foundation.hover.spatialHoverEffectGroup
import com.pico.spatial.ui.foundation.hover.tween
import com.pico.spatial.ui.foundation.material.backgroundMaterial
import com.pico.spatial.ui.platform.Material

/**
 * PICO OS 6.3 Cloud Crystal day-theme color & geometry tokens matching native OS 6.3 Settings.
 */
object CloudCrystalTokens {
    val InkPrimary: Color = Color(0xFF1C1E21)
    val InkSecondary: Color = Color(0xB31C1E21)
    val InkMuted: Color = Color(0x851C1E21)
    val InkHairline: Color = Color(0x1A1C1E21)

    val PicoBlue: Color = Color(0xFF2563EB)
    val PicoBlueBright: Color = Color(0xFF3377FF)
    val SkyArcCyan: Color = Color(0xFF38BDF8)

    val HoverCapsuleBg: Color = Color(0xEBFFFFFF)
    val RoomLockEmerald: Color = Color(0xFF10B981)

    // Ultra-light specular glass sheen & rim over native PICO Material.Regular frosted glass
    val GlassTintTop: Color = Color(0x3DFFFFFF)
    val GlassTintBottom: Color = Color(0x1AEFF5FF)
    val GlassRimBorder: Color = Color(0xB3FFFFFF)

    // Slightly crisper daylight sheen & specular rim when AttachmentPanelStyle hosts Material.Regular
    val HostGlassTintTop: Color = Color(0x52FFFFFF)
    val HostGlassTintMid: Color = Color(0x24FFFFFF)
    val HostGlassTintBottom: Color = Color(0x2EEFF5FF)
    val HostGlassRimBorder: Color = Color(0xD9FFFFFF)

    val RingTrackColor: Color = Color(0x1C1C1E21)
    val SliderTrackColor: Color = Color(0x241C1E21)
    val SliderThumbColor: Color = Color(0xF5FFFFFF)

    val HoverCapsuleShape: RoundedCornerShape = RoundedCornerShape(18.dp)
    val DrawerCornerShape: RoundedCornerShape = RoundedCornerShape(28.dp)
}

/**
 * Translucent Cloud Crystal native frosted-glass surface for `AttachmentPanel` roots.
 *
 * Preserves `Color.Transparent` root backing and applies PICO's native compositor frosted glass
 * either via the parent `AttachmentPanelStyle(backgroundMaterial = Material.Regular)` when
 * [useHostMaterial] is true (avoiding stacked double-blur) or via `Modifier.backgroundMaterial`.
 */
@Composable
fun CloudCrystalGlassSurface(
    shape: Shape,
    modifier: Modifier = Modifier,
    contentAlignment: Alignment = Alignment.TopStart,
    useHostMaterial: Boolean = false,
    content: @Composable BoxScope.() -> Unit
) {
    val sheenBrush = remember(useHostMaterial) {
        if (useHostMaterial) {
            Brush.verticalGradient(
                0f to CloudCrystalTokens.HostGlassTintTop,
                0.42f to CloudCrystalTokens.HostGlassTintMid,
                1f to CloudCrystalTokens.HostGlassTintBottom
            )
        } else {
            Brush.verticalGradient(
                0f to CloudCrystalTokens.GlassTintTop,
                0.38f to Color(0x14FFFFFF),
                1f to CloudCrystalTokens.GlassTintBottom
            )
        }
    }
    val materialModifier = if (useHostMaterial) {
        Modifier
    } else {
        Modifier.backgroundMaterial(enable = true, style = Material.Regular)
    }
    val rimWidth = if (useHostMaterial) 1.5.dp else 1.dp
    val rimColor = if (useHostMaterial) CloudCrystalTokens.HostGlassRimBorder else CloudCrystalTokens.GlassRimBorder
    Box(
        modifier = modifier
            .background(Color.Transparent)
            .clip(shape)
            .then(materialModifier)
            .background(sheenBrush, shape)
            .border(width = rimWidth, color = rimColor, shape = shape),
        contentAlignment = contentAlignment,
        content = content
    )
}

/**
 * Strict PICO OS 6.3 eye-focus-only button/chip capsule.
 *
 * - **At rest:** Clean text and/or vector icon directly on the translucent Cloud Crystal glass,
 *   with NO permanent box, border, or filled pill background. Active state is shown solely via
 *   PICO semantic blue (`#2563EB`) text/icon (and optional subtle blue dot).
 * - **On eye focus / spatial ray hover:** Compositor-level `SpatialHoverEffectGroup` (`Trigger`
 *   on the clickable container, `TriggerAndResponder` on the `matchParentSize()` capsule) smoothly
 *   fades in `Color(0xEBFFFFFF)` (`RoundedCornerShape(18.dp)`) over `120 ms`.
 */
@Composable
fun CloudCrystalActionButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    label: String? = null,
    active: Boolean = false,
    muted: Boolean = false,
    showActiveDot: Boolean = false,
    enabled: Boolean = true,
    fontSize: TextUnit = 12.sp,
    contentPadding: PaddingValues = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
    icon: (@Composable (tint: Color) -> Unit)? = null
) {
    val hoverGroup = remember { SpatialHoverEffectGroup.obtain() }
    val interactionSource = remember { MutableInteractionSource() }
    val capsuleShape = CloudCrystalTokens.HoverCapsuleShape

    val contentColor = when {
        !enabled -> CloudCrystalTokens.InkMuted
        active -> CloudCrystalTokens.PicoBlue
        muted -> CloudCrystalTokens.InkSecondary
        else -> CloudCrystalTokens.InkPrimary
    }

    Box(
        modifier = modifier
            .clip(capsuleShape)
            .spatialHoverEffectGroup(
                hoverGroup.behavior(SpatialHoverEffectGroup.Behavior.Trigger)
            )
            .disableSpatialHoverEffect(disabled = !enabled)
            .clickable(
                enabled = enabled,
                interactionSource = interactionSource,
                indication = null,
                onClick = onClick
            ),
        contentAlignment = Alignment.Center
    ) {
        // Eye-focus-only frosted-white capsule: 0% opacity at rest, 100% on compositor hover (120 ms)
        Box(
            modifier = Modifier
                .matchParentSize()
                .clip(capsuleShape)
                .background(CloudCrystalTokens.HoverCapsuleBg, capsuleShape)
                .spatialHoverEffectGroup(
                    hoverGroup.behavior(SpatialHoverEffectGroup.Behavior.TriggerAndResponder)
                )
                .disableSpatialHoverEffect(disabled = !enabled)
                .spatialHoverEffect { ctx ->
                    animation(tween(durationMillis = 120)) {
                        alpha(if (ctx.isActive) 1f else 0f)
                    }
                }
        )

        Row(
            modifier = Modifier.padding(contentPadding),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            if (showActiveDot && active) {
                Box(
                    modifier = Modifier
                        .size(4.5.dp)
                        .clip(CircleShape)
                        .background(CloudCrystalTokens.PicoBlue)
                )
            }
            if (icon != null) {
                icon(contentColor)
            }
            if (label != null) {
                Text(
                    text = label,
                    color = contentColor,
                    fontSize = fontSize,
                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium,
                    maxLines = 1
                )
            }
        }
    }
}

/**
 * Hairline Cloud Crystal section separator (`1.dp`, `#1A1C1E21`).
 */
@Composable
fun CloudCrystalDivider(modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(1.dp)
            .background(CloudCrystalTokens.InkHairline)
    )
}

/**
 * Native PICO SpatialUI `Slider` styled in the Cloud Crystal daylight palette.
 */
@Composable
fun CloudCrystalSlider(
    value: Float,
    onValueChange: (Float) -> Unit,
    valueRange: ClosedFloatingPointRange<Float>,
    modifier: Modifier = Modifier
) {
    Slider(
        value = value.coerceIn(valueRange.start, valueRange.endInclusive),
        onValueChange = onValueChange,
        valueRange = valueRange,
        sliderSpec = SliderDefaults.Small,
        colors = SliderDefaults.sliderColors(
            trackColor = CloudCrystalTokens.SliderTrackColor,
            progressColor = CloudCrystalTokens.PicoBlue,
            progressHighColor = CloudCrystalTokens.PicoBlueBright,
            thumbColor = CloudCrystalTokens.SliderThumbColor,
            thumbHighColor = Color.White
        ),
        modifier = modifier.fillMaxWidth()
    )
}

// =================================================================================================
// Crisp vector glyphs drawn with Compose Canvas (zero Material Icons dependencies)
// =================================================================================================

@Composable
fun SparkleGlyph(
    tint: Color,
    size: Dp = 15.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val stroke = Stroke(width = w * 0.085f, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val star = Path().apply {
            moveTo(w * 0.48f, h * 0.12f)
            lineTo(w * 0.56f, h * 0.36f)
            lineTo(w * 0.78f, h * 0.44f)
            lineTo(w * 0.56f, h * 0.52f)
            lineTo(w * 0.48f, h * 0.76f)
            lineTo(w * 0.40f, h * 0.52f)
            lineTo(w * 0.18f, h * 0.44f)
            lineTo(w * 0.40f, h * 0.36f)
            close()
        }
        drawPath(star, color = tint, style = stroke)
        drawCircle(color = tint, radius = w * 0.075f, center = Offset(w * 0.80f, h * 0.76f))
    }
}

@Composable
fun SlideArrowsGlyph(
    tint: Color,
    size: Dp = 12.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.11f
        val cy = h * 0.5f
        drawLine(tint, Offset(w * 0.16f, cy), Offset(w * 0.84f, cy), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.32f, h * 0.30f), Offset(w * 0.14f, cy), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.32f, h * 0.70f), Offset(w * 0.14f, cy), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.68f, h * 0.30f), Offset(w * 0.86f, cy), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.68f, h * 0.70f), Offset(w * 0.86f, cy), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun SlidersGlyph(
    tint: Color,
    size: Dp = 12.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.11f
        // Top track & knob
        drawLine(tint, Offset(w * 0.14f, h * 0.30f), Offset(w * 0.56f, h * 0.30f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.74f, h * 0.30f), Offset(w * 0.86f, h * 0.30f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.64f, h * 0.18f), Offset(w * 0.64f, h * 0.42f), strokeWidth = sw, cap = StrokeCap.Round)
        // Bottom track & knob
        drawLine(tint, Offset(w * 0.14f, h * 0.70f), Offset(w * 0.30f, h * 0.70f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.48f, h * 0.70f), Offset(w * 0.86f, h * 0.70f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.38f, h * 0.58f), Offset(w * 0.38f, h * 0.82f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun PinGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.10f
        val stroke = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val body = Path().apply {
            moveTo(w * 0.32f, h * 0.16f)
            lineTo(w * 0.68f, h * 0.16f)
            lineTo(w * 0.62f, h * 0.44f)
            lineTo(w * 0.76f, h * 0.58f)
            lineTo(w * 0.24f, h * 0.58f)
            lineTo(w * 0.38f, h * 0.44f)
            close()
        }
        drawPath(body, color = tint, style = stroke)
        drawLine(tint, Offset(w * 0.50f, h * 0.58f), Offset(w * 0.50f, h * 0.88f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun ChevronDownGlyph(
    tint: Color,
    size: Dp = 14.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.11f
        val path = Path().apply {
            moveTo(w * 0.22f, h * 0.38f)
            lineTo(w * 0.50f, h * 0.66f)
            lineTo(w * 0.78f, h * 0.38f)
        }
        drawPath(path, color = tint, style = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
}

@Composable
fun ConstellationGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.095f
        val p1 = Offset(w * 0.20f, h * 0.72f)
        val p2 = Offset(w * 0.46f, h * 0.28f)
        val p3 = Offset(w * 0.80f, h * 0.48f)
        drawLine(tint, p1, p2, strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, p2, p3, strokeWidth = sw, cap = StrokeCap.Round)
        drawCircle(tint, radius = w * 0.085f, center = p1)
        drawCircle(tint, radius = w * 0.095f, center = p2)
        drawCircle(tint, radius = w * 0.085f, center = p3)
    }
}

@Composable
fun SnowflakeGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.095f
        drawLine(tint, Offset(w * 0.50f, h * 0.14f), Offset(w * 0.50f, h * 0.86f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.18f, h * 0.32f), Offset(w * 0.82f, h * 0.68f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.82f, h * 0.32f), Offset(w * 0.18f, h * 0.68f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun SpeakerGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.095f
        val stroke = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val cone = Path().apply {
            moveTo(w * 0.18f, h * 0.40f)
            lineTo(w * 0.36f, h * 0.40f)
            lineTo(w * 0.58f, h * 0.22f)
            lineTo(w * 0.58f, h * 0.78f)
            lineTo(w * 0.36f, h * 0.60f)
            lineTo(w * 0.18f, h * 0.60f)
            close()
        }
        drawPath(cone, color = tint, style = stroke)
        drawLine(tint, Offset(w * 0.74f, h * 0.36f), Offset(w * 0.74f, h * 0.64f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.86f, h * 0.28f), Offset(w * 0.86f, h * 0.72f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun RefreshGlyph(
    tint: Color,
    size: Dp = 12.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.105f
        val inset = w * 0.18f
        drawArc(
            color = tint,
            startAngle = 35f,
            sweepAngle = 290f,
            useCenter = false,
            topLeft = Offset(inset, inset),
            size = androidx.compose.ui.geometry.Size(w - inset * 2f, h - inset * 2f),
            style = Stroke(width = sw, cap = StrokeCap.Round)
        )
        drawLine(tint, Offset(w * 0.82f, h * 0.18f), Offset(w * 0.82f, h * 0.44f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.82f, h * 0.44f), Offset(w * 0.56f, h * 0.44f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun TreeGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.095f
        val stroke = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val crown = Path().apply {
            moveTo(w * 0.50f, h * 0.12f)
            lineTo(w * 0.28f, h * 0.44f)
            lineTo(w * 0.40f, h * 0.44f)
            lineTo(w * 0.20f, h * 0.72f)
            lineTo(w * 0.80f, h * 0.72f)
            lineTo(w * 0.60f, h * 0.44f)
            lineTo(w * 0.72f, h * 0.44f)
            close()
        }
        drawPath(crown, color = tint, style = stroke)
        drawLine(tint, Offset(w * 0.50f, h * 0.72f), Offset(w * 0.50f, h * 0.88f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}

@Composable
fun GiftGlyph(
    tint: Color,
    size: Dp = 13.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.095f
        val stroke = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val box = Path().apply {
            moveTo(w * 0.18f, h * 0.36f)
            lineTo(w * 0.82f, h * 0.36f)
            lineTo(w * 0.82f, h * 0.52f)
            lineTo(w * 0.18f, h * 0.52f)
            close()
            moveTo(w * 0.24f, h * 0.52f)
            lineTo(w * 0.24f, h * 0.84f)
            lineTo(w * 0.76f, h * 0.84f)
            lineTo(w * 0.76f, h * 0.52f)
        }
        drawPath(box, color = tint, style = stroke)
        drawLine(tint, Offset(w * 0.50f, h * 0.36f), Offset(w * 0.50f, h * 0.84f), strokeWidth = sw, cap = StrokeCap.Round)
        drawCircle(tint, radius = w * 0.095f, center = Offset(w * 0.39f, h * 0.26f), style = stroke)
        drawCircle(tint, radius = w * 0.095f, center = Offset(w * 0.61f, h * 0.26f), style = stroke)
    }
}

@Composable
fun ArrowUpGlyph(
    tint: Color,
    size: Dp = 18.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val sw = w * 0.115f
        val head = Path().apply {
            moveTo(w * 0.24f, h * 0.44f)
            lineTo(w * 0.50f, h * 0.16f)
            lineTo(w * 0.76f, h * 0.44f)
        }
        drawPath(head, color = tint, style = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round))
        drawLine(
            color = tint,
            start = Offset(w * 0.50f, h * 0.18f),
            end = Offset(w * 0.50f, h * 0.84f),
            strokeWidth = sw,
            cap = StrokeCap.Round
        )
    }
}

@Composable
fun TargetReticleGlyph(
    tint: Color,
    size: Dp = 12.dp,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val c = Offset(w * 0.5f, h * 0.5f)
        val sw = w * 0.10f
        drawCircle(tint, radius = w * 0.30f, center = c, style = Stroke(width = sw))
        drawCircle(tint, radius = w * 0.08f, center = c)
        drawLine(tint, Offset(w * 0.50f, h * 0.08f), Offset(w * 0.50f, h * 0.22f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.50f, h * 0.78f), Offset(w * 0.50f, h * 0.92f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.08f, h * 0.50f), Offset(w * 0.22f, h * 0.50f), strokeWidth = sw, cap = StrokeCap.Round)
        drawLine(tint, Offset(w * 0.78f, h * 0.50f), Offset(w * 0.92f, h * 0.50f), strokeWidth = sw, cap = StrokeCap.Round)
    }
}
