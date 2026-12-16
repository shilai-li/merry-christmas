package com.merrychristmas.spatial

import androidx.compose.ui.unit.dp
import com.merrychristmas.spatial.content.HomeStage
import com.merrychristmas.spatial.ui.ControlPanelStateHolder
import com.merrychristmas.spatial.ui.ControlPanelWindow
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.dsl.DefaultStage
import com.pico.spatial.ui.foundation.dsl.Form
import com.pico.spatial.ui.foundation.dsl.SpatialAppScope
import com.pico.spatial.ui.foundation.dsl.WindowContainer
import com.pico.spatial.ui.foundation.dsl.WindowContainerSize

fun mainApp(scope: SpatialAppScope) =
    with(scope) {
        DefaultStage {
            PicoTheme {
                HomeStage()
            }
        }

        WindowContainer(
            id = ControlPanelStateHolder.CONTROL_PANEL_WINDOW_ID,
            form = Form.Planar,
            defaultSize = WindowContainerSize(width = 430.dp, height = 660.dp),
            enableMaterialBackground = true
        ) {
            ControlPanelWindow()
        }
    }
