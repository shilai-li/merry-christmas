# AGENTS.md — Merry Christmas (PICO OS 6 Spatial App)

## Project Overview

- **Goal:** Build a polished, interactive Mixed Reality Christmas spatial app for the **PICO × TRAE「圣诞空间奇境」Vibe Coding** contest and publish it to **PICO Vibe Lab**.
- **Deadline:** Build, verify on real hardware, upload to Vibe Lab, and pass content review **before 2026-12-24**.
- **Submission note:** Include `参加「圣诞空间奇境」征集赛` in the Vibe Lab version release notes.
- **Target hardware:** PICO Space Pro (`PICO OS 6`, `product:swan model:B3110 device:swan`).

## Core Experience: 3-Act Ritual Loop

Design every feature around a strong sense of ritual (*仪式感*) and an immediate 3-second visual hook in MR passthrough:

1. **Act 1 — Slide Open the Ceiling Sky:**
   - A subtle glowing skylight frame appears on the room ceiling.
   - The user pushes both hands apart horizontally (or pinch-drags the center seam) to smoothly slide the ceiling panels open (*平推开*), revealing a winter night sky with stars and soft aurora overhead.
2. **Act 2 — Light Shaft & First Snow:**
   - Soft starlight beams spill downward from the opening into the real room.
   - Snowflakes drift down through the skylight, and a glowing star/seed floats down onto the floor or table.
3. **Act 3 — Dynamic Christmas Tree Growth:**
   - Where the star lands, a stylized Christmas tree sprouts and grows upward toward the open sky in staged beats:
     1. Trunk rises
     2. Foliage tiers unfold from bottom to top with spring easing
     3. Ornaments and warm fairy lights pop in and pulse
     4. Topper star illuminates with gentle snowfall and spatial chimes
   - **Replayable interactions:** Slide the ceiling open/closed anytime, tap the sky to switch weather/aurora modes, or tap the tree to cycle lighting themes / trigger snow.

### Quality & Scope Guardrails
- Must run stably on real PICO Space Pro hardware with genuine interaction (no static demos or pure model viewers).
- Always provide a **manual height/position fallback** for ceiling and floor placement (e.g., default ceiling at `headY + 1.1 m` with a drag/height control) so the experience works even when plain white ceilings are slow to detect.
- Keep scope tight and shippable before Dec 24; prioritize visual polish, smooth animation easing, and rock-solid stability over extra modes.

## Technical Architecture

- **Stack:** Native Kotlin + Jetpack Compose Spatial targeting **PICO Spatial SDK 6.3.x** (`com.pico.spatial:bom:6.3.4`: `core`, `ui:platform`, `ui:foundation`, `ui:design`, `sense`).
- **Android SDK baseline:** `compileSdk = 35`, `minSdk = 35`, `targetSdk = 35`, ABI `arm64-v8a`.
- **Spatial mode:**
  - Use **Full Space** (`Stage` with `Mixed` VST passthrough) for `PlaneTrackingManager` and `WorldTrackingManager` anchoring.
  - Request runtime permission `com.picovr.permission.SPATIAL_DATA`.
  - Do **not** attempt programmatic plane detection or world anchoring in Shared Space (OS blocks them there).
- **Swappable 3D asset boundary:** Keep 3D model loading behind a clean renderer interface so procedural placeholders can be swapped for Blender `.glb` assets without rewriting stage, gesture, or anchor logic.
- **Hybrid UI:** Keep any debug/settings controls minimal and tucked into a compact 2D `Planar` panel that can be hidden cleanly for video recording.

## 3D Asset Pipeline (Blender → `.glb`)

- Editable `.blend` sources: `assets/blender/<name>.blend`
- Exported runtime `.glb` models: `app/src/main/assets/models/<name>.glb`
- Modeling & export rules:
  - Author in metric units (`scale_length = 1.0`) at realistic room scale.
  - Keep exportable model meshes under a dedicated root collection; keep preview lights/cameras in a separate `Studio` collection.
  - Under AgX color management, keep emissive strength around `1.8–2.5` so colored lights/stars stay vivid rather than clipping to white.
  - Export glTF binary with: `export_format='GLB'`, `use_selection=True`, `export_apply=True`, `export_yup=True`, `export_materials='EXPORT'`, `export_lights=False`, `export_cameras=False`.

## Build, Test & Deploy (Linux Host)

### 1. Build & Unit Tests
Pin JDK 21 via `mise` (Gradle 8.13 fails under system JDK 27):

```bash
JAVA_HOME="$(mise where java@21)" ./gradlew testDebugUnitTest assembleDebug
```

### 2. Deploy to Physical PICO Space Pro
Always inspect connected devices first and pass `-s <SERIAL>` explicitly (multiple Android devices may be attached):

```bash
adb devices -l
adb -s <SERIAL> install -r app/build/outputs/apk/debug/app-debug.apk
adb -s <SERIAL> shell 'am force-stop <package> && am start -n <package>/.MainActivity'
```

- Identify the headset by `product:swan model:B3110 device:swan`.
- If `am start` returns cleanly but no process starts, put on the headset—`VrGuardianService` defers ADB launches while unworn.
- On Linux, `@picoxr/pico-cli` is managed via `mise` (update with `mise upgrade`, not `npm update -g`). `primer-cli` Spatial Emulator/Editor are not available on Linux, so verify on the physical headset.

## Repo Conventions

- **Naming:** Use `snake_case` for project folders, asset files, and scripts; follow standard Kotlin/Android conventions (`PascalCase.kt`, Gradle module layout) inside `app/`.
- **Privacy & hygiene:** Never commit secrets, personal identifiers, email addresses, or hardcoded device serials.
- **Verification:** Run unit tests and a clean `assembleDebug` build after every meaningful code change, and test spatial visuals/interactions on the physical PICO Space Pro before marking milestones done.
