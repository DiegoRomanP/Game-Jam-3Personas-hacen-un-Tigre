# Operación Tigre: Final de Gráfica — Design Document

**Date:** 2026-12-05
**Course:** Computación Gráfica (UNI) — PC5
**Theme:** *"Tres personas hacen un tigre"* (Three people make a tiger)

## 1. Intent & Goals
Build a complete, self-contained, playable 3D+2D video game in **Python (`pygame` + `PyOpenGL` + `numpy`)** managed with `uv` that:
- Completes cleanly in **under 5 minutes** (target 3.5–4.5 minutes, enforced by a visible `05:00` countdown).
- Is **immediately understandable** to an unfamiliar university student playtester (clear rules on title screen, permanent HUD, objective beacons and directional hints).
- Showcases modern **OpenGL 4.6 Core Profile** graphics grounded directly in Weeks 9–12 theory (MVP matrices, `(M^-1)^T` normal matrix, Blinn-Phong + anime cel-shading, `.obj` mesh loading $\le 1\text{ MB}$, depth testing vs alpha blending, and 2D-Surface-to-GL-Texture post-processing shaders).
- Delivers high-creativity Peruvian UNI + anime + meme storytelling around *"Tres personas hacen un tigre"*.

## 2. Non-Goals & Anti-Goals
- No browser/WebXR stack (Semana 12 is out of scope for PC5 PyGame/PyOpenGL).
- No legacy `glBegin`/`glEnd` immediate-mode OpenGL.
- No recreating SDL windows when switching between 3D and 2D (prevents flickering/context loss).
- No external large binary assets (>1 MB) or unverified network dependencies at runtime.
- No long unskippable cutscenes that could push gameplay past 5 minutes.

## 3. Technical Architecture (Chosen Approach: Approach A)
**Unified OpenGL 4.6 Core Pipeline (3D Toon/Blinn-Phong + shadows + HDR bloom + 2D-in-Texture Post-FX):**
- *Updated 2026-12-06:* migrated from 3.3 to 4.6 Core (DSA, UBO/SSBO, compute shaders, KHR_debug). See `.plans/specs/2026-12-06-opengl46-upgrade.md`.
- *Updated 2026-12-07:* PBR renderer (Cook-Torrance GGX, split-sum IBL from a baked probe, SH9 irradiance, ≤32 point lights in an SSBO, PCSS shadows) is the default; the toon/Blinn-Phong path stays as a runtime toggle (`T`). The classroom is built and baked headless in Blender at build time (`tools/blender/build_classroom.py` → `assets/scenes/`: GLB + RGBM lightmap atlases + probe + light list); Blender is never a runtime dependency. Post: SSAO, shadow-mapped volumetric sun, mip bloom, grading, `--quality high|low`. See `.plans/graphics/2026-12-07-pbr-blender-pipeline.md`.
- Single `pygame.display.set_mode((1280, 720), DOUBLEBUF | OPENGL)` window with a Core 4.6 debug profile; MSAA 4x lives in the HDR offscreen framebuffer.
- **3D Pass (`GL_DEPTH_TEST` on):** Renders the stylized UNI corridor/courtyard, low-poly interactive NPCs/stations, and a lightweight `.obj` Golden Tiger statue (`assets/models/uni_tiger.obj`, <50 KB) using GLSL 330 Blinn-Phong + cel-shading + rim light + fog.
- **2D Pass (`GL_DEPTH_TEST` off, `GL_BLEND` on):** Renders HUD, Title/End screens, and the three 2D encounter scenes onto an off-screen RGBA `pygame.Surface`, uploads it via `glTexSubImage2D` to a `GL_TEXTURE_2D`, and draws a fullscreen quad with selectable GLSL post-processing modes:
  - `0`: Clean HUD / UI
  - `1`: Game Boy LCD (pixel grid + retro green tint + scanlines)
  - `2`: UNIBOT Cyber-CRT (scanlines + cyan glow)
  - `3`: Anime Menacing (speedline vignette + chromatic pulse)
  - Plus shader transitions (Pokémon horizontal blinds wipe & anime flash cut) between 3D and 2D!
- **Audio:** Procedural 8-bit chiptune loops and SFX synthesized via `numpy` + `pygame.sndarray` (with graceful headless/no-audio fallback).

### Approaches Considered
- **Approach A (Selected):** Unified OpenGL 4.6 Core + 2D-in-Texture Post-FX. Zero window glitches, 60 FPS, demonstrates shaders in both 3D and 2D.
- **Approach B (Rejected):** Recreating SDL modes between 2D and 3D. Unstable across drivers/Wayland/X11 and loses GL resources.
- **Approach C (Rejected):** Pure 3D switching Perspective ↔ Orthographic. Loses crisp Game Boy 2D pixel aesthetic and slows down UNIBOT UI readability.

## 4. Game Rules & Storytelling (3 Acts = "Tres personas hacen un tigre")
- **Victory Condition:** Collect **3/3 Sellos del Tigre** before `05:00` runs out and while `Chamuyo HP > 0`.
- **Defeat Condition:** Countdown reaches `00:00` OR `Chamuyo HP` reaches `0`.
- **Hub 3D (Pabellón UNI):** Compact walkable 3D hallway/patio (`WASD` + `←/→` or mouse look + `E` to interact) with glowing beacon over the active objective.
  1. **Act 1 — Rumor Oficial (2D Pokémon Game Boy Battle vs. Keiko):** Comedic parody turn-based battle (4 moves, ~3–4 turns, ~75s). Reward: Tiger 1/3.
  2. **Act 2 — Foto Viral (2D UNIBOT Lab):** Build the absurd 3-part prompt (*zancudo gigante + hospital + ola del Fenómeno del Niño*), then survive a 25s Galaga-inspired anti-fake filter dodge/shoot sequence while UNIBOT renders the fake Peruvian tabloid meme. Reward: Tiger 2/3.
  3. **Act 3 — El Tercer Testigo (2D Ace Attorney / JoJo Duel vs. Delegado):** Present your 2 forged proofs + herd-effect climax against 3 timed objections (`¡PROTESTO!`). The Delegate panics and sends the WhatsApp audio to the whole class — becoming the 3rd person. Reward: Tiger 3/3 → 3D Victory Finale!

## 5. Verification Plan
- Unit tests (`pytest`) covering `GameState` (win/loss/timer/HP), `math3d` (MVP/normal matrix), `.obj` loader, and pure state-machine logic for Acts 1, 2, and 3.
- Live headless/OpenGL smoke test confirming GLSL 330 shader compilation, `.obj` upload, frame rendering across all scene transitions (Title → 3D → Act 1 → Act 2 → Act 3 → Victory/Defeat) with zero GL errors.
