# Plan: migración a OpenGL 4.6 Core + mejora gráfica

**Rama:** `feat/opengl-4.6` (tarea nueva). Agentes en worktrees.
**Hardware verificado:** Mesa Intel Iris Xe → 4.6 Core Profile. PyOpenGL expone DSA, KHR_debug, compute y `GL_TEXTURE_MAX_ANISOTROPY`.

## Métricas de aceptación
1. `uv run pytest -v` en verde (tests actuales + nuevos).
2. `uv run python main.py --smoke-test` sale con 0, imprime `4.6 Core` y registra 0 mensajes `KHR_debug` de severidad HIGH/MEDIUM.
3. `grep -rn "#version 330\|glGenBuffers\|glGenVertexArrays\|glGenTextures\|glTexImage2D" src` → 0 resultados.
4. Hub 3D ≥ 60 FPS promedio a 1280×720 en Iris Xe (medido y logueado en el smoke test).
5. Reglas del spec intactas: 1 ventana, sin `glBegin/glEnd`, assets ≤ 1 MB, sin dependencias nuevas, partida < 5 min.
6. Capturas antes/después (título, hub, victoria) en `.docs/graphics/`.

## Fases

### F0 — Contexto y reglas (bloqueante)
- `app.py`: contexto 4.6 Core + flag debug; `glDebugMessageCallback` con logging; aborta si el driver no da ≥ 4.6.
- Todos los shaders → `#version 460 core` con `layout(location)` y `layout(binding)`.
- Actualizar regla en `CLAUDE.md`, spec (`docs/superpowers/specs/...`), `README.md` y docstrings: 3.3 → 4.6.

### F1 — Motor a DSA (bloqueante)
- `engine/mesh.py::GLMesh`: `glCreateVertexArrays`, `glNamedBufferStorage`, `glVertexArrayVertexBuffer/AttribFormat`.
- Texturas (`campus3d.py` piso, `overlay2d.py`): `glCreateTextures`, `glTextureStorage2D`, `glTextureSubImage2D`, `glBindTextureUnit`, anisotropía 16× (core en 4.6).
- UBO `std140` binding 0 con datos por frame (view, proj, cam, sol, luz puntual, niebla) → menos `glUniform*` por draw.

### F2 — Efectos nuevos (paralelo: 3 agentes, archivos propios + hook pequeño en `campus3d.py`/`app.py`)
- **A. Sombras** (`engine/shadow.py`): shadow map 2048² del sol, `ortho()` ya existe, `sampler2DShadow` + PCF 3×3.
- **B. HDR + Bloom + Tonemap** (`engine/postfx.py`): FBO MSAA `RGBA16F` → `glBlitNamedFramebuffer` → bright-pass + blur en **compute shader** → ACES. Las luces emisivas (fluorescentes, monitor UNIBOT, baliza, tigre dorado) brillan de verdad.
- **C. Partículas en GPU** (`engine/particles.py`): SSBO + compute shader; chispas doradas en la baliza activa y confeti en la victoria.

### F3 — Integración y verificación (bloqueante)
- Merge de A/B/C, smoke test extendido (versión, mensajes debug, FPS), tests puros nuevos (matriz light-space, layout UBO std140), capturas.

### F4 — Code review
- Revisión contra las 6 métricas + reglas globales (sin comentarios, código mínimo, commits Conventional sin atribución a Claude).
