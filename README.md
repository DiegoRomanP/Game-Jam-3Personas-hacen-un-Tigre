# Operación Tigre: Final de Gráfica (PC5 — Computación Gráfica UNI)

Videojuego híbrido **3D + 2D** en **Python + PyGame + PyOpenGL (OpenGL 4.6 Core Profile)** inspirado en el proverbio chino **«Tres personas hacen un tigre»** (*三人成虎*), pensado para jugarse y resolverse en **menos de 5 minutos**.

## Premisa
Faltan **5:00 minutos** para el Examen Final de Computación Gráfica en la UNI y necesitas fabricar **3 pruebas virales** que se refuercen entre sí hasta que todo el salón crea que el examen se canceló:

1. **Acto 1 — Patio del Rumor (Batalla 2D estilo Pokémon Game Boy + Shader LCD):** Difunde el rumor del feriado de Keiko... ¡pero cuidado, aparece justo detrás de ti!
2. **Acto 2 — PC del Laboratorio (UNIBOT AI Studio + Arcade Anti-Fake + Shader CRT):** Arma el prompt viral (*al profe le picó un zancudo gigante y en el hospital una ola del Fenómeno del Niño se lo llevó*) y defiende el render de los verificadores.
3. **Acto 3 — Puerta del Aula (Juicio Anime estilo Ace Attorney / JoJo + Shader Menacing):** Combina tus pruebas ante **El Delegado** con **¡PROTESTO!** y conviértelo en el tercer testigo.

## Requisitos e instalación

Requiere **Python 3.11+**, una GPU/driver con **OpenGL 4.6 Core** (no funciona en macOS) y [`uv`](https://docs.astral.sh/uv/) (o `pip`).

```bash
uv sync
uv run python main.py
```

También puedes ejecutar el script instalado:

```bash
uv run operacion-tigre
```

## Controles

| Modo | Teclas | Acción |
| --- | --- | --- |
| **Campus 3D** | `W A S D` o `↑ ↓` | Caminar por el pabellón UNI |
| **Campus 3D** | `← / →` o arrastrar mouse | Girar cámara |
| **Campus 3D** | `E` / `Espacio` / `Enter` | Interactuar con la estación activa (rombo dorado) |
| **Minijuegos 2D** | `1–4`, flechas + `Enter` o clic | Elegir ataques, opciones de UNIBOT o pruebas (`¡PROTESTO!`) |
| **Arcade UNIBOT** | `A / D` o `← / →` + `Espacio` | Mover firewall y disparar a drones Anti-Fake |
| **Global** | `M` / `ESC` / `R` | Silenciar audio / Pausa / Reiniciar |

## Condiciones de victoria y derrota
- **Victoria:** Completar los **3 Tigres** antes de que el reloj llegue a `00:00` y con **Chamuyo HP > 0**.
- **Derrota:** El reloj de `05:00` llega a `00:00` o tu barra de **Chamuyo HP** cae a `0`.

## Dificultad y rejugabilidad
- **El rumor se enfría:** fuera de los minijuegos pierdes 0.4 HP/s; cada Tigre devuelve +25 HP.
- **Partidas distintas:** las opciones de UNIBOT y del Duelo se barajan en cada partida y la secuencia de ataques de Keiko cambia en cada ciclo.
- **Keiko (Lv.99, 150 HP):** anuncia su próximo ataque; al 50% entra en **FURIA** (+20 HP y +4 de daño). Spamear el mismo ataque no gana.
- **UNIBOT arcade:** curva de dificultad progresiva, drones blindados (2 impactos) y fugas que cuestan 9 HP.
- **Duelo:** 11 s por objeción; una respuesta errónea cuesta 20 HP.

## Créditos de referencias visuales
- Jefa final: retrato oficial de dominio público de Keiko Fujimori (Wikimedia Commons), deformado y reducido a paleta Game Boy (`tools/sprites/build_keiko_boss.py`).
- Estatua: modelada en Blender a partir de las proporciones de *Tiger Walking* de Hamish Mackie (CC BY-SA 4.0, Wikimedia Commons) (`tools/blender/build_tiger.py`).
- Aula: replica una foto real de un aula universitaria peruana, *Full classroom in the Faculty of Law and Political Science in National University of San Marcos* de QM Keen (CC BY-SA 4.0, Wikimedia Commons). Toma de ella el piso de granito pulido, el cielo raso blanco liso, las fluorescentes lineales con rejilla, las cortinas de los ventanales, las carpetas de madera con estructura negra y los muros crema con zócalo gris. Texturas PBR de Poly Haven (CC0) (`tools/blender/build_classroom.py`).

## Conceptos de Computación Gráfica aplicados (Semanas 9–12)
- **Pipeline moderno OpenGL 4.6 Core:** Direct State Access (`glCreate*`, `glNamedBufferStorage`, `glTextureStorage2D`), shaders GLSL 460 con `layout(binding)`, Uniform Buffer Object `std140` por frame y salida de depuración `KHR_debug`.
- **Sombras en tiempo real:** *shadow mapping* direccional 2048² con `sampler2DShadow` y PCF 3×3.
- **HDR + Bloom + Tonemapping:** framebuffer MSAA 4x `RGBA16F`, *bright-pass* y desenfoque gaussiano separable en **compute shaders**, tonemapping ACES.
- **Partículas en GPU:** simulación en *compute shader* sobre un SSBO (chispas doradas en el objetivo y confeti de victoria) dibujadas como *point sprites* HDR.
- **Filtrado anisotrópico 16×** (núcleo en 4.6) en la textura del piso.
- **Transformaciones 3D y cámara:** Matrices `Model`, `View` (`look_at`), `Perspective`, y **Matriz Normal** `(M^-1)^T` para normales correctas bajo escalado no uniforme.
- **Iluminación híbrida:** Blinn-Phong + *cel-shading* (Toon) + luz puntual dinámica en el monitor de UNIBOT + luz de borde (*rim lighting*) + niebla exponencial.
- **Modelos `.obj` y texturas 2D:** Personajes y estatua de bronce modelados en Blender (skin modifier + AO horneado en colores por vértice, `assets/models/*.obj` < 1 MB) y textura procedural `GL_TEXTURE_2D` con mipmaps en el piso del patio.
- **Post-procesado GLSL y blending:** Escenas 2D y HUD renderizados en `pygame.Surface` y compuestos en un *fullscreen quad* con shaders de pantalla Game Boy DMG, monitor CRT y transiciones animadas con `GL_BLEND`.

## Pruebas automatizadas y verificación OpenGL

```bash
uv run pytest -v
uv run python main.py --smoke-test
```
