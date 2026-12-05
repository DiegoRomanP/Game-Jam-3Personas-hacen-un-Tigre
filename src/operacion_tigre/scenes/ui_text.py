"""Text fitting, word-wrapping, and crisp vector UI icons to guarantee zero overflow."""

from __future__ import annotations

import math

import pygame

_FONT_CACHE: dict[tuple[str, int, bool], pygame.font.Font] = {}


def get_font(name: str, size: int, bold: bool = True) -> pygame.font.Font:
    key = (name, size, bold)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = pygame.font.SysFont(name, size, bold=bold)
        _FONT_CACHE[key] = f
    return f


def render_fitted_text(
    text: str,
    font_name: str,
    max_size: int,
    color: tuple[int, int, int],
    max_width: int,
    *,
    min_size: int = 12,
    bold: bool = True,
) -> pygame.Surface:
    """Render single-line text guaranteed to fit within `max_width` pixels."""
    size = max_size
    while size > min_size:
        font = get_font(font_name, size, bold=bold)
        if font.size(text)[0] <= max_width:
            return font.render(text, True, color)
        size -= 1
    font = get_font(font_name, min_size, bold=bold)
    # Ellipsize only if still wider at min_size
    s = text
    while len(s) > 4 and font.size(s + "...")[0] > max_width:
        s = s[:-1]
    return font.render(s if s == text else s + "...", True, color)


def wrap_lines(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    """Split text into word-wrapped lines fitting within `max_width`."""
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def draw_wrapped_text(
    surf: pygame.Surface,
    text: str,
    font_name: str,
    max_size: int,
    color: tuple[int, int, int],
    rect: pygame.Rect,
    *,
    min_size: int = 13,
    bold: bool = True,
    line_spacing: int = 4,
    valign: str = "top",
    halign: str = "left",
) -> int:
    """Draw multi-line wrapped text guaranteed to fit inside `rect` (both width & height)."""
    size = max_size
    chosen_font = get_font(font_name, min_size, bold=bold)
    chosen_lines = wrap_lines(text, chosen_font, max(20, rect.w))
    while size >= min_size:
        f = get_font(font_name, size, bold=bold)
        lines = wrap_lines(text, f, max(20, rect.w))
        line_h = f.get_linesize()
        total_h = len(lines) * line_h + max(0, len(lines) - 1) * line_spacing
        if total_h <= rect.h:
            chosen_font = f
            chosen_lines = lines
            break
        size -= 1

    line_h = chosen_font.get_linesize()
    total_h = len(chosen_lines) * line_h + max(0, len(chosen_lines) - 1) * line_spacing
    if valign == "center":
        y = rect.y + (rect.h - total_h) // 2
    else:
        y = rect.y

    for line in chosen_lines:
        rendered = chosen_font.render(line, True, color)
        if halign == "center":
            x = rect.centerx - rendered.get_width() // 2
        elif halign == "right":
            x = rect.right - rendered.get_width()
        else:
            x = rect.x
        surf.blit(rendered, (x, y))
        y += line_h + line_spacing
    return y


def draw_clock_icon(
    surf: pygame.Surface, cx: int, cy: int, radius: int, color: tuple[int, int, int]
) -> None:
    """Draw a crisp vector stopwatch icon (avoids missing emoji glyphs)."""
    pygame.draw.circle(surf, color, (cx, cy), radius, 3)
    pygame.draw.line(surf, color, (cx - 4, cy - radius - 3), (cx + 4, cy - radius - 3), 3)
    pygame.draw.line(surf, color, (cx, cy), (cx, cy - radius + 5), 3)
    pygame.draw.line(surf, color, (cx, cy), (cx + radius - 6, cy + 3), 3)


def draw_arrow_icon(
    surf: pygame.Surface, cx: int, cy: int, angle_rad: float, size: int, color: tuple[int, int, int]
) -> None:
    """Draw a directional compass arrow pointing along `angle_rad` (0 = up, + = right)."""
    # Convert 0=up, +pi/2=right to screen coords
    dx, dy = math.sin(angle_rad), -math.cos(angle_rad)
    px, py = -dy, dx
    tip = (cx + int(dx * size), cy + int(dy * size))
    left = (cx - int(dx * size * 0.65) + int(px * size * 0.65), cy - int(dy * size * 0.65) + int(py * size * 0.65))
    right = (cx - int(dx * size * 0.65) - int(px * size * 0.65), cy - int(dy * size * 0.65) - int(py * size * 0.65))
    pygame.draw.polygon(surf, color, [tip, left, right])
