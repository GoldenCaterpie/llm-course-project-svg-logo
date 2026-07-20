from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

SVG_RE = re.compile(r"<svg\b[\s\S]*?</svg\s*>", re.I)
SVG_START_RE = re.compile(r"<svg\b", re.I)
SVG_END_RE = re.compile(r"</svg\s*>", re.I)
HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
STYLE_COLOR_RE = re.compile(r"(?:^|;)\s*(fill|stroke|color|stop-color)\s*:\s*([^;]+)", re.I)

GRAPHIC_TAGS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text"}
RISKY_TAGS = {"script", "foreignobject", "image", "iframe", "object", "embed"}
COLOR_ATTRS = {"fill", "stroke", "color", "stop-color"}
DIM_ATTRS = {"r", "rx", "ry", "width", "height", "stroke-width"}
COORD_ATTRS = {"x", "y", "cx", "cy", "x1", "y1", "x2", "y2", "dx", "dy", "r", "rx", "ry", "width", "height", "points"}

COLOR_WORDS = {
    "red": ["red", "crimson", "scarlet", "burgundy", "maroon"],
    "orange": ["orange", "amber", "coral"],
    "yellow": ["yellow", "lemon"],
    "gold": ["gold", "golden"],
    "green": ["green", "lime", "emerald", "olive"],
    "teal": ["teal", "turquoise"],
    "cyan": ["cyan", "aqua"],
    "blue": ["blue", "azure", "cobalt"],
    "navy": ["navy"],
    "purple": ["purple", "violet", "lavender", "magenta"],
    "pink": ["pink", "rose"],
    "brown": ["brown", "tan", "beige"],
    "black": ["black"],
    "white": ["white"],
    "gray": ["gray", "grey", "silver"],
    "cream": ["cream", "ivory"],
}

SHAPE_WORDS = {
    "circle": ["circle", "circular", "disc", "disk", "round badge"],
    "rectangle": ["rectangle", "rectangular", "square"],
    "triangle": ["triangle", "triangular"],
    "ellipse": ["ellipse", "elliptical", "oval"],
    "line": ["line", "lines"],
    "text": ["text", "letter", "letters", "word", "words", "initial", "initials", "monogram", "typography"],
}

CSS_COLORS = {
    "black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0),
    "green": (0, 128, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
    "orange": (255, 165, 0), "purple": (128, 0, 128), "violet": (238, 130, 238),
    "pink": (255, 192, 203), "brown": (165, 42, 42), "gray": (128, 128, 128),
    "grey": (128, 128, 128), "silver": (192, 192, 192), "gold": (255, 215, 0),
    "navy": (0, 0, 128), "teal": (0, 128, 128), "cyan": (0, 255, 255),
    "aqua": (0, 255, 255), "magenta": (255, 0, 255), "maroon": (128, 0, 0),
    "olive": (128, 128, 0), "lime": (0, 255, 0), "beige": (245, 245, 220),
    "ivory": (255, 255, 240), "coral": (255, 127, 80), "turquoise": (64, 224, 208),
    "lavender": (230, 230, 250),
}

COLOR_PROTOTYPES = {
    "red": [(220, 45, 45), (170, 25, 45)],
    "orange": [(242, 145, 45), (255, 111, 70)],
    "yellow": [(245, 210, 55), (255, 235, 110)],
    "gold": [(201, 162, 39), (242, 169, 59)],
    "green": [(70, 160, 95), (35, 120, 70)],
    "teal": [(46, 180, 170), (35, 130, 135)],
    "cyan": [(30, 190, 220), (80, 210, 230)],
    "blue": [(55, 105, 200), (80, 145, 210)],
    "navy": [(15, 40, 80), (25, 60, 100)],
    "purple": [(125, 80, 180), (155, 80, 170)],
    "pink": [(230, 120, 165), (245, 165, 190)],
    "brown": [(135, 85, 50), (120, 60, 45)],
    "black": [(15, 15, 20), (35, 35, 40)],
    "white": [(250, 250, 250), (235, 240, 245)],
    "gray": [(130, 130, 135), (180, 185, 190)],
    "cream": [(246, 238, 215), (255, 248, 230)],
}


def clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def local_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    return name.split("}", 1)[-1].split(":", 1)[-1].lower()


def get_attr(elem: ET.Element, wanted: str) -> str | None:
    for key, value in elem.attrib.items():
        if local_name(key) == wanted.lower():
            return value
    return None


def has_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-zA-Z]){re.escape(phrase)}(?![a-zA-Z])", text, re.I) is not None


def find_groups(text: str, groups: dict[str, list[str]]) -> list[str]:
    return [name for name, phrases in groups.items() if any(has_phrase(text, p) for p in phrases)]


def normalize_hex(value: str) -> str | None:
    value = value.strip().lower()
    if re.fullmatch(r"#[0-9a-f]{3}", value):
        return "#" + "".join(ch * 2 for ch in value[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", value):
        return value
    return None


def color_to_rgb(value: str) -> tuple[int, int, int] | None:
    value = value.strip().lower()
    if value in {"", "none", "transparent", "inherit", "currentcolor"} or value.startswith("url("):
        return None
    h = normalize_hex(value)
    if h:
        return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
    m = re.fullmatch(r"rgb\(\s*([^)]+)\)", value, re.I)
    if m:
        parts = [x.strip() for x in m.group(1).split(",")]
        if len(parts) != 3:
            return None
        out = []
        for part in parts:
            try:
                if part.endswith("%"):
                    out.append(round(clamp(float(part[:-1]) / 100) * 255))
                else:
                    out.append(round(clamp(float(part) / 255) * 255))
            except ValueError:
                return None
        return tuple(out)  # type: ignore[return-value]
    return CSS_COLORS.get(value)


def extract_svg(output: str) -> dict[str, Any]:
    matches = list(SVG_RE.finditer(output))
    if not matches:
        return {
            "svg": None,
            "prefix": output.strip(),
            "suffix": "",
            "complete_count": 0,
            "start_count": len(SVG_START_RE.findall(output)),
            "end_count": len(SVG_END_RE.findall(output)),
        }
    first = matches[0]
    return {
        "svg": first.group(0),
        "prefix": output[:first.start()].strip(),
        "suffix": output[first.end():].strip(),
        "complete_count": len(matches),
        "start_count": len(SVG_START_RE.findall(output)),
        "end_count": len(SVG_END_RE.findall(output)),
    }


def parse_viewbox(root: ET.Element) -> tuple[bool, bool, str | None]:
    raw = get_attr(root, "viewbox")
    if raw is None:
        return False, False, None
    parts = [x for x in re.split(r"[\s,]+", raw.strip()) if x]
    if len(parts) != 4:
        return False, False, raw
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return False, False, raw
    valid = all(math.isfinite(x) for x in nums)
    return valid, valid and nums == [0.0, 0.0, 256.0, 256.0], raw


def collect_colors(root: ET.Element) -> dict[str, Any]:
    raw: list[str] = []
    rgb: list[tuple[int, int, int]] = []
    for elem in root.iter():
        for key, value in elem.attrib.items():
            name = local_name(key)
            candidates: list[str] = []
            if name in COLOR_ATTRS:
                candidates.append(value)
            elif name == "style":
                candidates.extend(m.group(2) for m in STYLE_COLOR_RE.finditer(value))
            for candidate in candidates:
                candidate = candidate.strip().lower()
                if (
                    not candidate
                    or candidate.startswith("url(")
                    or candidate in {"none", "transparent", "inherit", "currentcolor"}
                ):
                    continue
                raw.append(candidate)
                parsed = color_to_rgb(candidate)
                if parsed is not None:
                    rgb.append(parsed)
    return {"raw": raw, "distinct": sorted(set(raw)), "rgb": rgb}


def safety_info(root: ET.Element) -> dict[str, Any]:
    risky, events, external = set(), set(), []
    for elem in root.iter():
        tag = local_name(elem.tag)
        if tag in RISKY_TAGS:
            risky.add(tag)
        for key, value in elem.attrib.items():
            name = local_name(key)
            if name.startswith("on"):
                events.add(name)
            if name == "href" and value.strip() and not value.strip().startswith("#"):
                external.append(value.strip())
    return {"risky_tags": sorted(risky), "event_attributes": sorted(events), "external_references": external}


def is_visible_candidate(elem: ET.Element) -> bool:
    style = (get_attr(elem, "style") or "").lower().replace(" ", "")
    if (get_attr(elem, "display") or "").lower() == "none" or "display:none" in style:
        return False
    if (get_attr(elem, "visibility") or "").lower() in {"hidden", "collapse"}:
        return False
    opacity = get_attr(elem, "opacity")
    if opacity:
        try:
            if float(opacity) <= 0:
                return False
        except ValueError:
            pass
    tag = local_name(elem.tag)
    for attr in ({"r"} if tag == "circle" else {"rx", "ry"} if tag == "ellipse" else {"width", "height"} if tag == "rect" else set()):
        raw = get_attr(elem, attr)
        if raw:
            nums = NUMBER_RE.findall(raw)
            if nums and float(nums[0]) <= 0:
                return False
    fill = (get_attr(elem, "fill") or "").lower()
    stroke = (get_attr(elem, "stroke") or "").lower()
    if fill in {"none", "transparent"} and stroke in {"", "none", "transparent"}:
        return False
    return True


def duplicate_ratio(root: ET.Element) -> float:
    items = [ET.tostring(e, encoding="unicode") for e in root.iter() if local_name(e.tag) in GRAPHIC_TAGS]
    return 0.0 if not items else (len(items) - len(set(items))) / len(items)


def first_number(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    match = NUMBER_RE.search(value)
    if match is None:
        return default
    try:
        number = float(match.group(0))
    except ValueError:
        return default
    return number if math.isfinite(number) else default


def simple_bbox(elem: ET.Element) -> tuple[float, float, float, float] | None:
    """
    Estimate a bounding box for basic SVG shapes.

    Returns None for elements such as <path> whose visible bounds cannot be
    reliably estimated without a renderer.
    """
    tag = local_name(elem.tag)

    if tag == "circle":
        cx = first_number(get_attr(elem, "cx"))
        cy = first_number(get_attr(elem, "cy"))
        r = max(0.0, first_number(get_attr(elem, "r")))
        return cx - r, cy - r, cx + r, cy + r

    if tag == "ellipse":
        cx = first_number(get_attr(elem, "cx"))
        cy = first_number(get_attr(elem, "cy"))
        rx = max(0.0, first_number(get_attr(elem, "rx")))
        ry = max(0.0, first_number(get_attr(elem, "ry")))
        return cx - rx, cy - ry, cx + rx, cy + ry

    if tag == "rect":
        x = first_number(get_attr(elem, "x"))
        y = first_number(get_attr(elem, "y"))
        width = max(0.0, first_number(get_attr(elem, "width")))
        height = max(0.0, first_number(get_attr(elem, "height")))
        return x, y, x + width, y + height

    if tag == "line":
        x1 = first_number(get_attr(elem, "x1"))
        y1 = first_number(get_attr(elem, "y1"))
        x2 = first_number(get_attr(elem, "x2"))
        y2 = first_number(get_attr(elem, "y2"))
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    if tag in {"polygon", "polyline"}:
        raw = get_attr(elem, "points") or ""
        nums = [float(x) for x in NUMBER_RE.findall(raw)]
        if len(nums) < 4:
            return None
        xs = nums[0::2]
        ys = nums[1::2]
        if not xs or not ys:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    return None


def canvas_intersection_info(
    graphics: list[ET.Element],
    canvas: tuple[float, float, float, float] = (0.0, 0.0, 256.0, 256.0),
) -> dict[str, Any]:
    """
    Check whether basic shapes intersect the target canvas.

    This is deliberately conservative: if an element is a <path> or another
    shape whose bounds cannot be estimated safely, it is marked unassessable
    rather than treated as off-canvas.
    """
    left, top, right, bottom = canvas
    assessable = 0
    intersecting = 0
    unassessable = 0

    for elem in graphics:
        bbox = simple_bbox(elem)
        if bbox is None:
            unassessable += 1
            continue

        assessable += 1
        x1, y1, x2, y2 = bbox
        intersects = not (
            x2 < left
            or x1 > right
            or y2 < top
            or y1 > bottom
        )
        if intersects:
            intersecting += 1

    ratio = None if assessable == 0 else intersecting / assessable

    return {
        "assessable": assessable,
        "intersecting": intersecting,
        "unassessable": unassessable,
        "intersection_ratio": ratio,
    }


def geometry_quality(root: ET.Element) -> tuple[float, float, dict[str, Any]]:
    checked = bad = 0
    coords: list[float] = []
    for elem in root.iter():
        for key, raw in elem.attrib.items():
            name = local_name(key)
            nums = NUMBER_RE.findall(raw)
            if name in DIM_ATTRS and nums:
                checked += 1
                try:
                    value = float(nums[0])
                    if not math.isfinite(value) or value < 0:
                        bad += 1
                except ValueError:
                    bad += 1
            if name in COORD_ATTRS:
                for text in nums:
                    try:
                        value = float(text)
                        if math.isfinite(value):
                            coords.append(value)
                    except ValueError:
                        pass
    dim_q = 1.0 if checked == 0 else 1.0 - bad / checked
    if not coords:
        coord_q = 1.0
    else:
        severity = [0.0 if abs(v) <= 512 else clamp((abs(v) - 512) / (4096 - 512)) for v in coords]
        coord_q = 1.0 - statistics.mean(severity)
    return clamp(dim_q), clamp(coord_q), {"checked_dimensions": checked, "invalid_dimensions": bad, "coordinate_values": len(coords)}


def count_quality(count: int) -> float:
    if count <= 0: return 0.0
    if count == 1: return 0.5
    if count <= 42: return 1.0
    if count <= 80: return 1.0 - 0.6 * ((count - 42) / 38)
    if count <= 160: return 0.4 * (1 - (count - 80) / 80)
    return 0.0


def duplicate_quality(ratio: float) -> float:
    if ratio <= 0.10: return 1.0
    if ratio <= 0.50: return 1.0 - 0.75 * ((ratio - 0.10) / 0.40)
    return max(0.0, 0.25 * (1 - (ratio - 0.50) / 0.50))


def palette_quality(count: int) -> float:
    if count <= 0: return 0.0
    if count == 1: return 2 / 3
    if count <= 17: return 1.0
    if count <= 30: return 1.0 - 0.6 * ((count - 17) / 13)
    if count <= 60: return 0.4 * (1 - (count - 30) / 30)
    return 0.0


def length_quality(length: int) -> float:
    if length < 80: return 0.0
    if length < 120: return (length - 80) / 40
    if length <= 8000: return 1.0
    if length <= 20000: return 1.0 - (length - 8000) / 12000
    return 0.0


def rgb_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def prompt_fidelity(prompt: str, root: ET.Element, colors: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    criteria: list[tuple[str, float, float]] = []
    details: dict[str, Any] = {}

    requested_hex = sorted({normalize_hex(x) for x in HEX_RE.findall(prompt)} - {None})
    requested_colors = find_groups(prompt.lower(), COLOR_WORDS)
    requested_shapes = find_groups(prompt.lower(), SHAPE_WORDS)
    details.update({"requested_hex": requested_hex, "requested_colors": requested_colors, "requested_shapes": requested_shapes})

    if requested_hex:
        svg_rgb = set(colors["rgb"])
        matched = sum(color_to_rgb(h) in svg_rgb for h in requested_hex)
        value = matched / len(requested_hex)
        criteria.append(("exact_hex", 10.0, value))
        details["exact_hex_ratio"] = value

    if requested_colors:
        per_color = {}
        for group in requested_colors:
            if not colors["rgb"]:
                per_color[group] = 0.0
                continue
            best = min(rgb_distance(c, p) for c in colors["rgb"] for p in COLOR_PROTOTYPES[group])
            per_color[group] = clamp(1 - best / 170)
        value = statistics.mean(per_color.values())
        criteria.append(("named_colors", 8.0, value))
        details["named_color_scores"] = per_color

    tags = Counter(local_name(e.tag) for e in root.iter())
    non_text_shapes = [s for s in requested_shapes if s != "text"]
    if non_text_shapes:
        per_shape = {}
        for shape in non_text_shapes:
            direct = {
                "circle": tags["circle"] > 0 or tags["ellipse"] > 0,
                "rectangle": tags["rect"] > 0,
                "triangle": tags["polygon"] > 0,
                "ellipse": tags["ellipse"] > 0 or tags["circle"] > 0,
                "line": tags["line"] > 0 or tags["polyline"] > 0,
            }.get(shape, False)
            per_shape[shape] = 1.0 if direct else 0.35 if tags["path"] > 0 else 0.0
        value = statistics.mean(per_shape.values())
        criteria.append(("basic_shapes", 4.0, value))
        details["shape_scores"] = per_shape

    if "text" in requested_shapes:
        has_text = tags["text"] > 0
        criteria.append(("text_presence", 4.0, 1.0 if has_text else 0.0))
        details["has_text_element"] = has_text

    if not criteria:
        return 20.0, {**details, "note": "No reliable programmatic prompt checks; neutral full score."}

    earned = sum(w * q for _, w, q in criteria)
    possible = sum(w for _, w, _ in criteria)
    details["criteria"] = {name: {"weight": w, "quality": q} for name, w, q in criteria}
    return 20.0 * earned / possible, details


def score_svg(prompt: str, output: str) -> dict[str, Any]:
    extracted = extract_svg(output)
    svg = extracted["svg"]
    breakdown = {"structure_and_safety": 0.0, "content_and_geometry": 0.0, "prompt_fidelity": 0.0, "complexity_and_degeneration": 0.0}
    details: dict[str, Any] = {"extraction": extracted}
    caps: list[dict[str, Any]] = []

    structure = 5.0 if svg is not None else 2.0 if extracted["start_count"] > 0 else 0.0
    if svg is None:
        breakdown["structure_and_safety"] = structure
        caps.append({"reason": "no complete SVG block", "maximum_total": 5.0})
        return {"total": round(min(structure, 5.0), 2), "breakdown": breakdown, "details": details, "caps_applied": caps}

    try:
        root = ET.fromstring(svg)
        structure += 15.0
    except ET.ParseError as error:
        details["parse_error"] = str(error)
        structure += 3.0 if extracted["complete_count"] == 1 else 0.0
        structure += 2.0 if not extracted["prefix"] else 0.0
        structure += 2.0 if not extracted["suffix"] else 0.0
        breakdown["structure_and_safety"] = structure
        caps.append({"reason": "XML parse failed", "maximum_total": 15.0})
        return {"total": round(min(structure, 15.0), 2), "breakdown": {k: round(v, 2) for k, v in breakdown.items()}, "details": details, "caps_applied": caps}

    root_is_svg = local_name(root.tag) == "svg"
    namespace_ok = isinstance(root.tag, str) and root.tag.startswith("{http://www.w3.org/2000/svg}")
    structure += 3.0 if root_is_svg else 0.0
    structure += 2.0 if namespace_ok else 0.0
    vb_valid, vb_exact, vb_raw = parse_viewbox(root)
    structure += 8.0 if vb_exact else 4.0 if vb_valid else 0.0
    structure += 3.0 if extracted["complete_count"] == 1 else 0.0

    extra_chars = len(extracted["prefix"]) + len(extracted["suffix"])
    output_length = max(1, len(output.strip()))
    extra_ratio = extra_chars / output_length

    if extra_chars == 0:
        cleanliness_quality = 1.0
    else:
        by_length = clamp(1.0 - extra_chars / 200.0)
        by_ratio = clamp(1.0 - extra_ratio / 0.25)
        cleanliness_quality = min(by_length, by_ratio)

    structure += 4.0 * cleanliness_quality
    safety = safety_info(root)
    issue_types = sum([bool(safety["risky_tags"]), bool(safety["event_attributes"]), bool(safety["external_references"])])
    structure += 5.0 * (1 - issue_types / 3)
    breakdown["structure_and_safety"] = structure
    details.update({
        "root_is_svg": root_is_svg,
        "namespace_ok": namespace_ok,
        "viewbox": {"raw": vb_raw, "valid": vb_valid, "exact_256": vb_exact},
        "safety": safety,
        "output_cleanliness": {
            "extra_characters": extra_chars,
            "extra_ratio": extra_ratio,
            "quality": cleanliness_quality,
        },
    })

    graphics = [e for e in root.iter() if local_name(e.tag) in GRAPHIC_TAGS]
    visible = [e for e in graphics if is_visible_candidate(e)]
    content = 0.0 if not visible else 3.0 if len(visible) == 1 else 6.0
    content += 5.0 * count_quality(len(graphics))
    dim_q, coord_q, geom_details = geometry_quality(root)
    content += 6.0 * dim_q + 4.0 * coord_q
    dup = duplicate_ratio(root)
    content += 4.0 * duplicate_quality(dup)
    canvas_info = canvas_intersection_info(graphics)
    breakdown["content_and_geometry"] = content
    details.update({
        "graphic_count": len(graphics),
        "visible_graphic_count": len(visible),
        "geometry": geom_details,
        "dimension_quality": dim_q,
        "coordinate_quality": coord_q,
        "duplicate_ratio": dup,
        "canvas_intersection": canvas_info,
    })

    colors = collect_colors(root)
    prompt_score, prompt_details = prompt_fidelity(prompt, root, colors)
    breakdown["prompt_fidelity"] = prompt_score
    details["prompt_fidelity"] = prompt_details

    complexity = 3.0 * palette_quality(len(colors["distinct"]))
    complexity += 2.0 * length_quality(len(svg))
    long_lines = [line.strip() for line in svg.splitlines() if len(line.strip()) >= 15]
    repeat_ratio = 0.0 if not long_lines else (len(long_lines) - len(set(long_lines))) / len(long_lines)
    complexity += 2.0 * (1 - repeat_ratio)
    chars_per_graphic = len(svg) / len(graphics) if graphics else float("inf")
    efficiency = 0.0 if not graphics else 1.0 if 20 <= chars_per_graphic <= 800 else clamp(chars_per_graphic / 20) if chars_per_graphic < 20 else clamp(1 - (chars_per_graphic - 800) / 2200)
    complexity += 3.0 * efficiency
    breakdown["complexity_and_degeneration"] = complexity
    details.update({"distinct_color_count": len(colors["distinct"]), "svg_character_length": len(svg), "repeated_line_ratio": repeat_ratio, "chars_per_graphic": chars_per_graphic})

    total = sum(breakdown.values())
    maximum = 100.0

    if not root_is_svg:
        maximum = min(maximum, 20.0)
        caps.append({"reason": "root tag is not svg", "maximum_total": 20.0})

    if issue_types:
        maximum = min(maximum, 20.0)
        caps.append({"reason": "unsafe or external content", "maximum_total": 20.0})

    if not visible:
        maximum = min(maximum, 30.0)
        caps.append({"reason": "no potentially visible graphics", "maximum_total": 30.0})

    # A large amount of text outside the SVG is a serious failure for a
    # task that explicitly requires SVG-only output. Small wrappers such as
    # a short Markdown fence receive only a smooth score reduction.
    if extra_chars > 1000 or extra_ratio > 0.30:
        maximum = min(maximum, 50.0)
        caps.append({"reason": "large amount of text outside SVG", "maximum_total": 50.0})
    elif extra_chars > 200 or extra_ratio > 0.10:
        maximum = min(maximum, 70.0)
        caps.append({"reason": "substantial text outside SVG", "maximum_total": 70.0})

    if extracted["complete_count"] > 1 or extracted["start_count"] > 1:
        maximum = min(maximum, 60.0)
        caps.append({"reason": "multiple SVG documents", "maximum_total": 60.0})

    # Moderate repetition is scored continuously. Extremely repetitive
    # output receives a cap because otherwise its perfect syntax can hide
    # a clear generation collapse.
    if dup >= 0.80 or repeat_ratio >= 0.80 or len(graphics) > 160:
        maximum = min(maximum, 45.0)
        caps.append({"reason": "severe repeated-content degeneration", "maximum_total": 45.0})
    elif dup >= 0.55 or repeat_ratio >= 0.55 or len(graphics) > 100:
        maximum = min(maximum, 60.0)
        caps.append({"reason": "strong repeated-content degeneration", "maximum_total": 60.0})

    # Only apply this cap when every graphic is a basic shape whose bounds
    # can be estimated. Unknown <path> bounds never trigger the cap.
    if (
        graphics
        and canvas_info["assessable"] == len(graphics)
        and canvas_info["intersecting"] == 0
    ):
        maximum = min(maximum, 35.0)
        caps.append({"reason": "all assessable graphics are outside the canvas", "maximum_total": 35.0})

    total = min(total, maximum)
    return {"total": round(total, 2), "breakdown": {k: round(v, 2) for k, v in breakdown.items()}, "details": details, "caps_applied": caps}


def prompt_and_answer(sample: dict[str, Any]) -> tuple[str, str]:
    prompt = answer = ""
    for message in sample.get("messages", []):
        if message.get("role") == "user" and not prompt:
            prompt = message.get("content", "")
        elif message.get("role") == "assistant":
            answer = message.get("content", "")
    return prompt, answer


def evaluate_dataset(path: Path) -> dict[str, Any]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            prompt, answer = prompt_and_answer(sample)
            result = score_svg(prompt, answer)
            rows.append({"index": index, "total": result["total"], "breakdown": result["breakdown"], "caps_applied": result["caps_applied"]})
    scores = [row["total"] for row in rows]
    mean_breakdown = {}
    if rows:
        for key in rows[0]["breakdown"]:
            mean_breakdown[key] = statistics.mean(
                row["breakdown"][key] for row in rows
            )
    summary = {
        "samples": len(rows),
        "mean": statistics.mean(scores) if scores else 0.0,
        "median": statistics.median(scores) if scores else 0.0,
        "min": min(scores) if scores else 0.0,
        "max": max(scores) if scores else 0.0,
        "below_60": sum(x < 60 for x in scores),
        "below_80": sum(x < 80 for x in scores),
        "mean_breakdown": mean_breakdown,
    }
    return {"summary": summary, "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reward V2 for SVG logo generation")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.dataset:
        report = evaluate_dataset(args.dataset)
    elif args.output_file:
        report = score_svg(args.prompt, args.output_file.read_text(encoding="utf-8"))
    else:
        parser.error("Use --dataset or --output-file")
    if args.dataset:
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved to: {args.save}")


if __name__ == "__main__":
    main()
