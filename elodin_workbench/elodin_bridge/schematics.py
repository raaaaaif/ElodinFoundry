"""Generate validated native `elodin.ui` Python schematics from real DB component schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

PALETTE = ["cyan", "orange", "mint", "pink", "yellow", "hyperblue"]


def generate_python_schematic(
    components: Iterable[str],
    *,
    frame: str = "ENU",
    camera_pos: tuple[float, float, float] = (12.0, 12.0, 8.0),
    look_at: Optional[str] = None,
    sphere_radius: float = 0.35,
) -> str:
    """Generate a clean, valid `elodin.ui` Python schematic script with `build()`."""
    comp_list = [c.strip() for c in components if c.strip() and not c.startswith("Globals")]
    world_pos_entities: list[str] = []
    graph_targets: list[str] = []

    for c in comp_list:
        if c.endswith(".world_pos"):
            ent = c.rsplit(".", 1)[0]
            if ent not in world_pos_entities:
                world_pos_entities.append(ent)
        elif "." in c and not any(c.endswith(suf) for suf in (".seed", ".inertia", ".tick")):
            if len(graph_targets) < 6:
                graph_targets.append(c)

    if not graph_targets and world_pos_entities:
        graph_targets.append(f"{world_pos_entities[0]}.world_pos")

    primary = world_pos_entities[0] if world_pos_entities else None
    cx, cy, cz = (round(float(v), 4) for v in camera_pos)
    if look_at:
        look_expr = look_at
        # EQL tuple syntax rejects unary minus/scientific notation in some parsers; keep fixed decimals
        pos_expr = f"(0,0,0,0,{abs(cx):.4f},{abs(cy):.4f},{abs(cz):.4f})"
    elif primary:
        look_expr = f"{primary}.world_pos"
        pos_expr = f"{primary}.world_pos.translate({cx:.4f}, {cy:.4f}, {cz:.4f})"
    else:
        look_expr = "(0,0,0,0,0,0,0)"
        pos_expr = f"(0,0,0,0,{abs(cx):.4f},{abs(cy):.4f},{abs(cz):.4f})"

    obj_blocks = []
    for idx, ent in enumerate(world_pos_entities[:8]):
        color = PALETTE[idx % len(PALETTE)]
        obj_blocks.append(
            f'        ui.object_3d("{ent}.world_pos", mesh=ui.sphere(radius={sphere_radius}, color="{color}")),'
        )
        obj_blocks.append(
            f'        ui.line_3d("{ent}.world_pos", line_width=4.0, perspective=False, color="{color}"),'
        )

    graph_target = graph_targets[0] if graph_targets else "tick"
    if len(graph_targets) > 1:
        graph_expr = f'"({", ".join(graph_targets[:4])})"'
    else:
        graph_expr = f'"{graph_target}"'
    objs_joined = "\n".join(obj_blocks) if obj_blocks else ""

    return f'''"""Auto-generated Elodin native schematic (compatible with `elodin editor --schematic`)."""
import elodin.ui as ui


def build():
    return ui.schematic(
        ui.hsplit(
            ui.tabs(
                ui.viewport(
                    name="3D Viewport",
                    pos="{pos_expr}",
                    look_at="{look_expr}",
                    show_grid=True,
                    hdr=True,
                ),
                share=0.62,
            ),
            ui.vsplit(
                ui.tabs(
                    ui.graph({graph_expr}, name="Telemetry"),
                    share=0.65,
                ),
                ui.tabs(
                    ui.inspector(),
                    share=0.35,
                ),
                share=0.38,
            ),
        ),
{objs_joined}
        coordinate=ui.coordinate(frame="{frame}"),
    )
'''


def write_schematic_for_db(
    db_path: Path,
    components: Iterable[str],
    *,
    out_path: Optional[Path] = None,
    frame: str = "ENU",
    camera_pos: tuple[float, float, float] = (12.0, 12.0, 8.0),
    sphere_radius: float = 0.35,
) -> Path:
    """Write a native `elodin.ui` schematic next to a DB directory."""
    target = out_path or (db_path.parent / f"{db_path.name}_schematic.py")
    target.parent.mkdir(parents=True, exist_ok=True)
    src = generate_python_schematic(
        components,
        frame=frame,
        camera_pos=camera_pos,
        sphere_radius=sphere_radius,
    )
    target.write_text(src, encoding="utf-8")
    return target
