---
id: "05_schematics_and_visualization"
title: "Python Schematics (elodin.ui), KDL Emission & Elodin Editor Visualization"
elodin_version: "0.21.1"
tags: ["schematic", "elodin.ui", "viewport", "graph", "object_3d", "sphere", "line_3d", "coordinate", "kdl", "editor"]
summary: "Native elodin.ui Python schematics (viewport, graph, object_3d, line_3d), w.schematic(), and elodin editor CLI."
---

# Schematics & 3D Visualization (`elodin.ui`)

In Elodin v0.21.1, author schematics in typed Python using `import elodin.ui as ui` rather than hand-editing raw KDL. A Python schematic file exposing `build() -> ui.Schematic` works both inside `w.schematic(...)` and directly with `elodin editor --schematic`.

## Complete Copy-Paste Python Schematic (`schematic.py`)

```python
import elodin.ui as ui

def build() -> ui.Schematic:
    return ui.schematic(
        ui.hsplit(
            ui.tabs(
                ui.viewport(
                    name="3D Viewport",
                    pos="ball.world_pos.translate_world(8, -8, 5)",
                    look_at="ball.world_pos",
                    fov=45.0,
                    hdr=True,
                    show_grid=True,
                    active=True,
                ),
                share=0.62,
            ),
            ui.vsplit(
                ui.tabs(
                    ui.graph("ball.world_pos", name="Position"),
                    ui.graph("ball.world_vel", name="Velocity"),
                    share=0.65,
                ),
                ui.tabs(ui.inspector(), share=0.35),
                share=0.38,
            ),
        ),
        ui.object_3d(
            "ball.world_pos",
            mesh=ui.sphere(radius=0.25, color="orange"),
        ),
        ui.line_3d(
            "ball.world_pos",
            line_width=3.0,
            perspective=False,
            color="cyan",
        ),
        ui.vector_arrow(
            "ball.world_vel[3],ball.world_vel[4],ball.world_vel[5]",
            origin="ball.world_pos",
            scale=0.5,
            name="Velocity",
            color=ui.color(255, 230, 51, 180),
        ),
        ui.object_3d(
            "(0,0,0,1, 0,0,0)",
            mesh=ui.plane(width=200.0, depth=200.0, color=ui.color(32, 128, 32, 125)),
        ),
        coordinate=ui.coordinate(frame="ENU"),
    )

if __name__ == "__main__":
    print(build().emit_kdl())
```

## Key `elodin.ui` Primitives (Verified v0.21.1)

- **Root**: `ui.schematic(*elems, coordinate=ui.coordinate(frame="ENU"), environment=None, theme=None, timeline=None)`
- **Layouts**: `ui.hsplit(*children, share=...)`, `ui.vsplit(*children, share=...)`, `ui.tabs(*children, share=...)`, `ui.inspector()`, `ui.hierarchy()`, `ui.schematic_tree()`.
- **Panels**:
  - `ui.viewport(name=..., pos=..., look_at=..., fov=45.0, hdr=True, show_grid=True, active=True, cinematic=False, smoothing=0.0, frame=None)`
  - `ui.graph(eql, name=..., graph_type=None, locked=False, auto_y_range=True, y_min=None, y_max=None)` (pass comma-separated EQL string for multi-series: `"sat.radius, sat.speed"`)
  - `ui.query_plot(name=..., query=..., ...)` (use for EQL geo conversions / SQL)
- **3D Scene Elements**:
  - `ui.object_3d(eql, mesh=..., frame=None, orientation=None, icon=None)`
  - Meshes: `ui.sphere(radius=..., color=..., emissivity=0.0)`, `ui.box(x=..., y=..., z=..., color=...)`, `ui.cylinder(radius=..., height=..., color=...)`, `ui.plane(width=..., depth=..., color=...)`, `ui.glb("model.glb", scale=1.0, translate=(0,0,0), rotate=(0,0,0))`.
  - `ui.line_3d(eql, line_width=2.0, color="white", perspective=True, frame=None)`
  - `ui.vector_arrow(vector, origin=..., scale=..., name=..., color=...)`
  - Colors: named (`"orange"`, `"cyan"`, `"yellow"`, `"pink"`, `"mint"`, `"white"`, `"hyperblue"`, `"yolk"`) or `ui.color(r, g, b, a)` with `0..255` integer channels.
- **Coordinate Frames**: `ui.coordinate(frame="ENU" | "NED" | "ECEF", lat=None, lon=None, alt=None)`.
  - Camera `pos` is a 7-vector pose literal `"(0,0,0,0, 10,5,6)"` or EQL formula:
    - World-fixed chase: `"drone.world_pos.translate_world(-5, -5, 3)"`
    - Body-frame FPV: `"car.world_pos.translate_x(-2.0).translate_z(1.0)"`
  - For orbital ECEF scenes with built-in 3D Earth: set `coordinate=ui.coordinate(frame="ECEF")`, `environment=ui.environment(sun=ui.sun(), ambient=0.05, earth=ui.earth())`, and **exactly one** `ui.viewport(..., cinematic=True, hdr=False)` (never mix `cinematic=True` and `hdr=True`).

## Attaching to a World & Launching `elodin editor`

```python
# Embed schematic into DB (written to {db_path}/assets/schematics/main.kdl)
w.schematic(build(), "main.kdl")
```

```bash
# Open a recorded DB with an external Python or KDL schematic
elodin editor ./sim_db --schematic ./schematic.py
elodin editor ./sim_db --schematic ./main.kdl --addr 127.0.0.1:14200 --read-only

# Replay progressively like a live session
elodin editor ./sim_db --replay --schematic ./schematic.py

# Live-reload a Python schematic against a running DB
elodin ui watch ./schematic.py --db 127.0.0.1:2240

# Headless GPU screenshot capture via native Editor
ELODIN_SCREENSHOT=./frame.png ELODIN_SCREENSHOT_DELAY=6 ELODIN_SCREENSHOT_EXIT=1 \
  elodin editor --addr 127.0.0.1:14200 --offline --schematic ./schematic.py ./sim_db
```

**Asset root resolution** for `.glb` / textures: `$ELODIN_ASSETS` -> `<sim_dir>/assets` -> `<cwd>/assets` -> nearest ancestor `assets/`. When recording with `db_path=...`, assets are ingested once into `{db_path}/assets/` and local paths become `db:...` for portable replay.
