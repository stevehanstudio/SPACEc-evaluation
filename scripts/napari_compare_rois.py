#!/usr/bin/env python3
"""Interactive napari comparison of production, Cellpose-SAM, DAPI2 and expansion masks.

Launch from the evaluation root with a napari-capable environment:

    conda activate napari-env
    python scripts/napari_compare_rois.py
    python scripts/napari_compare_rois.py --roi vascular
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import yaml

EVAL_ROOT = Path(__file__).resolve().parents[1]
PATHS = yaml.safe_load((EVAL_ROOT / "configs" / "paths.yaml").read_text())
ROI_DIR = Path(PATHS["validation_rois"]["directory"])
MASK_DIR = EVAL_ROOT / "results" / "masks"
EXP_DIR = EVAL_ROOT / "results" / "expansion"
SETTINGS_PATH = EVAL_ROOT / "results" / "viewer_display_settings.json"
OVERVIEW_PATH = EVAL_ROOT / "figures" / "roi_overview" / "dapi_overview.png"
PIXEL_UM = float(PATHS["sample"]["pixel_size_um"])
MANIFEST = json.loads((ROI_DIR / "rois.json").read_text())

CONFIG_ORDER = [
    "production",
    "B_cpsam_dapi",
    "C_cpsam_dapi_panck",
    "D_cpsam_dapi_panck_vim",
    "E_cpsam_dapi_panck_cd45ro",
    "F_cpsam_dapi2",
    "G_expand_1um",
    "H_expand_2um",
    "I_expand_3um",
]
CONFIG_DISPLAY = {
    "production": "Production — Original BladderDIVE DAPI masks",
    "B_cpsam_dapi": "B — Cellpose-SAM / DAPI",
    "C_cpsam_dapi_panck": "C — Cellpose-SAM / DAPI + PanCK",
    "D_cpsam_dapi_panck_vim": "D — Cellpose-SAM / DAPI + PanCK + VIM",
    "E_cpsam_dapi_panck_cd45ro": "E — Cellpose-SAM / DAPI + PanCK + CD45RO",
    "F_cpsam_dapi2": "F — Cellpose-SAM / DAPI2",
    "G_expand_1um": "G — Nuclear expansion 1 µm",
    "H_expand_2um": "H — Nuclear expansion 2 µm",
    "I_expand_3um": "I — Nuclear expansion 3 µm",
}
CONFIG_COLORS = {
    "production": (1.0, 0.92, 0.15, 1.0),
    "B_cpsam_dapi": (0.10, 0.90, 1.00, 1.0),
    "C_cpsam_dapi_panck": (1.00, 0.20, 0.90, 1.0),
    "D_cpsam_dapi_panck_vim": (0.40, 1.00, 0.20, 1.0),
    "E_cpsam_dapi_panck_cd45ro": (1.00, 0.55, 0.10, 1.0),
    "F_cpsam_dapi2": (1.00, 0.15, 0.15, 1.0),
    "G_expand_1um": (0.95, 0.95, 0.40, 1.0),
    "H_expand_2um": (0.95, 0.70, 0.20, 1.0),
    "I_expand_3um": (0.95, 0.45, 0.15, 1.0),
}
CONFIG_HELP = {
    "production": "Existing whole-slide DAPI production crop; comparator, not ground truth.",
    "B_cpsam_dapi": "SPACEc Cellpose-SAM on DAPI only.",
    "C_cpsam_dapi_panck": "SPACEc Cellpose-SAM on DAPI plus PanCK.",
    "D_cpsam_dapi_panck_vim": "SPACEc Cellpose-SAM on DAPI plus PanCK and VIM.",
    "E_cpsam_dapi_panck_cd45ro": "SPACEc Cellpose-SAM on DAPI plus PanCK and CD45RO.",
    "F_cpsam_dapi2": "SPACEc Cellpose-SAM on the later-round DAPI2 channel.",
    "G_expand_1um": "1 µm nearest-label expansion of B; territory approximation.",
    "H_expand_2um": "2 µm nearest-label expansion of B; territory approximation.",
    "I_expand_3um": "3 µm nearest-label expansion of B; territory approximation.",
}
# Display colors: original OME rainbow is retained for markers, with brighter
# substitutes for very dark nuclear colors so DAPI remains visible.
CHANNEL_COLORS = {
    "DAPI": "#4DA3FF",
    "CD45": "#3D6BFF",
    "CD3E": "#4D6BFF",
    "Ki67": "#5A7CFF",
    "CD8a": "#3D7CFF",
    "VIM": "#006CFF",
    "CD68": "#0099FF",
    "HLADR": "#00C8FF",
    "CD31": "#00F6FF",
    "ACTA2": "#25FFDA",
    "CD20": "#54FFAB",
    "CD163": "#82FF7E",
    "CD44": "#AFFF50",
    "PANCK": "#DEFF21",
    "CD38": "#FFF200",
    "CD11c": "#FFC400",
    "PDGFRA": "#FF9500",
    "COL1A1": "#FF6800",
    "CD14": "#FF3900",
    "EPCAM": "#FF0B00",
    "CD56": "#DC0000",
    "CD45RO": "#FF4D4D",
    "DAPI2": "#C77DFF",
}
PRESETS = {
    "A_nuclear": {"channels": {"DAPI": True}, "gray": True, "masks": ["production"]},
    "B_dapi_compare": {"channels": {"DAPI": True, "DAPI2": True}, "gray": False, "masks": []},
    "C_tissue": {"channels": {"DAPI": True, "PANCK": True, "VIM": True}, "gray": False, "masks": []},
    "D_immune": {
        "channels": {"DAPI": True, "PANCK": True, "CD45RO": True, "CD68": True},
        "gray": False,
        "masks": [],
    },
    "E_segmentation": {"channels": {"DAPI": True}, "gray": True, "masks": ["production", "B_cpsam_dapi"]},
    "F_custom": None,
}


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def load_roi(roi: str):
    names = MANIFEST[roi]["channels"]
    stack = tifffile.imread(ROI_DIR / f"{roi}.ome.tif")
    masks = {"production": tifffile.imread(ROI_DIR / f"{roi}_mask_dapi_only.tif").astype(np.uint32)}
    for cfg in CONFIG_ORDER:
        if cfg == "production":
            continue
        path = MASK_DIR / f"{roi}__{cfg}.tif"
        if not path.exists():
            path = EXP_DIR / f"{roi}__{cfg}.tif"
        if path.exists():
            masks[cfg] = tifffile.imread(path).astype(np.uint32)
    return stack, names, masks


def apply_label_color(layer, color, random_colors: bool) -> None:
    try:
        from napari.utils import DirectLabelColormap
    except Exception:
        DirectLabelColormap = None
    if random_colors:
        layer.colormap = "turbo"
        return
    if DirectLabelColormap is not None:
        layer.colormap = DirectLabelColormap(color_dict={None: color, 0: (0, 0, 0, 0)})
    else:
        layer.colormap = {None: color}


def disagreement_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(a.shape, dtype=np.uint8)
    out[(a > 0) & (b == 0)] = 1
    out[(b > 0) & (a == 0)] = 2
    out[(a > 0) & (b > 0) & (a != b)] = 3
    return out


class ViewerState:
    def __init__(self, viewer, roi: str):
        self.viewer = viewer
        self.roi = roi
        self.stack = None
        self.names = None
        self.masks = {}
        self.active_config = "B_cpsam_dapi"
        self.compare_config = "production"
        self.boundary_only = True
        self.outline_width = 1
        self.mask_opacity = 0.9
        self.random_colors = False
        self.disagreement_points = []
        self.disagreement_index = 0
        self.status = None
        self.reload(roi, reset_camera=True)

    def camera(self):
        cam = self.viewer.camera
        return {"center": tuple(cam.center), "zoom": float(cam.zoom)}

    def restore_camera(self, state) -> None:
        self.viewer.camera.center = state["center"]
        self.viewer.camera.zoom = state["zoom"]

    def reload(self, roi: str, reset_camera: bool = False) -> None:
        cam = None if reset_camera else self.camera()
        self.roi = roi
        self.stack, self.names, self.masks = load_roi(roi)
        self.viewer.layers.clear()
        for idx, name in enumerate(self.names):
            self.viewer.add_image(
                self.stack[idx],
                name=name,
                colormap="gray",
                blending="additive",
                visible=name == "DAPI",
                scale=(PIXEL_UM, PIXEL_UM),
                metadata={"channel": name, "roi": roi},
            )
        for cfg, mask in self.masks.items():
            layer = self.viewer.add_labels(
                mask,
                name=CONFIG_DISPLAY[cfg],
                opacity=self.mask_opacity,
                scale=(PIXEL_UM, PIXEL_UM),
                metadata={"config": cfg, "roi": roi},
            )
            apply_label_color(layer, CONFIG_COLORS[cfg], self.random_colors)
            layer.contour = self.outline_width if self.boundary_only else 0
            layer.visible = cfg == self.active_config
        self.viewer.add_labels(
            np.zeros(self.stack.shape[1:], dtype=np.uint8),
            name="Disagreement highlight",
            opacity=0.45,
            scale=(PIXEL_UM, PIXEL_UM),
            visible=False,
        )
        if cam is not None:
            self.restore_camera(cam)
        self.update_disagreement()

    def channel_layer(self, name: str):
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def mask_layer(self, cfg: str):
        display = CONFIG_DISPLAY.get(cfg)
        return self.viewer.layers[display] if display in self.viewer.layers else None

    def apply_preset(self, preset: str, contrasting_dapi: bool = False) -> None:
        spec = PRESETS.get(preset)
        if spec is None:
            return
        for name in self.names:
            layer = self.channel_layer(name)
            visible = bool(spec["channels"].get(name, False))
            layer.visible = visible
            if spec["gray"]:
                layer.colormap = "gray"
            elif contrasting_dapi and name == "DAPI":
                layer.colormap = "cyan"
            elif contrasting_dapi and name == "DAPI2":
                layer.colormap = "magenta"
            else:
                color = CHANNEL_COLORS.get(name, "#FFFFFF")
                layer.colormap = color
        for cfg in self.masks:
            layer = self.mask_layer(cfg)
            if layer is not None:
                layer.visible = cfg in spec["masks"]

    def set_config(self, cfg: str, compare: str | None = None) -> None:
        cam = self.camera()
        self.active_config = cfg
        if compare is not None:
            self.compare_config = compare
        for name, mask_cfg in ((CONFIG_DISPLAY[c], c) for c in self.masks):
            layer = self.viewer.layers[name]
            layer.visible = mask_cfg in {self.active_config, self.compare_config}
            layer.contour = self.outline_width if self.boundary_only else 0
            layer.opacity = self.mask_opacity
            apply_label_color(layer, CONFIG_COLORS[mask_cfg], self.random_colors)
        self.restore_camera(cam)
        self.update_disagreement()

    def update_disagreement(self) -> None:
        if self.active_config not in self.masks or self.compare_config not in self.masks:
            return
        img = disagreement_image(self.masks[self.compare_config], self.masks[self.active_config])
        layer = self.viewer.layers["Disagreement highlight"]
        layer.data = img
        ys, xs = np.nonzero(img)
        if ys.size:
            step = max(int(ys.size / 40), 1)
            self.disagreement_points = list(zip(ys[::step].tolist(), xs[::step].tolist()))
        else:
            self.disagreement_points = []
        self.disagreement_index = 0

    def goto_next_disagreement(self) -> None:
        if not self.disagreement_points:
            return
        y, x = self.disagreement_points[self.disagreement_index % len(self.disagreement_points)]
        self.disagreement_index += 1
        self.viewer.camera.center = (0, y * PIXEL_UM, x * PIXEL_UM)

    def selected_info(self) -> str:
        layer = self.mask_layer(self.active_config)
        if layer is None:
            return "No active mask"
        lab = int(layer.selected_label or 0)
        if lab <= 0:
            return "No object selected"
        mask = self.masks[self.active_config]
        pix = mask == lab
        area = int(pix.sum())
        diam_um = 2.0 * np.sqrt(area / np.pi) * PIXEL_UM
        ys, xs = np.nonzero(pix)
        cy, cx = float(ys.mean()), float(xs.mean())
        origin = MANIFEST[self.roi]["origin_yx_level0"]
        sy, sx = origin[0] + cy, origin[1] + cx
        prod_id = ""
        if "production" in self.masks:
            prod_vals = self.masks["production"][pix]
            prod_vals = prod_vals[prod_vals > 0]
            if prod_vals.size:
                prod_id = f" production_id={int(np.bincount(prod_vals).argmax())}"
        match_txt = []
        for cfg, other in self.masks.items():
            if cfg == self.active_config:
                continue
            vals = other[pix]
            vals = vals[vals > 0]
            if vals.size:
                match_txt.append(f"{cfg}:{int(np.bincount(vals).argmax())}")
        return (
            f"{self.roi} {CONFIG_DISPLAY[self.active_config]} id={lab} "
            f"area={area}px diam={diam_um:.2f}µm "
            f"centroid_slide=({sy:.1f},{sx:.1f}){prod_id} "
            f"matches[{', '.join(match_txt[:4])}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", default="lymphoid", choices=PATHS["validation_rois"]["names"])
    args = parser.parse_args()

    import napari
    from magicgui import magicgui
    from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget, QApplication

    viewer = napari.Viewer(title="SPACEc ROI segmentation comparison")
    state = ViewerState(viewer, args.roi)

    info = QLabel("Move the cursor to inspect coordinates.")
    selected = QLabel("No object selected")
    legend = QLabel(
        "Outline colors: Production yellow | B cyan | C magenta | D lime | E orange | F red"
    )
    copy_btn = QPushButton("Copy coordinates")
    panel = QWidget()
    layout = QVBoxLayout()
    layout.addWidget(info)
    layout.addWidget(selected)
    layout.addWidget(legend)
    layout.addWidget(copy_btn)
    if OVERVIEW_PATH.exists():
        from qtpy.QtGui import QPixmap
        from qtpy.QtCore import Qt

        mini = QLabel()
        pix = QPixmap(str(OVERVIEW_PATH)).scaled(280, 240, Qt.KeepAspectRatio)
        mini.setPixmap(pix)
        layout.addWidget(mini)
    panel.setLayout(layout)
    viewer.window.add_dock_widget(panel, area="right", name="Coordinates")

    last_coord = {"text": ""}

    def on_move(viewer_, event):
        if event.position is None:
            return
        y_um, x_um = event.position[-2:]
        y_local = y_um / PIXEL_UM
        x_local = x_um / PIXEL_UM
        origin = MANIFEST[state.roi]["origin_yx_level0"]
        y_slide = origin[0] + y_local
        x_slide = origin[1] + x_local
        text = (
            f"ROI {state.roi} | local YX=({y_local:.1f},{x_local:.1f}) | "
            f"slide YX=({y_slide:.1f},{x_slide:.1f}) | "
            f"µm YX=({y_slide * PIXEL_UM:.2f},{x_slide * PIXEL_UM:.2f})"
        )
        info.setText(text)
        last_coord["text"] = text
        selected.setText(state.selected_info())

    viewer.mouse_move_callbacks.append(on_move)

    def copy_coords():
        QApplication.clipboard().setText(last_coord["text"] + " | " + state.selected_info())

    copy_btn.clicked.connect(copy_coords)

    @magicgui(
        roi={"choices": PATHS["validation_rois"]["names"]},
        preset={"choices": list(PRESETS)},
        config={"choices": [c for c in CONFIG_ORDER]},
        compare={"choices": [c for c in CONFIG_ORDER]},
        call_button="Apply",
    )
    def controls(
        roi: str = args.roi,
        preset: str = "E_segmentation",
        config: str = "B_cpsam_dapi",
        compare: str = "production",
        boundary_only: bool = True,
        outline_width: int = 1,
        opacity: float = 0.9,
        random_colors: bool = False,
        show_disagreement: bool = False,
        contrasting_dapi: bool = False,
        dapi_visible: bool = True,
        dapi2_visible: bool = False,
    ):
        if roi != state.roi:
            state.reload(roi, reset_camera=True)
        state.boundary_only = boundary_only
        state.outline_width = max(int(outline_width), 1)
        state.mask_opacity = float(opacity)
        state.random_colors = random_colors
        if preset != "F_custom":
            state.apply_preset(preset, contrasting_dapi=contrasting_dapi)
        else:
            if state.channel_layer("DAPI") is not None:
                state.channel_layer("DAPI").visible = dapi_visible
            if state.channel_layer("DAPI2") is not None:
                state.channel_layer("DAPI2").visible = dapi2_visible
        state.set_config(config, compare)
        state.viewer.layers["Disagreement highlight"].visible = show_disagreement
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(
            json.dumps(
                {
                    "roi": roi,
                    "preset": preset,
                    "config": config,
                    "compare": compare,
                    "boundary_only": boundary_only,
                    "outline_width": outline_width,
                    "opacity": opacity,
                },
                indent=2,
            )
        )

    viewer.window.add_dock_widget(controls, area="right")
    controls.preset.value = "E_segmentation"
    state.apply_preset("E_segmentation")
    state.set_config("B_cpsam_dapi", "production")

    @viewer.bind_key("1")
    def _k1(v):
        state.set_config("production")

    @viewer.bind_key("2")
    def _k2(v):
        state.set_config("B_cpsam_dapi")

    @viewer.bind_key("3")
    def _k3(v):
        state.set_config("C_cpsam_dapi_panck")

    @viewer.bind_key("4")
    def _k4(v):
        state.set_config("D_cpsam_dapi_panck_vim")

    @viewer.bind_key("5")
    def _k5(v):
        state.set_config("E_cpsam_dapi_panck_cd45ro")

    @viewer.bind_key("6")
    def _k6(v):
        state.set_config("F_cpsam_dapi2")

    @viewer.bind_key("b")
    def _kb(v):
        state.boundary_only = not state.boundary_only
        state.set_config(state.active_config, state.compare_config)

    @viewer.bind_key("n")
    def _kn(v):
        state.goto_next_disagreement()

    @viewer.bind_key("a")
    def _ka(v):
        state.set_config(state.compare_config, state.active_config)

    @viewer.bind_key("g")
    def _kg(v):
        state.set_config("G_expand_1um")

    @viewer.bind_key("h")
    def _kh(v):
        state.set_config("H_expand_2um")

    @viewer.bind_key("i")
    def _ki(v):
        state.set_config("I_expand_3um")

    napari.run()


if __name__ == "__main__":
    main()
