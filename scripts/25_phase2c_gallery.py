"""Build a local Phase 2C figure index and HTML gallery."""

from __future__ import annotations

from pathlib import Path

from eval_common import EVAL_ROOT


PRIMARY = [
    ("01", "figures/acquisition/acquisition_matrix.png", "Acquisition matrix", "Do channel labels match the imaging-order table?"),
    ("02", "figures/lymphoid/aggregate_proposal_overlay.png", "Lymphoid aggregate proposal", "Can a densely nucleated structure be outlined from DAPI without using CD20?"),
    ("03", "figures/lymphoid/A_lymphocyte/lymphoid_1331.2um.png", "Lymphoid panel A, full ROI", "How are DAPI, CD45, CD3E, CD8a and CD20 organized?"),
    ("04", "figures/lymphoid/A_lymphocyte/lymphoid_200um.png", "Lymphoid panel A, 200 µm", "What does the aggregate interior look like at cell scale?"),
    ("05", "figures/lymphoid/B_proliferation/lymphoid_200um.png", "Lymphoid panel B", "Are Ki67, HLADR and CD38 spatially organized with CD20?"),
    ("06", "figures/lymphoid/composites/A_cd20_cd3e_dapi_200um.png", "CD20 / CD3E / DAPI composite", "Does CD20 overlap CD3E? Overlap is not co-expression proof."),
    ("07", "figures/lymphoid/radial_profiles.png", "Radial marker profiles", "How do continuous marker medians change with distance from the DAPI center?"),
    ("08", "figures/cd20_qc/lymphoid/af555/lymphoid_200um.png", "AF555 sequence, lymphoid", "Does CD20 resemble earlier AF555 channels?"),
    ("09", "figures/cd20_qc/lymphoid/round3/lymphoid_200um.png", "Round 3 channels, lymphoid", "Is CD20 distinct from same-round ACTA2, CD163 and CD44?"),
    ("10", "figures/cd20_qc/scatter_cd20_cd3e_lymphoid.png", "CD20 vs CD3E scatter", "Is there pixel-level association inside the lymphoid ROI?"),
    ("11", "figures/autofluorescence/all_channels/suspected_autofluorescence_500um.png", "Suspected autofluorescence, 500 µm", "Is the bright feature present across unrelated channels?"),
    ("12", "figures/autofluorescence/region_masks.png", "Glow versus textured regions", "Are the diffuse glow and adjacent textured signal the same structure?"),
    ("13", "figures/grid_qc/af647/lymphoid_500um.png", "AF647 channels", "Is the Ki67 grid shared by other AF647 channels?"),
    ("14", "figures/grid_qc/profiles_Ki67.png", "Ki67 residual profiles", "What period is measured from original image data?"),
    ("15", "figures/grid_qc/correction_pilot_ki67.png", "Ki67 correction pilot", "Does any limited correction reduce technical structure without inventing biology?"),
    ("16", "figures/tissue_architecture/1_muscle_ecm.png", "ACTA2 / COL1A1 / DAPI", "How do muscle and extracellular matrix relate across the slide?"),
    ("17", "figures/tissue_architecture/3_epithelial_muscle.png", "PANCK / ACTA2 / DAPI", "How do epithelium and muscle compartments relate?"),
    ("18", "figures/epithelial_surface_phase2c/roi_overview/epithelial_surface_1331.2um.png", "Epithelial-surface ROI overview", "What does the complete candidate window look like?"),
    ("19", "figures/epithelial_surface_phase2c/A_organization/epithelial_surface_200um.png", "Epithelial organization, 200 µm", "How do PANCK, VIM, ACTA2 and COL1A1 relate at the surface?"),
    ("20", "figures/channel_correlations/tissue_pearson_fluorophore.png", "Tissue correlations by fluorophore", "Which associations follow fluorophore rather than biology?"),
]


def main() -> None:
    report = EVAL_ROOT / "reports" / "phase2c_figure_index.md"
    gallery = EVAL_ROOT / "figures" / "phase2c_gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 2C primary figure review",
        "",
        "This is a curated local review set. Additional diagnostic figures remain in their investigation folders.",
        "",
    ]
    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 2C gallery</title>",
        "<style>body{font-family:sans-serif;margin:24px;background:#fff;color:#111} img{max-width:100%;height:auto;border:1px solid #ccc} section{margin-bottom:36px}</style>",
        "</head><body><h1>Phase 2C local gallery</h1>",
        "<p>Local files only. No external requests.</p>",
    ]
    kept = 0
    for num, rel, title, question in PRIMARY:
        path = EVAL_ROOT / rel
        if not path.exists():
            lines.append(f"## {num}. {title}\n\nMissing: `{rel}`\n")
            continue
        kept += 1
        lines += [
            f"## {num}. {title}",
            "",
            f"- File: `{path.name}`",
            f"- Path: `{rel}`",
            f"- Question: {question}",
            f"- Preview: ![](../{rel})",
            "- Manual review: pending",
            "- Limitation: exploratory visualization; not a biological classification",
            "",
        ]
        gallery_rel = Path("..") / Path(rel).relative_to("figures")
        html += [
            f"<section id='f{num}'><h2>{num}. {title}</h2>",
            f"<p>{question}</p>",
            f"<p><a href='{gallery_rel.as_posix()}'>Open full-resolution image</a></p>",
            f"<p><a href='{gallery_rel.as_posix()}'><img src='{gallery_rel.as_posix()}' alt='{title}'></a></p>",
            "</section>",
        ]
    html.append("</body></html>")
    report.write_text("\n".join(lines) + "\n")
    (gallery / "index.html").write_text("\n".join(html))
    print(f"Wrote gallery with {kept} figures")


if __name__ == "__main__":
    main()
