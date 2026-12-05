#!/usr/bin/env python
"""
Copies the figures written by the section scripts into output/ under their numbers in the paper:
  output/main/Fig1.png ... Fig7.png          (and .pdf)
  output/supplementary/Supplementary_Fig_01 ... _20
Run the section scripts first (make_all.sh does both).
Usage:  python collect_figures.py [paper_figures_folder]     (default: this folder)
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = sys.argv[1] if len(sys.argv) > 1 else HERE
OUT = os.path.join(PAPER, "output", "supplementary")
MAIN_OUT = os.path.join(PAPER, "output", "main")
MAIN = ["R1_model", "R2_tau", "R3_atlas", "R4_axes", "R5_spatial", "R6_rosmap", "R7_benchmark"]  # Fig. 1-7
SOURCES = [  # (section folder, file stem in <section>/figures/supplementary)
    ("R1_model", "FigS1_model_architecture"), ("R1_model", "FigS2_trajectory_shapes"),
    ("R2_tau", "FigS3_tau_reproducibility"), ("R2_tau", "FigS4_all_correlations"),
    ("R3_atlas", "FigS7_direction_concordance"),
    ("R3_atlas", "FigS6_shape_classes"), ("R3_atlas", "FigS8_group_onsets"),
    ("R4_axes", "FigS9_axis_calls_by_subclass"), ("R4_axes", "FigS10_representative_genes"),
    ("R4_axes", "FigS11_attribution_agreement"),
    ("spatial_illustration", "FigS_layers"),                      # in spatial_illustration/figures
    ("R5_spatial", "FigS13_merfish_cohort_depth"), ("R5_spatial", "FigS14_measured_vs_predicted"),
    ("R5_spatial", "FigS16_layer_specific_genes"), ("R5_spatial", "FigS17_direct_composition_thickness"),
    ("R6_rosmap", "FigS22_depth_confound"), ("R6_rosmap", "FigS23_tau_rosmap"), ("R6_rosmap", "FigS24_donor_groups"),
    ("R6_rosmap", "FigS25_subtype_composition"), ("R6_rosmap", "FigS26_laminar_onsets"),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(MAIN_OUT, exist_ok=True)
    for n, sec in enumerate(MAIN, 1):
        for ext in ("png", "pdf"):
            src = os.path.join(PAPER, sec, "figures", f"Fig{n}.{ext}")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(MAIN_OUT, f"Fig{n}.{ext}"))
            else:
                print("missing:", src)
    for i, (sec, stem) in enumerate(SOURCES, 1):
        sub = "figures" if sec == "spatial_illustration" else os.path.join("figures", "supplementary")
        for ext in ("png", "pdf"):
            src = os.path.join(PAPER, sec, sub, f"{stem}.{ext}")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(OUT, f"Supplementary_Fig_{i:02d}.{ext}"))
            else:
                print("missing:", src)
    print(f"copied {len(SOURCES)} supplementary figures")


if __name__ == "__main__":
    main()
