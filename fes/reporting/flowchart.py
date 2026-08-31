# Reporting - system flowchart for the methodology section.
"""Draws the pipeline flowchart from the same description the code follows.

    python -m reporting.flowchart --out docs

Generating the diagram rather than drawing it by hand keeps it honest: the
stage order and the operations listed here are the ones the pipeline actually
performs, so the methodology figure cannot quietly fall out of step with the
implementation the way a hand-drawn image does.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402

# (module, title, operations). The order is the order of pipeline.run.
STAGES = [
    ("Input", "Raw fingerprint image",
     ["greyscale capture, 300 x 400 px",
      "uniform scaling onto the common grid",
      "physical pixel size recorded"]),
    ("M1", "Preprocessing",
     ["rotation-padding detection",
      "switching median (impulse only)",
      "non-local means, strength from measured noise",
      "contrast stretch over the valid region",
      "normalisation to M0 = 100, VAR0 = 100"]),
    ("M2", "Ridge orientation field",
     ["Sobel gradients",
      "block least-mean-square estimate, w = 16",
      "doubled-angle vector field",
      "low-pass filter at block level, wF = 5"]),
    ("M3", "Ridge frequency image",
     ["oriented window, 32 x 16, per block",
      "x-signature and mean peak spacing",
      "invalid outside [1/25, 1/3] at 500 dpi",
      "Gaussian interpolation of invalid blocks",
      "low-pass filter, wl = 7"]),
    ("M4", "Region mask and Gabor filtering",
     ["block segmentation: amplitude + darkness, Otsu",
      "three-region classification from alpha, beta, gamma",
      "reject below 40 per cent recoverable",
      "Gabor bank tuned by orientation AND frequency",
      "binarisation on the filter response sign"]),
    ("Output", "Enhanced print",
     ["enhanced greyscale image",
      "binary ridge map",
      "contour, bounding box and ridge objects",
      "dashboard figures and PDF report"]),
]

_COLOURS = {
    "Input": "#CBD5E1", "M1": "#BAE6FD", "M2": "#BBF7D0",
    "M3": "#FDE68A", "M4": "#FBCFE8", "Output": "#CBD5E1",
}


def draw(out_path):
    height = len(STAGES) * 1.55
    figure, axes = plt.subplots(figsize=(7.4, height))
    axes.set_xlim(0, 10)
    axes.set_ylim(-0.95, height)        # room for the caption below the boxes
    axes.axis("off")

    box_height = 1.12
    gap = (height - len(STAGES) * box_height) / (len(STAGES) + 1)

    centres = []
    for index, (module, title, operations) in enumerate(STAGES):
        top = height - gap - index * (box_height + gap)
        bottom = top - box_height
        axes.add_patch(FancyBboxPatch(
            (0.7, bottom), 8.6, box_height,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=_COLOURS[module], edgecolor="#334155", linewidth=1.1))

        label = title if module in ("Input", "Output") else f"{module}  {title}"
        axes.text(1.0, top - 0.26, label, fontsize=10.5, weight="bold",
                  va="center", ha="left", color="#0F172A")
        axes.text(1.0, bottom + 0.30, "\n".join(f"• {o}"
                                                for o in operations[:3]),
                  fontsize=7.2, va="center", ha="left", color="#1E293B",
                  linespacing=1.45)
        if len(operations) > 3:
            axes.text(5.3, bottom + 0.30,
                      "\n".join(f"• {o}" for o in operations[3:]),
                      fontsize=7.2, va="center", ha="left", color="#1E293B",
                      linespacing=1.45)
        centres.append((top, bottom))

    for index in range(len(STAGES) - 1):
        axes.add_patch(FancyArrowPatch(
            (5.0, centres[index][1]), (5.0, centres[index + 1][0]),
            arrowstyle="-|>", mutation_scale=14, linewidth=1.2,
            color="#334155"))

    axes.text(5.0, -0.55,
              "Stage order follows Hong, Wan and Jain (1998), section 2.2: "
              "normalise, orientation,\nfrequency, region mask, filter.",
              fontsize=7.4, ha="center", color="#475569")

    figure.tight_layout()
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    figure.savefig(os.path.splitext(out_path)[0] + ".svg",
                   bbox_inches="tight")
    plt.close(figure)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = draw(os.path.join(args.out, "flowchart.png"))
    print("wrote", path)
    print("wrote", os.path.splitext(path)[0] + ".svg")


if __name__ == "__main__":
    main()
