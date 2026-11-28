#!/usr/bin/env python
"""
Recolour a single-colour explorer layer in place — no Earth Engine, no re-render.

Layers drawn from a flat one-colour palette (cropland is the case this was
written for) bake exactly one RGB value into every frame, with the alpha channel
carrying the shape and its antialiased edges. So the colour can be swapped
locally in a second or two: rewrite RGB wherever alpha > 0, leave alpha
untouched, then fix the legend swatch in index.html.

This only works for FLAT layers. A layer drawn from a gradient (NDVI, VCI, soil
loss...) encodes its values in the colours themselves, so recolouring it would
destroy the data — the script refuses those.

    python recolor_layer.py explorer_all12_monthly crop "#1f78b4"
    python recolor_layer.py explorer_all12_monthly crop "#1f78b4" --dry-run

To change the colour for FUTURE builds as well, edit the palette in
ndvi_webviewer.py (CROP_LAYERS and friends).
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
from PIL import Image


def hex_to_rgb(h):
    h = h.strip().lstrip("#")
    if len(h) != 6:
        raise SystemExit(f"expected a 6-digit hex colour like #1f78b4, got {h!r}")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def frame_colours(path, cap=8):
    """Distinct RGB values among non-transparent pixels."""
    a = np.array(Image.open(path).convert("RGBA"))
    op = a[a[:, :, 3] > 0]
    if len(op) == 0:
        return []
    return [tuple(int(v) for v in c) for c in np.unique(op[:, :3], axis=0)[:cap]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("explorer_dir")
    p.add_argument("slug", help="layer slug, e.g. crop")
    p.add_argument("new_colour", help='hex, e.g. "#1f78b4"')
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    new_rgb = hex_to_rgb(args.new_colour)
    frames = sorted(glob.glob(os.path.join(args.explorer_dir, "*", args.slug, "*.png")))
    if not frames:
        raise SystemExit(f"no frames found for layer {args.slug!r} in {args.explorer_dir}")

    # Safety: refuse gradient layers, where colour IS the data.
    found = set()
    for f in frames[:12]:
        found.update(frame_colours(f))
    if len(found) > 2:
        raise SystemExit(
            f"{args.slug!r} uses {len(found)} colours — it is a gradient layer, "
            f"where colour encodes value. Recolouring would corrupt it. "
            f"Re-render with a new palette instead.")
    print(f"layer {args.slug!r}: {len(frames)} frames, existing colour(s) "
          f"{sorted(found)} -> {new_rgb}")

    if args.dry_run:
        print("dry run — nothing written")
        return

    changed = 0
    for f in frames:
        a = np.array(Image.open(f).convert("RGBA"))
        m = a[:, :, 3] > 0
        if not m.any():
            continue
        a[m, 0], a[m, 1], a[m, 2] = new_rgb          # alpha deliberately untouched
        Image.fromarray(a, "RGBA").save(f, optimize=True)
        changed += 1
    print(f"  recoloured {changed} frames")

    # Legend swatch lives in the page's layer metadata.
    idx = os.path.join(args.explorer_dir, "index.html")
    if os.path.exists(idx):
        html = open(idx).read()
        pat = re.compile(r'("slug":\s*"%s".*?"grad":\s*")([^"]*)(")' % re.escape(args.slug))
        m = pat.search(html)
        if m:
            grad = ", ".join([args.new_colour] * max(1, len(m.group(2).split(","))))
            html = pat.sub(lambda mo: mo.group(1) + grad + mo.group(3), html, count=1)
            open(idx, "w").write(html)
            print(f"  legend updated: {m.group(2)} -> {grad}")
        else:
            print("  WARNING: no legend entry found for this slug in index.html")
    else:
        print("  note: no index.html yet (build unfinished?) — frames still recoloured")


if __name__ == "__main__":
    sys.exit(main())
