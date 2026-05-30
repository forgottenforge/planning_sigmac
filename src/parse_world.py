"""Parse a MIGHTY Gazebo .world (SDF) into a 2D obstacle list.

A forest world is a set of <model> blocks, each a static cylinder
(a "tree"). Each model carries an absolute <pose> (x y z roll pitch yaw)
directly under <model>, and a <cylinder><radius> inside its collision
geometry. We project to 2D: every tree becomes a disc (x, y, radius).

Non-tree models (ground_plane, sun, the robot) are skipped by name and
by the absence of a cylinder geometry.
"""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Tree:
    x: float
    y: float
    radius: float


_SKIP_NAMES = {"ground_plane", "ground_plane_map", "sun", "asphalt_plane"}


def parse_world(path: str | Path) -> tuple[list[Tree], dict]:
    """Return (trees, meta). meta has bounding box and counts."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    # SDF often has a single <world> root; parse leniently.
    root = ET.fromstring(text)

    trees: list[Tree] = []
    skipped = 0
    for model in root.iter("model"):
        name = model.get("name", "")
        if name in _SKIP_NAMES:
            skipped += 1
            continue
        # absolute model pose = first <pose> that is a *direct* child of model
        pose_el = model.find("pose")
        if pose_el is None or not pose_el.text:
            skipped += 1
            continue
        nums = [float(v) for v in pose_el.text.split()]
        if len(nums) < 2:
            skipped += 1
            continue
        x, y = nums[0], nums[1]
        # radius: first cylinder radius anywhere inside this model
        radius = None
        for cyl in model.iter("cylinder"):
            r_el = cyl.find("radius")
            if r_el is not None and r_el.text:
                radius = float(r_el.text)
                break
        if radius is None:
            skipped += 1   # not a cylindrical obstacle (robot, plane, ...)
            continue
        trees.append(Tree(x, y, radius))

    if not trees:
        raise ValueError(f"No cylindrical obstacles found in {path}")

    xs = [t.x for t in trees]
    ys = [t.y for t in trees]
    rs = [t.radius for t in trees]
    meta = {
        "world": path.name,
        "n_trees": len(trees),
        "skipped": skipped,
        "x_min": min(xs), "x_max": max(xs),
        "y_min": min(ys), "y_max": max(ys),
        "r_min": min(rs), "r_max": max(rs), "r_mean": sum(rs) / len(rs),
    }
    return trees, meta


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "mighty/worlds/easy_forest.world"
    trees, meta = parse_world(p)
    for k, v in meta.items():
        print(f"{k:10s}: {v}")
    print(f"first 3 trees: {trees[:3]}")
