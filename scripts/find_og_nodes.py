"""find_og_nodes.py
────────────────────────────────────────────────────────────────────────────
Diagnostic: finds every OmniGraph node type related to lidar / laser / ROS2
by scanning the Isaac Sim extension cache for .ogn definition files.
Version-agnostic — does not rely on any OmniGraph Python registry API.

Run in Script Editor, paste the output here so fix_lidar_og.py can be
updated with the correct node-type strings for this Isaac Sim build.
"""

import os
import json
import glob

SEARCH_ROOTS = [
    "/isaac-sim/extscache",
    "/isaac-sim/exts",
    "/isaac-sim/kit/exts",
    "/isaac-sim/kit/extscache",
]

KEYWORDS = ["lidar", "laser", "scan", "ros2publish", "ROS2Publish",
            "ReadLidar", "RTXLidar", "PublishLaser"]

found = {}

for root in SEARCH_ROOTS:
    if not os.path.isdir(root):
        continue
    for ogn_path in glob.glob(os.path.join(root, "**", "*.ogn"), recursive=True):
        try:
            with open(ogn_path) as f:
                data = json.load(f)
        except Exception:
            continue

        # .ogn top-level key is the node type name
        for node_type in data.keys():
            tl = node_type.lower()
            for kw in KEYWORDS:
                if kw.lower() in tl:
                    found.setdefault(kw, []).append(node_type)
                    break

print("=" * 60)
print("  OmniGraph node types found in Isaac Sim extension cache")
print("=" * 60)
if not found:
    print("  Nothing found — search roots may differ on your install.")
    print("  Try running:  import glob; print(glob.glob('/isaac-sim/**/*.ogn', recursive=True)[:5])")
else:
    for kw, types in sorted(found.items()):
        print(f"\n  ── keyword '{kw}' ──")
        for t in sorted(set(types)):
            print(f"     {t}")
