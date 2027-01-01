"""Check that every file the nuScenes metadata expects is on disk and not empty.

Expected in this package: all keyframe files (is_key_frame = true) and all radar files.
Camera and LiDAR sweeps are deliberately not part of it.
Usage: python -I verify_nuscenes.py data/nuscenes
"""
import json
import os
import sys
from collections import Counter, defaultdict

root = sys.argv[1]


def records(path, chunk=16 * 1024 * 1024):
    """Stream a JSON array of flat objects without loading the whole 1.3 GB file."""
    dec, buf = json.JSONDecoder(), ""
    with open(path, encoding="utf-8") as f:
        while True:
            data = f.read(chunk)
            buf += data
            pos = 0
            while True:
                start = buf.find("{", pos)
                if start < 0:
                    pos = len(buf)
                    break
                try:
                    obj, pos = dec.raw_decode(buf, start)
                except json.JSONDecodeError:
                    pos = start
                    break
                yield obj
            buf = buf[pos:]
            if not data:
                if buf.strip():
                    raise ValueError("truncated JSON: " + path)
                return


expected = defaultdict(set)
total = 0
for r in records(os.path.join(root, "v1.0-trainval", "sample_data.json")):
    total += 1
    folder, name = r["filename"].rsplit("/", 1)
    if r["is_key_frame"] or "RADAR" in folder:
        expected[folder].add(name)

missing, empty, size = Counter(), Counter(), Counter()
examples = []
for folder, names in sorted(expected.items()):
    path = os.path.join(root, folder)
    found = {}
    if os.path.isdir(path):
        with os.scandir(path) as it:
            found = {e.name: e.stat().st_size for e in it}
    for n in names:
        s = found.get(n)
        if s is None:
            missing[folder] += 1
        elif s == 0:
            empty[folder] += 1
        else:
            size[folder] += s
            continue
        if len(examples) < 5:
            examples.append(folder + "/" + n)
    print(f"{folder:28s} expected {len(names):8,d}  missing {missing[folder]:6,d}  empty {empty[folder]:4,d}  {size[folder] / 1e9:7.2f} GB")

scenes = sum(1 for _ in records(os.path.join(root, "v1.0-trainval", "scene.json")))
bad = sum(missing.values()) + sum(empty.values())
print(f"sample_data rows {total:,}; scenes {scenes}; files expected {sum(map(len, expected.values())):,}; {sum(size.values()) / 1e9:.1f} GB")
for city in ("boston-seaport", "singapore-onenorth", "singapore-queenstown", "singapore-hollandvillage"):
    ok = os.path.isfile(os.path.join(root, "maps", "expansion", city + ".json"))
    bad += not ok
    print(f"HD map {city}: {'OK' if ok else 'MISSING'}")
print("RESULT:", "OK" if bad == 0 else f"{bad:,} problems, e.g. {examples}")
sys.exit(bad != 0)
