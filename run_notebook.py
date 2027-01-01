"""Run a notebook in place, printing time and text output of each code cell.

python run_notebook.py NOTEBOOK [--save] [--set NAME=VALUE ...]   run it (--save keeps partial results on failure)
python run_notebook.py NOTEBOOK --out FILE [--set ...]            same, but keep NOTEBOOK as it is and write to FILE
python run_notebook.py NOTEBOOK --check                            exit 0 only if it ran to the end without errors
"""
import argparse
import os
import re
import sys
import time

import nbformat

ap = argparse.ArgumentParser()
ap.add_argument("notebook")
ap.add_argument("--save", action="store_true")
ap.add_argument("--out", metavar="FILE", help="write the executed notebook (and an .html copy) here, leaving NOTEBOOK untouched")
ap.add_argument("--check", action="store_true")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
args = ap.parse_args()
nb = nbformat.read(args.notebook, 4)
cells = [c for c in nb.cells if c.cell_type == "code"]

if args.check:
    bad = [c for c in cells if c.execution_count is None or any(o.output_type == "error" for o in c.outputs)]
    print("complete" if not bad else f"{len(bad)} cells not run or failed")
    sys.exit(bool(bad))

for item in args.set:
    name, value = item.split("=", 1)
    n = 0
    for c in cells:
        # keep the trailing comment aligned: NAME = value   # comment
        c.source, k = re.subn(rf"(?m)^{name} = \S+", f"{name} = {value}", c.source)
        n += k
    if n != 1:
        sys.exit(f"--set {name}: expected one assignment, found {n}")

from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

for c in cells:
    c.outputs, c.execution_count = [], None
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(os.path.abspath(__file__))}})
rc = 0
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        t = time.time()
        try:
            client.execute_cell(cell, i)
        except CellExecutionError as e:
            rc = 1
            print(f"--- cell {i} FAILED\n{str(e)[-2500:]}", flush=True)
            break
        print(f"--- cell {i} ({time.time() - t:.0f} s)", flush=True)
        for o in cell.outputs:
            if o.output_type == "stream" and o.name == "stdout":
                print(o.text.rstrip(), flush=True)
            elif "data" in o:
                print(o.data.get("text/plain", ""), flush=True)
for c in cells:
    c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
    c.metadata.pop("execution", None)
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    nbformat.write(nb, args.out)
    try:
        from nbconvert import HTMLExporter
        html = os.path.splitext(args.out)[0] + ".html"
        with open(html, "w", encoding="utf-8") as f:
            f.write(HTMLExporter().from_notebook_node(nb)[0])
        print("--- saved", args.out, "and", html, flush=True)
    except ImportError:
        print("--- saved", args.out, flush=True)
elif rc == 0 or args.save:
    nbformat.write(nb, args.notebook)
sys.exit(rc)
