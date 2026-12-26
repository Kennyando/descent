"""Run the code shown in the lessons and compare it with the output we claim. Needs: numpy, node"""
import contextlib
import html
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
js = "import('./lessons.js').then(m => console.log(JSON.stringify(m.lessons)))"
lessons = json.loads(subprocess.run(["node", "-e", js], cwd=root, capture_output=True, check=True).stdout)
blocks = lambda s: [html.unescape(b) for b in re.findall(r"<pre>(.*?)</pre>", s, re.S)]
n = 0

# Printed tables wrap over several lines, and NumPy may show 0 as -0.
squash = lambda s: re.sub(r"-0\.(?!\d)", "0.", re.sub(r"\s+", "", s))
for lesson in lessons:
    ns = {"np": np}  # examples in one lesson build on each other
    for block in [b for part in lesson["parts"] for b in blocks(part["b"])]:
        if lesson["id"] and "# →" not in block:
            continue
        if block.startswith("FAIL"):  # sample test output, not code
            continue
        if "def " in block:
            exec(block, dict(ns))
            continue
        for line in block.splitlines():
            code, _, want = line.partition("# →")
            if want:
                got = str(eval(code, ns))
                assert squash(got) == squash(want), f"{code.strip()} gives {got}, not {want}"
                n += 1
            else:
                exec(code, ns)

for lesson in lessons:
    for q in lesson["qs"]:
        for block in blocks(q["q"]):
            if "print(" in block and "torch" not in block:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    exec(block, {"np": np})
                assert out.getvalue().strip() == q["a"][0], f"{q['id']} prints {out.getvalue()}"
                n += 1

rng = np.random.default_rng(0)
for lesson in lessons:
    v = rng.random(4)
    env = dict(np=np, rng=rng, X=rng.random((4, 3)), w=rng.random(3), b=1.0, v=v, y=v, e=v, z=v, p=v, A=rng.random((4, 3)), Y=rng.random((4, 3)), known=v > 0.5, error=v, out=rng.random((4, 3)),
               c=v[:3], d=v, W=rng.random((3, 3)), Z=v, order=np.arange(9), weights=v, ages=v, times=v, a=2, params=[v], grads=[v])
    if lesson.get("ex") == "ex03":
        env["A"] = np.eye(3)
    if lesson.get("ex") == "ex07":
        env |= dict(A=np.eye(3), B=np.eye(3), d=np.eye(3))
    if lesson.get("ex") == "ex10":
        env["b"] = 5
    for code, _ in lesson.get("np", []):
        exec(html.unescape(code), env)
        n += 1
print(n, "examples checked")

for path in sorted((root / "examples").glob("ex*.py")):
    text = path.read_text(encoding="utf-8")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(text, {})
    want = re.findall(r"# → (.*)", text)
    assert want and squash(out.getvalue()) == squash("".join(want)), f"{path.name}:\n{out.getvalue()}\nshown: {want}"
    print(path.name, "ok,", len(want), "outputs")
