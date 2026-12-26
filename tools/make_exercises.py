"""Build exercises/ from solutions/: each run of '#SOL' lines becomes a placeholder.
Existing exercises are left alone, because you may have answers in them. Delete a file to rebuild it."""
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def starter(text):
    out, hidden = [], False
    for line in text.splitlines():
        is_sol = line.endswith("#SOL")
        if is_sol and not hidden:
            indent = line[: len(line) - len(line.lstrip())]
            if indent:
                out.append(f'{indent}raise NotImplementedError("write your code here, then delete this line")')
            else:  # a top-level answer such as "a1 = ..."
                out.append(line.split("=")[0] + "= ...")
        if not is_sol:
            out.append(line)
        hidden = is_sol
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for src in sorted((root / "solutions").glob("ex*.py")):
        dest = root / "exercises" / src.name
        if dest.exists():
            print("kept", dest.name)
        else:
            dest.write_text(starter(src.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
            print("wrote", dest.name)
