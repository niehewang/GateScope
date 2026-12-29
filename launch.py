"""Child process for a single prepared stage. Use reproduce.py to launch."""
from pathlib import Path
import sys
import json

if __name__ == "__main__":
    stage, = sys.argv[1:]
    if not __debug__ or stage not in json.loads(Path("config/design.json").read_text())["stages"]:
        raise RuntimeError("Invalid stage or Python optimizations enabled")
    folder = Path("work") / stage
    out = folder / "out"
    if not out.is_dir() or any(out.iterdir()):
        raise RuntimeError("Expected an empty prepared output directory")
    sys.path.insert(0, str(folder.resolve()))
    import run
    if Path(run.__file__).resolve() != (folder / "run.py").resolve():
        raise RuntimeError("Wrong experiment module")
    run.main(out)
