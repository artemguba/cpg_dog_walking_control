"""Fresh interpreter for Kit, whose fast shutdown can exit the process."""
from pathlib import Path
import sys
from .isaac import run_isaac
from .storage import read_json, write_cell


if __name__ == "__main__":
    jobs = read_json(Path(sys.argv[1]))
    sys.argv = sys.argv[:1]
    run_isaac(jobs, write_cell)
