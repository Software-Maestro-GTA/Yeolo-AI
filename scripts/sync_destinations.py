"""Copy or compare the BE destination snapshot. Only maintainers need a sibling checkout."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("countries.tsv", "cities.tsv")
TARGET = ROOT / "app/data/locations"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT.parent / "Yeolo-BE/src/main/resources/data/locations")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    snapshot = {name: (args.source / name).read_bytes() for name in FILES}
    if not args.check:
        TARGET.mkdir(exist_ok=True, parents=True)
        for name, data in snapshot.items():
            (TARGET / name).write_bytes(data)
    for name, data in snapshot.items():
        if not (TARGET / name).is_file() or (TARGET / name).read_bytes() != data:
            raise SystemExit(f"Destination snapshot differs: {name}")
        print(name, data.splitlines()[0].decode())


if __name__ == "__main__":
    main()
