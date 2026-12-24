import argparse
import sys

from .datasets import ROOT, catalog, check, read_mapping


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m ecc_sid")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list registered datasets")
    verify = commands.add_parser("check", help="check for missing or empty inputs")
    verify.add_argument("dataset", nargs="?", help="dataset ID, defaults to all")
    verify.add_argument("--root", help="override the selected dataset's root")
    args = parser.parse_args(argv)
    datasets = catalog()
    if args.command == "list":
        for name, config in datasets.items():
            print(f"{name:10} {config['name']}")
        return 0
    if args.dataset and args.dataset not in datasets:
        parser.error(f"unknown dataset {args.dataset!r}, use 'list' for choices")
    if args.root and not args.dataset:
        parser.error("--root requires one dataset ID")
    local = ROOT / "paths.local.json"
    roots = read_mapping(local) if not args.root and local.exists() else {}
    failed = False
    for name in ([args.dataset] if args.dataset else datasets):
        root = args.root or roots.get(name)
        if not isinstance(root, str) or not root.strip():
            print(f"FAIL {name}: set a root in paths.local.json or use --root")
            failed = True
            continue
        total, missing = check(datasets[name], root)
        print(f"{'FAIL' if missing else 'OK'} {name}: {total - len(missing)}/{total} files")
        for path in missing:
            print(f"  missing or empty: {path}")
        failed |= bool(missing)
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError) as error:
        sys.exit(str(error))
