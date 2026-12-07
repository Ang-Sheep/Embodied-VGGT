"""Load reconstruction settings and optional geometry outputs."""

import yaml


PRODUCTS = ("cloud", "chunks", "overview")
DEFAULT_POINTS = 1_000_000


def load_settings(parser, args):
    path = args.config.expanduser()
    try:
        settings = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        parser.error(str(error))

    sizes = {"chunk_size", "overlap_size", "loop_size"}
    supported = sizes | {"alignment_workers", "precision", "export"}
    if not isinstance(settings, dict) or not sizes <= settings.keys() <= supported:
        parser.error(f"{path}: expected chunk_size, overlap_size and loop_size; optional keys are precision, alignment_workers and export")
    for key in (sizes | {"alignment_workers"}) & settings.keys():
        if type(settings[key]) is not int:
            parser.error(f"{path}: {key} must be an integer")
    args.chunk_size = settings["chunk_size"]
    args.overlap_size = settings["overlap_size"]
    args.loop_size = settings["loop_size"]
    args.alignment_workers = settings.get("alignment_workers", 4)
    args.precision = settings.get("precision", "fp32")
    products = settings.get("export", [])
    if not isinstance(products, list) or any(p not in PRODUCTS for p in products):
        parser.error(f"{path}: export must be a list of cloud, chunks or overview")
    if args.export is None:
        args.export = products
    if args.precision not in ("fp32", "tf32") or args.alignment_workers < 1:
        parser.error("precision must be fp32 or tf32 and alignment_workers must be positive")

