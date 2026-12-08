import sys

from .config import parse


def main(argv=None) -> int:
    cfg = parse(argv)
    from .pipeline import Converter
    return Converter(cfg).run()


if __name__ == "__main__":
    sys.exit(main())
