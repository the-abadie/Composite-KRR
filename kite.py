"""KITE project CLI. Keep the legacy entry point's template defaults independent."""

import krr_cli

DEFAULT_PRESET = "kite-1.2"


def main(argv=None):
    return krr_cli.main(argv, default_preset=DEFAULT_PRESET)


if __name__ == "__main__":
    raise SystemExit(main())
