"""Print a signed development JWT: ``python -m transverify.token <sub> <role> [tier]``."""

from __future__ import annotations

import sys
import time

from api_gateway.jwt_verify import sign_hs256
from shared_contracts.config import get_settings


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    claims = {"sub": args[0], "role": args[1], "exp": int(time.time()) + 3600}
    if len(args) == 3:
        claims["tier"] = args[2]
    print(sign_hs256(claims, get_settings().jwt_secret))
    return 0


if __name__ == "__main__":
    sys.exit(main())
