"""Run the LogiShield analysis service locally: ``python -m tokenization_ai``.

Binds to 127.0.0.1 only (local development / demonstration).
"""

import os

import uvicorn


def main() -> None:
    uvicorn.run("tokenization_ai.app:app", host=os.environ.get("TV_BIND_HOST", "127.0.0.1"), port=8010)


if __name__ == "__main__":
    main()
