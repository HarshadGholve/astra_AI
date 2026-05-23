"""Smart Astra daemon entry point.

Invoked via the `smart-astra` console script declared in pyproject.toml:

    uv run smart-astra
"""

from __future__ import annotations

import uvicorn

from astra.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "astra.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_config=None,  # we own logging via structlog
        reload=False,
        access_log=settings.is_dev,
    )


if __name__ == "__main__":
    main()
