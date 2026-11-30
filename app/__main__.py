"""Container / local entry point: `python -m app` (Vercel serves `app.main:app` directly).

Binds 0.0.0.0:$PORT (default 10000, as in the Dockerfile). uvicorn's proxy-header rewriting is
off, so `request.client` is always the real socket peer and app.ratelimit.client_ip is the
single place that interprets X-Forwarded-For. uvicorn's access log (raw IPs) is off too.
"""

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),  # reachable from outside the container
        port=int(os.environ.get("PORT", "10000")),
        proxy_headers=False,
        access_log=False,
        server_header=False,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
