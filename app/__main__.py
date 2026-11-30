"""Production entry point: `python -m app`.

Binds 0.0.0.0:$PORT (Render's default PORT is 10000). uvicorn's proxy-header rewriting is
off, so `request.client` is always the real socket peer and app.ratelimit.client_ip is the
single place that interprets X-Forwarded-For. uvicorn's access log (raw IPs) is off too.
"""

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),  # Render requires 0.0.0.0
        port=int(os.environ.get("PORT", "10000")),
        proxy_headers=False,
        access_log=False,
        server_header=False,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
