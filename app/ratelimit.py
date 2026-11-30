"""In-memory rate limiting: per client IP (minute + day) and a global daily cap.

State lives in process memory, so it resets on restart/redeploy (accepted for a single
free-tier instance). Days roll over at 00:00 UTC. Thread-safe because FastAPI runs sync
endpoints in a thread pool.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from starlette.requests import Request

MINUTE = 60.0
DAY = 86_400.0


@dataclass(frozen=True)
class Decision:
    allowed: bool
    retry_after: int = 0  # seconds, rounded up
    scope: str = ""  # "ip_minute" | "ip_day" | "global_day" when blocked


class RateLimiter:
    def __init__(
        self,
        *,
        per_minute: int,
        per_day: int,
        global_per_day: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._per_minute = per_minute
        self._per_day = per_day
        self._global_per_day = global_per_day
        self._clock = clock
        self._lock = threading.Lock()
        self._day = -1
        self._minute_hits: dict[str, deque[float]] = {}
        self._day_counts: dict[str, int] = {}
        self._global_count = 0

    def _roll_day(self, now: float) -> None:
        day = int(now // DAY)
        if day != self._day:
            self._day = day
            self._day_counts.clear()
            self._minute_hits.clear()
            self._global_count = 0

    def _seconds_to_midnight(self, now: float) -> int:
        return max(1, int((self._day + 1) * DAY - now) + 1)

    def check(self, key: str) -> Decision:
        """Count one request for `key` if allowed; blocked requests are not counted."""
        with self._lock:
            now = self._clock()
            self._roll_day(now)

            if self._global_count >= self._global_per_day:
                return Decision(False, self._seconds_to_midnight(now), "global_day")
            if self._day_counts.get(key, 0) >= self._per_day:
                return Decision(False, self._seconds_to_midnight(now), "ip_day")

            hits = self._minute_hits.setdefault(key, deque())
            while hits and hits[0] <= now - MINUTE:
                hits.popleft()
            if len(hits) >= self._per_minute:
                return Decision(False, max(1, int(hits[0] + MINUTE - now) + 1), "ip_minute")

            hits.append(now)
            self._day_counts[key] = self._day_counts.get(key, 0) + 1
            self._global_count += 1
            return Decision(True)


def forwarded_entry_count(request: Request, header: str) -> int:
    """How many entries the forwarding header carries (logged to learn the proxy layout)."""
    joined = ",".join(request.headers.getlist(header))
    return len([e for e in joined.split(",") if e.strip()])


def client_ip(request: Request, header: str, trusted_hops: int) -> str:
    """Client IP as seen by our proxies.

    With `trusted_hops` proxies in front of the app, each appends the address it saw to
    the header, so the entry `trusted_hops` from the right is the real client. Entries
    further left are client-controlled and ignored. With 0 hops, use the socket peer.
    """
    if trusted_hops > 0:
        # A header may arrive as several lines (one per proxy); join them in order, like
        # RFC 7230 says, so the rightmost entry is still the one our nearest proxy added.
        joined = ",".join(request.headers.getlist(header))
        entries = [e.strip() for e in joined.split(",") if e.strip()]
        if len(entries) >= trusted_hops:
            return entries[-trusted_hops]
    return request.client.host if request.client else "unknown"
