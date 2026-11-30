import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.chat import ChatService
from app.config import Settings
from app.denylist import compile_denylist
from app.knowledge import load_profile
from app.main import create_app, get_chat_service
from app.ratelimit import DAY, RateLimiter, client_ip, forwarded_entry_count
from tests.fakes import FakeChatModel, StubSearcher


class Clock:
    def __init__(self, start: float = 10 * DAY + 3600) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def limiter(
    clock: Clock, per_minute: int = 3, per_day: int = 5, global_per_day: int = 8
) -> RateLimiter:
    return RateLimiter(
        per_minute=per_minute, per_day=per_day, global_per_day=global_per_day, clock=clock
    )


class TestRateLimiter:
    def test_per_minute_limit_and_retry_after(self) -> None:
        clock = Clock()
        rl = limiter(clock)
        assert all(rl.check("a").allowed for _ in range(3))
        decision = rl.check("a")
        assert (decision.allowed, decision.scope) == (False, "ip_minute")
        assert 1 <= decision.retry_after <= 61

    def test_minute_window_slides(self) -> None:
        clock = Clock()
        rl = limiter(clock)
        for _ in range(3):
            rl.check("a")
        clock.now += 61
        assert rl.check("a").allowed

    def test_ips_are_independent(self) -> None:
        rl = limiter(Clock())
        for _ in range(3):
            rl.check("a")
        assert rl.check("b").allowed

    def test_per_day_limit_resets_at_utc_midnight(self) -> None:
        clock = Clock()
        rl = limiter(clock, per_minute=100)
        for _ in range(5):
            assert rl.check("a").allowed
        decision = rl.check("a")
        assert (decision.allowed, decision.scope) == (False, "ip_day")
        assert decision.retry_after == pytest.approx(DAY - 3600, abs=2)
        clock.now = 11 * DAY + 1
        assert rl.check("a").allowed

    def test_global_cap_applies_across_ips(self) -> None:
        rl = limiter(Clock(), per_minute=100, per_day=100, global_per_day=4)
        for ip in "abcd":
            assert rl.check(ip).allowed
        decision = rl.check("e")
        assert (decision.allowed, decision.scope) == (False, "global_day")

    def test_blocked_requests_are_not_counted(self) -> None:
        clock = Clock()
        rl = limiter(clock, per_minute=1, per_day=2)
        rl.check("a")
        for _ in range(10):
            assert not rl.check("a").allowed  # minute limit; must not burn the daily budget
        clock.now += 61
        assert rl.check("a").allowed


def make_request(
    headers: dict[str, str] | list[tuple[str, str]], peer: str = "10.0.0.1"
) -> Request:
    items = list(headers.items()) if isinstance(headers, dict) else headers
    scope = {
        "type": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in items],
        "client": (peer, 1234),
    }
    return Request(scope)


class TestClientIp:
    def test_rightmost_entry_with_one_trusted_hop(self) -> None:
        req = make_request({"X-Forwarded-For": "6.6.6.6, 1.2.3.4"})
        assert client_ip(req, "X-Forwarded-For", 1) == "1.2.3.4"

    def test_spoofed_left_entries_are_ignored(self) -> None:
        a = make_request({"X-Forwarded-For": "1.1.1.1, 9.9.9.9"})
        b = make_request({"X-Forwarded-For": "2.2.2.2, 9.9.9.9"})
        assert client_ip(a, "X-Forwarded-For", 1) == client_ip(b, "X-Forwarded-For", 1)

    def test_two_hops(self) -> None:
        req = make_request({"X-Forwarded-For": "6.6.6.6, 1.2.3.4, 172.16.0.9"})
        assert client_ip(req, "X-Forwarded-For", 2) == "1.2.3.4"

    def test_missing_header_falls_back_to_peer(self) -> None:
        assert client_ip(make_request({}), "X-Forwarded-For", 1) == "10.0.0.1"

    def test_zero_hops_uses_peer(self) -> None:
        req = make_request({"X-Forwarded-For": "1.2.3.4"})
        assert client_ip(req, "X-Forwarded-For", 0) == "10.0.0.1"

    def test_repeated_header_lines_are_joined_in_order(self) -> None:
        req = make_request([("X-Forwarded-For", "6.6.6.6"), ("X-Forwarded-For", "1.2.3.4")])
        assert client_ip(req, "X-Forwarded-For", 1) == "1.2.3.4"
        assert forwarded_entry_count(req, "X-Forwarded-For") == 2

    def test_custom_header(self) -> None:
        req = make_request({"True-Client-IP": "5.5.5.5"})
        assert client_ip(req, "True-Client-IP", 1) == "5.5.5.5"


def api(per_minute: int = 2, per_day: int = 60, global_cap: int = 500) -> TestClient:
    settings = Settings(
        _env_file=None,
        RATE_LIMIT_PER_MINUTE=per_minute,
        RATE_LIMIT_PER_DAY=per_day,
        GLOBAL_DAILY_CAP=global_cap,
    )
    app = create_app(settings)
    service = ChatService(
        profile=load_profile(),
        retriever=StubSearcher(),
        model=FakeChatModel(),
        denylist=compile_denylist(["ZQX"]),
        relevance_threshold=0.58,
    )
    app.dependency_overrides[get_chat_service] = lambda: service
    return TestClient(app)


def post(client: TestClient, ip: str) -> int:
    response = client.post(
        "/chat", json={"message": "Which databases?"}, headers={"X-Forwarded-For": ip}
    )
    return response.status_code


class TestApiRateLimit:
    def test_third_request_in_a_minute_gets_429_with_retry_after(self) -> None:
        with api(per_minute=2) as c:
            assert [post(c, "1.1.1.1") for _ in range(2)] == [200, 200]
            response = c.post(
                "/chat",
                json={"message": "Which databases?"},
                headers={"X-Forwarded-For": "1.1.1.1"},
            )
        assert response.status_code == 429
        assert int(response.headers["retry-after"]) >= 1
        assert "wait" in response.json()["detail"]

    def test_other_ip_is_not_affected(self) -> None:
        with api(per_minute=1) as c:
            assert post(c, "1.1.1.1") == 200
            assert post(c, "1.1.1.1") == 429
            assert post(c, "2.2.2.2") == 200

    def test_global_cap_message(self) -> None:
        with api(per_minute=10, global_cap=1) as c:
            assert post(c, "1.1.1.1") == 200
            response = c.post(
                "/chat", json={"message": "x"}, headers={"X-Forwarded-For": "2.2.2.2"}
            )
        assert response.status_code == 429
        assert "daily limit" in response.json()["detail"]

    def test_health_is_never_limited(self) -> None:
        with api(per_minute=1, global_cap=1) as c:
            post(c, "1.1.1.1")
            assert all(c.get("/health").status_code == 200 for _ in range(5))

    def test_invalid_requests_also_count(self) -> None:
        with api(per_minute=1) as c:
            c.post("/chat", json={"message": ""}, headers={"X-Forwarded-For": "1.1.1.1"})
            assert post(c, "1.1.1.1") == 429
