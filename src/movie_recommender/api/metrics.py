"""Request metrics in the Prometheus text format."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from collections.abc import Iterator

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class RequestMetrics:
    """Counts and latency histograms per route.

    Routes are labelled by template ("/movies/{movie_id}") rather than path; otherwise every
    movie would create its own time series.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, int]] = Counter()
        self._buckets: defaultdict[tuple[str, str], list[int]] = defaultdict(
            lambda: [0] * (len(BUCKETS) + 1)
        )
        self._seconds: defaultdict[tuple[str, str], float] = defaultdict(float)

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        slot = next((i for i, bound in enumerate(BUCKETS) if seconds <= bound), len(BUCKETS))
        with self._lock:
            self._requests[method, route, status] += 1
            self._buckets[method, route][slot] += 1
            self._seconds[method, route] += seconds

    def render(self) -> str:
        with self._lock:
            requests = sorted(self._requests.items())
            buckets = {key: list(counts) for key, counts in sorted(self._buckets.items())}
            seconds = dict(self._seconds)
        return "\n".join(self._lines(requests, buckets, seconds)) + "\n"

    @staticmethod
    def _lines(requests, buckets, seconds) -> Iterator[str]:
        yield "# HELP http_requests_total Requests served."
        yield "# TYPE http_requests_total counter"
        for (method, route, status), count in requests:
            labels = f'method="{method}",route="{_escape(route)}",status="{status}"'
            yield f"http_requests_total{{{labels}}} {count}"

        name = "http_request_duration_seconds"
        yield f"# HELP {name} Time spent handling requests."
        yield f"# TYPE {name} histogram"
        for (method, route), counts in buckets.items():
            labels = f'method="{method}",route="{_escape(route)}"'
            running = 0
            for bound, count in zip((*map(str, BUCKETS), "+Inf"), counts, strict=True):
                running += count
                yield f'{name}_bucket{{{labels},le="{bound}"}} {running}'
            yield f"{name}_sum{{{labels}}} {seconds[method, route]:.6f}"
            yield f"{name}_count{{{labels}}} {running}"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
