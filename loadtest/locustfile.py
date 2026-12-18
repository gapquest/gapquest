"""Load test for GET /v1/quests. LOCAL API ONLY.

Never point this at production (getgapquest.com, *.fly.dev) or any shared server:
it sends hundreds of requests a second. It refuses any host but this computer.

    uv run uvicorn gapquest_api.main:app --port 8000 --no-access-log   # in one shell
    uv run --group loadtest locust -f loadtest/locustfile.py --headless \\
        --host http://127.0.0.1:8000 -u 10 -r 10 -t 30s

`loadtest/run.py` runs several concurrency levels and prints a table. See
docs/mlops.md ("Load test") for the whole setup, with a local Postgres.

Each simulated person asks for quests near a random point inside one of the
regions the API serves (as the app does when the map opens), with no wait between
requests: `-u` is the number of requests in flight at once.
"""

from __future__ import annotations

import os
import random
from urllib.parse import urlparse

from locust import HttpUser, events, task

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0", "host.docker.internal"}

# A request with a client_id also writes impression events (one row per quest).
# Off by default: the test measures reading quests. Set e.g. 0.2 to mix writes in.
CLIENT_SHARE = float(os.environ.get("GAPQUEST_LOADTEST_CLIENT_SHARE", "0"))


@events.test_start.add_listener
def _local_only(environment, **_):
    host = urlparse(environment.host or "").hostname
    if host not in LOCAL_HOSTS:
        raise SystemExit(f"refusing to load-test {host!r}: run it against a local API only")


class AppUser(HttpUser):
    def on_start(self):
        self.regions = self.client.get("/v1/regions").json()
        self.client_id = f"loadtest-{random.getrandbits(48):012x}"

    @task
    def quests_near_me(self):
        west, south, east, north = random.choice(self.regions)["bbox"]
        params = {
            "lat": round(random.uniform(south, north), 4),
            "lon": round(random.uniform(west, east), 4),
            "radius_km": 25,
        }
        if random.random() < CLIENT_SHARE:
            params["client_id"] = self.client_id
        self.client.get("/v1/quests", params=params, name="/v1/quests")
