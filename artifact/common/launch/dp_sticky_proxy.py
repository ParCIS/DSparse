#!/usr/bin/env python3
"""Minimal session-sticky DP router for SGLang DPA (X-Correlation-ID -> X-Data-Parallel-Rank).

Assigns each newly seen X-Correlation-ID deterministically via `counter % dp_size`,
guaranteeing strict load balance across DP ranks and 100% intra-session KV cache affinity.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("dp_sticky_proxy")


class DPStickyProxy:
    def __init__(self, upstream: str, dp_size: int) -> None:
        self.upstream = upstream.rstrip("/")
        self.dp_size = dp_size
        self.session_to_rank: dict[str, int] = {}
        self.next_idx: int = 0
        self.rank_req_counts: Counter[int] = Counter()
        self.client: ClientSession | None = None

    def pick_rank(self, corr_id: str | None) -> int | None:
        if not corr_id:
            return None
        rank = self.session_to_rank.get(corr_id)
        if rank is None:
            rank = self.next_idx % self.dp_size
            self.next_idx += 1
            self.session_to_rank[corr_id] = rank
            log.info(
                "Bind session #%d (%s) -> DP%d | total_reqs_per_rank=%s",
                self.next_idx,
                corr_id[:24],
                rank,
                dict(sorted(self.rank_req_counts.items())),
            )
        self.rank_req_counts[rank] += 1
        return rank

    async def handle(self, request: web.Request) -> web.StreamResponse:
        assert self.client is not None
        target_url = f"{self.upstream}{request.rel_url}"
        body = await request.read()

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length", "transfer-encoding", "connection")
        }
        corr_id = request.headers.get("X-Correlation-ID")
        rank = self.pick_rank(corr_id)
        if rank is not None:
            fwd_headers["X-Data-Parallel-Rank"] = str(rank)

        async with self.client.request(
            method=request.method,
            url=target_url,
            headers=fwd_headers,
            data=body if body else None,
        ) as up_resp:
            resp_headers = [
                (k, v)
                for k, v in up_resp.headers.items()
                if k.lower() not in ("transfer-encoding", "connection", "keep-alive")
            ]
            resp = web.StreamResponse(status=up_resp.status, headers=resp_headers)
            await resp.prepare(request)
            try:
                async for chunk in up_resp.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
            except (ConnectionResetError, BrokenPipeError):
                pass
            return resp

    async def on_startup(self, _app: web.Application) -> None:
        connector = TCPConnector(limit=0, keepalive_timeout=300)
        timeout = ClientTimeout(total=7200, sock_connect=30, sock_read=7200)
        self.client = ClientSession(connector=connector, timeout=timeout, auto_decompress=False)
        log.info("dp_sticky_proxy started -> upstream=%s dp_size=%d", self.upstream, self.dp_size)

    async def on_cleanup(self, _app: web.Application) -> None:
        log.info(
            "dp_sticky_proxy shutting down | unique_sessions=%d reqs_per_rank=%s",
            len(self.session_to_rank),
            dict(sorted(self.rank_req_counts.items())),
        )
        if self.client is not None:
            await self.client.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--upstream", default="http://127.0.0.1:30000")
    ap.add_argument("--dp-size", type=int, default=8)
    args = ap.parse_args()

    proxy = DPStickyProxy(upstream=args.upstream, dp_size=args.dp_size)
    app = web.Application(client_max_size=512 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", proxy.handle)
    app.on_startup.append(proxy.on_startup)
    app.on_cleanup.append(proxy.on_cleanup)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
