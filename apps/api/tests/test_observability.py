"""Prometheus /metrics endpoint (docs/10 §6, FR-14.1)."""

import httpx


async def test_metrics_endpoint_exposes_request_metrics(client: httpx.AsyncClient) -> None:
    async with client:
        # Generate traffic on a known route so a counter series exists.
        await client.get("/api/v1/health")

        r = await client.get("/metrics")
        assert r.status_code == 200
        assert "text/plain" in r.headers["content-type"]
        body = r.text
        assert "studio_http_requests_total" in body
        assert "studio_http_request_duration_seconds" in body
        assert "studio_http_requests_in_progress" in body
        # Labels use the matched route template, not the raw path.
        assert 'route="/health"' in body


async def test_metrics_uses_route_template_not_raw_path(client: httpx.AsyncClient) -> None:
    """A 404 on a random path must not create a per-path label (cardinality)."""
    async with client:
        await client.get(f"/api/v1/projects/{'a' * 8}-nonexistent")
        r = await client.get("/metrics")
        assert r.status_code == 200
        assert "nonexistent" not in r.text  # raw path never becomes a label
