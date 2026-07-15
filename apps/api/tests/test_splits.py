"""Versioned splits tests (FR-3.6, FR-3.7)."""

import httpx

from helpers import make_project, make_user
from test_datasets import create_dataset, upload_and_complete

CSV = b"a,label\n1,x\n2,y\n3,x\n4,y\n"


async def test_splits_create_new_immutable_version(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "splitter")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid, "splitme")
        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
        v1 = r.json()

        r = await client.post(
            f"/api/v1/dataset-versions/{v1['id']}/splits",
            json={
                "train": {"fraction": 0.8},
                "val": {"fraction": 0.1},
                "test": {"fraction": 0.1},
                "seed": 7,
            },
            headers=user["headers"],
        )
        assert r.status_code == 201, r.text
        v2 = r.json()
        assert v2["version"] == v1["version"] + 1
        assert v2["status"] == "ready"
        assert v2["splits"]["seed"] == 7
        assert v2["splits"]["fractions"] == {"train": 0.8, "val": 0.1, "test": 0.1}
        assert v2["num_samples"] == v1["num_samples"]

        # v1 is untouched (immutability).
        r = await client.get(f"/api/v1/dataset-versions/{v1['id']}", headers=user["headers"])
        assert r.json()["splits"] is None

        # Analysis carried forward to the new version.
        r = await client.get(
            f"/api/v1/dataset-versions/{v2['id']}/analysis", headers=user["headers"]
        )
        assert r.status_code == 200
        assert r.json()["summary"]["num_rows"] == 4


async def test_split_fraction_validation(client: httpx.AsyncClient) -> None:
    async with client:
        user = await make_user(client, "badsplit")
        pid = await make_project(client, user)
        dataset = await create_dataset(client, user["headers"], pid)
        r = await upload_and_complete(client, user["headers"], dataset["id"], "d.csv", CSV)
        version_id = r.json()["id"]

        r = await client.post(
            f"/api/v1/dataset-versions/{version_id}/splits",
            json={
                "train": {"fraction": 0.8},
                "val": {"fraction": 0.1},
                "test": {"fraction": 0.2},  # sums to 1.1
            },
            headers=user["headers"],
        )
        assert r.status_code == 422
        assert "sum to 1.0" in r.json()["error"]["message"]
