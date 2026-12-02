"""API 级回归：写入失败回滚、重启续用、重置后第一笔、并发顺序、细分扫描量。"""
from __future__ import annotations

import asyncio
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.test_api import _build_app


def _reset(client: TestClient) -> None:
    r = client.post("/admin/reset")
    assert r.status_code == 200, r.text


def test_api_write_failure_keeps_state_and_next_move_uses_old_occupancy(tmp_path):
    module = _build_app(tmp_path / "fail.db")
    with TestClient(module.app) as client:
        _reset(client)
        conn = module.app.state.db
        conn.execute(
            """
            CREATE TEMP TRIGGER fail_journal BEFORE INSERT ON movement_journal
            BEGIN SELECT RAISE(ABORT, 'injected journal failure'); END
            """
        )
        with pytest.raises(sqlite3.IntegrityError):
            client.post("/trains/T1/move", json={"train_id": "T1", "distance_mm": 3000})

        state = client.get("/state").json()
        t1 = next(t for t in state["trains"] if t["id"] == "T1")
        assert t1["head_mm"] == 600
        assert client.get("/journal").json() == []

        conn.execute("DROP TRIGGER fail_journal")
        r = client.post("/trains/T1/move", json={"train_id": "T1", "distance_mm": 3000})
        assert r.status_code == 200
        body = r.json()
        assert body["journal_seq"] == 1
        assert body["head_before_mm"] == 600
        assert (body["actual_mm"], body["blocking_segment"]) == (400, "S2")


def test_api_restart_uses_existing_db_and_first_move_uses_restored_layout(tmp_path):
    db_file = tmp_path / "restart.db"
    module = _build_app(db_file)
    with TestClient(module.app) as client:
        client.post("/admin/reset")
        r = client.post("/trains/T1/move", json={"train_id": "T1", "distance_mm": 200})
        assert r.json()["head_after_mm"] == 800

    module2 = _build_app(db_file)
    with TestClient(module2.app) as client2:
        assert client2.get("/health").json()["seeded"] is False
        state = client2.get("/state").json()
        t1 = next(t for t in state["trains"] if t["id"] == "T1")
        assert t1["head_mm"] == 800
        first = client2.post(
            "/trains/T1/move", json={"train_id": "T1", "distance_mm": 3000}
        ).json()
        assert first["journal_seq"] == 2
        assert first["head_before_mm"] == 800
        assert (first["actual_mm"], first["blocking_segment"]) == (200, "S2")


def test_api_concurrent_moves_still_journal_in_enqueue_order(tmp_path):
    module = _build_app(tmp_path / "conc.db")
    with TestClient(module.app) as client:
        _reset(client)

        async def fire():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=module.app),
                base_url="http://shunt",
            ) as ac:
                return await asyncio.gather(
                    ac.post("/trains/T1/move", json={"train_id": "T1", "distance_mm": 3000}),
                    ac.post("/trains/T2/move", json={"train_id": "T2", "distance_mm": 3000}),
                )

        responses = asyncio.run(fire())
        bodies = [r.json() for r in responses]
        assert [b["journal_seq"] for b in bodies] == [1, 2]
        assert bodies[0]["head_after_mm"] == 1000
        assert bodies[1]["head_after_mm"] == 4000
        journal = client.get("/journal").json()
        assert [j["seq"] for j in journal] == [2, 1]
        state = client.get("/state").json()
        t1 = next(t for t in state["trains"] if t["id"] == "T1")
        t2 = next(t for t in state["trains"] if t["id"] == "T2")
        assert set(t1["occupied_segments"]).isdisjoint(t2["occupied_segments"])
