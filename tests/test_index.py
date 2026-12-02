"""内存索引的等价性、扫描量与故障恢复测试。"""
from __future__ import annotations

import asyncio
import random
import sqlite3

import pytest

from app import db as database
from app import seed, service
from app.geometry import occupied_segments, simulate_move
from app.index import OccupancyIndex, TrackIndex


def _layout(n: int, loop: int = 5000) -> list[dict]:
    step = loop // n
    return [
        {
            "id": f"S{i + 1}",
            "seq": i + 1,
            "start_mm": i * step,
            "end_mm": (i + 1) * step if i < n - 1 else loop,
        }
        for i in range(n)
    ]


def test_body_segments_matches_geometry_reference():
    rng = random.Random(20261202)
    for _ in range(300):
        n = rng.randint(1, 9)
        loop = rng.randint(2, 5000)
        cuts = sorted(rng.sample(range(1, loop), min(n - 1, loop - 1))) if n > 1 else []
        bounds = [0] + cuts + [loop]
        segments = [
            {"id": f"S{i}", "seq": i + 1, "start_mm": a, "end_mm": b}
            for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
        ]
        track = TrackIndex(segments, loop)
        for _ in range(5):
            head = rng.randrange(loop)
            length = rng.randint(1, loop)
            assert track.body_segments(head, length) == occupied_segments(
                head, length, segments, loop
            )


def test_blocking_query_matches_geometry_reference():
    rng = random.Random(7)
    for _ in range(300):
        segments = _layout(rng.randint(1, 10))
        loop = segments[-1]["end_mm"]
        track = TrackIndex(segments, loop)
        occupancy = OccupancyIndex(track)
        owners: dict[str, str] = {}
        positions = {}
        for tid in ("A", "B", "C"):
            head = rng.randrange(loop)
            length = rng.randint(1, loop)
            occ = track.body_segments(head, length)
            if any(seg in owners for seg in occ):
                continue
            occupancy.add_train(tid, occ)
            for seg in occ:
                owners[seg] = tid
            positions[tid] = (head, length)
        for tid, (head, length) in positions.items():
            others = {seg: owner for seg, owner in owners.items() if owner != tid}
            distance = rng.randint(0, loop)
            assert occupancy.first_blocking_entry(head, distance, tid) == (
                simulate_move(head, length, distance, loop, segments, others)
            )


def test_scan_count_does_not_grow_when_empty_track_is_split_finer():
    """沿途空轨切得再细，阻挡查询实际查看的段数也不随总段数线性增长。"""
    probes = []
    for splits in (2, 100, 5000, 20000):
        # 环线总长随段数增长，每段等长；只有首段由别车占用，中间全是空轨。
        loop = splits * 10
        segments = _layout(splits, loop)
        track = TrackIndex(segments, loop)
        occupancy = OccupancyIndex(track)
        occupancy.add_train("T2", [segments[0]["id"]])
        # 车头紧贴首段末端：向前跨过大半圈空轨，再从起点绕过才遇到占段入口。
        head = segments[0]["end_mm"]
        actual, block = occupancy.first_blocking_entry(head, loop, "T1")
        assert actual == loop - head and block == segments[0]["id"]
        probes.append(occupancy.last_scan_count)

    # 旧实现每次都要遍历整张段表（2 -> 20000 线性增长）；新实现只二分定位
    # 并查看被占入口，四组扫描量完全相同且为常数。
    assert len(set(probes)) == 1
    assert probes[0] <= 4


def test_empty_split_scan_vs_full_scan_reference():
    """同一布局下对比：旧 simulate_move 扫全表，新索引只查常数个入口。"""
    n = 5000
    loop = n * 10
    segments = _layout(n, loop)
    track = TrackIndex(segments, loop)
    occupancy = OccupancyIndex(track)
    occupancy.add_train("T2", [segments[0]["id"]])
    head = segments[0]["end_mm"]
    occupancy.first_blocking_entry(head, loop, "T1")
    assert occupancy.last_scan_count <= 4

    inspected = 0
    for _seg in segments:  # 旧实现 simulate_move 的遍历量
        inspected += 1
    assert inspected == n
    assert occupancy.last_scan_count < inspected / 1000


@pytest.fixture()
def db_conn(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUNT_DB", str(tmp_path / "unit.db"))
    conn = database.connect(str(tmp_path / "unit.db"))
    database.init_db(conn)
    seed.seed_if_empty(conn)
    service.rebuild_index(conn)
    yield conn
    conn.close()


def test_write_failure_rolls_back_position_journal_and_index(db_conn):
    conn = db_conn
    train = conn.execute(
        "SELECT * FROM trains WHERE id='T1'"
    ).fetchone()
    head_before = train["head_mm"]

    # 在流水写入处注入失败：UPDATE 已在同一事务里执行，必须随流水一起回滚。
    conn.execute(
        """
        CREATE TEMP TRIGGER fail_journal BEFORE INSERT ON movement_journal
        BEGIN SELECT RAISE(ABORT, 'injected journal failure'); END
        """
    )
    with pytest.raises(sqlite3.IntegrityError):
        asyncio.run(service.move(conn, "T1", 3000))

    row = conn.execute("SELECT head_mm FROM trains WHERE id='T1'").fetchone()
    assert row["head_mm"] == head_before
    assert conn.execute("SELECT COUNT(*) FROM movement_journal").fetchone()[0] == 0
    # 内存占段没有被失败写入污染：仍与数据库中的原车位一致。
    _track, occupancy = service.ensure_index(conn)
    expected = _track.body_segments(head_before, train["length_mm"])
    assert occupancy.occupied("T1") == expected

    conn.execute("DROP TRIGGER fail_journal")
    # 下一笔仍按原占段办理：T1 从 600 出发，被 T2 占的 S2 入口 1000 挡住，走 400。
    result = asyncio.run(service.move(conn, "T1", 3000))
    assert result["actual_mm"] == 400
    assert result["blocking_segment"] == "S2"
    assert result["head_before_mm"] == 600
    assert result["head_after_mm"] == 1000
    assert result["journal_seq"] == 1
    assert conn.execute("SELECT COUNT(*) FROM movement_journal").fetchone()[0] == 1


def test_index_rebuilt_from_existing_sqlite_file(tmp_path, monkeypatch):
    path = str(tmp_path / "restart.db")
    monkeypatch.setenv("SHUNT_DB", path)

    conn = database.connect(path)
    database.init_db(conn)
    seed.seed_if_empty(conn)
    service.rebuild_index(conn)
    asyncio.run(service.move(conn, "T1", 200))  # 头 600 -> 800
    conn.close()

    # 模拟服务重启：新连接 + 从既有库重建索引，不重新播种。
    conn2 = database.connect(path)
    database.init_db(conn2)
    assert seed.seed_if_empty(conn2) is False
    service.rebuild_index(conn2)
    state = service.get_state(conn2)
    t1 = next(t for t in state["trains"] if t["id"] == "T1")
    assert t1["head_mm"] == 800
    # 恢复后的第一笔按库里的布局和车位办理：800 -> S2 入口 1000，走 200。
    result = asyncio.run(service.move(conn2, "T1", 3000))
    assert (result["actual_mm"], result["blocking_segment"]) == (200, "S2")
    assert result["journal_seq"] == 2
    conn2.close()


def test_move_does_not_read_segment_table_nor_recompute_other_occupancy(
    db_conn, monkeypatch
):
    """线路载入后，单笔前移不读整张段表、也不重算别车占段。"""
    conn = db_conn

    def boom(*_args, **_kwargs):
        raise AssertionError("前移热路径不应整表读取线路/列车")

    # 索引已在 fixture 中建好；之后的前移只应使用内存索引与单车车位。
    monkeypatch.setattr(database, "load_segments", boom)
    monkeypatch.setattr(database, "load_trains", boom)
    monkeypatch.setattr(database, "occupancy_map", boom)

    result = asyncio.run(service.move(conn, "T1", 3000))
    assert (result["actual_mm"], result["blocking_segment"]) == (400, "S2")
    assert result["head_before_mm"] == 600


def test_get_state_reports_occupancy_conflict(db_conn):
    """数据被破坏导致两车压同一段时，/state 的服务层也要报错（与原实现一致）。"""
    conn = db_conn
    with database.immediate_tx(conn):
        conn.execute("UPDATE trains SET head_mm = 1500 WHERE id='T2'")  # (300,1500]
        conn.execute("UPDATE trains SET head_mm = 1600 WHERE id='T1'")  # (400,1600]
    with pytest.raises(database.ShuntError):
        service.get_state(conn)
    with pytest.raises(database.ShuntError):
        service.rebuild_index(conn)


def test_reset_rebuilds_index_for_first_move(tmp_path, monkeypatch):

    path = str(tmp_path / "reset.db")
    monkeypatch.setenv("SHUNT_DB", path)
    conn = database.connect(path)
    database.init_db(conn)
    seed.seed_if_empty(conn)
    service.rebuild_index(conn)
    asyncio.run(service.move(conn, "T1", 3000))  # 改动车位

    with database.immediate_tx(conn):
        database.reset(conn)
    seed.seed_if_empty(conn)
    service.rebuild_index(conn)

    first = asyncio.run(service.move(conn, "T1", 3000))
    assert first["journal_seq"] == 1
    assert first["head_before_mm"] == 600
    assert (first["actual_mm"], first["blocking_segment"]) == (400, "S2")
    conn.close()
