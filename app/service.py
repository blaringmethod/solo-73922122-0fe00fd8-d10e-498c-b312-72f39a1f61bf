"""调车业务服务。

并发前移由模块级 asyncio.Lock 串行化：FastAPI 的 asyncio 锁按协程获取
顺序（FIFO）放行，因此“入账顺序”即请求获得锁的顺序；每个请求在独立的
BEGIN IMMEDIATE 事务里提交位置更新与流水。

前移热路径使用启动时构建的内存索引（``TrackIndex`` + ``OccupancyIndex``）：

* 车长覆盖的轨段由二分定位后只遍历实际压住的少量轨段；
* 别车占段入口维护在有序数组里，阻挡查询是 O(log k)，与环线轨段总数无关；
* 只有事务成功提交后才把新车位对应的占段增量写回索引；写入失败时索引不动，
  下一笔仍按原占段办理。
"""
from __future__ import annotations

import asyncio
import json
import sqlite3

from . import db as database
from .geometry import freed_segments, normalize
from .index import OccupancyConflict, OccupancyIndex, TrackIndex

_move_lock = asyncio.Lock()

# 对外暴露同一把锁：main 的重置接口也须经此串行化，保证索引与库一致。
move_lock = _move_lock

_track: TrackIndex | None = None
_occupancy: OccupancyIndex | None = None


class TrainNotFound(Exception):
    pass


class InvalidDistance(Exception):
    pass


def rebuild_index(conn: sqlite3.Connection) -> None:
    """从数据库重建静态轨段索引与占段索引（启动、重置后调用）。"""
    segments = database.load_segments(conn)
    if not segments:
        raise database.ShuntError("缺少轨段表，无法建立线路索引")
    loop = database.loop_length(segments)
    track = TrackIndex(segments, loop)
    occupancy = OccupancyIndex(track)
    try:
        for train in database.load_trains(conn):
            occupancy.add_train(
                train["id"],
                track.body_segments(train["head_mm"], train["length_mm"]),
            )
    except OccupancyConflict as exc:
        raise database.ShuntError(str(exc)) from exc
    global _track, _occupancy
    _track, _occupancy = track, occupancy


def ensure_index(conn: sqlite3.Connection) -> tuple[TrackIndex, OccupancyIndex]:
    if _track is None or _occupancy is None:
        rebuild_index(conn)
    assert _track is not None and _occupancy is not None
    return _track, _occupancy


def get_state(conn: sqlite3.Connection) -> dict:
    """查询完整环线与各车占段（运维接口，可读整张段表）。

    与原实现一致：返回前校验“同一轨段不得被两车占用”，冲突时报 ShuntError。
    """
    segments = database.load_segments(conn)
    loop = database.loop_length(segments)
    track = TrackIndex(segments, loop)
    trains = database.load_trains(conn)
    check = OccupancyIndex(track)
    try:
        for train in trains:
            check.add_train(
                train["id"],
                track.body_segments(train["head_mm"], train["length_mm"]),
            )
    except OccupancyConflict as exc:
        raise database.ShuntError(str(exc)) from exc
    return {
        "loop_length_mm": loop,
        "segments": [
            {
                "id": s["id"],
                "seq": s["seq"],
                "start_mm": s["start_mm"],
                "end_mm": s["end_mm"],
                "length_mm": s["end_mm"] - s["start_mm"],
            }
            for s in segments
        ],
        "trains": [
            {
                "id": t["id"],
                "length_mm": t["length_mm"],
                "head_mm": t["head_mm"],
                "occupied_segments": track.body_segments(
                    t["head_mm"], t["length_mm"]
                ),
            }
            for t in trains
        ],
    }


def _move_unlocked(conn: sqlite3.Connection, train_id: str, distance_mm: int) -> dict:
    track, occupancy = ensure_index(conn)

    row = conn.execute(
        "SELECT id, length_mm, head_mm FROM trains WHERE id = ?", (train_id,)
    ).fetchone()
    if row is None:
        raise TrainNotFound(train_id)
    if distance_mm < 0:
        raise InvalidDistance("前移距离不能为负")
    loop = track.loop_mm
    if distance_mm > loop:
        raise InvalidDistance(f"前移距离 {distance_mm} 超过一圈 {loop} mm")

    head_before = row["head_mm"]
    length_mm = row["length_mm"]
    before = occupancy.occupied(train_id)

    actual_mm, blocking_seg = occupancy.first_blocking_entry(
        head_before, distance_mm, train_id
    )
    head_after = normalize(head_before + actual_mm, loop)
    after = track.body_segments(head_after, length_mm)
    released = freed_segments(before, after)

    # 先校验新占段与别车互斥，再写库；提交成功后索引只做增量替换。
    for seg_id in after:
        owner = occupancy.owner_of(seg_id)
        if owner is not None and owner != train_id:
            raise database.ShuntError(
                f"轨段 {seg_id} 同时被列车 {owner} 与 {train_id} 占用"
            )

    with database.immediate_tx(conn):
        conn.execute(
            "UPDATE trains SET head_mm = ? WHERE id = ?",
            (head_after, train_id),
        )
        cur = conn.execute(
            """
            INSERT INTO movement_journal(
                train_id, requested_mm, actual_mm, blocking_segment,
                freed_segments, head_before_mm, head_after_mm
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                train_id,
                distance_mm,
                actual_mm,
                blocking_seg,
                json.dumps(released, ensure_ascii=False),
                head_before,
                head_after,
            ),
        )
        journal_seq = cur.lastrowid

    try:
        occupancy.set_train(train_id, after)
    except OccupancyConflict as exc:  # 理论上预校验已排除，防御性处理
        raise database.ShuntError(str(exc)) from exc

    return {
        "journal_seq": journal_seq,
        "train_id": train_id,
        "requested_mm": distance_mm,
        "actual_mm": actual_mm,
        "blocking_segment": blocking_seg,
        "freed_segments": released,
        "head_before_mm": head_before,
        "head_after_mm": head_after,
        "occupied_segments": after,
        "loop_length_mm": loop,
    }


async def move(conn: sqlite3.Connection, train_id: str, distance_mm: int) -> dict:
    """串行化的前移动作（按协程获取锁的先后顺序入账）。"""
    async with _move_lock:
        return await asyncio.to_thread(
            _move_unlocked, conn, train_id, distance_mm
        )


def list_journal(conn: sqlite3.Connection, limit: int = 100) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM movement_journal ORDER BY seq DESC LIMIT ?",
        (limit,),
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["freed_segments"] = json.loads(item["freed_segments"])
        result.append(item)
    return result
