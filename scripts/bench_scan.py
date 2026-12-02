"""对比“沿途空轨细分前后”的单笔前移扫描量与耗时。

构造同一条 5000 mm 环线：
* B  [0,1000)   由别车占用，是绕行后的阻挡段；
* M  [1000,2000) 前移列车所在区段，车身只压这一段；
* A  [2000,5000) 沿途全空，按 3 / 300 / 3000 段细分。

同一笔前移（车头 1001、车长 1、请求 5000 mm）分别走：

* 旧路径（geometry.simulate_move + occupied_segments）：逐段遍历整张段表；
* 新路径（TrackIndex + OccupancyIndex）：二分定位 + 只查看别车占段入口，
  车身只遍历自己实际压住的段。

空轨细分只发生在“沿途”区域（车身并不占用），因此新路径的逐段检查次数
应当保持常数，而旧路径随总段数线性增长。

运行：python3 scripts/bench_scan.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.geometry import occupied_segments, simulate_move
from app.index import OccupancyIndex, TrackIndex

LOOP = 5000
MOVING_HEAD = 1001       # 车身 (1000, 1001]：车尾恰在 M 段起点，只压 M 一段
MOVING_LENGTH = 1
REQUEST = 5000           # 绕行大半圈，最终被 B 段入口挡住


def build_layout(empty_splits: int) -> list[dict]:
    """B [0,1000) + M [1000,2000) + A [2000,5000) 均分为 empty_splits 段。"""
    span = LOOP - 2000
    step = span // empty_splits
    assert step * empty_splits == span
    segments = [
        {"id": "B", "seq": 1, "start_mm": 0, "end_mm": 1000},
        {"id": "M", "seq": 2, "start_mm": 1000, "end_mm": 2000},
    ]
    for i in range(empty_splits):
        start = 2000 + i * step
        segments.append(
            {
                "id": f"E{i + 1}",
                "seq": i + 3,
                "start_mm": start,
                "end_mm": start + step,
            }
        )
    return segments


def measure(empty_splits: int, repeats: int = 500):
    segments = build_layout(empty_splits)
    others = {"B": "OTHER"}

    start = time.perf_counter()
    for _ in range(repeats):
        old_occ = occupied_segments(MOVING_HEAD, MOVING_LENGTH, segments, LOOP)
        old_move = simulate_move(
            MOVING_HEAD, MOVING_LENGTH, REQUEST, LOOP, segments, others
        )
    old_seconds = (time.perf_counter() - start) / repeats
    # 旧路径逐段检查次数：占段扫描 + 阻挡扫描各遍历一遍整表
    old_scans = 2 * len(segments)

    track = TrackIndex(segments, LOOP)
    occupancy = OccupancyIndex(track)
    occupancy.add_train("OTHER", ["B"])

    start = time.perf_counter()
    for _ in range(repeats):
        new_occ = track.body_segments(MOVING_HEAD, MOVING_LENGTH)
        new_move = occupancy.first_blocking_entry(MOVING_HEAD, REQUEST, "MOVER")
    new_seconds = (time.perf_counter() - start) / repeats
    # 新路径：阻挡查询查看的占段入口数 + 车身实际覆盖的段数
    new_scans = occupancy.last_scan_count + len(new_occ)

    assert old_occ == new_occ, (old_occ, new_occ)
    assert old_move == new_move, (old_move, new_move)
    return {
        "segments": len(segments),
        "old_scans": old_scans,
        "new_scans": new_scans,
        "old_us": old_seconds * 1e6,
        "new_us": new_seconds * 1e6,
        "result": old_move,
    }


def main() -> None:
    print(
        f"环线 {LOOP} mm，B 段被别车占用，沿途空轨 A 细分；"
        f"车头 {MOVING_HEAD}、车长 {MOVING_LENGTH}、请求 {REQUEST} mm"
    )
    print(
        f"{'轨段总数':>10} {'旧路径检查段数':>14} {'新路径检查段数':>14} "
        f"{'旧路径 µs/笔':>12} {'新路径 µs/笔':>12} {'结果':>22}"
    )
    for splits in (3, 300, 3000):  # 空轨 A 每段 1000 / 10 / 1 mm
        row = measure(splits)
        actual, block = row["result"]
        print(
            f"{row['segments']:>10} {row['old_scans']:>14} {row['new_scans']:>14} "
            f"{row['old_us']:>12.1f} {row['new_us']:>12.1f} "
            f"{f'实走 {actual} 挡在 {block}':>22}"
        )


if __name__ == "__main__":
    main()
