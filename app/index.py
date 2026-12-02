"""线路与占段的内存索引（前移热路径专用）。

设计要点：

* ``TrackIndex`` 在服务启动（或重置）时用轨段表一次性构建。此后每笔前移只做
  二分查找定位车头所在段、并沿列车实际压住的少量段生成占段列表，
  **不再读取整张 segments 表**，也不会因为沿途空轨被切细而线性扫描。
* ``OccupancyIndex`` 只保存“已被占用”的轨段入口（按坐标排序），随每次成功入账
  增量增删。查询“车头前方最近的别车占段入口”是 O(log k)（k 为被占段数），
  与轨段总数、空轨细分粒度无关。
* 索引只在数据库事务成功提交后才更新；写入失败时调用方直接丢弃新结果，
  内存状态与数据库一起保持原样。
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Iterable


class OccupancyConflict(Exception):
    """同一轨段被两列车同时占用。"""


class TrackIndex:
    """静态轨段索引：按坐标二分定位，按顺时针生成某段车身的占段列表。"""

    __slots__ = ("segments", "n", "loop_mm", "ids", "starts", "ends", "by_id")

    def __init__(self, segments: Iterable[dict], loop_mm: int):
        ordered = sorted(segments, key=lambda s: s["start_mm"])
        if not ordered:
            raise ValueError("轨段表不能为空")
        if loop_mm <= 0:
            raise ValueError("环线长度必须为正")
        self.segments = ordered
        self.n = len(ordered)
        self.loop_mm = loop_mm
        self.ids = [s["id"] for s in ordered]
        self.starts = [s["start_mm"] for s in ordered]
        self.ends = [s["end_mm"] for s in ordered]
        self.by_id = {s["id"]: s for s in ordered}

    def segment_at(self, coord_mm: int) -> dict:
        """返回坐标所在的半开区间 [start, end) 轨段。"""
        coord = coord_mm % self.loop_mm
        idx = bisect_right(self.starts, coord) - 1
        if idx < 0:  # 正常情况下首段从 0 开始，这里只作防御
            idx = self.n - 1
        return self.segments[idx]

    def _first_segment_from(self, coord: int) -> int:
        """返回从 coord 开始（含）的第一个轨段下标，coord ∈ [0, L)。"""
        idx = bisect_right(self.starts, coord) - 1
        if idx >= 0 and self.ends[idx] == coord:
            idx += 1
        if idx >= self.n:
            idx = 0
        return idx

    def body_segments(self, head_mm: int, length_mm: int) -> list[str]:
        """返回车身开区间 (head-length, head] 正长度重叠的轨段，按顺时针排序。

        与 ``geometry.occupied_segments`` 结果完全一致。只走车尾到车头之间实际
        压住的轨段（k 段），起点用二分查找得到，不遍历整张轨段表。
        """
        loop = self.loop_mm
        head = head_mm % loop
        tail = head - length_mm  # (-loop, loop)

        if tail >= 0:
            idx = self._first_segment_from(tail)
            shift = 0
        else:
            idx = self._first_segment_from(tail + loop)
            shift = -loop

        result: list[str] = []
        seen: set[str] = set()
        steps = 0
        max_steps = 2 * self.n + 2
        while steps < max_steps:
            steps += 1
            lifted_start = self.starts[idx] + shift
            if lifted_start >= head:
                break
            seg_id = self.ids[idx]
            if seg_id not in seen:  # 车长接近一圈时同一段的两个副本只计一次
                seen.add(seg_id)
                result.append(seg_id)
            idx += 1
            if idx == self.n:
                idx = 0
                shift += loop
        return result


class OccupancyIndex:
    """增量维护的别车占段索引。

    ``_starts`` / ``_start_ids`` 是所有被占轨段入口坐标的有序数组；
    查询阻挡时只需在有序数组中二分并查看常数个候选，不必扫描空轨。
    """

    __slots__ = (
        "track",
        "_owner",
        "_by_train",
        "_starts",
        "_start_ids",
        "last_scan_count",
    )

    def __init__(self, track: TrackIndex):
        self.track = track
        self._owner: dict[str, str] = {}
        self._by_train: dict[str, list[str]] = {}
        self._starts: list[int] = []
        self._start_ids: list[str] = []
        # 最近一次阻挡查询实际查看的占段候选数（用于扫描量对比，不影响结果）
        self.last_scan_count = 0

    # ---- 维护 ---------------------------------------------------------
    def add_train(self, train_id: str, segment_ids: Iterable[str]) -> None:
        ids = list(segment_ids)
        if train_id in self._by_train:
            raise OccupancyConflict(f"列车 {train_id} 的占段已存在")
        self._check_disjoint(train_id, ids)
        self._insert(train_id, ids)

    def set_train(self, train_id: str, segment_ids: Iterable[str]) -> None:
        """用新的占段集合替换该车旧的占段集合（先校验后替换）。"""
        ids = list(segment_ids)
        self._check_disjoint(train_id, ids)
        self.remove_train(train_id)
        self._insert(train_id, ids)

    def remove_train(self, train_id: str) -> None:
        for seg_id in self._by_train.pop(train_id, ()):
            if self._owner.get(seg_id) == train_id:
                del self._owner[seg_id]
            start = self.track.by_id[seg_id]["start_mm"]
            pos = bisect_left(self._starts, start)
            if pos < len(self._starts) and self._starts[pos] == start:
                del self._starts[pos]
                del self._start_ids[pos]

    def _check_disjoint(self, train_id: str, segment_ids: list[str]) -> None:
        for seg_id in segment_ids:
            owner = self._owner.get(seg_id)
            if owner is not None and owner != train_id:
                raise OccupancyConflict(
                    f"轨段 {seg_id} 同时被列车 {owner} 与 {train_id} 占用"
                )

    def _insert(self, train_id: str, segment_ids: list[str]) -> None:
        # 保持传入顺序（body_segments 已按顺时针给出），供腾段顺序直接使用。
        self._by_train[train_id] = list(segment_ids)
        for seg_id in segment_ids:
            self._owner[seg_id] = train_id
            start = self.track.by_id[seg_id]["start_mm"]
            pos = bisect_left(self._starts, start)
            self._starts.insert(pos, start)
            self._start_ids.insert(pos, seg_id)

    # ---- 查询 ---------------------------------------------------------
    def owner_of(self, segment_id: str) -> str | None:
        return self._owner.get(segment_id)

    def occupied(self, train_id: str) -> list[str]:
        return list(self._by_train.get(train_id, ()))

    def first_blocking_entry(
        self, head_mm: int, distance_mm: int, train_id: str
    ) -> tuple[int, str | None]:
        """返回 (实际可走距离, 阻挡段)；无阻挡时阻挡段为 None。

        规则与原几何实现一致：
        * 车头已在别车占段内部或恰在入口：距离 0，立即阻挡；
        * 否则取请求距离内顺时针最先到达的别车占段入口；
        * 入口距离恰好等于请求距离也算阻挡；
        * 绕起点时，取所有被占段入口中坐标最小的那个作为下一圈首选。
        """
        loop = self.track.loop_mm
        head = head_mm % loop
        probes = 0

        seg = self.track.segment_at(head)
        probes += 1
        owner = self._owner.get(seg["id"])
        if owner is not None and owner != train_id:
            self.last_scan_count = probes
            return 0, seg["id"]

        starts = self._starts
        start_ids = self._start_ids
        count = len(starts)

        # 1) 车头前方、本圈内最近的“非本车”占段入口。
        best_dist: int | None = None
        best_seg: str | None = None
        idx = bisect_right(starts, head)
        while idx < count:
            probes += 1
            seg_id = start_ids[idx]
            if self._owner.get(seg_id) != train_id:
                best_dist = starts[idx] - head
                best_seg = seg_id
                break
            idx += 1

        # 2) 绕过起点后最先遇到的“非本车”占段入口。
        idx = 0
        while idx < count:
            probes += 1
            seg_id = start_ids[idx]
            if self._owner.get(seg_id) != train_id:
                wrapped_dist = starts[idx] + loop - head
                if best_dist is None or wrapped_dist < best_dist:
                    best_dist = wrapped_dist
                    best_seg = seg_id
                break
            idx += 1

        self.last_scan_count = probes
        if best_dist is None or best_dist > distance_mm:
            return distance_mm, None
        return best_dist, best_seg
