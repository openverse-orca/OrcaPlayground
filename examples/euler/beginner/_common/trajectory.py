"""轨迹助手 — 41/42 课共用的记录文件读写与俯视图。

第 41 课引入：记录表（CSV）的列、存盘与读回、俯视轨迹图。巡航器的
控制逻辑留在课内正文（它才是 34/41 课的教学内核）；这里只收「怎么存、
怎么读、怎么画」这类杂务。
"""

from __future__ import annotations

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")  # 不弹窗口，直接存图（后端须在导入 pyplot 之前选定）

import matplotlib.pyplot as plt
import numpy as np

# 记录表的列：一行一个时刻
COLUMNS: tuple[str, ...] = ("t", "x", "y", "yaw", "vx", "wz", "speed")

# 俯视图里各条轨迹的颜色（按传入顺序取用）
_COLORS: tuple[str, ...] = ("#1f77b4", "#d62728", "#2ca02c")


def save_track(path: pathlib.Path, track: np.ndarray) -> pathlib.Path:
    """把记录表存成 CSV：第一行是列名，之后每行一个时刻。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows([[f"{value:.6f}" for value in row] for row in track])
    return path


def load_track(path: pathlib.Path) -> np.ndarray:
    """读回记录表，返回 (行数, 7) 的数组，列顺序同 COLUMNS。

    记录文件由第 41 课生成；找不到时给出指引而不是让 numpy 报一串
    难懂的错。
    """
    if not path.exists():
        raise FileNotFoundError(
            f"没有找到记录文件 {path}。先运行第 41 课生成它，或用 --input 指定别的记录文件。"
        )
    track = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if track.shape[1] != len(COLUMNS):
        raise ValueError(f"{path} 不是第 41 课生成的记录文件：应有 {len(COLUMNS)} 列，实际 {track.shape[1]} 列。")
    return track


def track_length(xy: np.ndarray) -> float:
    """折线长度：相邻两行位置的距离之和。少于两行时为 0。"""
    if len(xy) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def plot_track(
    path: pathlib.Path,
    tracks: dict[str, np.ndarray],
    markers: list[tuple[float, float]],
    title: str = "",
) -> pathlib.Path:
    """存一张俯视图：每条轨迹一条线（起点圆点、终点方块），路标画成灰色方块。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    # 颜色表只有 3 个：传入更多条轨迹时，多的不画（当前两课最多 2 条）
    for color, (label, xy) in zip(_COLORS, tracks.items(), strict=False):
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.5, label=label)
        ax.plot(xy[0, 0], xy[0, 1], "o", color=color, markersize=8)
        ax.plot(xy[-1, 0], xy[-1, 1], "s", color=color, markersize=8)
    for mx, my in markers:
        ax.plot(mx, my, "s", color="gray", markersize=9)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":")
    ax.legend(loc="upper left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
