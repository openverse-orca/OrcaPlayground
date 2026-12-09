"""第 35 课：机械臂摆姿态 — 阶段 6 操作分支：姿态与关节轨迹插值。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现积木臂（body 名含 arm_base）；没有就加 --default-scene 兜底
（自动摆桌子 + 积木臂）。

本课新知识：**姿态与轨迹插值**。
    姿态（pose）= 一组关节角——机器人「摆一个姿势」，就是让每个
    关节各转到一个角度。从一个姿态到另一个姿态，关节角不能瞬间跳变，
    得沿一条轨迹走过去：

        q(τ) = q_start + s(τ) · (q_goal − q_start)，τ = t / T ∈ [0, 1]

    s(τ) 叫进度函数，决定这段运动「按什么节奏走」。所有关节共用同一个
    s——走得远的关节自然走得快，于是同时起步、同时到达（同步）。

三幕演出：
    幕 1 匀速（s = τ）：起步、停止瞬间速度跳变；末端走的不是直线
    幕 2 平滑（s = 3τ² − 2τ³）：起停速度为 0，中段最快——峰值速度
        是平均速度的 1.5 倍
    幕 3 姿态序列：home → 姿态 B → 姿态 C → home，每段平滑过渡
        ——一个「动作」就是姿态序列 + 每段的过渡时间

驱动方式：积木臂没有电机（执行器数 = 0），沿用 19/20 课的做法直接写
关节角——相当于「无限强伺服」。本课只关心「走哪条路、按什么节奏」，
不涉及「用多大力」；真实机械臂用 27 课的位置伺服去跟踪这条轨迹。

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_35_arm_joint_motion.run --default-scene

验证点（默认配方）:
    1. 幕 1（匀速，home → 肩 60°/肘 90°）：两关节到位（±1°）；走到一半时
       两关节都完成 50%；起步第一拍速度就达到平均速度；末端正走到一半时
       偏离起终点连线约 15.7 cm（关节空间插值 ≠ 末端直线）
    2. 幕 2（平滑，回到 home）：到位；起步第一拍速度接近 0；峰值速度
       ≈ 平均速度的 1.5 倍
    3. 幕 3（姿态序列）：三段依次到位，每段 1.5 s、共 4.5 s；第 1 段峰值
       速度 ≈ 平均速度的 1.5 倍（平滑轮廓）
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import BLOCK_ARM, FLOOR, TABLE
from examples.euler.beginner._common.discovery import find_body
from examples.euler.beginner._common.scene_recipe import (
    FLOOR_Z_OFFSET,
    ActorSpec,
    clear_scene,
    report_rundata,
    setup_console_logging,
    spawn_recipe,
)

_logger = get_orca_logger()

_ARM_KEYWORD = "arm_base"  # 积木臂底座 body 关键词（arm_1_arm_base / 自拖实例均含）
_TABLE_TOP = 0.75  # 桌面顶高（table_usda 约定）

# ======================= 配方区（改这里） =======================
# 姿态 = (肩角, 肘角)，单位度。关节限位：肩 ±110°、肘 ±130°
POSE_HOME: tuple[float, float] = (0.0, 0.0)  # 归位姿态：整臂伸直
POSE_READY: tuple[float, float] = (60.0, 90.0)  # 准备姿态：臂折向左前方
# 幕 3 的姿态序列（从 home 出发，依次摆过去）
POSE_SEQUENCE: tuple[tuple[float, float], ...] = (POSE_READY, (-70.0, 60.0), POSE_HOME)
MOVE_DURATION: float = 2.0  # 幕 1/2 单段过渡时长（秒）
SEQ_DURATION: float = 1.5  # 幕 3 每段过渡时长（秒）
# 进度函数 s(τ)，决定运动的节奏（可选值见 PROFILES）：
#   "linear" 匀速：s = τ                    ——起停速度跳变，峰值 = 平均 × 1.0
#   "smooth" 平滑：s = 3τ² − 2τ³            ——起停速度为 0，峰值 = 平均 × 1.5
#   "quintic" 更柔：s = 10τ³ − 15τ⁴ + 6τ⁵   ——起停加速度也为 0，峰值 = 平均 × 1.875
SEQ_PROFILE: str = "smooth"  # 幕 3 姿态序列用的进度函数
# 判定容差
ARRIVE_TOL_DEG: float = 1.0  # 关节到位容差（度）
SYNC_TOL: float = 0.03  # 同步容差：任意两关节的进度差（0–1）
PEAK_TOL: float = 0.15  # 峰值速度倍数容差
MID_WINDOW_TICKS: int = 10  # 峰值测速窗口的半宽（拍）——正中共 0.2 s
HOLD_S: float = 0.3  # 到位后的停稳时长（秒）
# ================================================================

# 积木臂几何（block_arm.xml 源头约定，勿随意改——改臂先改 XML）
_UPPER_LEN = 0.20  # 肩→肘（上臂梁）
_FOREARM_LEN = 0.185  # 肘→推球头中心（前臂梁）
_SHOULDER_RANGE_DEG = 110.0  # 肩关节限位（±）
_ELBOW_RANGE_DEG = 130.0  # 肘关节限位（±）


def _smooth(tau: float) -> float:
    """平滑进度函数：3τ² − 2τ³（两端速度为 0）。"""
    return tau * tau * (3.0 - 2.0 * tau)


def _quintic(tau: float) -> float:
    """更柔的进度函数：10τ³ − 15τ⁴ + 6τ⁵（两端速度、加速度都为 0）。"""
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)


# 进度函数表（策略表）：新增节奏只需加一行，运动循环不用改
PROFILES: dict[str, Callable[[float], float]] = {
    "linear": lambda tau: tau,
    "smooth": _smooth,
    "quintic": _quintic,
}
# 各进度函数的峰值速度（平均速度的倍数）= max s'(τ)——验证行的理论值
PEAK_FACTOR: dict[str, float] = {"linear": 1.0, "smooth": 1.5, "quintic": 1.875}


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 桌子 + 积木臂（桌心，横梁离桌面 0.15 m）。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="table_1", asset_path=TABLE, position=(0.0, 0.0, 0.0)),
        ActorSpec(name="arm_1", asset_path=BLOCK_ARM, position=(0.0, 0.0, _TABLE_TOP)),
    ]


def check_pose(pose: tuple[float, float], label: str) -> None:
    """关节限位检查（XML range 约定），越界即失败——避免摆出一个到不了的姿态。"""
    shoulder, elbow = (abs(value) for value in pose)
    assert shoulder <= _SHOULDER_RANGE_DEG and elbow <= _ELBOW_RANGE_DEG, (
        f"{label}：姿态 (肩 {pose[0]:+.1f}°, 肘 {pose[1]:+.1f}°) 超出关节限位"
        f"（肩 ±{_SHOULDER_RANGE_DEG:.0f}°、肘 ±{_ELBOW_RANGE_DEG:.0f}°）"
    )


def forward_kinematics(pose_deg: tuple[float, float]) -> tuple[float, float]:
    """正运动学：(肩角, 肘角) → 推球头位置 (x, y)，相对臂底座（米）。

    角度约定同 20 课：绕 +z 正转把 +y 转向 −x，方位角 φ 的方向向量为
    (−sinφ, cosφ)。
    """
    t1, t2 = (math.radians(value) for value in pose_deg)
    return (
        -_UPPER_LEN * math.sin(t1) - _FOREARM_LEN * math.sin(t1 + t2),
        _UPPER_LEN * math.cos(t1) + _FOREARM_LEN * math.cos(t1 + t2),
    )


def chord_detour(start: tuple[float, float], goal: tuple[float, float]) -> float:
    """算关节各走一半时，末端偏离「起终点连线」多远（米）。

    关节空间插值只保证关节角线性/平滑地变化，不保证末端走直线——
    这个数就是「不直」的量化。
    """
    mid = ((start[0] + goal[0]) / 2.0, (start[1] + goal[1]) / 2.0)
    mid_xy = np.asarray(forward_kinematics(mid))
    chord_mid = (np.asarray(forward_kinematics(start)) + np.asarray(forward_kinematics(goal))) / 2.0
    return float(np.linalg.norm(mid_xy - chord_mid))


def _resolve_joints(
    env: OrcaGymEulerEnv, arm_base_name: str
) -> tuple[tuple[int, int], tuple[int, int]]:
    """解析肩、肘两个铰链关节的地址，返回 (qpos 地址对, dof 地址对)。"""
    # 肩挂在 shoulder body、肘挂在 elbow body（arm_base 的子链，同 20 课的命名推导）
    qadr: list[int] = []
    vadr: list[int] = []
    for part in ("shoulder", "elbow"):
        body = arm_base_name.replace("arm_base", part)
        joint_name, q, v = sim_link.resolve_hinge_joint(env, body)
        if joint_name is None:
            _logger.error(f"未在 {body} 上找到铰链关节——资产可能不是积木臂。请用 --default-scene。")
            raise SystemExit(1)
        _logger.info(f"[关节] {joint_name}：qpos 地址 {q}，dof 地址 {v}")
        qadr.append(q)
        vadr.append(v)
    return (qadr[0], qadr[1]), (vadr[0], vadr[1])


def move_to_pose(
    env: OrcaGymEulerEnv,
    qadr: tuple[int, int],
    vadr: tuple[int, int],
    start: tuple[float, float],
    goal: tuple[float, float],
    duration: float,
    profile: str,
    read_tip: Callable[[], np.ndarray],
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """把 (肩, 肘) 从 start 按进度函数插值走到 goal，再停稳 HOLD_S。

    返回 (关节角轨迹, 末端轨迹)：逐拍回读的 (N+1, 2) 数组，关节角单位度、
    末端位置单位米（相对臂底座）。第一行是起点、最后一行是终点。
    """
    s = PROFILES[profile]
    n_frames = int(round(duration / env.dt))
    start_rad = np.radians(np.asarray(start))
    delta_rad = np.radians(np.asarray(goal)) - start_rad
    ctrl = sim_link.zero_ctrl(env)
    track = np.zeros((n_frames + 1, 2))
    tip_track = np.zeros((n_frames + 1, 2))
    wall_start = time.perf_counter()
    for frame in range(n_frames + 1):
        tau = frame / n_frames
        qpos = np.asarray(env.data.qpos).copy()
        qvel = np.asarray(env.data.qvel).copy()
        if tau >= 1.0:
            qpos[list(qadr)] = start_rad + delta_rad
            qvel[list(vadr)] = 0.0
        else:
            qpos[list(qadr)] = start_rad + s(tau) * delta_rad
            # 关节速度 = s'(τ) · Δq / T：中心差分求导，三种进度函数共用一条式子
            h = 1e-6
            ds = (s(tau + h) - s(tau - h)) / (2.0 * h)
            qvel[list(vadr)] = ds * delta_rad / duration
        env.set_joint_qpos(qpos)
        env.set_joint_qvel(qvel)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        track[frame] = np.degrees(np.asarray(env.data.qpos)[list(qadr)])
        tip_track[frame] = read_tip()
    # 停稳：最后一拍若速度不为 0（匀速轮廓），关节会带着惯性冲过目标
    hold_frames = int(round(HOLD_S / env.dt))
    for k in range(hold_frames):
        qpos = np.asarray(env.data.qpos).copy()
        qvel = np.asarray(env.data.qvel).copy()
        qpos[list(qadr)] = start_rad + delta_rad
        qvel[list(vadr)] = 0.0
        env.set_joint_qpos(qpos)
        env.set_joint_qvel(qvel)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(duration + (k + 1) * env.dt, wall_start)
    track[-1] = np.degrees(np.asarray(env.data.qpos)[list(qadr)])
    tip_track[-1] = read_tip()
    _logger.info(
        f"[{label}] {profile}：肩 {start[0]:+.0f}°→{goal[0]:+.0f}°，"
        f"肘 {start[1]:+.0f}°→{goal[1]:+.0f}°，用时 {duration:.1f} s"
    )
    return track, tip_track


def profile_speeds(
    track: np.ndarray, start: tuple[float, float], goal: tuple[float, float], dt: float, duration: float
) -> tuple[float, float, float]:
    """由回读的关节角轨迹算速度，返回 (起步第一拍速度, 峰值速度, 行程最大关节的中间进度)。

    速度单位是「平均速度的倍数」。以行程最大的关节为准——行程大，读数
    噪声占比小。峰值取「正中 MID_WINDOW_TICKS×2 拍窗口的平均速度」：
    三种进度函数都对称，峰值就在 τ=0.5；而逐拍回读的关节角带 ±3% 级
    抖动，逐拍差分再取最大值会被单拍噪声抬高（实测匀速被抬到 1.05）。
    """
    travel = np.abs(np.asarray(goal) - np.asarray(start))
    ref = int(np.argmax(travel))
    progress = (track[:, ref] - start[ref]) / (goal[ref] - start[ref])
    tick_speed = np.diff(progress) / dt * duration
    mid = len(progress) // 2
    peak = (progress[mid + MID_WINDOW_TICKS] - progress[mid - MID_WINDOW_TICKS]) * duration / (
        2 * MID_WINDOW_TICKS * dt
    )
    return float(tick_speed[0]), float(peak), float(progress[mid])


def verify_arrival(track: np.ndarray, goal: tuple[float, float], label: str) -> bool:
    """终点回读 vs 目标姿态（逐关节 ±ARRIVE_TOL_DEG）。"""
    err = np.abs(track[-1] - np.asarray(goal))
    ok = bool(np.all(err <= ARRIVE_TOL_DEG))
    _logger.info(
        f"[验证] {label}：到位 肩 {track[-1][0]:+.1f}° / 肘 {track[-1][1]:+.1f}°"
        f" vs 目标 {goal[0]:+.0f}° / {goal[1]:+.0f}°（±{ARRIVE_TOL_DEG:.0f}° {'✓' if ok else '✗'}）"
    )
    return ok


def verify_sync(track: np.ndarray, start: tuple[float, float], goal: tuple[float, float], label: str) -> bool:
    """走到一半时，每个关节是否都完成了一半（共用同一个进度函数的结果）。"""
    row = track[len(track) // 2]
    progress = [
        (row[i] - start[i]) / (goal[i] - start[i]) for i in range(2) if goal[i] != start[i]
    ]
    spread = max(progress) - min(progress)
    ok = abs(progress[0] - 0.5) <= SYNC_TOL and spread <= SYNC_TOL
    _logger.info(
        f"[验证] {label}：走到一半时进度 肩 {progress[0] * 100:.0f}% / 肘 {progress[-1] * 100:.0f}%"
        f"（同时起步、同时到达 {'✓' if ok else '✗'}）"
    )
    return ok


def run_lesson(env: OrcaGymEulerEnv, arm_base_name: str) -> int:
    """三幕演出：匀速 → 平滑 → 姿态序列。返回退出码（0 = 全部验证通过）。"""
    qadr, vadr = _resolve_joints(env, arm_base_name)
    elbow_name = arm_base_name.replace("arm_base", "elbow")
    base_xy = sim_link.read_xy(env, arm_base_name)
    ctrl = sim_link.zero_ctrl(env)

    def read_tip() -> np.ndarray:
        """实测推球头位置（相对臂底座）：肘 body 位置 + 沿前臂方向伸出 0.185 m。

        前臂沿 elbow body 的局部 +y 伸出（XML 约定），xmat 第 2 列即局部
        +y 在世界的方向。
        """
        elbow_pos = np.asarray(env.data.body_xpos(elbow_name)).copy()
        xmat = np.asarray(env.data.body_xmat(elbow_name)).reshape(3, 3).copy()
        tip = elbow_pos + _FOREARM_LEN * xmat[:, 1]
        return tip[:2] - base_xy

    for pose in (POSE_HOME, POSE_READY, *POSE_SEQUENCE):
        check_pose(pose, "配方区姿态")
    if SEQ_PROFILE not in PROFILES:
        raise SystemExit(f"SEQ_PROFILE 只能是 {sorted(PROFILES)}，收到 {SEQ_PROFILE!r}")

    all_ok = True
    _logger.info(f"[铭牌] 关节限位 : 肩 ±{_SHOULDER_RANGE_DEG:.0f}°、肘 ±{_ELBOW_RANGE_DEG:.0f}°")
    _logger.info(
        f"[铭牌] 臂长     : 肩→肘 {_UPPER_LEN} m，肘→末端 {_FOREARM_LEN} m"
        f"（末端离肩最远 {_UPPER_LEN + _FOREARM_LEN:.3f} m）"
    )

    # 开场停稳
    _logger.info("[静置] 积木臂停在归位姿态")
    wall_start = time.perf_counter()  # 节拍锚点必须在循环外取一次
    for frame in range(int(round(0.5 / env.dt))):
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)

    # 幕 1 匀速：home → 准备姿态
    track, tip_track = move_to_pose(
        env, qadr, vadr, POSE_HOME, POSE_READY, MOVE_DURATION, "linear", read_tip, "幕 1 匀速"
    )
    ok = verify_arrival(track, POSE_READY, "幕 1")
    ok &= verify_sync(track, POSE_HOME, POSE_READY, "幕 1")
    start_speed, peak, _ = profile_speeds(track, POSE_HOME, POSE_READY, env.dt, MOVE_DURATION)
    profile_ok = abs(start_speed - 1.0) <= PEAK_TOL and abs(peak - 1.0) <= PEAK_TOL
    _logger.info(
        f"[验证] 幕 1：起步第一拍速度 = 平均 × {start_speed:.2f}，峰值 = 平均 × {peak:.2f}"
        f"（匀速应为 × 1.00 / × 1.00——起步那一下速度从 0 直接跳到全速 {'✓' if profile_ok else '✗'}）"
    )
    ok &= profile_ok
    predicted = chord_detour(POSE_HOME, POSE_READY)
    chord_mid = (np.asarray(forward_kinematics(POSE_HOME)) + np.asarray(forward_kinematics(POSE_READY))) / 2
    mid_tip = tip_track[len(tip_track) // 2]
    measured = float(np.linalg.norm(mid_tip - chord_mid))
    detour_ok = abs(measured - predicted) <= 0.02
    _logger.info(
        f"[验证] 幕 1：关节各走一半时末端在 ({mid_tip[0]:+.3f}, {mid_tip[1]:+.3f})，"
        f"偏离起终点连线 {measured * 100:.1f} cm（几何预测 {predicted * 100:.1f} cm {'✓' if detour_ok else '✗'}）"
        f"——关节走直线，末端走的是弧线"
    )
    ok &= detour_ok

    # 幕 2 平滑：准备姿态 → home
    track, _ = move_to_pose(
        env, qadr, vadr, POSE_READY, POSE_HOME, MOVE_DURATION, "smooth", read_tip, "幕 2 平滑"
    )
    ok &= verify_arrival(track, POSE_HOME, "幕 2")
    ok &= verify_sync(track, POSE_READY, POSE_HOME, "幕 2")
    start_speed, peak, _ = profile_speeds(track, POSE_READY, POSE_HOME, env.dt, MOVE_DURATION)
    profile_ok = start_speed <= 0.1 and abs(peak - PEAK_FACTOR["smooth"]) <= PEAK_TOL
    _logger.info(
        f"[验证] 幕 2：起步第一拍速度 = 平均 × {start_speed:.2f}，峰值 = 平均 × {peak:.2f}"
        f"（平滑应为起步 ≈ 0 / 峰值 × {PEAK_FACTOR['smooth']:.2f} {'✓' if profile_ok else '✗'}）"
    )
    ok &= profile_ok

    # 幕 3 姿态序列
    current = POSE_HOME
    seq_ok = True
    first_segment: np.ndarray | None = None
    for index, pose in enumerate(POSE_SEQUENCE, start=1):
        track, _ = move_to_pose(
            env, qadr, vadr, current, pose, SEQ_DURATION, SEQ_PROFILE, read_tip, f"幕 3 第 {index} 段"
        )
        seq_ok &= verify_arrival(track, pose, f"幕 3 第 {index} 段")
        if first_segment is None:
            first_segment = track
        current = pose
    assert first_segment is not None
    _, peak, _ = profile_speeds(first_segment, POSE_HOME, POSE_SEQUENCE[0], env.dt, SEQ_DURATION)
    peak_ok = abs(peak - PEAK_FACTOR[SEQ_PROFILE]) <= PEAK_TOL
    _logger.info(
        f"[验证] 幕 3：第 1 段峰值速度 = 平均 × {peak:.2f}"
        f"（{SEQ_PROFILE} 理论 × {PEAK_FACTOR[SEQ_PROFILE]:.3f} {'✓' if peak_ok else '✗'}）"
    )
    seq_ok &= peak_ok
    _logger.info(
        f"[验证] 幕 3：{len(POSE_SEQUENCE)} 段依次到位（{'✓' if seq_ok else '✗'}），"
        f"每段 {SEQ_DURATION:.1f} s，共 {len(POSE_SEQUENCE) * SEQ_DURATION:.1f} s"
        f"——「动作」= 姿态序列 + 每段的过渡时间"
    )
    ok &= seq_ok

    _logger.info(
        "[解释] 姿态是一组关节角，两个姿态之间由进度函数 s(τ) 铺出一条轨迹：匀速的起停最生硬，"
        "平滑的把快慢分给了中段；所有关节共用同一个 s，所以走得远的关节走得快、大家同时到达。"
        "关节角平滑不等于末端走直线——想让末端走直线，要每拍先在直线上取点、再做 20 课的逆解。"
    )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 35 课：机械臂摆姿态（阶段 6 操作分支）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底）；不指定则使用你自己的场景",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 35 课：机械臂摆姿态 — 姿态与关节轨迹插值")
    _logger.info(
        f"  三幕：匀速 {MOVE_DURATION:.1f} s → 平滑 {MOVE_DURATION:.1f} s → "
        f"姿态序列 {len(POSE_SEQUENCE)} 段 × {SEQ_DURATION:.1f} s（{SEQ_PROFILE}）"
    )
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（桌子 + 积木臂）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    # 默认配方模式精确命中自己 spawn 的 arm_1；自摆场景模式退回关键词首个匹配
    arm_base = find_body(
        env, f"arm_1_{_ARM_KEYWORD}" if args.default_scene else _ARM_KEYWORD
    )
    if arm_base is None:
        _logger.error(
            "未找到积木臂（body 名含 arm_base）。"
            "拖入积木臂 block_arm（放在桌子上），或加 --default-scene 运行默认配方。"
        )
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察
        return 1

    try:
        return run_lesson(env, arm_base)
    finally:
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback

        _logger.error(f"脚本异常退出: {exc}\n{traceback.format_exc()}")
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
