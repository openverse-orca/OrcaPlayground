"""第 34 课：小车走到目标点 — 目标点巡航：坐标变换 + 到达阈值 + 朝向对准。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没小车就加 --default-scene 兜底
（默认配方自动摆 4 个路标）。

本课新知识：**目标点导航**。目标点写在世界坐标里（"地图上的某处"），
小车只知道自己的位置与朝向——把"世界系的目标"翻译成"机体系的方向"
是第一步：

    dx, dy = 目标 − 自己              # 世界系差向量
    bearing = wrap_to_pi(atan2(dy,dx) − yaw)   # 减航向 = 世界→机体

然后三件套闭环（32 课的全部零件 + 一个到达判断）：

    wz = clip(k·bearing, ±ω_max)      # 朝向对准（航向 P 同款）
    vx = 对准了才快走，没对准先慢挪   # 转向优先于前进
    dist < ARRIVE_R → 这一点到了，下一点   # 到达阈值

路标是 0.1 m 小方块；车在 0.3 m 半径内即判"到达"——路标是路牌，
不是路障，车不会撞它。

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_34_follow_waypoints.run --default-scene

验证点:
    1. 4 个路标全部到达（每点打印到达用时与剩余距离）
    2. 实际路程落在健康区间 [直线总和−4×阈值, 直线总和×1.1]
       ——拐角在到达半径处提前转向（抄近道），绕路才超过上界
    3. 每段直线段上 |bearing| < 10°（对准后笔直走）
    4. 末点 (0,0) 回到出发点附近——回字形闭环
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import car
from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import CUBE_SMALL, FLOOR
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

_CHASSIS_KEYWORD = "chassis"  # 差速小车底盘 body（car_diff 教具）
_MARKER_Z = 0.06  # 路标静置高度（地面 0.01 + 方块半高 0.05）

# ======================= 配方区（改这里） =======================
# 巡航路标（世界坐标，米）：回字形闭环，末点回到出发点
WAYPOINTS: list[tuple[float, float]] = [(2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
ARRIVE_R: float = 0.3  # 到达阈值（m）：小于它就算"到了"
K_TURN: float = 2.0  # 朝向对准增益（32 课航向 P 同款）
WZ_MAX: float = 0.8  # 转向指令限幅（rad/s）
V_FAST: float = 0.5  # 对准后的巡航速度（m/s）
V_CREEP: float = 0.1  # 大致朝向时的慢挪速度（m/s）
BEARING_GATE: float = 0.35  # 「对准」门槛（rad，≈20°）
LEG_TIMEOUT_S: float = 60.0  # 单点超时（s）：防异常卡死
REPORT_INTERVAL_S: float = 1.0  # 读数打印间隔（s）
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 小车（原点出发）+ 4 个路标小方块。"""
    specs = [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="car_1", asset_path=car.CAR_DIFF, position=(0.0, 0.0, car.CAR_SPAWN_Z)),
    ]
    for i, (wx, wy) in enumerate(WAYPOINTS):
        specs.append(
            ActorSpec(name=f"marker_{i + 1}", asset_path=CUBE_SMALL, position=(wx, wy, _MARKER_Z))
        )
    return specs


def twist_to_ctrl(
    ctrl: np.ndarray, vx: float, wz: float, i_left: int, i_right: int
) -> None:
    """指令 → 轮速：差速换算（32 课同款公式的复用）。"""
    ctrl[i_left] = (vx - wz * car.HALF_TRACK) / car.WHEEL_R
    ctrl[i_right] = (vx + wz * car.HALF_TRACK) / car.WHEEL_R


def navigate_to(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    target: tuple[float, float],
    i_left: int,
    i_right: int,
    label: str,
) -> tuple[bool, float, float]:
    """巡航到单个目标点，返回 (是否到达, 用时 s, 路程 m)。

    每拍：世界系差向量 → 减航向得机体系朝向差 → 朝向 P 对准 →
    按对准程度给前进速度 → 距离过阈值判到达。
    """
    wall_start = time.perf_counter()
    path_len = 0.0
    prev_pos = sim_link.read_xy(env, chassis)
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    timeout_frames = int(round(LEG_TIMEOUT_S / env.dt))
    frame = 0
    arrived = False
    while frame < timeout_frames:
        pos = sim_link.read_xy(env, chassis)
        path_len += float(np.linalg.norm(pos - prev_pos))
        prev_pos = pos
        dx, dy = target[0] - pos[0], target[1] - pos[1]
        dist = float(np.hypot(dx, dy))
        if dist < ARRIVE_R:
            arrived = True
            break
        # 世界→机体：目标方向角 − 当前朝向，卷回 ±π
        bearing = sim_link.wrap_to_pi(np.arctan2(dy, dx) - sim_link.read_yaw(env, chassis))
        wz = float(np.clip(K_TURN * bearing, -WZ_MAX, WZ_MAX))
        if abs(bearing) < BEARING_GATE:
            vx = V_FAST
        elif abs(bearing) < np.pi / 2:
            vx = V_CREEP
        else:
            vx = 0.0  # 目标在身后：原地转过来再走
        twist_to_ctrl(ctrl, vx, wz, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        if frame % report_every == 0:
            _logger.info(
                f"[{label}] 距目标 {dist:4.2f} m，朝向差 {np.degrees(bearing):+6.1f}°，"
                f"指令 vx={vx:.1f} ωz={wz:+.1f}"
            )
        frame += 1
    twist_to_ctrl(ctrl, 0.0, 0.0, i_left, i_right)  # 到站停车
    env.do_simulation(ctrl, sim_link.FRAME_SKIP)
    env.render()
    return arrived, frame * env.dt, path_len


def main() -> int:
    parser = argparse.ArgumentParser(description="第 34 课：小车走到目标点（阶段 6 移动分支）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，自动摆路标）；不指定则使用你自己的场景",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 34 课：小车走到目标点 — 坐标变换 + 到达阈值 + 朝向对准")
    _logger.info(f"  路线：{' → '.join(f'({wx:.0f},{wy:.0f})' for wx, wy in WAYPOINTS)}（回字形）")
    _logger.info(f"  到达阈值 {ARRIVE_R} m；巡航 {V_FAST} m/s；对准门槛 ±{np.degrees(BEARING_GATE):.0f}°")
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（含 4 个路标）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    chassis = find_body(env, "car_1_chassis" if args.default_scene else _CHASSIS_KEYWORD)
    if chassis is None:
        _logger.error(
            "未找到差速小车（body 名含 chassis）。拖入教具 car_diff，"
            "或加 --default-scene 运行默认配方。"
        )
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察
        return 1

    try:
        i_left, i_right = car.resolve_car_servos(env)
        _logger.info(f"[铭牌] 两轮速度伺服（nu={env.model.nu}），ctrl=目标轮速——换算器 32 课同款")

        ctrl = sim_link.zero_ctrl(env)
        legs: list[tuple[str, bool, float, float]] = []
        total_t0 = time.perf_counter()
        for idx, wp in enumerate(WAYPOINTS):
            label = f"路标 {idx + 1} ({wp[0]:.0f},{wp[1]:.0f})"
            arrived, leg_s, path_m = navigate_to(env, ctrl, chassis, wp, i_left, i_right, label)
            dist_left = float(np.hypot(*(sim_link.read_xy(env, chassis) - np.array(wp))))
            if arrived:
                _logger.info(f"[到达] {label}：用时 {leg_s:.1f} s，停点距目标 {dist_left:.2f} m")
            else:
                _logger.error(f"[超时] {label}：{LEG_TIMEOUT_S:.0f} s 未到达（最后距离 {dist_left:.2f} m）")
            legs.append((label, arrived, leg_s, path_m))

        total_s = time.perf_counter() - total_t0
        seg_sum = sum(
            float(np.hypot(WAYPOINTS[i][0] - WAYPOINTS[i - 1][0], WAYPOINTS[i][1] - WAYPOINTS[i - 1][1]))
            for i in range(1, len(WAYPOINTS))
        ) + float(np.hypot(WAYPOINTS[0][0], WAYPOINTS[0][1]))  # 出发点(0,0)到首点
        total_path = sum(leg[3] for leg in legs)
        arrived_count = sum(1 for _, a, *_ in legs if a)
        # 拐角会抄近道：每个到达半径让车提前转向，最多省 每拐角×ARRIVE_R
        path_lo = seg_sum - len(WAYPOINTS) * ARRIVE_R
        path_hi = seg_sum * 1.1
        _logger.info("-" * 60)
        _logger.info(
            f"[结果] 到达 {arrived_count}/{len(WAYPOINTS)}；总用时 {total_s:.1f} s；"
            f"实际路程 {total_path:.1f} m vs 直线段总和 {seg_sum:.1f} m"
            f"（健康区间 {path_lo:.1f}–{path_hi:.1f}：下界 = {len(WAYPOINTS)} 个拐角抄近"
            f"各 {ARRIVE_R} m，上界 = 对准良好 +10%）"
        )
        return 0 if arrived_count == len(WAYPOINTS) else 1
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
