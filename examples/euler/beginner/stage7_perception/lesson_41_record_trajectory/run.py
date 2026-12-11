"""第 41 课：记录一次运动 — 逐拍记下机器人走过的路。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没有就加 --default-scene 兜底
（地面 + 小车 + 4 个路标）。

本课新知识：**轨迹记录**。
    记录 = 每隔固定的时间，把机器人当时的状态写进一张表：
        t（时刻）、x, y（位置）、yaw（朝向）、vx, wz（当时发的指令）、
        speed（实测车速）
    表存成一个 CSV 文件，一行一个时刻。机器人是怎么走的，这张表
    全部记得。第 42 课读回这张表，把这段运动重新放出来。

    三幕演出：
    幕 1 记录——小车沿 34 课的回字形路线巡航，每 0.05 秒写一行
    幕 2 读回——从文件读出这张表：行数、总时长、路程
    幕 3 画出——把表里的 (x, y) 连成线，存成一张俯视图

    巡航器就是 34 课的：目标方向角减去车的朝向得到偏离角，朝向 P 控制
    对准，对准了才快走（目标在身后就原地转，偏在侧前方就慢挪）。

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_41_record_trajectory.run --default-scene

验证点（默认配方）:
    1. 幕 1：4 个路标全部到达，记录表的行数 = 总拍数 ÷ 记录间隔
    2. 幕 2：从文件算出的路程 ≈ 巡航时实测的路程
    3. 幕 3：俯视图存盘成功，轨迹经过 4 个路标附近
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import car
from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common import trajectory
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

_CHASSIS_KEYWORD = "chassis"  # 差速小车底盘 body 关键词（car_diff 教具）
_MARKER_Z = 0.06  # 路标静置高度（地面 0.01 + 方块半高 0.05）

# ======================= 配方区（改这里） =======================
# 巡航路标（世界坐标，米）：与 34 课相同的回字形闭环
WAYPOINTS: list[tuple[float, float]] = [(2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
RECORD_EVERY: int = 5  # 每隔多少拍记一行（一拍 0.01 s → 每 0.05 s 一行，每秒 20 行）
OUTPUT = "outputs/lesson_41/trajectory.csv"  # 记录文件的保存位置
# 巡航参数（34 课同款）
ARRIVE_R: float = 0.3  # 到达阈值（m）
K_TURN: float = 2.0  # 朝向对准增益
WZ_MAX: float = 0.8  # 转向指令限幅（rad/s）
V_FAST: float = 0.5  # 对准后的巡航速度（m/s）
V_CREEP: float = 0.1  # 大致朝向时的慢挪速度（m/s）
BEARING_GATE: float = 0.35  # 「对准」门槛（rad，≈20°）
LEG_TIMEOUT_S: float = 60.0  # 单点超时（s）
REPORT_INTERVAL_S: float = 1.0  # 读数打印间隔（s）
# 判定参数
PATH_TOL_M: float = 0.02  # 文件路程与实测路程的允许差（米）
ARRIVE_LOG_M: float = 0.5  # 轨迹上任一路标附近的判定距离（米）
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 小车（原点出发）+ 4 个路标小方块。"""
    specs = [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="car_1", asset_path=car.CAR_DIFF, position=(0.0, 0.0, car.CAR_SPAWN_Z)),
    ]
    for i, (wx, wy) in enumerate(WAYPOINTS):
        specs.append(ActorSpec(name=f"marker_{i + 1}", asset_path=CUBE_SMALL, position=(wx, wy, _MARKER_Z)))
    return specs


def steer_toward(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    target: tuple[float, float],
    i_left: int,
    i_right: int,
) -> tuple[float, float]:
    """34 课的巡航器：朝目标对准并前进，返回这一拍的指令 (vx, wz)。"""
    pos = sim_link.read_xy(env, chassis)
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    bearing = sim_link.wrap_to_pi(np.arctan2(dy, dx) - sim_link.read_yaw(env, chassis))  # 世界 → 机体
    wz = float(np.clip(K_TURN * bearing, -WZ_MAX, WZ_MAX))
    if abs(bearing) < BEARING_GATE:
        vx = V_FAST  # 对准了：快走
    elif abs(bearing) < np.pi / 2:
        vx = V_CREEP  # 偏在侧前方：慢挪着转
    else:
        vx = 0.0  # 目标在身后：原地转
    ctrl[i_left] = (vx - wz * car.HALF_TRACK) / car.WHEEL_R  # 差速换算（32 课）
    ctrl[i_right] = (vx + wz * car.HALF_TRACK) / car.WHEEL_R
    return vx, wz


def record_route(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    i_left: int,
    i_right: int,
) -> tuple[np.ndarray, int, float, int]:
    """沿路标巡航并逐拍记录，返回 (记录表, 总拍数, 实测路程, 到达的路标数)。"""
    rows: list[list[float]] = []
    tick = 0
    path_len = 0.0
    arrived = 0
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    wall_start = time.perf_counter()  # 节拍锚点在整段巡航里只取一次
    for index, waypoint in enumerate(WAYPOINTS):
        label = f"路标 {index + 1} ({waypoint[0]:.0f},{waypoint[1]:.0f})"
        prev_pos = sim_link.read_xy(env, chassis)
        for _ in range(int(round(LEG_TIMEOUT_S / env.dt))):
            pos = sim_link.read_xy(env, chassis)
            path_len += float(np.linalg.norm(pos - prev_pos))
            prev_pos = pos
            if float(np.hypot(waypoint[0] - pos[0], waypoint[1] - pos[1])) < ARRIVE_R:
                break
            vx, wz = steer_toward(env, ctrl, chassis, waypoint, i_left, i_right)
            env.do_simulation(ctrl, sim_link.FRAME_SKIP)
            env.render()
            sim_link.pace(tick * env.dt, wall_start)
            tick += 1
            if tick % RECORD_EVERY == 0:  # 到了记录的时刻：写一行（记的是这一拍走完后的状态）
                now = sim_link.read_xy(env, chassis)
                rows.append(
                    [
                        tick * env.dt,
                        now[0],
                        now[1],
                        sim_link.read_yaw(env, chassis),
                        vx,
                        wz,
                        float(np.linalg.norm(sim_link.read_linear_velocity(env, chassis))),
                    ]
                )
            if tick % report_every == 0:
                _logger.info(
                    f"[{label}] 距目标 {np.hypot(waypoint[0] - pos[0], waypoint[1] - pos[1]):4.2f} m，"
                    f"已记录 {len(rows)} 行"
                )
        else:
            _logger.error(f"[超时] {label}：{LEG_TIMEOUT_S:.0f} s 未到达")
            break
        arrived += 1
        _logger.info(f"[到达] {label}：已记录 {len(rows)} 行")
    ctrl[i_left] = ctrl[i_right] = 0.0  # 到站停车
    return np.array(rows), tick, path_len, arrived


def main() -> int:
    parser = argparse.ArgumentParser(description="第 41 课：记录一次运动（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，自动摆路标）；不指定则使用你自己的场景",
    )
    parser.add_argument("--output", default=OUTPUT, help="记录文件的保存路径")
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    output = pathlib.Path(args.output)
    _logger.info("=" * 60)
    _logger.info("第 41 课：记录一次运动 — 把机器人走过的路记成一张表")
    _logger.info(f"  每 {RECORD_EVERY} 拍记一行（{RECORD_EVERY * 0.01:.2f} s）；记录存到 {output}")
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
        ctrl = sim_link.zero_ctrl(env)
        all_ok = True

        def check(name: str, ok: bool, detail: str) -> None:
            nonlocal all_ok
            all_ok &= ok
            _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

        # 幕 1：一边巡航一边记录
        _logger.info(f"[幕 1] 小车沿路线巡航：{' → '.join(f'({wx:.0f},{wy:.0f})' for wx, wy in WAYPOINTS)}")
        rows, ticks, live_path, arrived = record_route(env, ctrl, chassis, i_left, i_right)
        check(
            "幕 1",
            arrived == len(WAYPOINTS) and len(rows) == ticks // RECORD_EVERY,
            f"到达 {arrived}/{len(WAYPOINTS)} 个路标；共 {ticks} 拍，记下 {len(rows)} 行"
            f"（{ticks} ÷ {RECORD_EVERY} = {ticks // RECORD_EVERY}）",
        )
        path = trajectory.save_track(output, rows)
        _logger.info(f"[幕 1] 记录已存到 {path}")
        if len(rows) > 1:
            first, last = rows[0], rows[-1]
            _logger.info(
                f"[读数] 第一行：t={first[0]:.2f} s，位置 ({first[1]:.2f}, {first[2]:.2f})，"
                f"指令 vx={first[4]:.1f} ωz={first[5]:+.1f}；最后一行：t={last[0]:.2f} s，位置 ({last[1]:.2f}, {last[2]:.2f})"
            )

        # 幕 2：读回
        track = trajectory.load_track(output)
        interval = float(track[1, 0] - track[0, 0]) if len(track) > 1 else 0.0
        file_path = trajectory.track_length(track[:, 1:3])
        duration = float(track[-1, 0] - track[0, 0]) + interval
        _logger.info(
            f"[幕 2] 读回 {len(track)} 行：每行间隔 {interval:.2f} s，总时长约 {duration:.1f} s，"
            f"按文件算出的路程 {file_path:.2f} m（巡航时实测 {live_path:.2f} m）"
        )
        if RECORD_EVERY == 5:  # 默认每 0.05 s 一行：拐角处切掉的拐角很小
            check(
                "幕 2",
                len(track) == len(rows) and abs(file_path - live_path) < PATH_TOL_M,
                f"行数 {len(track)}（记录了 {len(rows)} 行）；路程 {file_path:.2f} m 对实测 {live_path:.2f} m"
                f"（差 {abs(file_path - live_path):.3f} m）",
            )
        else:  # 记得太稀时，把相邻两行连成直线会切掉拐角，路程明显偏短——不按默认容差核对
            _logger.info(
                f"[读数] 行数 {len(track)}；按文件算出的路程 {file_path:.2f} m，比实测的 {live_path:.2f} m "
                f"{'少' if file_path < live_path else '多'} {abs(file_path - live_path):.3f} m"
                "（记录间隔大，拐角被相邻两行之间的直线切掉了）"
            )

        # 幕 3：画出俯视图
        figure = output.parent / "path.png"
        trajectory.plot_track(
            figure,
            {"recorded trajectory": track[:, 1:3]},  # 图例用英文：默认字体没有中文字形
            WAYPOINTS,
            "lesson 41: recorded trajectory",
        )
        near = [
            float(np.min(np.linalg.norm(track[:, 1:3] - np.array(waypoint), axis=1))) for waypoint in WAYPOINTS
        ]
        _logger.info(f"[幕 3] 俯视图已存到 {figure}")
        check(
            "幕 3",
            max(near) < ARRIVE_LOG_M,
            "轨迹离 4 个路标的最近距离：" + "、".join(f"{d:.2f} m" for d in near),
        )

        _logger.info(
            "[解释] 记录就是定时把机器人的状态写进一张表。有了这张表，第 42 课不用再开车，"
            "就能把这段运动重新放出来。"
        )
        return 0 if all_ok else 1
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
