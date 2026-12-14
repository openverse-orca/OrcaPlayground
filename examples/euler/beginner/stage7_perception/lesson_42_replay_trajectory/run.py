"""第 42 课：回放刚才的运动 — 把第 41 课的记录重新放出来。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没有就加 --default-scene 兜底
（地面 + 小车 + 4 个路标）。记录文件来自第 41 课。

本课新知识：**回放（replay）**。
    回放 = 按记录表，让机器人重新走一遍记录下来的运动。有两种做法：
        状态回放——把车直接摆到记录的位置上，一拍一拍摆过去。
              不经过物理，和记录分毫不差，像播放录像
        指令回放——把当时发的指令 (vx, wz) 重新发给控制器，让车
              自己再开一遍。经过物理，结果可能和原来有出入

    三幕演出：
    幕 1 读记录——打开第 41 课的记录表：行数、时长、起点和终点
    幕 2 状态回放——照着表里的位置和朝向，把车逐行摆过去，并逐行
        读回位置与记录对照
    幕 3 指令回放——照着表里的指令重新开一遍，把两条轨迹画在同一张
        俯视图上对照

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_42_replay_trajectory.run --default-scene

验证点（默认配方）:
    1. 幕 1：记录表的行数与记录间隔（每行 0.05 s）
    2. 幕 2：状态回放时逐行读回的位置与记录一致（偏差小于 1 mm）
    3. 幕 3：指令回放的轨迹与记录的轨迹对照，画出俯视图并报告最大偏差
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import orca_gym.utils.rotations as rotations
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
# 巡航路标（世界坐标，米）：与 41 课相同，只用来摆场景和画图
WAYPOINTS: list[tuple[float, float]] = [(2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
INPUT = "outputs/lesson_41/trajectory.csv"  # 41 课生成的记录文件
REPLAY_SPEED: float = 1.0  # 回放速度（倍）：2.0 是快进，0.5 是慢放
OUTPUT_DIR = "outputs/lesson_42"  # 对照图的保存目录
# 判定参数
STATE_TOL_M: float = 0.001  # 状态回放：读回位置与记录的允许偏差（米）
STATE_TOL_RAD: float = 0.01  # 状态回放：读回朝向与记录的允许偏差（弧度）
COMMAND_TOL_M: float = 0.10  # 指令回放：轨迹与记录的允许偏差（米）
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


def replay_states(
    env: OrcaGymEulerEnv,
    chassis: str,
    qadr: int,
    track: np.ndarray,
) -> np.ndarray:
    """状态回放：把车逐行摆到记录的位置和朝向上，返回逐行读回的 (x, y, yaw)。"""
    qpos = np.asarray(env.data.qpos).copy()
    z = qpos[qadr + 2]  # 高度保持不变，只改水平位置和朝向
    read_back: list[list[float]] = []
    wall_start = time.perf_counter()  # 节拍锚点在整段回放里只取一次
    for row in track:
        qpos[qadr : qadr + 3] = (row[1], row[2], z)
        qpos[qadr + 3 : qadr + 7] = rotations.euler2quat(np.array([0.0, 0.0, row[3]]))  # 朝向 yaw → 四元数
        env.set_joint_qpos(qpos)
        env.set_joint_qvel(np.zeros(env.model.nv))
        env.mj_forward()  # 不做物理步进，只按新状态刷新读数
        env.render()
        sim_link.pace(float(row[0] - track[0, 0]) / REPLAY_SPEED, wall_start)
        read_back.append([*sim_link.read_xy(env, chassis), sim_link.read_yaw(env, chassis)])
    return np.array(read_back)


def replay_commands(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    i_left: int,
    i_right: int,
    track: np.ndarray,
    ticks_per_row: int,
) -> np.ndarray:
    """指令回放：把记录里的指令逐行重新发给小车，返回每行时刻小车的 (x, y, yaw)。"""
    wall_start = time.perf_counter()  # 节拍锚点在整段回放里只取一次
    read_back: list[list[float]] = []
    for index, row in enumerate(track):
        vx, wz = row[4], row[5]
        ctrl[i_left] = (vx - wz * car.HALF_TRACK) / car.WHEEL_R  # 差速换算（32 课）
        ctrl[i_right] = (vx + wz * car.HALF_TRACK) / car.WHEEL_R
        for _ in range(ticks_per_row):
            env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(float(row[0] - track[0, 0]) / REPLAY_SPEED, wall_start)
        if index % 20 == 0:
            pos = sim_link.read_xy(env, chassis)
            _logger.info(
                f"[读数] 第 {index + 1}/{len(track)} 行：指令 vx={vx:.1f} ωz={wz:+.1f}，"
                f"小车在 ({pos[0]:.2f}, {pos[1]:.2f})"
            )
        read_back.append([*sim_link.read_xy(env, chassis), sim_link.read_yaw(env, chassis)])
    ctrl[i_left] = ctrl[i_right] = 0.0  # 停车指令
    return np.array(read_back)


def main() -> int:
    parser = argparse.ArgumentParser(description="第 42 课：回放刚才的运动（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，自动摆路标）；不指定则使用你自己的场景",
    )
    parser.add_argument("--input", default=INPUT, help="41 课生成的记录文件")
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    input_path = pathlib.Path(args.input)
    _logger.info("=" * 60)
    _logger.info("第 42 课：回放刚才的运动 — 照着记录把运动重新放出来")
    _logger.info(f"  记录文件 {input_path}；回放速度 {REPLAY_SPEED:.1f} 倍")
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
        try:
            track = trajectory.load_track(input_path)
        except (FileNotFoundError, ValueError) as exc:
            _logger.error(str(exc))
            return 1
        i_left, i_right = car.resolve_car_servos(env)
        ctrl = sim_link.zero_ctrl(env)
        joint, qadr = sim_link.resolve_free_joint(env, chassis)
        if joint is None:
            _logger.error("小车上没有自由关节，无法摆位回放。请用 --default-scene。")
            return 1
        all_ok = True

        def check(name: str, ok: bool, detail: str) -> None:
            nonlocal all_ok
            all_ok &= ok
            _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

        # 幕 1：读记录
        interval = float(track[1, 0] - track[0, 0]) if len(track) > 1 else 0.0
        duration = float(track[-1, 0] - track[0, 0]) + interval
        first, last = track[0], track[-1]
        _logger.info(f"[幕 1] 读回记录表：{len(track)} 行，每行间隔 {interval:.2f} s，总时长约 {duration:.1f} s")
        _logger.info(
            f"[读数] 起点 ({first[1]:.2f}, {first[2]:.2f})，终点 ({last[1]:.2f}, {last[2]:.2f})；"
            f"路程 {trajectory.track_length(track[:, 1:3]):.1f} m"
        )
        check(
            "幕 1",
            len(track) > 1,
            f"{len(track)} 行记录，时长约 {duration:.1f} s",
        )

        # 幕 2：状态回放
        _logger.info("[幕 2] 状态回放：把车逐行摆到记录的位置上，不做物理步进")
        wall_start = time.perf_counter()
        read_back = replay_states(env, chassis, qadr, track)
        _logger.info(f"[读数] 状态回放用时 {time.perf_counter() - wall_start:.1f} s（墙钟）")
        pos_gap = float(np.linalg.norm(read_back[:, :2] - track[:, 1:3], axis=1).max())
        yaw_gap = float(np.abs(read_back[:, 2] - track[:, 3]).max())
        check(
            "幕 2",
            pos_gap < STATE_TOL_M and yaw_gap < STATE_TOL_RAD,
            f"逐行读回的位置与记录最多相差 {pos_gap * 1000:.2f} mm，朝向最多相差 {np.degrees(yaw_gap):.3f}°",
        )

        # 幕 3：指令回放
        ticks_per_row = max(1, int(round(interval / env.dt)))
        _logger.info(
            f"[幕 3] 指令回放：把记录里的指令重新发给小车（每行的指令保持 {ticks_per_row} 拍），"
            "让车自己再开一遍"
        )
        sim_link.reset_env(env)  # 车回到出发点，带零速度重新开始
        wall_start = time.perf_counter()
        driven = replay_commands(env, ctrl, chassis, i_left, i_right, track, ticks_per_row)
        _logger.info(f"[读数] 指令回放用时 {time.perf_counter() - wall_start:.1f} s（墙钟）")
        drive_gap = float(np.linalg.norm(driven[:, :2] - track[:, 1:3], axis=1).max())
        # 每行的指令保持得越久，指令回放偏得越多：容差随记录间隔放大（以 0.05 s 为基准）
        gap_tol = COMMAND_TOL_M * max(1.0, interval / 0.05)
        figure = pathlib.Path(OUTPUT_DIR) / "replay.png"
        trajectory.plot_track(
            figure,
            {"recorded": track[:, 1:3], "command replay": driven[:, :2]},  # 图例用英文：默认字体没有中文字形
            WAYPOINTS,
            "lesson 42: recorded vs command replay",
        )
        _logger.info(f"[幕 3] 对照图已存到 {figure}（蓝线是记录，红线是指令回放）")
        check(
            "幕 3",
            drive_gap < gap_tol,
            f"指令回放的轨迹与记录最多相差 {drive_gap * 1000:.1f} mm（允许 {gap_tol * 1000:.0f} mm）",
        )

        _logger.info(
            "[解释] 状态回放像放录像：不经过物理，照着记录摆，分毫不差。"
            "指令回放是让车自己再开一遍：经过物理，结果和原来可能有出入。"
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
