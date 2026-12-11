"""第 40 课：测目标距离 — 仿真真值：按位置算出机器人离目标多远。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）与目标（body 名含 target_）；没有就加
--default-scene 兜底（地面 + 小车 + 3 个目标方块）。

本课新知识：**仿真真值（ground truth）**。
    在仿真里，每个物体的位置都是已知数——不用相机、不用传感器，
    直接读出两个位置就能算出距离：

        箭头 = 目标位置 − 机器人位置
        距离 = 箭头的长度 = √(Δx² + Δy²)

    37、38 课的相机读数是「传感器看到的」，本课算出的是「真实值」。
    同一个目标，两者之间的差就是传感器的误差——现实中没有这种
    真值，机器人只能靠传感器估计；仿真里两者都有，才能互相核对。

    三幕演出：
    幕 1 两个位置、一个距离——读出机器人和目标的位置，算出距离，
        并用勾股定理手算对照
    幕 2 走近再看——小车直行一段，再看距离缩短了多少
    幕 3 哪个目标最近——算出到三个目标的距离，挑出最近的那个

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_40_measure_target_distance.run --default-scene

验证点（默认配方）:
    1. 幕 1：出发时到目标 A 的距离 = 2.00 m（手算 √(1.2² + 1.6²)）
    2. 幕 2：直行后距离变小，但缩短的量小于走过的路程（车不是正对着
       目标走）
    3. 幕 3：出发时最近的是目标 A，走完之后最近的是目标 B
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

_CHASSIS_KEYWORD = "chassis"  # 差速小车底盘 body 关键词（car_diff 教具）
_TARGET_KEYWORDS: tuple[str, ...] = ("target_a", "target_b", "target_c")  # 三个目标方块
_MARKER_Z = 0.06  # 目标方块静置高度（地面 0.01 + 方块半高 0.05）
_DEFAULT_TARGETS: dict[str, tuple[float, float]] = {
    "target_a": (1.2, 1.6),
    "target_b": (2.0, 0.7),
    "target_c": (2.4, -0.7),
}  # 默认摆法（供配方区复制，也用来判断配方有没有被改过）

# ======================= 配方区（改这里） =======================
# 三个目标的位置（地图坐标，米）。目标 A 故意放在 (1.2, 1.6)：
# √(1.2² + 1.6²) = 2.00，方便手算对照
TARGETS: dict[str, tuple[float, float]] = {
    "target_a": (1.2, 1.6),
    "target_b": (2.0, 0.7),
    "target_c": (2.4, -0.7),
}
V_FAST: float = 0.5  # 幕 2 直行速度（m/s）
DRIVE_S: float = 2.0  # 幕 2 直行时长（s）
REPORT_INTERVAL_S: float = 0.5  # 读数打印间隔（s）
# 判定参数
DIST_TOL_M: float = 0.03  # 读出的距离与手算值的允许差（米）
# ================================================================


def distance_to(env: OrcaGymEulerEnv, chassis: str, target: str) -> tuple[np.ndarray, float]:
    """按位置算出机器人到目标的距离，返回 (从机器人指向目标的箭头 xy, 距离 m)。"""
    robot = sim_link.read_xy(env, chassis)  # 机器人现在在哪（地图坐标）
    goal = sim_link.read_xy(env, target)  # 目标在哪（地图坐标）
    arrow = goal - robot  # 从机器人指向目标的箭头
    return arrow, float(np.linalg.norm(arrow))  # 箭头的长度就是距离


def drive_straight(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    target_body: str,
    i_left: int,
    i_right: int,
) -> float:
    """小车直行 DRIVE_S 秒（两轮同速），返回实际走过的路程（米）。"""
    ctrl[i_left] = ctrl[i_right] = V_FAST / car.WHEEL_R  # 目标轮速 = 车速 ÷ 轮半径
    pos0 = sim_link.read_xy(env, chassis)
    wall_start = time.perf_counter()
    frames = int(round(DRIVE_S / env.dt))
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    for frame in range(frames):
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        if frame % report_every == 0:
            pos = sim_link.read_xy(env, chassis)
            _logger.info(
                f"[读数] t={frame * env.dt:3.1f}s 小车在 ({pos[0]:.2f}, {pos[1]:.2f})，"
                f"到目标 A 还有 {distance_to(env, chassis, target_body)[1]:.2f} m"
            )
    ctrl[i_left] = ctrl[i_right] = 0.0  # 停车指令
    env.do_simulation(ctrl, sim_link.FRAME_SKIP)  # 让停车的这一拍也走完
    return float(np.linalg.norm(sim_link.read_xy(env, chassis) - pos0))


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 小车（原点出发）+ 3 个目标方块。"""
    specs = [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="car_1", asset_path=car.CAR_DIFF, position=(0.0, 0.0, car.CAR_SPAWN_Z)),
    ]
    for name, (x, y) in TARGETS.items():
        specs.append(ActorSpec(name=name, asset_path=CUBE_SMALL, position=(x, y, _MARKER_Z)))
    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description="第 40 课：测目标距离（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，自动摆 3 个目标方块）；不指定则使用你自己的场景",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 40 课：测目标距离 — 按位置算出距离（仿真真值）")
    _logger.info("  三幕：两个位置、一个距离 → 走近再看 → 哪个目标最近")
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（地面 + 小车 + 3 个目标方块）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    chassis = find_body(env, "car_1_chassis" if args.default_scene else _CHASSIS_KEYWORD)
    targets = {name: find_body(env, name) for name in _TARGET_KEYWORDS}
    if chassis is None or any(body is None for body in targets.values()):
        _logger.error(
            "未找到小车或目标。拖入差速小车 car_diff 和名字含 target_a / target_b / target_c 的物体，"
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

        # 幕 1：两个位置、一个距离
        robot = sim_link.read_xy(env, chassis)
        goal = sim_link.read_xy(env, targets["target_a"])
        arrow, dist = distance_to(env, chassis, targets["target_a"])
        hand = float(np.hypot(*TARGETS["target_a"]))  # 手算：√(1.2² + 1.6²)
        _logger.info("[幕 1] 按位置算距离：不用相机，也不用传感器")
        _logger.info(f"[读数] 机器人在 ({robot[0]:.2f}, {robot[1]:.2f})，目标 A 在 ({goal[0]:.2f}, {goal[1]:.2f})")
        _logger.info(f"[读数] 从机器人指向目标 A 的箭头是 ({arrow[0]:.2f}, {arrow[1]:.2f})，长度就是距离")
        check(
            "幕 1",
            abs(dist - hand) < DIST_TOL_M,
            f"按读出的位置算出 {dist:.2f} m，手算 √(1.2² + 1.6²) = {hand:.2f} m"
            f"（差 {abs(dist - hand):.3f} m）",
        )

        # 出发时：到三个目标的距离，最近的那个
        before = {name: distance_to(env, chassis, body)[1] for name, body in targets.items()}
        nearest_before = min(before, key=before.get)
        _logger.info("[幕 3] 出发时到三个目标的距离：" + "、".join(f"{name[-1].upper()} {d:.2f} m" for name, d in before.items()))
        _logger.info(f"[幕 3] 出发时最近的是目标 {nearest_before[-1].upper()}")

        # 幕 2：走近再看
        _logger.info(f"[幕 2] 小车直行 {DRIVE_S:.0f} s（{V_FAST} m/s），不转向")
        path = drive_straight(env, ctrl, chassis, targets["target_a"], i_left, i_right)
        after_a = distance_to(env, chassis, targets["target_a"])[1]
        shortened = before["target_a"] - after_a
        _logger.info(
            f"[读数] 小车走了 {path:.2f} m；到目标 A 的距离从 {before['target_a']:.2f} m "
            f"缩短到 {after_a:.2f} m，缩短了 {shortened:.2f} m"
        )
        aimed = shortened > path - 0.05
        check(
            "幕 2",
            0.0 < shortened <= path + 0.02,
            f"走了 {path:.2f} m，距离缩短 {shortened:.2f} m——"
            + ("车正对着目标 A 走" if aimed else "车不是正对着目标 A 走"),
        )

        # 幕 3：走完之后，哪个目标最近
        after = {name: distance_to(env, chassis, body)[1] for name, body in targets.items()}
        nearest_after = min(after, key=after.get)
        _logger.info("[幕 3] 走完之后到三个目标的距离：" + "、".join(f"{name[-1].upper()} {d:.2f} m" for name, d in after.items()))
        if TARGETS == _DEFAULT_TARGETS:  # 默认摆法下，直行之后最近的目标会换一个
            check(
                "幕 3",
                nearest_before == "target_a" and nearest_after == "target_b",
                f"最近的目标从 {nearest_before[-1].upper()} 变成了 {nearest_after[-1].upper()}——机器人靠算距离来选目标",
            )
        else:
            _logger.info(
                f"[读数] 最近的目标从 {nearest_before[-1].upper()} 变成了 {nearest_after[-1].upper()}"
                "（目标位置改动过，不核对是哪一个）"
            )

        _logger.info(
            "[解释] 仿真里每个物体的位置都是已知数，不用传感器就能算出距离，这是「仿真真值」。"
            "现实中没有这样的真值，机器人只能靠传感器去估计距离；仿真里两者都有，"
            "才能拿真值去核对传感器（38 课的深度读数就是这样验证的）。"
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
