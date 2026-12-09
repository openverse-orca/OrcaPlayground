"""第 31 课：小车前进与停止 — 阶段 6 移动分支第一课：认识「动作」。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没小车就加 --default-scene 兜底。

本课新知识：**动作缩放契约**。前面课程里 ctrl 直接写「目标值」；
真实的机器人控制通常不说绝对值，而是说：

    目标 = home + 动作 × 缩放

home 是「原位」，动作是「相对原位偏移多少份」，缩放把「份数」翻译
成物理单位。本课轮子的 home 恰好是 0（静止），所以公式看起来最简：
两轮目标 = 0 + 动作 × 10 rad/s。别小看这个形状——机械臂的关节、
四足机器人的腿部指令都长这样（home 不再是 0 的版本）。

直行的唯一秘诀是**左右轮协同**：两个轮子严格同一个目标转速，
快慢不齐就开始画圆弧（32 课的内核）。

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_31_car_forward.run --default-scene

验证点:
    1. 幕 1 动作 0.5：两轮目标 5 rad/s → 理论车速 0.5×10×0.05
       = 0.25 m/s，实测对照（±0.05）
    2. 幕 2 动作 1.0：理论 0.50 m/s，实测对照（±0.05）
    3. 幕 3 动作归零：轮伺服主动刹车，3 s 内车速 < 0.05 m/s
    4. 直行笔直：全幕 y 向漂移 < 0.05 m——协同的证据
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
from examples.euler.beginner._common.discovery import find_body
from examples.euler.beginner._common.scene_recipe import (
    clear_scene,
    report_rundata,
    setup_console_logging,
    spawn_recipe,
)

_logger = get_orca_logger()

_CHASSIS_KEYWORD = "chassis"  # 差速小车底盘 body（car_diff 教具）

# ======================= 配方区（改这里） =======================
# 动作缩放契约：目标轮速 = 轮子 home + 动作 × ACTION_SCALE
ACTION_SCALE: float = 10.0  # 缩放（rad/s 每 1 份动作）
WHEEL_HOME: float = 0.0  # 轮子 home：静止小车的原位轮速，恰为 0
ACTION_SLOW: float = 0.5  # 幕 1 动作：0.5 × 10 = 5 rad/s → 0.30 m/s
ACTION_FAST: float = 1.0  # 幕 2 动作：1.0 × 10 = 10 rad/s → 0.60 m/s
WATCH_S: float = 3.0  # 每幕观察时长（s）
_START_POS: tuple[float, float] = (-2.2, 0.0)  # 出发角：全幕行程 ≈2.7 m 不出 5×5 地面
REPORT_INTERVAL_S: float = 0.5  # 读数打印间隔（s）
# ================================================================


def apply_action(
    ctrl: np.ndarray, action: float, i_left: int, i_right: int
) -> float:
    """把「动作」翻译成两轮目标轮速（动作缩放契约 + 左右轮协同）。

    目标 = home + 动作 × 缩放；两轮写同一个值——协同是直行的全部，
    哪个轮子快了，车就往哪边画圆弧。
    """
    target = WHEEL_HOME + action * ACTION_SCALE
    ctrl[i_left] = target
    ctrl[i_right] = target
    return target


def run_action_phase(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    action: float,
    i_left: int,
    i_right: int,
    label: str,
) -> tuple[float, float]:
    """按一个动作直行 WATCH_S 秒，返回 (末段稳态实测车速 m/s, y 向漂移 m)。

    y 漂移 = 沿车身初始横向的偏移——两轮严格同速则近似为 0，
    它是「左右轮协同」最直接的证据。
    """
    target = apply_action(ctrl, action, i_left, i_right)
    theory = abs(action) * ACTION_SCALE * car.WHEEL_R
    _logger.info(
        f"[{label}] 动作 {action:+.1f} → 两轮目标 {WHEEL_HOME:+.1f}+{action:+.1f}×{ACTION_SCALE:.0f}"
        f" = {target:+.1f} rad/s → 理论车速 {theory:.2f} m/s"
    )
    pos0 = sim_link.read_xy(env, chassis)
    wall_start = time.perf_counter()
    watch_frames = int(round(WATCH_S / env.dt))
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    speeds: list[float] = []
    for frame in range(watch_frames):
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        speeds.append(float(np.linalg.norm(sim_link.read_linear_velocity(env, chassis))))
        if frame % report_every == 0:
            _logger.info(
                f"[读数] t={frame * env.dt:4.1f}s 实测车速 {speeds[-1]:.2f} m/s"
                f"（理论 {theory:.2f}）"
            )
    steady = float(np.mean(speeds[-100:]))  # 末段 1 s 稳态
    y_drift = abs(float(sim_link.read_xy(env, chassis)[1] - pos0[1]))
    return steady, y_drift


def main() -> int:
    parser = argparse.ArgumentParser(description="第 31 课：小车前进与停止（阶段 6 移动分支）")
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
    _logger.info("第 31 课：小车前进与停止 — 认识「动作」")
    _logger.info(f"  契约：目标轮速 = home {WHEEL_HOME:+.1f} + 动作 × {ACTION_SCALE:.0f} rad/s")
    _logger.info(f"  三幕：动作 {ACTION_SLOW:+.1f} → {ACTION_FAST:+.1f} → 归零（各 {WATCH_S:.0f} s）")
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info(f"[兜底] 使用默认配方重建教学场景（小车出发角 {_START_POS}）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, car.build_car_recipe(car_pos=_START_POS))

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
        names = list(env.model.get_actuator_dict().keys())
        ctrlrange = np.asarray(env.model.get_actuator_ctrlrange())
        _logger.info(f"[铭牌] 执行器名  : {', '.join(names)}")
        _logger.info(f"[铭牌] ctrlrange = {ctrlrange[i_left].round(1)} rad/s（左右轮同）")
        _logger.info(
            f"[铭牌] ctrl 语义 : 目标轮速（rad/s）= home {WHEEL_HOME:+.1f} + 动作 × {ACTION_SCALE:.0f}"
            "——本课写它的是动作缩放契约"
        )

        ctrl = sim_link.zero_ctrl(env)
        for label, action in (("幕 1 慢速", ACTION_SLOW), ("幕 2 快速", ACTION_FAST), ("幕 3 归零", 0.0)):
            steady, y_drift = run_action_phase(env, ctrl, chassis, action, i_left, i_right, label)
            theory = abs(action) * ACTION_SCALE * car.WHEEL_R
            if action == 0.0:
                _logger.info(f"[验证] 归零：实测车速 {steady:.3f} m/s（< 0.05 判停）")
            else:
                _logger.info(
                    f"[验证] {label}：实测 {steady:.2f} m/s vs 理论 {theory:.2f}（±0.05）"
                    f"；y 向漂移 {y_drift:.3f} m（< 0.05 为协同直行）"
                )
        _logger.info(
            "[解释] 三幕只用一个公式：目标 = home + 动作 × 缩放。两轮写同一个"
            "目标就是直行；写不同目标会怎样？——这正是下一课的主题（差速转弯）"
        )
        return 0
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
