"""第 32 课：小车转弯 — 差速运动学 + 把 PD 泛化到航向控制。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没小车就加 --default-scene 兜底。

本课新知识：**差速转弯**与**航向闭环**。31 课两轮同速是直行；把
其中一个轮放慢，车就绕它画圆弧。原地转是它的极限形式（左轮倒、
右轮进，绕自己的中心转）：

    v_左 = vx − ωz·b/2      v_右 = vx + ωz·b/2
    原地转：vx=0 → 左右轮等速反向；圆弧：半径 R = vx/ωz

幕 3 是本课内核——**航向 P 控制**，30 课单关节 PD 的航向版：

    ωz = clip( k·wrap_to_pi(θ_target − θ), −ω_max, +ω_max )

误差（目标朝向 − 当前朝向）乘增益得转向指令，再限幅。角度差先卷回
±π：350° 与 −10° 是同一个方向，不卷的话控制器会绕远路。

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_32_car_turn.run --default-scene

验证点:
    1. 幕 1 原地转：指令 ωz=1.2 rad/s（轮速 ±3.0）→ 实测转速
       ≈1.2 rad/s；定时 1.31 s 停 → 转角约 85°（目标 90°，开环定时偏少约 5.5°）
    2. 幕 2 圆弧：vx=0.4、ωz=0.4 → R=1 m，8 s 累计转角 ≈3.2 rad（±10%）
    3. 幕 3 闭环：目标 180°，P 控制收敛到 ±2° 且顶住——反馈把瞬态与
       打滑的误差全部吃掉（开环定时的"≈"变成闭环的"="）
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
# 幕 1 原地转向（开环定时）
WZ_SPIN: float = 1.2  # 原地转向指令 ωz（rad/s）→ 轮速 ±WZ_SPIN·b/2/r = ±3.0
SPIN_TARGET_DEG: float = 90.0  # 目标转角（度）
# 幕 2 圆弧转弯（开环）
VX_ARC: float = 0.4  # 圆弧前进速度（m/s）
WZ_ARC: float = 0.4  # 圆弧转向速度（rad/s）→ 半径 R = VX_ARC/WZ_ARC = 1 m
ARC_S: float = 8.0  # 圆弧时长（s）→ 累计转角 ≈ 3.2 rad
# 幕 3 航向 P 控制（闭环）
TARGET_DEG: float = 180.0  # 目标朝向（度）
K_HEADING: float = 2.0  # 航向 P 增益（rad/s 每 rad 误差）
WZ_MAX: float = 0.8  # 转向指令限幅（rad/s）
SETTLE_DEG: float = 2.0  # 判稳误差带（度）
SETTLE_HOLD_S: float = 1.0  # 在误差带内持续多久算稳（s）
HEADING_TIMEOUT_S: float = 60.0  # 幕 3 超时（s）：增益太小或小车被卡时防死循环
# ================================================================


def twist_to_ctrl(
    ctrl: np.ndarray, vx: float, wz: float, i_left: int, i_right: int
) -> None:
    """指令 → 轮速：差速换算（31 课协同公式的推广，原地写 ctrl）。

    v_左 = vx − ωz·b/2、v_右 = vx + ωz·b/2；vx=0 即原地转，
    ωz=0 即 31 课的直行——一个公式覆盖直行、原地、圆弧全部。
    """
    ctrl[i_left] = (vx - wz * car.HALF_TRACK) / car.WHEEL_R
    ctrl[i_right] = (vx + wz * car.HALF_TRACK) / car.WHEEL_R


def spin_open_loop(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    i_left: int,
    i_right: int,
) -> float:
    """幕 1：开环定时原地转 SPIN_TARGET_DEG 度，返回实测转角（度）。"""
    yaw0 = sim_link.read_yaw(env, chassis)
    spin_s = np.deg2rad(SPIN_TARGET_DEG) / WZ_SPIN
    _logger.info(
        f"[幕 1] 原地转向（开环）：ωz={WZ_SPIN} rad/s（轮速 ±{WZ_SPIN * car.HALF_TRACK / car.WHEEL_R:.1f}），"
        f"定时 {spin_s:.2f} s 后停——不看朝向，只看表"
    )
    wall_start = time.perf_counter()
    frames = int(round(spin_s / env.dt))
    for frame in range(frames):
        twist_to_ctrl(ctrl, 0.0, WZ_SPIN, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
    for frame in range(100):  # 发 0 刹住
        twist_to_ctrl(ctrl, 0.0, 0.0, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace((frames + frame) * env.dt, wall_start)
    turned = np.degrees(sim_link.wrap_to_pi(sim_link.read_yaw(env, chassis) - yaw0))
    _logger.info(
        f"[验证] 幕 1：实测转角 {turned:.1f}° vs 目标 {SPIN_TARGET_DEG:.0f}°（开环定时，实测通常少几度）"
        f"；理论转速 2·{WZ_SPIN * car.HALF_TRACK / car.WHEEL_R:.1f}·{car.WHEEL_R}/{car.HALF_TRACK * 2}"
        f" = {WZ_SPIN} rad/s"
    )
    return float(turned)


def arc_open_loop(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    i_left: int,
    i_right: int,
) -> float:
    """幕 2：开环圆弧行驶 ARC_S 秒，返回累计转角（rad）。"""
    yaw0 = sim_link.read_yaw(env, chassis)
    _logger.info(
        f"[幕 2] 圆弧转弯（开环）：vx={VX_ARC} m/s、ωz={WZ_ARC} rad/s → "
        f"半径 R = vx/ωz = {VX_ARC / WZ_ARC:.1f} m（视口能看到半个多圆）"
    )
    wall_start = time.perf_counter()
    frames = int(round(ARC_S / env.dt))
    for frame in range(frames):
        twist_to_ctrl(ctrl, VX_ARC, WZ_ARC, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
    for frame in range(100):  # 停车
        twist_to_ctrl(ctrl, 0.0, 0.0, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace((frames + frame) * env.dt, wall_start)
    turned = sim_link.wrap_to_pi(sim_link.read_yaw(env, chassis) - yaw0)
    theory = WZ_ARC * ARC_S
    _logger.info(
        f"[验证] 幕 2：累计转角 {turned:.2f} rad vs 理论 ωz×t = {theory:.2f}（±10%）"
        f"；行驶弧长 ≈ {VX_ARC * ARC_S:.1f} m"
    )
    return float(turned)


def heading_p_control(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    chassis: str,
    i_left: int,
    i_right: int,
) -> float:
    """幕 3：航向 P 闭环转到 TARGET_DEG，返回用时（s）。

    每拍读朝向 → 误差卷回 ±π → P 增益 × 限幅 → 差速换算——30 课
    PD 的航向版：P 拉着转向目标，转向指令的限幅就是天然的"刹车"。
    """
    target = np.deg2rad(TARGET_DEG)
    _logger.info(
        f"[幕 3] 航向闭环：目标 {TARGET_DEG:.0f}°，ωz = clip({K_HEADING:.0f}·wrap(目标−当前)，±{WZ_MAX})"
        f"——误差带 ±{SETTLE_DEG}° 内持续 {SETTLE_HOLD_S:.0f} s 判稳"
    )
    band = np.deg2rad(SETTLE_DEG)
    hold_frames = int(round(SETTLE_HOLD_S / env.dt))
    # 初始误差在出发前读：它是幕 1、幕 2 累计下来的，不是 180°
    err0 = abs(float(sim_link.wrap_to_pi(target - sim_link.read_yaw(env, chassis))))
    in_band = 0
    wall_start = time.perf_counter()
    frame = 0
    timeout_frames = int(round(HEADING_TIMEOUT_S / env.dt))
    while in_band < hold_frames and frame < timeout_frames:
        yaw = sim_link.read_yaw(env, chassis)
        err = sim_link.wrap_to_pi(target - yaw)
        wz = float(np.clip(K_HEADING * err, -WZ_MAX, WZ_MAX))
        twist_to_ctrl(ctrl, 0.0, wz, i_left, i_right)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        in_band = in_band + 1 if abs(err) < band else 0
        frame += 1
    twist_to_ctrl(ctrl, 0.0, 0.0, i_left, i_right)
    env.do_simulation(ctrl, sim_link.FRAME_SKIP)
    env.render()
    elapsed = frame * env.dt
    final_err = np.degrees(sim_link.wrap_to_pi(target - sim_link.read_yaw(env, chassis)))
    if in_band < hold_frames:
        _logger.error(
            f"[超时] 幕 3：{HEADING_TIMEOUT_S:.0f} s 未判稳（末段误差 {final_err:+.2f}°）"
            f"——增益太小或小车被卡？配方区可调 K_HEADING / HEADING_TIMEOUT_S"
        )
        return float(final_err)
    # 用时估算按幕 3 真实的初始误差算：
    # 满速段 + 指数尾巴（从限幅交界处、或从更小的初始误差处，衰减到误差带）+ 误差带内保持
    sat_err = WZ_MAX / K_HEADING  # 限幅交界处的误差：初始误差比它大时 ωz 才会顶格
    full_speed_s = max(0.0, err0 - sat_err) / WZ_MAX
    peak_err = min(err0, sat_err)  # 指数衰减的起点误差（初始误差已在带内时估算为 0）
    tail_s = max(0.0, float(np.log(peak_err / band))) / K_HEADING if peak_err > band else 0.0
    _logger.info(
        f"[验证] 幕 3：收敛用时 {elapsed:.1f} s，末段误差 {final_err:+.2f}°"
        f"（估算：初始误差 {np.degrees(err0):.0f}° → 满速段 {full_speed_s:.1f} s"
        f" + 指数尾巴 {tail_s:.1f} s + 误差带内保持 {SETTLE_HOLD_S:.1f} s"
        f" ≈ {full_speed_s + tail_s + SETTLE_HOLD_S:.1f} s）"
    )
    return float(final_err)


def main() -> int:
    parser = argparse.ArgumentParser(description="第 32 课：小车转弯（阶段 6 移动分支）")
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
    _logger.info("第 32 课：小车转弯 — 差速运动学 + 航向 P 控制")
    _logger.info(
        f"  三幕：原地转 {SPIN_TARGET_DEG:.0f}°（开环）→ 圆弧 R={VX_ARC / WZ_ARC:.1f} m（开环）"
        f"→ 闭环转到 {TARGET_DEG:.0f}°"
    )
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, car.build_car_recipe())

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
        _logger.info("[铭牌] ctrl 语义 : 目标轮速（rad/s）= (vx ∓ ωz·b/2)/r——本课换算器住在 run.py")

        ctrl = sim_link.zero_ctrl(env)
        spin_open_loop(env, ctrl, chassis, i_left, i_right)
        arc_open_loop(env, ctrl, chassis, i_left, i_right)
        heading_p_control(env, ctrl, chassis, i_left, i_right)
        _logger.info(
            "[解释] 幕 1/2 是开环：发了指令不回头看，「≈」里藏着瞬态与打滑；"
            "幕 3 闭环每拍读朝向再修正——误差被反馈吃掉，还能顶住扰动。"
            "30 课 PD 管一个关节，本课同一套思路管整台车的朝向。"
            "下一课把这些概念合体：键盘指令（33）+ 目标点巡航（34）"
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
