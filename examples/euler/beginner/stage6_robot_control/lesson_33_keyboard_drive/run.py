"""第 33 课：键盘开小车 — 阶段 6 移动分支：把「按键」翻译成「指令」。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现小车（body 名含 chassis）；没小车就加 --default-scene 兜底。

本课新知识：**指令接口**。你在 OrcaLab 视口按键，脚本把按键翻译成
三条锁存指令，再按差速运动学拆成左右轮目标转速：

    指令 = (前进 vx, 横走 vy, 转向 ωz)     单位：m/s、m/s、rad/s
    ω_左 = (vx − ωz·b/2) / r              ω_右 = (vx + ωz·b/2) / r

四条契约（详见 manual_command.py）：
    1. 上升沿才生效（按住不连发）  2. 指令锁存（松键保持）
    3. 通道限幅（累加到界即饱和）  4. 空格归零（停下也是指令）

用法:
    交互模式（先点一下 OrcaLab 视口获得键盘焦点，再按 W/A/S/D）:
    python -m examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.run --default-scene
    自动演示（不读键盘，合成按键序列 + 数字命中理论自检）:
    python -m examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.run --default-scene --demo

验证点（--demo 自动核对）:
    1. 累加：连按 5 次 W → vx = 5×0.1 = 0.5 m/s，实测车速 ≈ 0.5 m/s
    2. 锁存：按住 W 不放 30 拍 → 指令纹丝不动（按住 ≠ 连发）
    3. 限幅：W 累加到 1.0 m/s 后触顶（上边界饱和，不再涨）
    4. 归零：空格后指令清零，轮伺服主动刹车 → 3 s 内车速 < 0.05 m/s
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from orca_gym.devices.keyboard import KeyboardInput, KeyboardInputSourceType
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common.assets import CAR_DIFF, FLOOR
from examples.euler.beginner._common.discovery import find_body
from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.scene_recipe import (
    FLOOR_Z_OFFSET,
    ActorSpec,
    clear_scene,
    report_rundata,
    setup_console_logging,
    spawn_recipe,
)
from examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.manual_command import (
    ManualVelocityController,
)

_logger = get_orca_logger()

_CHASSIS_KEYWORD = "chassis"  # 差速小车底盘 body（car_diff 教具）
_SERVO_L = "wheel_left_servo"  # 左轮速度伺服（铭牌名）
_SERVO_R = "wheel_right_servo"  # 右轮速度伺服（铭牌名）
_SPAWN_Z = 0.075  # 底盘中心落位（轮底贴地：地面 0.01 + 轮半径 0.06 + 余量）

# ======================= 配方区（改这里） =======================
# 每次按键累加的步长（锁存接口的「步」）
STEP: float = 0.1
# 三通道限幅 (下限, 上限)：前进 m/s / 横走 m/s / 转向 rad/s
#（横走通道差速小车用不上——底盘不能横着走；接口保留三通道是通用契约）
RANGES: tuple[tuple[float, float], ...] = ((-0.6, 1.0), (-0.4, 0.4), (-0.8, 0.8))
# 小车几何（与 car_diff 教具铭牌一致）：轮半径 r、半轮距 b/2
WHEEL_R: float = 0.06
HALF_TRACK: float = 0.125
# 交互模式读数打印间隔（s）
REPORT_INTERVAL_S: float = 0.5
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 差速小车（轮底贴地摆放）。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="car_1", asset_path=CAR_DIFF, position=(0.0, 0.0, _SPAWN_Z)),
    ]


def resolve_servo_ids(env: OrcaGymEulerEnv) -> tuple[int, int]:
    """解析左右轮速度伺服的 ctrl 下标（场景无关：按铭牌名子串匹配）。"""
    actuators = env.model.get_actuator_dict()
    i_left = i_right = None
    for name, info in actuators.items():
        if _SERVO_L in name:
            i_left = int(info["ActuatorId"])
        elif _SERVO_R in name:
            i_right = int(info["ActuatorId"])
    if i_left is None or i_right is None:
        _logger.error(
            f"场景里没有左右轮伺服（找 { _SERVO_L }/{ _SERVO_R }）。"
            "拖入差速小车 car_diff，或加 --default-scene 运行默认配方"
            "（资产包需含 car_diff，见 README「准备」）。"
        )
        raise SystemExit(1)
    return i_left, i_right


def print_nameplate(env: OrcaGymEulerEnv, i_left: int, i_right: int) -> None:
    """打印执行器铭牌（25–30 课统一模式：换电机先读铭牌）。"""
    names = list(env.model.get_actuator_dict().keys())
    ctrlrange = np.asarray(env.model.get_actuator_ctrlrange())
    _logger.info(f"[铭牌] 执行器数量 nu = {env.model.nu}")
    _logger.info(f"[铭牌] 执行器名   : {', '.join(names)}")
    _logger.info(f"[铭牌] ctrlrange  = {ctrlrange[i_left].round(1)} rad/s（左右轮同）")
    _logger.info(
        "[铭牌] ctrl 语义  : 目标轮速（rad/s，28 课速度伺服同款）——"
        f"本课写它的是指令换算器：ω = (vx ∓ ωz·{HALF_TRACK}) / {WHEEL_R}"
    )
    _logger.info(
        f"[铭牌] 指令限幅   : vx ∈ {RANGES[0]} m/s、vy ∈ {RANGES[1]} m/s"
        f"（小车用不上）、ωz ∈ {RANGES[2]} rad/s；步长 {STEP}"
    )


def command_to_wheel_ctrl(
    ctrl: np.ndarray, command: tuple[float, float, float], i_left: int, i_right: int
) -> None:
    """指令 → 轮速：差速运动学换算（原地写 ctrl buffer）。

    ω_左 = (vx − ωz·b/2)/r，ω_右 = (vx + ωz·b/2)/r——左右轮快慢差
    就是转弯的全部秘密（32 课的内核）。横走 vy 对差速底盘恒为 0。
    """
    vx, _vy, wz = command
    ctrl[i_left] = (vx - wz * HALF_TRACK) / WHEEL_R
    ctrl[i_right] = (vx + wz * HALF_TRACK) / WHEEL_R


def step_with_keys(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    latcher: ManualVelocityController,
    keys: set[str],
    i_left: int,
    i_right: int,
) -> None:
    """一拍：喂键 → 更新指令 → 换算轮速 → 实时节拍步进渲染。"""
    if latcher.update(keys):
        vx, vy, wz = latcher.command
        sat = "（顶格）" if vx == RANGES[0][1] else ""
        _logger.info(f"[指令] vx={vx:+.1f} vy={vy:+.1f} ωz={wz:+.1f}{sat}")
    command_to_wheel_ctrl(ctrl, latcher.command, i_left, i_right)
    t0 = float(env.data.time)
    wall_start = time.perf_counter()
    env.do_simulation(ctrl, sim_link.FRAME_SKIP)
    env.render()
    sim_link.pace(float(env.data.time) - t0, wall_start)


def run_interactive(
    env: OrcaGymEulerEnv,
    chassis: str,
    i_left: int,
    i_right: int,
    addr: str,
) -> int:
    """交互模式：读 OrcaLab 视口按键，锁存指令驱动小车，Ctrl+C 退出。"""
    latcher = ManualVelocityController(ranges=RANGES, step=STEP)
    ctrl = sim_link.zero_ctrl(env)
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    keyboard = KeyboardInput(KeyboardInputSourceType.ORCASTUDIO, grpc_address=addr)
    _logger.info(
        "[操作] W 前进 / S 后退 / A 左转 / D 右转（每按一次 ±一步，按住不连发）；"
        "空格 归零急停；Ctrl+C 退出"
    )
    frame = 0
    try:
        while True:
            keyboard.update()
            keys = {k for k, v in keyboard.get_state().items() if v}
            step_with_keys(env, ctrl, latcher, keys, i_left, i_right)
            if frame % report_every == 0:
                speed = float(np.linalg.norm(sim_link.read_linear_velocity(env, chassis)))
                vx, _vy, wz = latcher.command
                _logger.info(f"[读数] 指令 vx={vx:+.1f} m/s | 实测车速 {speed:.2f} m/s | ωz={wz:+.1f}")
            frame += 1
    except KeyboardInterrupt:
        _logger.info("[退出] 手动中断——已发空指令并关闭连接")
        latcher.update({"Space"})
    finally:
        keyboard.close()
    return 0


def tap(latcher: ManualVelocityController, key: str) -> None:
    """合成一次「按下→松开」（demo 用，一拍按下、一拍松开）。"""
    latcher.update({key})
    latcher.update(set())


def check(label: str, ok: bool, detail: str, failures: list[str]) -> None:
    """核对一行：✓/✗ + 期望与实测，失败记入汇总。"""
    _logger.info(f"[验证] {label}：{detail} {'✓' if ok else '✗ 未通过'}")
    if not ok:
        failures.append(label)


def run_demo(env: OrcaGymEulerEnv, chassis: str, i_left: int, i_right: int) -> int:
    """自动演示：先纯逻辑核对锁存器语义，再实跑小车数字命中理论。"""
    latcher = ManualVelocityController(ranges=RANGES, step=STEP)
    ctrl = sim_link.zero_ctrl(env)
    failures: list[str] = []

    # ── 第一段：指令层纯逻辑核对（零仿真——指令接口可脱离机器人单测） ──
    _logger.info("[演示 1/5] 指令层核对：连按 5 次 W（按下即松）")
    for _ in range(5):
        tap(latcher, "W")
    check("累加", abs(latcher.command[0] - 0.5) < 1e-9,
          f"5×0.1 → vx={latcher.command[0]:.1f}（期望 0.5）", failures)

    _logger.info("[演示 2/5] 指令层核对：按住 W 共 30 拍（按住只算一次按下——锁存）")
    latcher.update({"W"})  # 按下：唯一生效的上升沿
    for _ in range(29):
        latcher.update({"W"})
    latcher.update(set())  # 松开
    check("锁存", abs(latcher.command[0] - 0.6) < 1e-9,
          f"按住 30 拍共 +0.1 → vx={latcher.command[0]:.1f}（按住若连发应一路顶到 1.0）", failures)

    _logger.info("[演示 3/5] 指令层核对：再连按 20 次 W（0.5+2.0 应被上边界削顶）")
    for _ in range(20):
        tap(latcher, "W")
    check("限幅", abs(latcher.command[0] - 1.0) < 1e-9,
          f"累加至 {latcher.command[0]:.1f} m/s（期望顶在 {RANGES[0][1]}）", failures)

    tap(latcher, "Space")
    check("归零", latcher.command == (0.0, 0.0, 0.0),
          f"空格 → 指令 {latcher.command}（三条一次清零）", failures)

    # ── 第二段：车体实测（复位后按时间表合成按键，数字命中理论） ──
    sim_link.reset_env(env)

    def drive_phases(taps: dict[int, set[str]], n_ticks: int, label: str) -> list[float]:
        """按时间表驱动 n 拍（taps: 拍号 → 该拍按住的键），返回逐拍车速。"""
        speeds: list[float] = []
        for tick in range(n_ticks):
            step_with_keys(env, ctrl, latcher, taps.get(tick, set()), i_left, i_right)
            speeds.append(float(np.linalg.norm(sim_link.read_linear_velocity(env, chassis))))
        _logger.info(f"[演示] {label}：指令 vx={latcher.command[0]:+.1f} m/s")
        return speeds

    _logger.info("[演示] 车体累加：每秒按一次 W × 5，随后 2 s 测稳态车速")
    speeds = drive_phases({i * 100: {"W"} for i in range(5)}, 800, "5 秒 5 连击")
    steady = float(np.mean(speeds[-200:]))
    check("累加实测", abs(steady - 0.5) <= 0.05,
          f"末段实测车速 {steady:.2f} m/s vs 指令 0.5（±0.05）", failures)

    _logger.info("[演示] 车体限幅：每 0.4 秒按一次 W × 20，随后 2 s 测稳态车速")
    speeds = drive_phases({i * 40: {"W"} for i in range(20)}, 1000, "追加上限")
    steady = float(np.mean(speeds[-200:]))
    check("限幅实测", abs(steady - 1.0) <= 0.05,
          f"末段实测车速 {steady:.2f} m/s vs 顶格指令 1.0（±0.05）", failures)

    _logger.info("[演示] 车体转向：每 0.5 秒按一次 A × 3（ωz=0.3，圆弧半径 R=vx/ωz≈3.3 m，视口可见）")
    speeds = drive_phases({i * 50: {"A"} for i in range(3)}, 300, "圆弧行驶")
    check("转向指令", abs(latcher.command[2] - 0.3) < 1e-9,
          f"ωz={latcher.command[2]:.1f}（期望 3×0.1）", failures)

    _logger.info("[演示] 车体归零：按一次空格，3 秒内轮伺服应把车刹停")
    speeds = drive_phases({10: {"Space"}}, 300, "空格急停")
    check("归零实测", float(speeds[-1]) < 0.05,
          f"末拍实测车速 {speeds[-1]:.2f} m/s（< 0.05 判停）", failures)

    if failures:
        _logger.error(f"[结果] {len(failures)} 项未通过：{ '、'.join(failures) }")
        return 1
    _logger.info("[结果] 演示全部通过——指令接口四契约 + 数字命中理论 ✓")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="第 33 课：键盘开小车（阶段 6 移动分支）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底）；不指定则使用你自己的场景",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="自动演示：不读键盘，合成按键序列自检（数字命中理论）",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 33 课：键盘开小车 — 把「按键」翻译成「指令」")
    _logger.info(f"  模式：{'自动演示（--demo）' if args.demo else '交互（W/A/S/D + 空格，Ctrl+C 退出）'}")
    _logger.info(f"  指令：步长 {STEP}，限幅 vx{RANGES[0]} / vy{RANGES[1]} / ωz{RANGES[2]}")
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景")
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
        i_left, i_right = resolve_servo_ids(env)
        print_nameplate(env, i_left, i_right)
        if args.demo:
            return run_demo(env, chassis, i_left, i_right)
        return run_interactive(env, chassis, i_left, i_right, args.addr)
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
