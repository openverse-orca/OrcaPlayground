"""第 36 课：夹爪张开与闭合 — 阶段 6 操作分支：行程、接触与夹持力。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词
发现手指（body 名含 finger_left/finger_right）；没有就加
--default-scene 兜底（自动摆夹爪 + 待夹方块）。

本课新知识：**行程与接触**。夹爪两指各由一台位置伺服推动（27 课
同款 kp=100、kv=8），指令是「合拢量 c」——手指从开口位走过的距离：

    ctrl = c ∈ [0, 0.175]（行程上限）；开口宽度 = 2×(0.19 − c) − 0.03

三幕演出「位置伺服的两种命运」：
    幕 1 近距（c=0.10）：没碰到东西 → 手指精确走到指令（水平滑轨
        无重力分量，对照 27 课摆的静差——这里没有静差）
    幕 2 合拢（c=0.15）：碰到方块 → 手指停在物面上，指令没走完。
        27 课静差公式在此反用：**没走完的行程 × kp = 持续施加的
        夹持力**；开口恰为物宽——夹爪顺带成了「量宽仪」
    幕 3 松开（c=0）：手指回到开口位

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_36_gripper_control.run --default-scene

验证点（默认场景，cube_small 0.1 m 宽）:
    1. 幕 1：实际行程 = 0.100 ± 0.002（无接触、无静差）
    2. 幕 2：手指停在 c≈0.127（= 0.19−0.05−0.015，软接触再压进约 2 mm），
       开口 ≈ 96 mm（方块宽 100 mm，±5）；未走完 ≈0.023 → 夹持力
       = kp×0.023 ≈ 2.3 N/指（按几何差 0.025 算是 2.5）
    3. 幕 3：行程回到 0 ± 0.002，开口全开 0.35 m
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common.assets import (  # noqa: F401 — BOX_BLUE 供小挑战切换待夹物
    BOX_BLUE,
    CUBE_SMALL,
    FLOOR,
    GRIPPER,
)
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

_logger = get_orca_logger()

_FINGER_L = "finger_left"  # 左指 body 关键词（car_diff 教具同款发现模式）
_FINGER_R = "finger_right"

_GRIPPER_Z = 0.012  # 夹爪落位：坐实地面（0.01）+ 2 mm

# ======================= 配方区（改这里） =======================
# 三幕指令：合拢量 c（米）——两指同一个 c，对称收拢
APPROACH_C: float = 0.10  # 幕 1 近距：开口收到 0.15 m，不碰到 0.1 m 方块
CLOSE_C: float = 0.15  # 幕 2 合拢：目标开口 0.05 m < 物宽 0.1 → 接触停住
RELEASE_C: float = 0.0  # 幕 3 松开：回到全开
# 待夹物四项一起换（小挑战「换物体宽度」）：
#   窄物：CUBE_SMALL / OBJECT_SCALE=1.0 / OBJECT_Z=0.55 / EXPECTED_WIDTH=0.100
#   宽物：BOX_BLUE   / OBJECT_SCALE=0.6 / OBJECT_Z=0.62 / EXPECTED_WIDTH=0.180
# OBJECT_SCALE：待夹物的资产缩放倍数。box_blue 原尺寸 0.3 m，放进 0.35 m
# 的开口只剩 25 mm/侧余量，像把夹爪塞满，比例不合理；缩到 0.18 m
# （窄物的 1.8 倍）才是「明显更宽、但两侧留得出手」的宽物。
# OBJECT_Z 是方块中心高度：方块顶面必须低于顶梁底面（z=0.83），且不宜
# 贴着平台放——留约 1 cm 落差让方块落稳即可。
OBJECT_ASSET: str = CUBE_SMALL
OBJECT_SCALE: float = 1.0
OBJECT_Z: float = 0.55
EXPECTED_WIDTH: float = 0.100  # 待夹物宽度（验证行据此对齐）
# 教具铭牌数（gripper.xml；行程/力换算用）
KP: float = 100.0  # 位置伺服刚度（N/m）——夹持力 = KP × 未走完行程
OPEN_Y: float = 0.19  # 手指开口位 |y|（m）
FINGER_HALF_T: float = 0.015  # 手指半厚（m）
# 判稳参数
SETTLE_TOL_M: float = 0.0002  # 行程变化小于此值视为「停住」
SETTLE_HOLD_S: float = 0.3  # 停住持续时长（s）
PHASE_TIMEOUT_S: float = 4.0  # 单幕超时（s）
REPORT_INTERVAL_S: float = 0.5
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 夹爪台座 + 待夹方块（落位含落差，静置落稳）。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="gripper_1", asset_path=GRIPPER, position=(0.0, 0.0, _GRIPPER_Z)),
        ActorSpec(
            name="cube_1", asset_path=OBJECT_ASSET, position=(0.0, 0.0, OBJECT_Z), scale=OBJECT_SCALE
        ),
    ]


def resolve_finger_servos(env: OrcaGymEulerEnv) -> tuple[int, int]:
    """解析左右指位置伺服的 ctrl 下标（场景无关：按铭牌名子串匹配）。"""
    i_left = i_right = None
    for name, info in env.model.get_actuator_dict().items():
        if "finger_left_servo" in name:
            i_left = int(info["ActuatorId"])
        elif "finger_right_servo" in name:
            i_right = int(info["ActuatorId"])
    if i_left is None or i_right is None:
        _logger.error(
            "场景里没有夹爪双指伺服（找 finger_left_servo/finger_right_servo）。"
            "拖入夹爪 gripper，或加 --default-scene 运行默认配方"
            "（资产包需含 gripper，见 README「准备」）。"
        )
        raise SystemExit(1)
    return i_left, i_right


def finger_strokes(
    env: OrcaGymEulerEnv, finger_l: str, finger_r: str, qadr_l: int, qadr_r: int
) -> tuple[float, float]:
    """读两指实际走过的行程 c（米）——qpos 与 ctrl 同单位同零点。"""
    qpos = np.asarray(env.data.qpos).copy()
    return float(qpos[qadr_l]), float(qpos[qadr_r])


def gap_width(c_l: float, c_r: float) -> float:
    """由指行程换算开口宽度（m）：两指 |y| 各内收 c，再扣指厚。"""
    return 2 * (OPEN_Y - (c_l + c_r) / 2) - 2 * FINGER_HALF_T


def run_phase(
    env: OrcaGymEulerEnv,
    ctrl: np.ndarray,
    i_left: int,
    i_right: int,
    finger_l: str,
    finger_r: str,
    qadr_l: int,
    qadr_r: int,
    c_target: float,
    label: str,
) -> tuple[float, float]:
    """发一个合拢量并等两指停住，返回 (左指行程, 右指行程)。"""
    ctrl[i_left] = c_target
    ctrl[i_right] = c_target
    _logger.info(f"[{label}] 指令 c = {c_target:.2f} m（开口目标 {gap_width(c_target, c_target) * 1000:.0f} mm）")
    wall_start = time.perf_counter()
    hold_frames = int(round(SETTLE_HOLD_S / env.dt))
    report_every = max(1, int(round(REPORT_INTERVAL_S / env.dt)))
    timeout_frames = int(round(PHASE_TIMEOUT_S / env.dt))
    stable = 0
    frame = 0
    prev_c: tuple[float, float] | None = None
    while frame < timeout_frames and stable < hold_frames:
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        c_l, c_r = finger_strokes(env, finger_l, finger_r, qadr_l, qadr_r)
        if prev_c is not None and abs(c_l - prev_c[0]) < SETTLE_TOL_M and abs(c_r - prev_c[1]) < SETTLE_TOL_M:
            stable += 1
        else:
            stable = 0
        prev_c = (c_l, c_r)
        if frame % report_every == 0:
            _logger.info(
                f"[读数] t={frame * env.dt:4.1f}s 行程 左 {c_l:.4f} / 右 {c_r:.4f} m"
                f"（目标 {c_target:.2f}）——开口 {gap_width(c_l, c_r) * 1000:.0f} mm"
            )
        frame += 1
    assert prev_c is not None
    return prev_c


def main() -> int:
    parser = argparse.ArgumentParser(description="第 36 课：夹爪张开与闭合（阶段 6 操作分支）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，含待夹方块）；不指定则使用你自己的场景",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 36 课：夹爪张开与闭合 — 行程、接触与夹持力")
    _logger.info(
        f"  三幕：近距 c={APPROACH_C} → 合拢 c={CLOSE_C} → 松开 c={RELEASE_C}"
        f"（行程上限 0.175 m，开口 {gap_width(0.0, 0.0) * 1000:.0f} → {gap_width(0.175, 0.175) * 1000:.0f} mm）"
    )
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（夹爪 + 待夹方块）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    finger_l = find_body(env, _FINGER_L)
    finger_r = find_body(env, _FINGER_R)
    if finger_l is None or finger_r is None:
        _logger.error(
            "未找到夹爪双指（body 名含 finger_left/finger_right）。"
            "拖入教具 gripper，或加 --default-scene 运行默认配方。"
        )
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察
        return 1

    try:
        i_left, i_right = resolve_finger_servos(env)
        joint_l, qadr_l, _ = sim_link.resolve_slide_joint(env, finger_l)
        joint_r, qadr_r, _ = sim_link.resolve_slide_joint(env, finger_r)
        if joint_l is None or joint_r is None:
            _logger.error("手指上没有滑动关节——资产可能不是夹爪教具 gripper。请用 --default-scene。")
            raise SystemExit(1)
        names = list(env.model.get_actuator_dict().keys())
        ctrlrange = np.asarray(env.model.get_actuator_ctrlrange())
        _logger.info(f"[铭牌] 执行器名  : {', '.join(names)}")
        _logger.info(f"[铭牌] kp/kv    : {KP:.0f} / 8（27 课位置伺服同款——静差公式反用即夹持力）")
        _logger.info(
            f"[铭牌] ctrl 语义 : 合拢量 c ∈ [{ctrlrange[i_left][0]:.3f}, {ctrlrange[i_left][1]:.3f}] m"
            "（行程）；开口宽度 = 2×(0.19 − c) − 0.03"
        )

        ctrl = sim_link.zero_ctrl(env)

        # 开场静置：方块落稳、双指停在开口位
        _logger.info("[静置] 方块落位（含小落差），双指保持全开")
        wall_start = time.perf_counter()  # 节拍锚点必须在循环外取一次
        for frame in range(int(round(1.5 / env.dt))):
            env.do_simulation(ctrl, sim_link.FRAME_SKIP)
            env.render()
            sim_link.pace(frame * env.dt, wall_start)

        # 幕 1 近距：无接触 → 精确到位（对照 27 课静差）
        c_l, c_r = run_phase(
            env, ctrl, i_left, i_right, finger_l, finger_r, qadr_l, qadr_r, APPROACH_C, "幕 1 近距"
        )
        reached = abs(c_l - APPROACH_C) <= 0.002 and abs(c_r - APPROACH_C) <= 0.002
        if reached:
            verdict = "✓ 精确到位——水平滑轨无重力分量，没有 27 课的静差"
        else:
            # 没走到指令但两指对称走过一段 = 近距指令已越过物面（宽物会这样），
            # 属于接触而非故障；完全没动才是故障
            touched = min(c_l, c_r) > 0.005 and abs(c_l - c_r) <= 0.002
            verdict = (
                "✓ 提前停住——物体比近距指令还宽，手指在近距幕就触物了"
                if touched
                else "✗ 未到位"
            )
        _logger.info(
            f"[验证] 幕 1：实际行程 {c_l:.3f}/{c_r:.3f} vs 指令 {APPROACH_C}（±0.002 {verdict}）"
        )

        # 幕 2 合拢：接触 → 停在物面，未走完的行程 × kp = 夹持力
        c_l, c_r = run_phase(
            env, ctrl, i_left, i_right, finger_l, finger_r, qadr_l, qadr_r, CLOSE_C, "幕 2 合拢"
        )
        stall = min(c_l, c_r) < CLOSE_C - 0.002
        # 物面所在的行程：指令比它还小时，手指碰不到物体也能走到指令——不是故障
        object_face = OPEN_Y - EXPECTED_WIDTH / 2 - FINGER_HALF_T
        if not stall and CLOSE_C > object_face + 0.002:
            _logger.error(
                "[结果] 双指合到底了——夹爪中间没有物体？拖入 cube_small"
                "（或加 --default-scene），重跑本课看「接触停住」的两种命运。"
            )
            return 1
        walked = min(c_l, c_r)
        unfinished = CLOSE_C - walked
        gap = gap_width(c_l, c_r)
        force = KP * unfinished
        if not stall:
            _logger.info(
                f"[结果] 指令 c={CLOSE_C:.2f} 没有越过物面（按待夹物宽度，物面在 c≈{object_face:.3f}）："
                f"手指走到指令就停住，未走完 {max(unfinished, 0.0):.3f} m，没有夹持力。"
                "要夹住物体，把 CLOSE_C 改到比物面大（默认配方是 0.15）"
            )
        else:
            # 量宽容差 ±5 mm：软接触在 50 Hz 控制周期下有 1-2 mm 级渗透
            #（本地 500 Hz 直载为 99.1，引擎 50 Hz 实测 96.3——都是物理性形变）
            width_ok = abs(gap - EXPECTED_WIDTH) <= 0.005
            _logger.info(
                f"[验证] 幕 2：停在 {c_l:.4f}/{c_r:.4f}（未走完 {unfinished:.3f} m）"
                f"；开口 {gap * 1000:.1f} mm vs 期望 {EXPECTED_WIDTH * 1000:.0f} ±5"
                f"{'（夹爪量出了物体宽度）' if width_ok else '——量出的不是配方区物体？如实报告：夹爪只会量宽，不会认物'}"
            )
            _logger.info(
                f"[验证] 幕 2：夹持力 = kp × 未走完行程 = {KP:.0f} × {unfinished:.3f}"
                f" = {force:.1f} N/指——持续压着，松手前不会消失"
            )

        # 幕 3 松开：回到开口位
        c_l, c_r = run_phase(
            env, ctrl, i_left, i_right, finger_l, finger_r, qadr_l, qadr_r, RELEASE_C, "幕 3 松开"
        )
        released = abs(c_l) <= 0.002 and abs(c_r) <= 0.002
        _logger.info(
            f"[验证] 幕 3：行程回到 {c_l:.4f}/{c_r:.4f}（±0.002 {'✓' if released else '✗'}），"
            f"开口 {gap_width(c_l, c_r) * 1000:.0f} mm 全开"
        )
        _logger.info(
            "[解释] 幕 1 手指「走到指令」、幕 2 手指「停在物面」——位置伺服的两种命运，"
            "分界线就是接触。27 课的静差（误差扛负载）在这里变成夹持力（误差即压紧）；"
            "换不同宽度的物体重跑，同一指令会得到完全不同的停点与力——见小挑战。"
            "阶段 8 的 45 课会把本课的「夹紧」装进完整的抓取流程。"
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
