"""第 35 课：机器人摆姿态 — 阶段 6 操作分支：姿态、轨迹插值与 PD 跟踪。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词发现
机器狗（body 名含 base）与它的关节电机；没有就加 --default-scene 兜底
（自动摆地面 + Go2）。

本课新知识：**为什么需要轨迹插值**。
    姿态（pose）= 一组关节角。机器狗每条腿有 3 个关节（hip / thigh /
    calf），四条腿共 12 个，一个姿态就是这 12 个角的一组取值。

    电机只会用力矩推关节。要让机器人摆到目标姿态，每个关节都用
    30 课手写的 PD 去跟踪目标角：

        τ = kp · (q_目标 − q) − kv · q̇      （再按电机上限裁剪）

    目标角怎么给，差别很大：
    幕 1 阶跃指令——目标姿态一次性发出。第一拍误差就是整段行程，
        PD 算出的力矩远超电机上限，被裁剪后仍以最大力矩猛推，关节冲过
        目标再被拉回来（过冲）
    幕 2 轨迹插值——把大跳变摊成一串小步：
        q_目标(τ) = q_起点 + s(τ) · (q_终点 − q_起点)，τ = t / T
        s = 3τ² − 2τ³ 让起步和停止都平滑。每一步都足够小，电机不用
        顶到上限，关节稳稳跟住
    幕 3 姿态序列——站立 → 站高 → 站立，每段都插值过渡
        ——一个「动作」就是姿态序列 + 每段的过渡时间

开场会把机器狗一次性摆到站高姿态（相当于开机时的初始姿态）；此后只给
电机发力矩，关节去哪由物理决定——这是「控制」与「摆放」的分界，也是
本课与阶段 4（积木臂没有电机、直接写关节角到位）的区别。

用法:
    python -m examples.euler.beginner.stage6_robot_control.lesson_35_arm_joint_motion.run --default-scene

验证点（默认配方，数值以引擎实测为准）:
    1. 幕 1（阶跃，站高 → 趴低）：第一拍误差接近整段行程；力矩顶在上限；
       明显过冲
    2. 幕 2（插值，同一段）：无力矩饱和、峰值误差远小于阶跃、过冲减半
    3. 幕 3（姿态序列）：站高与趴低时机身高度明显不同，全程倾斜小于 5°
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import FLOOR, GO2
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

_BASE_KEYWORD = "base"  # 机身 body 关键词（默认配方为 go2_1_base）
_SPAWN_Z = 0.02  # 落位：腿伸直时脚底离地 4 mm（地面顶 0.01）；开场随即被摆到 START_POSE

# ======================= 配方区（改这里） =======================
# 姿态 = 每类关节的目标角（弧度）。四条腿的同名关节共用同一个角，
# 机身才会保持水平。关节限位（Go2 铭牌）：hip ±60°、thigh 见各腿铭牌、
# calf [−156°, −48°]
POSES: dict[str, dict[str, float]] = {
    "home": {"hip": 0.0, "thigh": 0.9, "calf": -1.8},  # 站立：开机后的归位姿态
    "tall": {"hip": 0.0, "thigh": 0.6, "calf": -1.2},  # 站高：腿伸得更直
    "low": {"hip": 0.0, "thigh": 1.2, "calf": -2.4},  # 趴低：腿收得更紧
}
# 幕 3 的姿态序列（从趴低出发：站立 → 站高 → 站立，机身先升后降）
POSE_SEQUENCE: tuple[str, ...] = ("home", "tall", "home")
START_POSE: str = "tall"  # 开场姿态（阶跃/插值两幕的共同起点）
# 阶跃/插值两幕的目标姿态。选「站高 → 趴低」：反向（趴低 → 站高）的阶跃
# 会把机器狗掀翻（实测倾斜 180°），这一组力矩照样顶满、有过冲，但站得稳
STEP_TARGET: str = "low"
MOVE_DURATION: float = 1.5  # 幕 2/3 每段过渡时长（秒）
INTERP_SETTLE_S: float = 0.5  # 插值到位后再观察多久（秒，不计入过渡时长）
STEP_SETTLE_S: float = 2.5  # 幕 1 阶跃后观察多久（秒）
# PD 增益（每类关节一组）：kp 越大跟得越紧，但太大会抖。
# 髋部外展关节要扛住挂在机身外侧约 0.1 m 的整条腿：kp=20 时静差约 11°，
# 提到 100 后降到 2° 左右——增益要按每个关节实际承受的负载来配
KP: dict[str, float] = {"hip": 100.0, "thigh": 100.0, "calf": 150.0}
KD: dict[str, float] = {"hip": 1.0, "thigh": 1.5, "calf": 2.0}
# Go2 铭牌几何（摆初始姿态时机身高度的计算依据）：大腿/小腿长 0.213 m、脚球半径 0.025 m
_THIGH_LEN = 0.213
_CALF_LEN = 0.213
_FOOT_RADIUS = 0.025
_GROUND_TOP = 0.01
# 判定参数
SATURATED_FRAC: float = 0.999  # 指令力矩占上限的比例达到此值即算「顶到上限」
TILT_TOL_DEG: float = 5.0  # 幕 3 全程机身倾斜上限（度）
MIN_HEIGHT_CHANGE: float = 0.03  # 姿态切换时机身高度的最小变化（米）
ARRIVE_TOL_DEG: float = 15.0  # 段末到位误差上限（度；含扛自重的静差）
# ================================================================


@dataclass(frozen=True)
class JointSpec:
    """一条腿关节的铭牌：名字、三个数组的下标、PD 增益与电机力矩上限。"""

    name: str
    actuator_id: int
    qpos_idx: int
    qvel_idx: int
    kp: float
    kv: float
    tau_limit: float


@dataclass(frozen=True)
class SegmentReport:
    """一段运动的跟踪表现（由回读的关节角与发出的力矩统计）。"""

    peak_err_deg: float  # 峰值跟踪误差：目标角与实际角的最大差
    saturated_ticks: int  # 至少一个电机顶到力矩上限的拍数
    overshoot_deg: float  # 过冲：关节冲过「最终停稳位置」的最大量
    final_err_deg: float  # 段末误差（含扛自重的静差）
    max_tilt_deg: float  # 段内机身最大倾斜（roll/pitch 取大）


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + Go2（腿伸直、脚底略高于地面，由电机自己站到姿态上）。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name="go2_1", asset_path=GO2, position=(0.0, 0.0, _SPAWN_Z)),
    ]


def resolve_leg_joints(env: OrcaGymEulerEnv) -> list[JointSpec]:
    """解析机器狗的全部腿关节（场景无关：按关节名里的 hip/thigh/calf 分类）。

    执行器铭牌里直接给出它驱动哪个关节（JointName），关节铭牌给出
    qpos / qvel 下标与执行器限幅——不假定 12 个关节的排列顺序。
    """
    joints = env.model.get_joint_dict()
    specs: list[JointSpec] = []
    for _, info in env.model.get_actuator_dict().items():
        joint_name = str(info["JointName"])
        part = next((key for key in KP if key in joint_name), None)
        if part is None or joint_name not in joints:
            continue
        limit = float(np.max(np.abs(np.asarray(info["CtrlRange"], dtype=float))))
        specs.append(
            JointSpec(
                name=joint_name,
                actuator_id=int(info["ActuatorId"]),
                qpos_idx=int(joints[joint_name]["QposIdxStart"]),
                qvel_idx=int(joints[joint_name]["QvelIdxStart"]),
                kp=KP[part],
                kv=KD[part],
                tau_limit=limit,
            )
        )
    if not specs:
        _logger.error(
            "场景里没有机器狗的腿关节电机（关节名含 hip/thigh/calf）。"
            "拖入 Go2，或加 --default-scene 运行默认配方。"
        )
        raise SystemExit(1)
    _logger.info(f"[铭牌] 腿关节电机：{len(specs)} 个（力矩上限 {specs[0].tau_limit:.1f} N·m 起，按电机各自铭牌裁剪）")
    return specs


def pose_target(specs: list[JointSpec], pose_name: str) -> np.ndarray:
    """把配方区的姿态展开成按 specs 顺序排列的目标角向量（弧度）。"""
    pose = POSES[pose_name]
    return np.array([pose[next(key for key in pose if key in spec.name)] for spec in specs])


def pd_torques(env: OrcaGymEulerEnv, specs: list[JointSpec], q_target: np.ndarray) -> np.ndarray:
    """PD 力矩：τ = kp·(目标 − 实际) − kv·角速度，按每个电机的上限裁剪。"""
    qpos = np.asarray(env.data.qpos)
    qvel = np.asarray(env.data.qvel)
    q = np.array([qpos[spec.qpos_idx] for spec in specs])
    qd = np.array([qvel[spec.qvel_idx] for spec in specs])
    kp = np.array([spec.kp for spec in specs])
    kv = np.array([spec.kv for spec in specs])
    limit = np.array([spec.tau_limit for spec in specs])
    return np.clip(kp * (q_target - q) - kv * qd, -limit, limit)


def read_angles(env: OrcaGymEulerEnv, specs: list[JointSpec]) -> np.ndarray:
    """回读各关节实际角度（弧度）。"""
    qpos = np.asarray(env.data.qpos)
    return np.array([qpos[spec.qpos_idx] for spec in specs])


def smoothstep(tau: float) -> float:
    """平滑进度函数 s = 3τ² − 2τ³：起步、停止时速度都为 0。"""
    return tau * tau * (3.0 - 2.0 * tau)


def place_at_pose(env: OrcaGymEulerEnv, specs: list[JointSpec], base_body: str, pose_name: str) -> None:
    """一次性把机器狗摆到某个姿态（关节角 + 机身高度），再用 PD 扶稳 0.5 s。

    相当于真实机器人开机时的初始姿态。这是本课唯一一次写关节状态：
    PD 在「目标 = 当前角」时不出力，腿伸直的机器狗一松手就会瘫倒，
    所以起点必须是一个自己站得住的姿态。此后所有运动都由电机完成。
    """
    q_target = pose_target(specs, pose_name)
    pose = POSES[pose_name]
    leg_height = _THIGH_LEN * np.cos(pose["thigh"]) + _CALF_LEN * np.cos(pose["thigh"] + pose["calf"])
    base_z = _GROUND_TOP + _FOOT_RADIUS + leg_height + 0.005
    qpos = np.asarray(env.data.qpos).copy()
    for spec, value in zip(specs, q_target, strict=True):
        qpos[spec.qpos_idx] = value
    free_name, free_qadr = sim_link.resolve_free_joint(env, base_body)
    if free_name is not None:
        # 机身位置和朝向一起复位：上一幕若把机器人掀翻，不能带着翻转的姿态进下一幕
        qpos[free_qadr : free_qadr + 3] = (0.0, 0.0, base_z)
        qpos[free_qadr + 3 : free_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    env.set_joint_qpos(qpos)
    env.set_joint_qvel(np.zeros(env.model.nv))
    env.mj_forward()
    ctrl = np.zeros(env.model.nu)
    for _ in range(int(round(0.5 / env.dt))):
        ctrl[[spec.actuator_id for spec in specs]] = pd_torques(env, specs, q_target)
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
    _logger.info(f"[摆位] 机器狗置于「{pose_name}」姿态（机身高度 {sim_link.read_height(env, base_body):.3f} m）")


def run_segment(
    env: OrcaGymEulerEnv,
    specs: list[JointSpec],
    base_body: str,
    q_goal: np.ndarray,
    duration: float,
    *,
    interpolate: bool,
) -> SegmentReport:
    """用 PD 跟踪一个目标姿态，持续 duration 秒，返回这段的跟踪表现。

    interpolate=True 时目标角用 duration 秒从当前实际角平滑过渡到 q_goal，
    到位后再观察 INTERP_SETTLE_S 秒；False 时（阶跃指令）第一拍就把
    q_goal 作为目标发出。
    """
    move_ticks = int(round(duration / env.dt))
    # 过渡时长严格等于 duration：到位后的观察时间不能摊进插值进度里
    n_ticks = move_ticks + (int(round(INTERP_SETTLE_S / env.dt)) if interpolate else 0)
    q_start = read_angles(env, specs)  # 轨迹起点取机器人现在实际在哪
    travel = q_goal - q_start
    direction = np.sign(travel)
    moving = np.abs(travel) > 0.05  # 行程太小的关节不参与过冲统计
    ctrl = np.zeros(env.model.nu)
    limits = np.array([spec.tau_limit for spec in specs])
    peak_err = 0.0
    farthest = -np.inf * np.ones(len(specs))  # 每个关节沿行程方向到过的最远点（相对起点）
    saturated = 0
    max_tilt = 0.0
    wall_start = time.perf_counter()
    for tick in range(n_ticks):
        progress = smoothstep(min(1.0, (tick + 1) / move_ticks)) if interpolate else 1.0
        q_target = q_start + progress * travel
        tau = pd_torques(env, specs, q_target)
        if np.any(np.abs(tau) >= SATURATED_FRAC * limits):
            saturated += 1
        ctrl[[spec.actuator_id for spec in specs]] = tau
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(tick * env.dt, wall_start)
        q = read_angles(env, specs)
        peak_err = max(peak_err, float(np.abs(q - q_target).max()))
        farthest = np.maximum(farthest, (q - q_start) * direction)
        max_tilt = max(max_tilt, sim_link.read_tilt(env, base_body))
    # 过冲 = 冲过「最终停稳位置」的量。以目标角为基准会把段末静差也算进去
    settled = (read_angles(env, specs) - q_start) * direction
    overshoot = float((farthest - settled)[moving].max()) if np.any(moving) else 0.0
    final_err = float(np.abs(read_angles(env, specs) - q_goal).max())
    return SegmentReport(
        peak_err_deg=float(np.degrees(peak_err)),
        saturated_ticks=saturated,
        overshoot_deg=float(np.degrees(overshoot)),
        final_err_deg=float(np.degrees(final_err)),
        max_tilt_deg=float(np.degrees(max_tilt)),
    )


def log_report(label: str, report: SegmentReport) -> None:
    _logger.info(
        f"[{label}] 峰值跟踪误差 {report.peak_err_deg:.1f}°，力矩顶到上限 {report.saturated_ticks} 拍，"
        f"过冲 {report.overshoot_deg:.1f}°，段末误差 {report.final_err_deg:.1f}°，最大倾斜 {report.max_tilt_deg:.1f}°"
    )


def run_lesson(env: OrcaGymEulerEnv, base_body: str) -> int:
    """三幕演出：阶跃指令 → 轨迹插值 → 姿态序列。返回退出码（0 = 全部验证通过）。"""
    specs = resolve_leg_joints(env)
    place_at_pose(env, specs, base_body, START_POSE)
    q_goal = pose_target(specs, STEP_TARGET)
    travel = float(np.degrees(np.abs(q_goal - read_angles(env, specs)).max()))
    _logger.info(
        f"[铭牌] 起点「{START_POSE}」→ 目标「{STEP_TARGET}」：thigh "
        f"{np.degrees(POSES[START_POSE]['thigh']):+.0f}° → {np.degrees(POSES[STEP_TARGET]['thigh']):+.0f}°，calf "
        f"{np.degrees(POSES[START_POSE]['calf']):+.0f}° → {np.degrees(POSES[STEP_TARGET]['calf']):+.0f}°，"
        f"最大单关节行程 {travel:.1f}°"
    )
    all_ok = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        all_ok &= ok
        _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

    # 幕 1 阶跃指令：目标姿态一次性发出
    _logger.info(f"[幕 1 阶跃] 目标姿态第一拍就发出，观察 {STEP_SETTLE_S:.1f} s")
    step = run_segment(env, specs, base_body, q_goal, STEP_SETTLE_S, interpolate=False)
    log_report("幕 1 阶跃", step)
    check(
        "幕 1",
        step.peak_err_deg >= 0.6 * travel
        and step.saturated_ticks > 0
        and step.overshoot_deg > 5.0,
        f"峰值误差 {step.peak_err_deg:.1f}° vs 整段行程 {travel:.1f}°，"
        f"{step.saturated_ticks} 拍力矩顶在上限，过冲 {step.overshoot_deg:.1f}°，"
        f"机身最大倾斜 {step.max_tilt_deg:.1f}°——电机被要求做到做不到的事",
    )

    # 幕 2 轨迹插值：回到同一起点，同样的终点，改用平滑过渡
    place_at_pose(env, specs, base_body, START_POSE)
    _logger.info(f"[幕 2 插值] 回到起点；目标角用 {MOVE_DURATION:.1f} s 平滑过渡到同一姿态")
    interp = run_segment(env, specs, base_body, q_goal, MOVE_DURATION, interpolate=True)
    log_report("幕 2 插值", interp)
    check(
        "幕 2",
        interp.saturated_ticks == 0
        and interp.peak_err_deg < 0.5 * step.peak_err_deg
        and interp.overshoot_deg < 0.5 * step.overshoot_deg,
        f"力矩顶到上限 {interp.saturated_ticks} 拍，峰值误差 {interp.peak_err_deg:.1f}°"
        f"（阶跃时 {step.peak_err_deg:.1f}°），过冲 {interp.overshoot_deg:.1f}°（阶跃时 {step.overshoot_deg:.1f}°）"
        "——同一组电机，换一种给目标的方式就平稳了",
    )

    # 幕 3 姿态序列
    z_ref = float(sim_link.read_height(env, base_body))
    _logger.info(f"[幕 3 序列] 从「{STEP_TARGET}」（机身高度 {z_ref:.3f} m）出发：" + " → ".join(POSE_SEQUENCE))
    height_log: list[tuple[str, float]] = []  # (姿态名, 相对起始姿态的机身高度变化)
    worst_tilt = 0.0
    seq_ok = True
    for name in POSE_SEQUENCE:
        report = run_segment(env, specs, base_body, pose_target(specs, name), MOVE_DURATION, interpolate=True)
        height = float(sim_link.read_height(env, base_body))
        height_log.append((name, height - z_ref))
        worst_tilt = max(worst_tilt, report.max_tilt_deg)
        seq_ok &= report.final_err_deg < ARRIVE_TOL_DEG and report.saturated_ticks == 0
        log_report(f"幕 3 → {name}", report)
        _logger.info(f"[幕 3 → {name}] 机身高度 {height:.3f} m（相对起始姿态 {height - z_ref:+.3f} m）")
    check(
        "幕 3",
        seq_ok
        and max(abs(change) for _, change in height_log) > MIN_HEIGHT_CHANGE
        and worst_tilt < TILT_TOL_DEG,
        "机身高度变化 "
        + "、".join(f"{name} {change * 100:+.0f} cm" for name, change in height_log)
        + f"，全程最大倾斜 {worst_tilt:.1f}°（上限 {TILT_TOL_DEG:.0f}°）",
    )

    _logger.info(
        "[解释] 电机只认力矩，PD 把「目标角与实际角的差」换成力矩。目标一次跳到位，差值巨大，"
        "力矩顶满上限，关节冲过头再被拉回；把目标角沿一条平滑轨迹一点点挪过去，每一拍的差值都很小，"
        "电机从容跟进。真实机器人开机后也是这样：先有一个站得住的初始姿态，再沿轨迹在姿态之间切换。"
    )
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 35 课：机器人摆姿态（阶段 6 操作分支）")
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
    _logger.info("第 35 课：机器人摆姿态 — 姿态、轨迹插值与 PD 跟踪")
    _logger.info(
        f"  三幕：阶跃指令 {STEP_SETTLE_S:.1f} s → 轨迹插值 {MOVE_DURATION:.1f} s → "
        f"姿态序列 {' → '.join(POSE_SEQUENCE)}（每段 {MOVE_DURATION:.1f} s）"
    )
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（地面 + Go2）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    # 默认配方模式精确命中自己 spawn 的机身；自摆场景模式退回关键词首个匹配
    base_body = find_body(env, "go2_1_base" if args.default_scene else _BASE_KEYWORD)
    if base_body is None:
        _logger.error(
            "未找到机器狗机身（body 名含 base）。拖入 Go2，或加 --default-scene 运行默认配方。"
        )
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察
        return 1

    try:
        return run_lesson(env, base_body)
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
