"""第 39 课：读传感器 — 机器人「看到的自己」。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，按关键词发现
鸭子（body 名含 trunk_base）；没有就加 --default-scene 兜底。

本课新知识：**传感器与观测向量**。
    机器人身上装着传感器，每个传感器每时每刻给出几个数。把某一时刻
    所有相关的数排成一串，就是机器人「看到的自己」——观测向量。

    鸭子身上有三种传感器（都在躯干里，相当于手机里的 IMU）：
        陀螺仪   imu_ang_vel   躯干的角速度（rad/s）
        姿态     orientation   躯干的姿态四元数（wxyz）
        加速度计 imu_accel     躯干感受到的加速度（m/s²）

    三幕演出：
    幕 1 陀螺仪——松手让鸭子倒下：倒的时候读数很大，静止后回到 0。
        它只说「此刻转不转」，不说「正不正」
    幕 2 投影重力——把姿态四元数变成一个看得懂的方向：「正下方」在
        机器人自己坐标系里指向哪。直立时是 (0, 0, −1)，躺下后重力
        指向机身的侧面。机器人没有 GPS 和视觉时，就靠它知道自己歪没歪
    幕 3 观测向量——把四块读数拼成 34 个数：陀螺仪 3 + 投影重力 3 +
        关节偏差 14 + 关节速度 14。鸭子的策略每次决策，看的就是这串数

本课只做「看」（简单版）。用这串数做决策的是学出来的策略，完整版见
README「完整版」一节。

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_39_read_sensor.run --default-scene

验证点（默认配方）:
    1. 开场：鸭子直立，投影重力 ≈ (0, 0, −1)
    2. 幕 1：倒下过程中陀螺仪读数明显非零；静止后回到 0 附近
    3. 幕 2：投影重力与「正下方」的夹角 = 机身实测倾斜角（两种算法对照）
    4. 幕 3：观测向量 34 维，四块读数依次是陀螺仪、投影重力、关节偏差、
       关节速度
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import DUCK, FLOOR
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

_ACTOR = "duck_1"
_BASE_KEYWORD = "trunk_base"  # 鸭子躯干 body 关键词（默认配方为 duck_1_trunk_base）

# ======================= 配方区（改这里） =======================
# 鸭子落地时的侧倾角（度，绕机身 x 轴）：0 = 直立；小挑战改成 90（侧躺）
SPAWN_ROLL_DEG: float = 0.0
OBSERVE_S: float = 2.5  # 观察时长（秒）
# 判定参数
GRAVITY_CROSS_TOL_DEG: float = 2.0  # 投影重力算出的倾角与机身倾斜角的允许差（度）
GYRO_STILL_TOL: float = 0.1  # rad/s：静止后陀螺仪读数的上限
JOINT_DEV_TOL_DEG: float = 20.0  # 关节偏差上限（度）：关节伺服把关节拉在 home 附近
ACCEL_CROSS_TOL: float = 1.5  # m/s²：加速度计读数与 −9.8 × 投影重力的逐分量最大差
# ================================================================

# 传感器名 = actor 名 + 模型里的传感器名。引擎里传感器名带 actor 前缀，
# 且没有列出全部传感器的接口——名字要从机器人的模型文件里查
GYRO_SENSOR = "imu_ang_vel"  # 陀螺仪：躯干角速度（rad/s）
ORIENTATION_SENSOR = "orientation"  # 姿态四元数（wxyz）
ACCEL_SENSOR = "imu_accel"  # 加速度计（m/s²）

# 14 个关节的顺序与 home 姿态（弧度）：与鸭子策略使用的观测约定一致
DUCK_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)  # fmt: skip
DUCK_HOME_POSE: tuple[float, ...] = (
    0, -0.08726646259971647, -0.457924, -0.004940, 0.452984,
    0.3490658503988659, 0.3490658503988659, 0, 0,
    0, 0.08726646259971647, 0.457924, 0.004940, -0.452984,
)  # fmt: skip
GRAVITY = np.array([0.0, 0.0, -1.0])  # 世界系里「正下方」的单位向量


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 鸭子（按配方区的侧倾角摆放）。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(
            name=_ACTOR,
            asset_path=DUCK,
            position=(0.0, 0.0, 0.0),
            rotation_xyz_deg=(SPAWN_ROLL_DEG, 0.0, 0.0),
        ),
    ]


def sensor_name(actor: str, sensor: str) -> str:
    """引擎里的传感器全名：actor 名 + 模型里的传感器名。"""
    return f"{actor}_{sensor}"


def read_sensors(env: OrcaGymEulerEnv, actor: str) -> dict[str, np.ndarray]:
    """读鸭子的三种传感器，返回 {传感器全名: 读数}。

    读数是引擎最近一次计算的结果——每一步仿真之后读一次即可。
    """
    names = [sensor_name(actor, name) for name in (GYRO_SENSOR, ORIENTATION_SENSOR, ACCEL_SENSOR)]
    try:
        return env.query_sensor_data(names)
    except KeyError as exc:
        raise RuntimeError(
            f"场景里的机器人没有传感器 {exc}。本课需要鸭子（订阅 robot_allcollisions_colour 并同步资产），"
            "或加 --default-scene 运行默认配方。"
        ) from exc


def quat_apply_inverse(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """把世界系向量转到机体系：用姿态四元数 q（wxyz）的逆旋转 vector。"""
    w, xyz = quat[0], quat[1:4]
    t = 2.0 * np.cross(xyz, vector)
    return vector - w * t + np.cross(xyz, t)


def gravity_tilt_deg(gravity: np.ndarray) -> float:
    """投影重力与「正下方」的夹角（度）：0 表示直立，90 表示完全躺平。"""
    return float(np.degrees(np.arccos(np.clip(-gravity[2], -1.0, 1.0))))


def resolve_joints(env: OrcaGymEulerEnv) -> list[tuple[int, int, int]]:
    """按 DUCK_JOINT_NAMES 顺序解析关节，返回 (执行器下标, qpos 下标, qvel 下标)。

    执行器铭牌里写着它驱动哪个关节（JointName），不假定 14 个关节的排列顺序。
    """
    actuators = env.model.get_actuator_dict()
    joints = env.model.get_joint_dict()
    resolved: list[tuple[int, int, int]] = []
    for name in DUCK_JOINT_NAMES:
        actuator = next(
            (info for info in actuators.values() if str(info["JointName"]).endswith(f"_{name}")), None
        )
        if actuator is None:
            raise RuntimeError(f"场景里的机器人没有关节 {name}——本课需要鸭子，或加 --default-scene。")
        joint = joints[str(actuator["JointName"])]
        resolved.append((int(actuator["ActuatorId"]), int(joint["QposIdxStart"]), int(joint["QvelIdxStart"])))
    return resolved


def read_observation(env: OrcaGymEulerEnv, actor: str, joints: list[tuple[int, int, int]]) -> np.ndarray:
    """鸭子「看到的自己」：观测向量的前 34 维。

    陀螺仪直接取传感器读数；投影重力由姿态传感器算出；关节偏差 = 关节角 −
    home 姿态；关节速度取各关节的速度读数。
    """
    sensors = read_sensors(env, actor)
    gyro = np.asarray(sensors[sensor_name(actor, GYRO_SENSOR)], dtype=float)
    quat = np.asarray(sensors[sensor_name(actor, ORIENTATION_SENSOR)], dtype=float)
    gravity = quat_apply_inverse(quat, GRAVITY)
    qpos = np.asarray(env.data.qpos)
    qvel = np.asarray(env.data.qvel)
    joint_pos = np.array([qpos[q] - home for (_, q, _), home in zip(joints, DUCK_HOME_POSE, strict=True)])
    joint_vel = np.array([qvel[v] for (_, _, v) in joints])
    return np.concatenate([gyro, gravity, joint_pos, joint_vel])


def log_reading(env: OrcaGymEulerEnv, actor: str, base_body: str, obs: np.ndarray, t: float) -> None:
    """打印一拍读数：三块传感器读数加机身实测倾斜。"""
    sensors = read_sensors(env, actor)
    accel = np.asarray(sensors[sensor_name(actor, ACCEL_SENSOR)])
    tilt = float(np.degrees(sim_link.read_tilt(env, base_body)))
    _logger.info(
        f"[读数] t={t:3.1f}s 陀螺仪 {np.round(obs[0:3], 2)} rad/s 投影重力 {np.round(obs[3:6], 3)}"
        f" 加速度计 {np.round(accel, 1)} m/s² 躯干倾斜 {tilt:5.1f}°"
    )


def run_lesson(env: OrcaGymEulerEnv, base_body: str, actor: str) -> int:
    """三幕：陀螺仪 → 投影重力 → 观测向量。返回退出码（0 = 全部验证通过）。"""
    joints = resolve_joints(env)
    all_ok = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        all_ok &= ok
        _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

    _logger.info(
        f"[铭牌] 传感器    : {sensor_name(actor, GYRO_SENSOR)}（陀螺仪）、"
        f"{sensor_name(actor, ORIENTATION_SENSOR)}（姿态）、{sensor_name(actor, ACCEL_SENSOR)}（加速度计）"
    )
    _logger.info("[铭牌] 读法      : env.query_sensor_data([传感器全名])——传感器名 = actor 名 + 模型里的名字")

    # 开场读数：还没开始仿真，鸭子保持摆放时的姿态
    obs = read_observation(env, actor, joints)
    log_reading(env, actor, base_body, obs, 0.0)
    tilt_now = gravity_tilt_deg(obs[3:6])
    check(
        "开场",
        abs(tilt_now - abs(SPAWN_ROLL_DEG)) < GRAVITY_CROSS_TOL_DEG,
        f"投影重力 {np.round(obs[3:6], 3)}，与正下方夹角 {tilt_now:.1f}°"
        f"（摆放侧倾 {SPAWN_ROLL_DEG:.0f}°）",
    )

    # 幕 1、2：松手，让鸭子在重力下运动，逐拍读传感器
    ctrl = np.zeros(env.model.nu)
    for (actuator_id, _, _), home in zip(joints, DUCK_HOME_POSE, strict=True):
        ctrl[actuator_id] = home  # 关节伺服把 14 个关节拉向 home 姿态
    n_frames = int(round(OBSERVE_S / env.dt))
    report_every = max(1, int(round(0.5 / env.dt)))
    peak_gyro = 0.0
    wall_start = time.perf_counter()  # 节拍锚点必须在循环外取一次
    for frame in range(1, n_frames + 1):
        env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        env.render()
        sim_link.pace(frame * env.dt, wall_start)
        obs = read_observation(env, actor, joints)
        peak_gyro = max(peak_gyro, float(np.linalg.norm(obs[0:3])))
        if frame % report_every == 0:
            log_reading(env, actor, base_body, obs, frame * env.dt)

    final_gyro = float(np.linalg.norm(obs[0:3]))
    check(
        "幕 1 陀螺仪",
        peak_gyro > GYRO_STILL_TOL and final_gyro < GYRO_STILL_TOL,
        f"运动过程中峰值角速度 {peak_gyro:.2f} rad/s，静止后 {final_gyro:.3f} rad/s"
        f"（< {GYRO_STILL_TOL}）——陀螺仪只说「此刻转不转」",
    )
    gravity_tilt = gravity_tilt_deg(obs[3:6])
    state_tilt = float(np.degrees(sim_link.read_tilt(env, base_body)))
    check(
        "幕 2 投影重力",
        abs(gravity_tilt - state_tilt) < GRAVITY_CROSS_TOL_DEG,
        f"投影重力 {np.round(obs[3:6], 3)} → 与正下方夹角 {gravity_tilt:.1f}°，"
        f"机身实测倾斜 {state_tilt:.1f}°（两种算法互相对照）",
    )
    # 静止时地面（或身体）撑着机器人，加速度计读到的是支撑力的反作用：
    # 数值上约为 −9.8 × 投影重力。两种传感器互相对照
    accel = np.asarray(read_sensors(env, actor)[sensor_name(actor, ACCEL_SENSOR)], dtype=float)
    accel_diff = float(np.abs(accel + 9.8 * obs[3:6]).max())
    check(
        "幕 2 加速度计",
        accel_diff < ACCEL_CROSS_TOL,
        f"加速度计 {np.round(accel, 1)} m/s² vs −9.8 × 投影重力 = {np.round(-9.8 * obs[3:6], 1)}"
        f"（逐分量最大差 {accel_diff:.1f}）",
    )
    max_dev = float(np.degrees(np.abs(obs[6:20]).max()))
    check(
        "幕 3 观测向量",
        obs.shape == (34,) and max_dev < JOINT_DEV_TOL_DEG,
        f"{obs.shape[0]} 维 = 陀螺仪 3 + 投影重力 3 + 关节偏差 14 + 关节速度 14；"
        f"最大关节偏差 {max_dev:.1f}°",
    )
    _logger.info("[观测向量] 前 10 维：" + " ".join(f"{value:+.2f}" for value in obs[:10]))
    _logger.info(
        "[解释] 静止后陀螺仪读数是 0，机器人却已经躺下：只有把姿态变成投影重力，"
        "才知道自己歪了。两块读数合在一起，才是机器人「看到的自己」。"
    )
    _logger.info(
        "[完整版] 本课只做「看」。鸭子的策略用这串观测向量决定下一步的关节目标——"
        "完整版（行走、踢球等策略）见 README「完整版」一节的公开仓库链接。"
    )
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 39 课：读传感器（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，地面 + 鸭子）；不指定则使用你自己的场景",
    )
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 39 课：读传感器 — 机器人「看到的自己」")
    _logger.info(f"  三幕：陀螺仪 → 投影重力 → 观测向量；观察时长 {OBSERVE_S:.1f} s")
    _logger.info("=" * 60)

    scene = None
    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（地面 + 鸭子）")
        clear_scene(args.addr)
        scene = spawn_recipe(args.addr, build_default_recipe())

    env = sim_link.connect_simulation_env(args.addr)
    base_body = find_body(env, f"{_ACTOR}_{_BASE_KEYWORD}" if args.default_scene else _BASE_KEYWORD)
    if base_body is None:
        _logger.error(
            "未找到鸭子（body 名含 trunk_base）。拖入鸭子（需订阅 robot_allcollisions_colour），"
            "或加 --default-scene 运行默认配方。"
        )
        env.close()
        if scene is not None:
            scene.close(auto_restore=False)  # 只关连接不清场，资产留在视口供课后观察
        return 1
    # actor 名 = 躯干 body 名去掉「_trunk_base」
    actor = base_body[: -len(_BASE_KEYWORD) - 1]
    try:
        return run_lesson(env, base_body, actor)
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
