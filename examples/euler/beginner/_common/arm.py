"""积木臂教具助手 — 阶段 4 臂课（19/20/21）共用的铭牌数与关节解析。

第 19 课引入（本次整改收口）：三课逐字重复的积木臂铭牌常量、肩/肘
关节解析与肘→推球头几何收到这里（同 car.py 先例——铭牌常量集中
共享，避免各课各抄一份硬编码）。教学主题全部留在各课源码内：19 课
的钳位驱动与 v=ωr 测量、20 课的 IK 解算、21 课的臂推/直推对比。
"""

from __future__ import annotations

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv

from examples.euler.beginner._common import sim_link

# 发现关键字（arm_base 的子 body 约定：..._shoulder / ..._elbow）
ARM_KEYWORD = "arm_base"  # 积木臂底座 body（arm_1_arm_base / 自拖实例均含）
BALL_KEYWORD = "sphere"  # 球资产内部名（..._sphere）——臂推球的发现关键字

# 场景铭牌（table_usda / block_arm.xml 约定，勿随意改——改资产先改 XML）
TABLE_TOP: float = 0.75  # 桌面顶高（臂课桌前操作，长边沿 x）
ARM_CENTER_HEIGHT: float = 0.15  # 横梁中心高于底盘底面（两球等高平推）

# 连杆几何（block_arm.xml 源头约定）
UPPER_LEN: float = 0.20  # 肩→肘（上臂梁，L1）
FOREARM_LEN: float = 0.185  # 肘→推球头中心（前臂梁，L2；沿肘 body 局部 +y 伸出）
TIP_RADIUS: float = 0.385  # 转轴→推球头中心（= UPPER_LEN + FOREARM_LEN；19/21 课 ω·r 的 r）
SHOULDER_RANGE_DEG: float = 110.0  # 肩关节限位（±，20 课解算校验用）
ELBOW_RANGE_DEG: float = 130.0  # 肘关节限位（±）


def resolve_arm_joints(
    env: OrcaGymEulerEnv, arm_base_name: str
) -> tuple[tuple[str | None, int, int], tuple[str | None, int, int]]:
    """解析肩/肘铰链关节，返回 (肩三元组, 肘三元组)——各为 (关节名, qpos 地址, dof 地址)。

    第 19/20/21 课逐字重复后上收（同 car.resolve_car_servos 先例）。
    失败语义与 sim_link.resolve_hinge_joint 一致：(None, -1, -1)——
    肩失败按资产不对处理（课内报错退出）；肘失败返回 None 三元组，
    自有臂可能无肘，课程据此决定是否钳定（19/21 课）。
    """
    shoulder_name = arm_base_name.replace(ARM_KEYWORD, "shoulder")
    elbow_name = arm_base_name.replace(ARM_KEYWORD, "elbow")
    return sim_link.resolve_hinge_joint(env, shoulder_name), sim_link.resolve_hinge_joint(env, elbow_name)


def elbow_tip_pos(env: OrcaGymEulerEnv, elbow_name: str) -> np.ndarray:
    """推球头中心的世界坐标 (3,)：肘 body 位置 + 前臂方向伸出 FOREARM_LEN。

    前臂沿肘 body 的局部 +y 伸出（XML 约定），xmat 第 2 列即局部 +y
    在世界的方向（(9,) 行优先 reshape 后取列）。19 课的梁端测点与
    20 课的末端实测共用这一点。
    """
    elbow_pos = np.asarray(env.data.body_xpos(elbow_name)).copy()
    xmat = np.asarray(env.data.body_xmat(elbow_name)).reshape(3, 3).copy()
    return elbow_pos + FOREARM_LEN * xmat[:, 1]
