"""差速小车教具助手 — 移动分支（31–34/46）共用的小车 spawn 与伺服解析。

第 31 课引入：31/32/33/34 四课逐字重复后收口到这里（同 sim_link 的
resolve_hinge_joint 在 19 课的引入先例）。教具是 car_diff（源 XML 见
assets/PlayGroundAssets/，铭牌：2 速度伺服轮 kv=0.02、ctrlrange ±25
rad/s、ctrl=目标轮速；差速换算公式 ω=(vx∓ωz·b/2)/r 是各课的教学
内核，仍留在课内正文——共享层只放"找到车、找到电机"这类杂务）。
"""

from __future__ import annotations

from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common.assets import CAR_DIFF, FLOOR
from examples.euler.beginner._common.scene_recipe import (
    FLOOR_Z_OFFSET,
    ActorSpec,
)

_logger = get_orca_logger()

# 底盘中心落位（轮底贴地：地面 0.01 + 轮半径 0.05 + 0.005 落地余量）
CAR_SPAWN_Z: float = 0.065

# 伺服铭牌名（spawn 后带 actor 前缀，按子串匹配兼容两种场景）
_SERVO_L = "wheel_left_servo"
_SERVO_R = "wheel_right_servo"

# 小车几何（与 car_diff 教具铭牌一致）：轮半径 r、半轮距 b/2
WHEEL_R: float = 0.05
HALF_TRACK: float = 0.125


def build_car_recipe(*, car_pos: tuple[float, float] = (0.0, 0.0)) -> list[ActorSpec]:
    """默认配方兜底：地面 + 差速小车（轮底贴地摆放）。

    car_pos 是底盘中心的水平落位（地面 5×5 m，原点在中心）——长行程
    课程（31 直行）把车挪到出发角，免得开出地面。
    """
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(
            name="car_1",
            asset_path=CAR_DIFF,
            position=(car_pos[0], car_pos[1], CAR_SPAWN_Z),
        ),
    ]


def resolve_car_servos(env: OrcaGymEulerEnv) -> tuple[int, int]:
    """解析左右轮速度伺服的 ctrl 下标（场景无关：按铭牌名子串匹配）。

    缺任一轮伺服时给出指引并 SystemExit(1)——移动分支各课的统一入口。
    """
    i_left = i_right = None
    for name, info in env.model.get_actuator_dict().items():
        if _SERVO_L in name:
            i_left = int(info["ActuatorId"])
        elif _SERVO_R in name:
            i_right = int(info["ActuatorId"])
    if i_left is None or i_right is None:
        _logger.error(
            f"场景里没有左右轮伺服（找 {_SERVO_L}/{_SERVO_R}）。"
            "拖入差速小车 car_diff，或加 --default-scene 运行默认配方"
            "（资产包需含 car_diff，见 README「准备」）。"
        )
        raise SystemExit(1)
    return i_left, i_right
