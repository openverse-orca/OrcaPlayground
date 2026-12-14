"""阶段 1–7 全资产审阅场景 — 10 倍大地面 + 全部教具一次摆齐供视口检视。

审阅工具（非课程）：只摆场不仿真。地面用 spawn 缩放 10 倍临时放大
（5×5 → 50×50 m）——不修改任何资产文件；其余 18 个教具的摆放高度与
姿态逐项取自各课已验证的默认配方（z 值注释标明出处）。

摆完即退出（关闭连接不清场，资产留在视口）——配色/造型有要调整的，
在视口里看清后回仓库改源 XML，再走「本地导入 → 重启」流程。

用法:
    python tools/review_assets.py

注意: 先重启 OrcaLab 使最新本地资产包生效（后导入的 PAK 优先）；
H1 无控制会缓缓倒下、摆锤摆动后停垂——均属正常物理，不是摆错。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from orca_gym.log.orca_log import get_orca_logger

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 脚本方式运行时 sys.path[0] 是 tools/，仓库根需自举（与 smoke_test_lessons.py 同款）
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.euler.beginner._common.assets import (
    BALL,
    BLOCK_ARM,
    BOX_BLUE,
    CAMERA_STAND,
    CAR_DIFF,
    CUBE,
    CUBE_SMALL,
    CUBOID,
    DUCK,
    FLOOR,
    GO2,
    GRIPPER,
    H1,
    PENDULUM,
    PENDULUM_POS,
    ROTOR_TORQUE,
    SHELF,
    TABLE,
    WHEEL_VEL,
)
from examples.euler.beginner._common.scene_recipe import (
    FLOOR_Z_OFFSET,
    ActorSpec,
    clear_scene,
    setup_console_logging,
    spawn_recipe,
)

_logger = get_orca_logger()

# 两排 4 m 间距铺开（第一排 y=0、第二排 y=5）；z 值逐项取自课程已验证配方
SPECS: list[ActorSpec] = [
    # 10 倍大地面（spawn 缩放，不改资产）：50×50 m，顶面仍在 z=0.01
    ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET), scale=10.0),
    # —— 第一排：阶段 1–4 基础物体与教具 ——
    ActorSpec(name="cube", asset_path=CUBE, position=(-16.0, 0.0, 0.52)),  # 01 课静置 0.5 + 2 cm 落差
    ActorSpec(name="cube_small", asset_path=CUBE_SMALL, position=(-12.0, 0.0, 0.06)),  # 34/40 课路标静置高
    ActorSpec(name="box_blue", asset_path=BOX_BLUE, position=(-8.0, 0.0, 0.005)),  # 37/38 课底面贴地
    ActorSpec(name="cuboid", asset_path=CUBOID, position=(-4.0, 0.0, 0.1), rotation_xyz_deg=(0.0, 0.0, 45.0)),  # 08 课
    ActorSpec(name="ball", asset_path=BALL, position=(0.0, 0.0, 0.16)),  # 24 课 0.01 + 半径 0.15
    ActorSpec(name="table", asset_path=TABLE, position=(4.0, 0.0, FLOOR_Z_OFFSET)),  # 02 课贴地
    ActorSpec(name="shelf", asset_path=SHELF, position=(8.0, 0.0, FLOOR_Z_OFFSET)),  # 02 课贴地
    ActorSpec(name="block_arm", asset_path=BLOCK_ARM, position=(12.0, 0.0, 0.02)),  # 原点=底盘底面（19–21 课桌上 0.75，此处落地）
    ActorSpec(name="duck", asset_path=DUCK, position=(16.0, 0.0, 0.0)),  # 39 课
    # —— 第二排：阶段 5–7 关节教具与机器人 ——
    ActorSpec(name="pendulum_passive", asset_path=PENDULUM, position=(-14.0, 5.0, 1.5)),  # 25/26 课悬挂点
    ActorSpec(name="pendulum_position", asset_path=PENDULUM_POS, position=(-10.0, 5.0, 1.5)),  # 27 课
    ActorSpec(name="wheel_velocity", asset_path=WHEEL_VEL, position=(-6.0, 5.0, 0.4)),  # 28 课轴心高（矮支架托起：脚板底 -0.39，spawn 0.4 坐实地面 0.01）
    ActorSpec(name="rotor_torque", asset_path=ROTOR_TORQUE, position=(-2.0, 5.0, 0.5)),  # 29/30 课轴心高（支柱悬浮属设计）
    ActorSpec(name="car_diff", asset_path=CAR_DIFF, position=(2.0, 5.0, 0.065)),  # car.py CAR_SPAWN_Z
    ActorSpec(name="gripper", asset_path=GRIPPER, position=(6.0, 5.0, 0.012)),  # 36 课
    ActorSpec(name="camera_stand", asset_path=CAMERA_STAND, position=(10.0, 5.0, 0.0)),  # 37/38 课
    ActorSpec(name="go2", asset_path=GO2, position=(14.0, 5.0, 0.02)),  # 35 课脚底离地 4 mm
    ActorSpec(name="h1", asset_path=H1, position=(18.0, 5.0, 0.0)),  # 03 课
]


def main() -> int:
    parser = argparse.ArgumentParser(description="阶段 1–7 全资产审阅场景（10 倍地面 + 全教具）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    args = parser.parse_args()

    setup_console_logging()
    _logger.info("=" * 60)
    _logger.info(f"全资产审阅场景：{len(SPECS) - 1} 个教具 + 10 倍大地面（50×50 m，spawn 缩放）")
    _logger.info("两排 4 m 间距（y=0 / y=5），摆放取自各课已验证配方")
    _logger.info("=" * 60)

    clear_scene(args.addr)
    scene = spawn_recipe(args.addr, SPECS)
    # 摆完即退：只关连接不清场，资产留在视口供检视（同各课「课后观察」语义）
    scene.close(auto_restore=False)
    _logger.info("审阅场景已就绪——请在 OrcaLab 视口检视（H1 会缓缓倒下、摆锤摆动后停垂，均属正常）")
    return 0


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
