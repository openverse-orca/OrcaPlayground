"""教学资产路径 — 初学者课程（beginner）共用的 spawnable 资产清单。

全部课程从本模块引用资产路径（单一事实源）：资产正式上传资产库后，
只需在此切换为云端正式包地址，无需逐课修改。
"""

from __future__ import annotations

_PREFIX = "assets/e071469a36d3c8aa/default_project/prefabs"

# 地面与基础物体
FLOOR = f"{_PREFIX}/floor_usda"  # 5×5 m 地面
CUBE = f"{_PREFIX}/cube_usda"  # 1 m 方块（body 中心静置高约 0.5 m）
CUBE_SMALL = f"{_PREFIX}/cube_small_usda"  # 小方块（0.1 m；13/23/24/34 课）
BOX_BLUE = f"{_PREFIX}/box_blue_usda"  # 蓝色方块（0.3 m；36 课「换物体宽度」挑战缩放到 0.18 m 用）
CUBOID = f"{_PREFIX}/cuboid_usda"  # 长方体（08 课旋转演示用）
BALL = f"{_PREFIX}/sphere_usda"  # 球（半径 0.15 m）
TABLE = f"{_PREFIX}/table_usda"  # 桌子（桌面顶面 0.75 m，长边沿 x）
SHELF = f"{_PREFIX}/metal_shelf_usda"  # 金属货架

# 教具（阶段 4 桌前操作）
BLOCK_ARM = f"{_PREFIX}/block_arm_usda"  # 积木臂（二连杆转台臂，横梁中心高于底盘底面 0.15 m）

# 教具（阶段 5 关节控制；源 XML 在 assets/PlayGroundAssets/，
# 已上架正式资产包 OrcaPlaygroundAssets——新手实例库配套资产）
PENDULUM = f"{_PREFIX}/pendulum_passive_usda"    # 被动摆（25/26 课，无执行器）
PENDULUM_POS = f"{_PREFIX}/pendulum_position_usda"  # 位置伺服摆（27 课，kp=100 kv=8）
WHEEL_VEL = f"{_PREFIX}/wheel_velocity_usda"     # 速度伺服轮（28 课，kv=0.1）
ROTOR_TORQUE = f"{_PREFIX}/rotor_torque_usda"    # 力矩旋臂（29/30 课，gear=1）

# 教具（阶段 6 移动分支；源 XML 同上）
# ⚠ 过渡期：本地导入测试路径（OrcaLab 本地导入注册于 345a60e1cced 包）；
# car_diff/gripper 上架正式资产包后，切回云端路径：
#   f"{_PREFIX}/car_diff_usda" / f"{_PREFIX}/gripper_usda"
_CAR_LOCAL = "assets/345a60e1cced/prefabs"
CAR_DIFF = f"{_CAR_LOCAL}/car_diff_usda"  # 差速小车（33 课起：2 速度伺服轮 + 滚珠）

# 教具（阶段 6 操作分支；源 XML 同上——同属本地导入过渡期，见上注）
GRIPPER = f"{_CAR_LOCAL}/gripper_usda"  # 平行双指夹爪（36 课起：2 位置伺服指 + 门型架台座）

# 机器人
GO2 = f"{_PREFIX}/go2_usda"  # go2 机器狗
H1 = f"{_PREFIX}/h1_usda"  # h1 人形机器人
# 教具（阶段 7 相机载体；源 XML 同上——同属本地导入过渡期，见上注）
# 相机支架：静态三脚架 + 立杆，相机 camera_head 在离地 1.74 m 处朝 +x 俯视 30°。
# 37/38 课原先用 H1 作相机载体，但 H1 不加控制会倒下，拍照只能挤在开场 0.3 秒内；
# 换成不会倒的支架后，拍照时刻不再受限制。
# ⚠ 过渡期：尚未上架，先用 OrcaLab 本地导入的资产（注册于 345a60e1cced 包，
# 导入源文件是本仓库的 PlayGroundAssets/camera_stand.xml）；上架正式资产包并
# 同步后，切回 f"{_PREFIX}/camera_stand_usda"
CAMERA_STAND = f"{_CAR_LOCAL}/camera_stand_usda"
# microduck 鸭子（14 关节）：不在 OrcaPlaygroundAssets 包里，需另行订阅 robot_allcollisions_colour
_DUCK_PREFIX = "assets/cb9b36b102080fdd/default_project/prefabs"
DUCK = f"{_DUCK_PREFIX}/robot_allcollisions_usda"  # 鸭子（39 课「读传感器」用）
