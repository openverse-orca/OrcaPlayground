# 配套资产包介绍（新手实例库配套资产 / OrcaPlaygroundAssets）

新手课程（01–30）使用的全部教具与机器人来自同一个配套资产包 **新手实例库配套资产**（英文名 OrcaPlaygroundAssets，下文简称 OrcaPlaygroundAssets）。本文介绍包里有什么、课程用了什么、还有哪些资产可供后续课程或自组场景时浏览查阅。

- 资产平台：https://simassets.orca3d.cn/
- 订阅方式：见 [01 课 README](../../examples/euler/beginner/stage1_scene_basics/lesson_01_hello_world/README.md)（订阅后需重启 OrcaLab 才生效）
- 课程侧引用：[assets.py](../../examples/euler/beginner/_common/assets.py) 单一事实源——已切换为正式资产包云端路径（`assets/e071469a36d3c8aa/default_project/prefabs`），全部课程经此一处引用教具

## 包内容总览

| 分类 | 数量 | 资源类型 | 与已发布课程的关系 |
|---|---|---|---|
| 教学教具 | 18 个 MJCF | 物理（刚体/关节/执行器） | 01–30 课在用；car_diff/gripper 供 33/36 课起阶段 6 分支 |
| 机器人模型 | 8 个机型族 | 物理（MJCF/URDF + 网格） | ⚠ 超纲储备（见下） |
| 场景物件 | 3 件 | 美术（usdc/obj 网格）+ 物理（xml） | 储备，当前未引用 |
| 地形 | legged_gym 系列 | 物理（MJCF） | 储备，面向足式主题 |
| 纹理 | 8 套 2K PBR | 美术 | 教具共用贴图源 |

> 约定（REQUIREMENTS FR-A06）：只有视觉网格、没有刚体/碰撞配置的资产不得用于物理课程——选资产做物理实验前先确认它带物理定义。

## 教学教具（01–30 课在用）

| 教具 | 说明 | 使用课程 |
|---|---|---|
| `floor` | 5×5 m 地面 | 全部课程（01–42） |
| `cube` | 1 m 方块 | 01/04/07/09/10/11/12、14–18 |
| `cube_small` | 小方块 | 13/23/24、34、36–38、40–42 |
| `cuboid` | 长方体（带方向标记，旋转可见） | 08 |
| `sphere` | 球（半径 0.15 m） | 02/04/05/06、19–22/24 |
| `table` | 桌子（桌面顶面 0.75 m，长边沿 x） | 02/04/05/06、19–21 |
| `metal_shelf` | 金属货架 | 02 |
| `box_red` / `box_blue` | 红蓝方块对（0.3 m；spawn API 无运行时改色，以双色对替代） | 备用；box_blue 为 36 课「换物体宽度」挑战用（缩放到 0.18 m） |
| `block_arm` | 积木臂（二连杆转台臂） | 19/20/21 |
| `pendulum_passive` | 被动摆（无执行器） | 25/26 |
| `pendulum_position` | 位置伺服摆（kp=100 kv=8） | 27 |
| `wheel_velocity` | 速度伺服轮（kv=0.1） | 28 |
| `rotor_torque` | 力矩旋臂（±5 N·m） | 29/30 |
| `car_diff` | 差速小车（鸭绿车身+橙车头标；2 速度伺服轮 kv=0.02、ctrlrange ±25 rad/s + 前后滚珠；碰撞体为隐形单点球——差速运动学成立条件，见源 XML 注释） | 31–34（阶段 6 移动分支）、40–42（阶段 7）；46 规划 |
| `gripper` | 平行双指夹爪（2 位置伺服指 kp=100 kv=8，ctrl=合拢量 0–0.175 m；门型架台座——结构避让待夹物活动区，见源 XML 注释） | 36（阶段 6 操作分支，45 规划） |
| `go2` | Unitree Go2（URDF + 网格；12 个力矩电机，hip/thigh ±23.7 N·m、calf ±45.4 N·m） | 03/05/06 **仅加载观看**；35 课 PD 力矩控制摆姿态 |
| `h1` | H1 人形机器人，模型里带相机 `camera_head`（640×480、视场角 90°；装在躯干正前方、俯视 30°，标定方法见下文「相机载体」）。不加控制会倒下（约 0.3 秒后躯干明显倾斜），所以不再用作 37、38 课的相机载体 | 03 **仅加载观看** |
| `camera_stand` | 相机支架（静态三脚架 + 立杆 + 云台，不会动也不会倒；相机头是日常相机外形，网格用 sand3d 生成，源程序在 `PlayGroundAssets/camera_stand/build_camera_head.py`），自带相机 `camera_head`（640×480、视场角 90°；离地 1.74 m、朝 +x 俯视 30°） | 37/38（阶段 7） |

> 教具物理参数与课程理论数字逐位对应（例：`pendulum_position` 的 kp/kv 正是 27 课静差公式参数）。修改教具参数前请先阅读对应课程 README，避免破坏"实测命中理论"的教学验证链。

## 外部订阅包资产（不在 OrcaPlaygroundAssets 包里）

> 新手课程新增的资产应仅限于 OrcaPlaygroundAssets 包。下表的鸭子是现有课程中的例外，是否保留待定。37、38 课原先使用的 G1 相机机器人 `g1_omnipicker_usda` 属于单独的 G1 Omnipicker 包，已改为本仓库自带的相机载体（`camera_stand`，见下文「相机载体」）。

| 资产 | 说明 | 元数据 | 使用课程 |
|---|---|---|---|
| `robot_allcollisions`（microduck 鸭子） | 14 自由度鸭子形机器人（两腿 10 + 脖子头 4）。**不在 OrcaPlaygroundAssets 包里**，需在资产库另行订阅 `robot_allcollisions_colour` 并同步资产 | 实际路径 `assets/cb9b36b102080fdd/default_project/prefabs/robot_allcollisions_usda`；关节序与 home 姿态见 36 课 `run.py` 的 `DUCK_JOINT_NAMES` / `DUCK_HOME_POSE`；关节执行器 14 个（位置伺服；增益在导入后变为 kp=1、kv=0，与模型文件里的 kp=50 不一致）；传感器在导入后保留，但引擎里的传感器名带 actor 前缀（如 `duck_1_imu_ang_vel`）：陀螺仪 `imu_ang_vel`、姿态 `orientation`、加速度计 `imu_accel`；对应课程 39 | 39 |

## 相机载体（37、38 课）

37、38 课用静态教具 `camera_stand`（相机支架）作相机载体。原先用 H1，但 H1
不加控制约 0.3 秒就会倒下，拍照只能挤在开场；换成不会倒的支架后，拍照时刻
不再受限制。

- **安装位置**：`camera_head` 在支架的横臂上，支架位于原点、朝 +x 时相机
  离地 1.74 m、朝前下方俯视 30°，画面正立，左下角露出支架落在地面上的影子
- **朝向写法**：`<camera>` 的 `quat` 按导入器的实际读取方式标定，**不是 MuJoCo 标准写法**（2026-12-10 实测：导入器只读取相机的 `quat` 属性，`xyaxes`、`zaxis`、`axisangle` 均被忽略；四个数按 x y z w 的顺序写入旋转矩阵；引擎把矩阵的行依次当作画面的右、前、上方向）。所以 `quat="-0.183013 0.183013 -0.683013 0.683013"` 对应俯视 30°，不要按 MuJoCo 的 w x y z 语义去改它
- **位姿标记点**：相机自身没有位姿查询接口，所以在同一位置放了同朝向的标记点 `camera_head_frame`（标准 w x y z 写法，x 向右、y 向上、z 向后），课程用 `_common/camera_link.py` 的 `camera_pose` 读取相机位置和视线方向
- **课程适配**：深度流读出的是沿相机视线方向的距离，须经 `depth_meters` 换算成米（含灰度范围还原）；约 0.78 m 以内读不出，读数按档位跳变（1.2 m 附近一档约 0.06 m、2 m 附近约 0.09 m）
- **上架（待用户上传）**：源文件是仓库里的 `camera_stand.xml`，尚未上架。上架前课程经 `_common/assets.py` 的 `CAMERA_STAND` 使用 **OrcaLab 本地导入**的资产（路径 `assets/345a60e1cced/prefabs/camera_stand_usda`，与 car_diff/gripper 的过渡期做法相同）。上传资产由用户完成，顺序是「本地导入自测 → 提交代码 → 用户上传」；上架并同步后把 `CAMERA_STAND` 切回 `f"{_PREFIX}/camera_stand_usda"`
- **H1 上的相机**：`h1.xml` 源文件里加的相机和标记点仍然保留（课程已不再引用）。这份改动尚未上架，是否随包发布待定

## 机器人模型（⚠ 超出已发布课程范围）

**01–30 课不涉及下列模型的控制。** 阶段 6 起 Go2 在 35 课由 PD 力矩控制驱动关节；h1 及其余模型在已发布课程里仍只是场景摆设"加载观看"（h1 模型自带的相机见上文「相机载体」）。其余模型的完整控制属于规划中的后续阶段，下列模型为其储备，现阶段标注为超纲内容：

| 机型 | 类型 | 备注 |
|---|---|---|
| Unitree Go2 | 四足机器狗 | 已在 03/05/06 课亮相 |
| G1（29 DoF） | 人形机器人 | MJCF + config |
| DeepRobotics Lite3 | 四足机器狗 | URDF + MJCF + STL |
| OpenLoong | 人形机器人 | 含 Robotiq 2F-85 夹爪 + 移动底盘（带操作能力） |
| RealMan RM65B / RM75B | 六/七轴协作机械臂 | |
| XBot-L | 人形机器人 | 54 body MJCF |
| zqsa01 | 腿式平台 | SolidWorks 导出 URDF |
| Hummer H2 | 车辆模型 | body/wheel usdc + MJCF |

## 场景物件与地形（美术 + 物理储备）

以下资产当前课程主线未引用，供后续课程、用户自组场景（层 3 倡导路径）或浏览查阅：

- **场景物件**：Cart_Basket（手推车篮）、Cup_of_Coffee（咖啡杯）、Office_Desk_7_MB（办公桌）——各含 usdc（美术呈现）+ xml（物理定义）+ obj（网格）三套格式
- **地形**：legged_gym 系列地形 MJCF（10° 坡面、低/高台阶、brics 等）+ height_map_helper——面向足式机器人运动主题（阶段 6+ / 选修）
- **纹理**：Metal009 / Metal044A / Metal044B / Plastic006 / Plastic010 / Plastic013A / oak_veneer_01 / wood_table_worn 共 8 套 2K PBR 纹理（Color / Normal / Roughness / Metalness）+ transparent_red.png——教具与机器人模型的共用贴图源

## 维护提醒

- 教具 XML 源在 OrcaPlayground 仓库 `examples/euler/beginner/assets/PlayGroundAssets/`（课程运行时单一事实源）；包制作源在本机 `OrcaPlaygroundAssets/` 目录——修改教具后需双侧同步、上架新版本并同步订阅端（重启 OrcaLab）
- robots/ 各模型的"超纲"标注是快照：阶段 6 开课后需更新本文使用状态
