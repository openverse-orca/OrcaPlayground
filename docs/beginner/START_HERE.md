# START_HERE — 新手村导航

> 本页由 `tools/gen_course_nav.py` 从各课 `example.yaml` **自动生成**
> （单一数据源，勿手工编辑）。改了课程元数据后重新运行生成器。

会一点 Python 但没碰过机器人仿真？从这里出发：42 节课（01–42 已交付、
43–48 规划中）带你从往场景里放一个方块，走到让机器人为你动起来。

## 第一步：跑起第一课

环境与资产按下面「安装」备好后，一条命令开始：

```bash
python -m examples.euler.beginner.stage1_scene_basics.lesson_01_hello_world.run
```

终端出现「场景已就绪」、视口出现地面和方块——恭喜，链路全通（预期效果：OrcaLab 视口出现地面与一个方块，终端显示连接与 spawn 成功）。
之后每课只是换一个模块名运行。

## 安装（从零到跑起第一课）

1. 拿到本仓库源码：`git clone https://github.com/openverse-orca/OrcaPlayground.git`
   （源码包直接可读可改，不装进 site-packages）
2. 准备 Python 环境：`conda activate orca`（还没有？先克隆安装 OrcaGym 开发版
   https://github.com/openverse-orca/OrcaGym ，再回来）
3. 启动 OrcaLab 客户端并进入 Studio 视口（课程经 localhost:50051 与它通信）
4. 在资产库 https://simassets.orca3d.cn/ 订阅下表资产包，并在 OrcaLab 顶栏
   「资产 → 同步资产」（或重启 OrcaLab）
5. 回到「第一步」跑起第一课。遇到报错：先看[第 01 课 README](
   ../../examples/euler/beginner/stage1_scene_basics/lesson_01_hello_world/README.md) 的常见问题表

## 资产包订阅总表

| 订阅状态 | 使用课程 |
|---|---|
| ✅ 已在 OrcaLab 资产库中订阅 **OrcaPlaygroundAssets** 资产包 | 第 01–42 课 |
| ✅ 已在 OrcaLab 资产库中订阅 **robot_allcollisions_colour** 资产包 | 第 39 课 |

## 课程总表（按阶段）

### 阶段 1 · 场景基础 —— 第一次看见自己的场景

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 01 | Hello OrcaGym | 脚本配方——改配方区参数做实验 | 替换 | 无 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_01_hello_world.run` |
| 02 | 导入一个物体 | 脚本配方——改配方区参数做实验 | 替换 | 01 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_02_load_object.run` |
| 03 | 导入一个机器人 | 脚本配方——改配方区参数做实验 | 组合 | 02 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_03_load_robot.run` |
| 04 | 导入一个场景 | 脚本配方——改配方区参数做实验 | 组合 | 03 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_04_load_scene.run` |
| 05 | 机器人 + 桌子 + 球 | 脚本配方——改配方区参数做实验 | 组合 | 04 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_05_compose_scene.run` |
| 06 | 找到指定物体 | 脚本配方——改配方区参数做实验 | 先猜再验证，**阶段毕业挑战** | 05 | `python -m examples.euler.beginner.stage1_scene_basics.lesson_06_identify_object.run` |

### 阶段 2 · 场景编辑 —— 像搭积木一样编辑场景

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 07 | 移动物体 | 脚本配方——改配方区参数做实验 | 组合 | 06 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_07_move_object.run` |
| 08 | 旋转物体 | 脚本配方——改配方区参数做实验 | 先猜再验证 | 07 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_08_rotate_object.run` |
| 09 | 缩放物体 | 脚本配方——改配方区参数做实验 | 替换 | 08 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_09_scale_object.run` |
| 10 | 改变颜色 | 脚本配方——改配方区参数做实验 | 组合 | 09 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_10_color_object.run` |
| 11 | 复制与排列 | 脚本配方——改配方区参数做实验 | 先猜再验证 | 10 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_11_duplicate_objects.run` |
| 12 | 删除与恢复 | 脚本配方——改配方区参数做实验 | 先猜再验证，**阶段毕业挑战** | 11 | `python -m examples.euler.beginner.stage2_scene_editing.lesson_12_delete_object.run` |

### 阶段 3 · 仿真时间 —— 让时间开始流动

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 13 | 开始、暂停、单步 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 12 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_13_step_simulation.run` |
| 14 | 回到初始状态 | 自己的场景，或 `--default-scene` 兜底 | 组合 | 13 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_14_reset_simulation.run` |
| 15 | 读取位置和速度 | 自己的场景，或 `--default-scene` 兜底 | 替换 | 14 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_15_read_state.run` |
| 16 | 修改重力 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 15 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_16_change_gravity.run` |
| 17 | 调整时间步长 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 16 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_17_change_timestep.run` |
| 18 | 让物体沿路径移动 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证，**阶段毕业挑战** | 17 | `python -m examples.euler.beginner.stage3_simulation_time.lesson_18_scripted_motion.run` |

### 阶段 4 · 物理交互 —— 体验真实的物理交互

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 19 | 积木臂登场 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 18 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_19_block_arm.run` |
| 20 | 双关节协调 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 19 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_20_dual_joint.run` |
| 21 | 臂式推放 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 20 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_21_arm_push.run` |
| 22 | 轻与重 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 21 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_22_compare_mass.run` |
| 23 | 光滑与粗糙 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 22 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_23_friction_slide.run` |
| 24 | 搭积木与推倒 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证，**阶段毕业挑战** | 23 | `python -m examples.euler.beginner.stage4_physics_interaction.lesson_24_stack_blocks.run` |

### 阶段 5 · 单关节控制 —— 从一个关节开始控制

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 25 | 认识关节 | 自己的场景，或 `--default-scene` 兜底 | 替换 | 24 | `python -m examples.euler.beginner.stage5_joint_control.lesson_25_inspect_joint.run` |
| 26 | 写关节状态 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 25 | `python -m examples.euler.beginner.stage5_joint_control.lesson_26_set_joint_pose.run` |
| 27 | 位置伺服 | 自己的场景，或 `--default-scene` 兜底 | 替换 | 26 | `python -m examples.euler.beginner.stage5_joint_control.lesson_27_position_control.run` |
| 28 | 速度伺服 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 27 | `python -m examples.euler.beginner.stage5_joint_control.lesson_28_velocity_control.run` |
| 29 | 力矩控制 | 自己的场景，或 `--default-scene` 兜底 | 组合 | 28 | `python -m examples.euler.beginner.stage5_joint_control.lesson_29_torque_control.run` |
| 30 | 手写 PD 控制器 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证，**阶段毕业挑战** | 29 | `python -m examples.euler.beginner.stage5_joint_control.lesson_30_pd_control.run` |

### 阶段 6 · 机器人控制 —— 控制完整机器人

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 31 | 小车前进与停止 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 30 | `python -m examples.euler.beginner.stage6_robot_control.lesson_31_car_forward.run` |
| 32 | 小车转弯 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 31 | `python -m examples.euler.beginner.stage6_robot_control.lesson_32_car_turn.run` |
| 33 | 键盘开小车 | 自己的场景，或 `--default-scene` 兜底 | 组合 | 32 | `python -m examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.run` |
| 34 | 小车走到目标点 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 33 | `python -m examples.euler.beginner.stage6_robot_control.lesson_34_follow_waypoints.run` |
| 35 | 机器人摆姿态 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 27、30 | `python -m examples.euler.beginner.stage6_robot_control.lesson_35_arm_joint_motion.run` |
| 36 | 夹爪张开与闭合 | 自己的场景，或 `--default-scene` 兜底 | 替换 | 30、35 | `python -m examples.euler.beginner.stage6_robot_control.lesson_36_gripper_control.run` |

### 阶段 7 · 感知 —— 让机器人读到世界

| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |
|---|---|---|---|---|---|
| 37 | 拍第一张照片 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 15 | `python -m examples.euler.beginner.stage7_perception.lesson_37_capture_rgb.run` |
| 38 | 看物体有多远 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 37 | `python -m examples.euler.beginner.stage7_perception.lesson_38_capture_depth.run` |
| 39 | 读传感器 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 25 | `python -m examples.euler.beginner.stage7_perception.lesson_39_read_sensor.run` |
| 40 | 测目标距离 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 34、38 | `python -m examples.euler.beginner.stage7_perception.lesson_40_measure_target_distance.run` |
| 41 | 记录一次运动 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证 | 34、40 | `python -m examples.euler.beginner.stage7_perception.lesson_41_record_trajectory.run` |
| 42 | 回放刚才的运动 | 自己的场景，或 `--default-scene` 兜底 | 先猜再验证，**阶段毕业挑战** | 41 | `python -m examples.euler.beginner.stage7_perception.lesson_42_replay_trajectory.run` |

## 毕业挑战一览（阶段末课）

| 阶段 | 毕业课 | 挑战 |
|---|---|---|
| 1 | 06 找到指定物体 | 地面+桌+至少 2 个你选的物体；把 SEARCH_KEYWORD 换成你的物体名，确认检索全部命中（验收：终端名单里能看到你的每个实例名） |
| 2 | 12 删除与恢复 | 视口 9→8→9 颗） |
| 3 | 18 让物体沿路径移动 | 阶段 3 毕业挑战（低重力落点）——先笔算月球重力下从 3m 落到静置高度约 0.5m 的时间 t=√(2×2.5/1.62)≈1.76 秒并写下预测，再运行 --moon 对照实测 |
| 4 | 24 搭积木与推倒 | 不传 --default-scene，在 OrcaLab 里自己拖三块 cube_small 搭一座故意偏心的塔（每层往同侧偏 ~1cm），先预测：① 塔还站得住吗（重心投影仍在底块支撑面内：三层累计偏 ~2cm < 底块半宽 5cm——站得住）；② 若站住，静力链还是 mg/2mg/3mg 吗（是——静力平衡只看力矩平衡，不看对不对称）；写下预测运行对照（脚本按高度自动识别底/中/顶），最后撞球推倒看倒塌事件流（验收：歪塔静置不倒 + 静力链 ±10% 命中 + 能说出它比正塔更易倒的原因——重心更贴近支撑面边缘） |
| 5 | 30 手写 PD 控制器 | 把配方区 KP 5.0→3.0，先笔算新 ωn=√(kp/I)=3.0 rad/s 与新临界 kv=2√(kp·I)=2.0，再预测原三组 kv=0.5/10/2.6 的新性格（提示：ζ=kv/(2√(kp·I))，弹簧变软同一根阻尼器相对变强——原临界 2.6 的 ζ 变 1.3，临界变过阻尼）；运行对照后把 KV_CRIT 改成你算出的 2.0，验证它成为三组里最快无超调的一组（验收：欠阻尼组超调 ≈44%、新临界组 ≈1.9 s 收敛） |
| 7 | 42 回放刚才的运动 | 回第 41 课把 WAYPOINTS 改成你的路线（如三角形 (2.0, 0.0)/(1.0, 1.7)/(0.0, 0.0)）重新记录，回本课回放，先预测三问——状态回放还逐行一致吗（一致，回放的就是记录本身，偏差仍 0.00 mm）；指令回放偏差量级变不变（仍几十 mm 级——57 mm 是回字形的数据不是常数，转弯更急的路线略大）；指令回放终点离你的终点路标多远（40 课真值思路：先量 √(dx²+dy²) 再对照俯视图） |

## 学完之后

- 阶段 8（43–48，任务实践）规划中；完成后在此更新导航
- 进阶路线：待公布

