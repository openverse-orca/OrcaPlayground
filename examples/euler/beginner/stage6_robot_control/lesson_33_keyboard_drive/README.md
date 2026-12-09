# 第 33 课：键盘开小车（阶段 6 移动分支）

## 本课效果
你点一下 OrcaLab 视口，然后按 **W/A/S/D**——差速小车听你的：每按一次
W，前进指令 +0.1 m/s；按住不放**不会**连发（一次按键只算一次）；
松开手小车继续走（指令是"当前意图"，锁存着）；连按 10 次 W 指令
顶在 1.0 m/s 不再涨（限幅）；按**空格**，三条指令一次清零，轮伺服
主动把车刹停。**A/D 是转向**：每按一次 A，转向指令 ωz +0.1 rad/s（D
为 −0.1）——先按几次 W 加出车速再按 A，车走左转圆弧；只按 A 不按 W，
车原地向左转。终端同步打印指令与实测车速，每次按键的变化一目了然。

## 准备
同第 01 课（OrcaPlaygroundAssets 订阅）。本课起资产包需包含差速
小车教具 **car_diff**；若 AddActor 报错"资产未找到"，说明包版本
较旧——升级订阅后**重启 OrcaLab** 再运行。
交互模式还差一步：**先点一下 OrcaLab 视口**，让窗口拿到键盘焦点。

## 运行
```bash
# 交互模式（W/A/S/D 开车，空格急停，Ctrl+C 退出）
python -m examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.run --default-scene

# 自动演示（不读键盘：合成按键序列，自动核对四契约 + 转向实测，数字命中理论）
python -m examples.euler.beginner.stage6_robot_control.lesson_33_keyboard_drive.run --default-scene --demo
```

## 关键代码
指令锁存器——四条契约全在这 12 行里（完整版见 `manual_command.py`）：
```python
rising = pressed_keys - self._previous   # 上升沿：本拍“新按下”的键
self._previous = set(pressed_keys)
if RESET_KEY in rising:                  # 空格 = 归零
    value = [0.0, 0.0, 0.0]
else:
    value = list(self.command)
    for key, (axis, sign) in BINDINGS.items():
        if key in rising:
            value[axis] += sign * self.step   # 每次按键 ±一步
    value = [min(max(v, lo), hi) for v, (lo, hi) in zip(value, self.ranges)]  # 限幅
```
指令再换算成左右轮目标转速（差速运动学，32 课的内核）：
```python
vx, _vy, wz = latcher.command
ctrl[i_left]  = (vx - wz * HALF_TRACK) / WHEEL_R   # 左轮慢 → 左转
ctrl[i_right] = (vx + wz * HALF_TRACK) / WHEEL_R   # 右轮快 → 左转
```
- **上升沿**：`pressed_keys − self._previous` 是"这一拍新按下的键"
  ——按住 100 拍，rising 只有第一拍非空，这就是"按住不连发"
- **锁存**：指令活在 `self.command` 里，不随松键消失——它是意图，
  不是油门
- **限幅**：`min(max(v, lo), hi)` 一行把三条通道拦在上下界内，
  到顶就饱和
- **指令是给机器人的话，轮速是给电机的话**：锁存器说前者（0.5 m/s），
  换算器翻译成后者（8.3 rad/s）——层次分清，机器人才听得懂

## 动手改
配方区 `STEP = 0.1` → `0.2`：挡位变粗——同样 5 次按键车速翻倍，
按 5 次就顶格；`RANGES` 的 vx 上限 `1.0` → `0.6`：更容易观察
"触顶饱和"（连按 6 次就停在 0.6）；改完先预测终端会打什么，再运行对照。

## 解释结果
- **按住 W 车速不变**——上升沿只认"新按下"；接口把"按键"当
  "事件"而不是"状态"，重复按键才是连续加步的正确姿势
- **松键后车继续走**——指令锁存的是意图；想让车停就按空格（归零
  也是一条指令），这是所有速度指令接口的通用语义（RC 遥控如此、
  导航系统也如此）
- **指令顶在 1.0 不再涨**——限幅是接口的护栏；留意实测车速在顶格段
  同样停在 ≈0.93 m/s：指令边界与电机能力（±25 rad/s × 0.05 m ≈
  1.25 m/s）是配套设计的
- **空格后车立刻停**——轮伺服的目标转速被清零，它主动刹车（28 课
  速度伺服的"刹车面"），不是断电滑行
- **实测车速与指令有小偏差**——轮地之间有微小打滑、滚珠有摩擦，
  指令是"希望"，物理是"结果"，≈号而非=号
- **vy 恒为 0**——差速底盘不能横着走；但接口保留三通道
  (vx, vy, ωz)，因为它是移动机器人的通用词汇——四足机器人会用到
  横走通道（第 39 课读观测向量时你会再见到这三件套）
- **按 A 后车走圆弧**——转向指令 ωz 让左右轮一慢一快（差速换算）；
  圆弧半径 = 车速 ÷ ωz：vx=0.5、ωz=0.3 时半径约 1.6 m。按 D 则右转
  （ωz 为负）。自动演示实测转向角速度 +0.30 / −0.30 rad/s，与指令一致
- **只按 A 车原地转**——vx=0 时左右轮等速反向，圆弧半径缩到 0；
  连按 8 次 A 后 ωz 顶在上限 0.8 rad/s（转向通道也有限幅），实测 0.78

## 小挑战（慢速挡）
给接口加一个**慢速挡**：按住 **LShift** 时，步进与各通道上限都减半
（提示：`KeyboardInput` 的状态里有 `"LShift"`；先算 `slow = "LShift"
in keys`，再决定给锁存器喂 `step/2` 与减半的 `RANGES`——可以给
`ManualVelocityController` 换一套构造参数重建，也可以给 `update`
前的按键集合做预处理）。先预测再验证两个问题——
1. 车正以 0.9 m/s 行驶时切进慢速挡，**不按任何键**，指令会变吗？
   （不会——限幅只拦"累加"，不回拉已锁存的指令）
2. 切挡后再按一次 W 呢？（0.9 + 0.05 = 0.95 会被新上限 0.5 削顶，
   指令**一步落到 0.5**——限幅管的其实是"写入"这个动作）

## 常见问题
| 现象 | 修复 |
|---|---|
| 按键没反应 | 点一下 OrcaLab 视口拿回键盘焦点；确认不是 --demo 模式（demo 不读键盘） |
| 报错"没有左右轮伺服"/找不到 chassis | 场景里没有差速小车——拖入 car_diff，或加 --default-scene；包版本旧则升级订阅并重启 OrcaLab |
| 车原地打转不前进 | 正常：只按 A/D 是原地转向（ωz 通道）；要跑圆弧先按几秒 W 加出 vx |
| 按键响应慢半拍 | 键盘状态每拍轮询一次 gRPC（100 Hz），正常延迟 ≤ 0.1 s；更大的延迟通常是视口掉帧 |
| Ctrl+C 退不干净 | 连按两次 Ctrl+C（批量脚本同款约定） |

## 参见

- 上一课：[第 32 课：小车转弯](../lesson_32_car_turn/README.md)
  （差速换算与航向 P——本课指令换算器的出处）
- [第 28 课：速度控制](../../stage5_joint_control/lesson_28_velocity_control/README.md)
  ——本课轮子里那台速度伺服的"单轮版"
- 下一课：[第 34 课：小车走到目标点](../lesson_34_follow_waypoints/README.md)
  ——本课你按出来的指令，正是它要替你自动发送的东西
- `_common/sim_link.py`（连接/步进）、`_common/assets.py`（教具路径）、
  本课 `manual_command.py`（指令锁存器——阶段 6 各课的指令入口）
