"""键盘指令锁存器 — 把「按键」翻译成「机器人指令」的纯逻辑件（零仿真依赖）。

指令接口的通用契约（移动机器人几乎都长这一个样）：
    指令 = (前进 vx, 横走 vy, 转向 ωz)   单位：m/s、m/s、rad/s
    1. 上升沿才生效：一次按键只加/减一步，**按住不放不会连发**
    2. 指令是锁存的：松键后指令保持——它是「当前意图」，不是油门
    3. 每通道有上/下限：累加到边界就停（饱和），护栏由构造参数给定
    4. 空格 = 急停归零：「停下」也是一条指令，三条通道一次清零

本模块不 import 仿真——指令层的对错可以脱离机器人单测（33 课
--demo 的第一段核对就是这么做的）。
"""

from __future__ import annotations

# 三通道默认限幅 (下限, 上限)：前进 m/s / 横走 m/s / 转向 rad/s。
# 横走通道差速小车用不上（底盘不能横着走）——接口照例保留，
# 四足机器人会用到它（第 39 课读观测时你会再见到这三件套）。
RANGES: tuple[tuple[float, float], ...] = ((-0.6, 1.0), (-0.4, 0.4), (-0.8, 0.8))

# 每次按键累加的步长（与通道同单位）
STEP: float = 0.1

# 键 → (通道号, 方向)：W/S 进退（通道 0），A/D 左右转（通道 2）
BINDINGS: dict[str, tuple[int, int]] = {
    "W": (0, +1),
    "S": (0, -1),
    "A": (2, +1),
    "D": (2, -1),
}

# 急停归零键
RESET_KEY = "Space"


class ManualVelocityController:
    """上升沿锁存的速度指令接口：喂入「当前按住的键」，维护三条指令。"""

    def __init__(self, *, ranges: tuple[tuple[float, float], ...] = RANGES, step: float = STEP) -> None:
        if len(ranges) != 3 or any(lo > hi for lo, hi in ranges):
            raise ValueError("需要三通道 ranges，且每通道 (下限, 上限) 有序")
        if step <= 0:
            raise ValueError("step 必须为正数")
        self.ranges = tuple(tuple(bound) for bound in ranges)
        self.step = float(step)
        self.command: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._previous: set[str] = set()

    def update(self, pressed_keys: set[str]) -> bool:
        """喂入当前按住的键集合，返回指令是否变化。

        上升沿 = 本拍新按下的键（当前集合 − 上一拍集合）——按住不放
        时它为空，指令纹丝不动；这就是「锁存」的全部秘密。
        """
        rising = pressed_keys - self._previous
        self._previous = set(pressed_keys)
        if RESET_KEY in rising:
            value = [0.0, 0.0, 0.0]
        else:
            value = list(self.command)
            for key, (axis, sign) in BINDINGS.items():
                if key in rising:
                    value[axis] += sign * self.step
            value = [min(max(v, lo), hi) for v, (lo, hi) in zip(value, self.ranges)]
        changed = tuple(value) != self.command
        self.command = (value[0], value[1], value[2])
        return changed
