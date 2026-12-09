"""相机助手 — 阶段 7 拍照课（37、38）共用的「开流 → 步进 → 取帧 → 存图」流程。

相机是场景里机器人自带的实体（本课程的载体是 G1，自带三个相机）。引擎
把画面编码成视频流推到本机端口，Python 端接收、解码后才得到图像数组。
要取到某一拍的画面，三件事必须对上号：

    1. 先登记「要第几帧」（simulate_index）；
    2. 再用同一个帧号调用 render(simulate_index=…)——引擎据此给这一帧
       打上编号，接收端才能把画面和仿真步对上；
    3. 渲染有帧率节流（默认 30 帧/秒）：相邻两次渲染间隔太短，这次渲染
       会被跳过，也就没有帧可取。

本模块把这三步收在一起：每调用一次 capture()，推进一拍并取回这一拍的图像。
只经公共接口访问（env.start_streaming / get_recorder_manager），不触碰
录制器内部属性（ruff SLF001）。
"""

from __future__ import annotations

import pathlib
import time
from concurrent.futures import Future

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger
from orca_gym.recorder.recording_task import SingleFrameTask
from orca_gym.recorder.rolling_frame_buffer import FrameEntry
from PIL import Image

from examples.euler.beginner._common import sim_link

_logger = get_orca_logger()

# 与引擎默认渲染帧率一致（env.metadata["render_fps"] = 30）
_RENDER_INTERVAL_S = 1.0 / 30
# 等待一帧到达并解码完成的时间上限（秒）
_FRAME_TIMEOUT_S = 5.0


class CameraLink:
    """一台相机的取图入口：每调用一次 capture()，推进一拍并返回这一拍的图像。"""

    def __init__(self, env: OrcaGymEulerEnv, camera_name: str, *, capture_depth: bool = False) -> None:
        """绑定一台相机。

        Args:
            env: 已完成复位的环境。
            camera_name: 相机名（可用 env.get_camera_names() 查询）。
            capture_depth: 是否同时取深度图（38 课用）。
        """
        self._env = env
        self._camera_name = camera_name
        self._kinds = ("color", "depth") if capture_depth else ("color",)
        self._sim_index = 0
        self._last_capture_time = 0.0

    def start(self) -> None:
        """打开彩色（及深度）采集与推流，并建立接收连接。

        Raises:
            ValueError: 场景里没有这台相机。
            ConnectionError: 接收连接超时（引擎需要仿真在运行才能输出图像）。
        """
        self._env.start_streaming(self._camera_name, capture_rgb=True, capture_depth="depth" in self._kinds)
        _logger.info(
            f"[相机] {self._camera_name} 已开流，取 {'彩色 + 深度' if 'depth' in self._kinds else '彩色'} 图像"
        )

    def capture(self, ctrl: np.ndarray) -> dict[str, np.ndarray | None]:
        """推进一拍并取回这一拍的图像：{"color": 图像, "depth": 灰度图?}。

        彩色图是 (高, 宽, 3) 的 uint8 数组（RGB 顺序）。没取到的图像为 None
        （渲染被节流或解码失败，原因见日志）。
        """
        self._wait_render_window()
        index = self._sim_index
        self._sim_index += 1
        # 先登记「要第 index 帧」，再渲染——登记晚于帧到达就取不到
        futures = {
            kind: self._env.get_recorder_manager().submit_task(
                self._camera_name, SingleFrameTask(index, _keep_frame), stream_kind=kind
            )
            for kind in self._kinds
        }
        self._env.do_simulation(ctrl, sim_link.FRAME_SKIP)
        self._env.render(simulate_index=index, request_idr=(index == 0))  # 首帧要关键帧才能解码
        return {kind: _wait_frame(future, self._camera_name, kind) for kind, future in futures.items()}

    def close(self) -> None:
        """停止接收并关闭这台相机的推流。"""
        manager = self._env.get_recorder_manager()
        manager.stop_recorder(self._camera_name)
        manager.set_streaming_enabled(self._camera_name, False)

    def _wait_render_window(self) -> None:
        """等到上一个渲染间隔结束，保证这次渲染不被帧率节流跳过。"""
        remaining = self._last_capture_time + _RENDER_INTERVAL_S - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        self._last_capture_time = time.perf_counter()


def find_camera(env: OrcaGymEulerEnv, preferred: str = "camera_head") -> str | None:
    """在场景已登记的相机里选一台：优先头部相机，否则取第一台。没有相机返回 None。"""
    names = list(env.get_camera_names())
    if preferred in names:
        return preferred
    return names[0] if names else None


def save_rgb(image: np.ndarray, path: str | pathlib.Path) -> pathlib.Path:
    """把 RGB 图像存成 PNG 文件，返回文件路径。"""
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(output)
    return output


def _keep_frame(entry: FrameEntry, frame: np.ndarray | None) -> np.ndarray | None:
    """取帧任务的回调：只要解码后的图像。"""
    return frame


def _wait_frame(future: Future, camera_name: str, kind: str) -> np.ndarray | None:
    """等待一帧到达并解码；没取到时记录原因并返回 None。"""
    try:
        frame = future.result(timeout=_FRAME_TIMEOUT_S)
    except TimeoutError:
        _logger.warning(f"[相机] {camera_name} 的{kind}帧在 {_FRAME_TIMEOUT_S:.0f} 秒内没有到达")
        return None
    if frame is None:
        _logger.warning(f"[相机] {camera_name} 的{kind}帧没有取到（该帧被跳过或解码失败）")
    return frame
