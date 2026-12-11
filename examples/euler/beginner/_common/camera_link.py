"""相机助手 — 阶段 7 拍照课（37、38）共用的「开流 → 步进 → 取帧 → 存图」流程。

相机是场景里自带的实体（本课程的载体是静态的相机支架教具 camera_stand，自带一个
相机 camera_head，离地 1.74 m、俯视 30°）。引擎
把画面编码成视频流推到本机端口，Python 端接收、解码后才得到图像数组。
要取到某一拍的画面，三件事必须对上号：

    1. 先登记「要第几帧」（simulate_index）；
    2. 再用同一个帧号调用 render(simulate_index=…)——引擎据此给这一帧
       打上编号，接收端才能把画面和仿真步对上；
    3. 渲染有帧率节流（默认 30 帧/秒）：相邻两次渲染间隔太短，这次渲染
       会被跳过，也就没有帧可取。

本模块把这三步收在一起：每调用一次 capture()，推进一拍并取回这一拍的图像。
深度图另由 CameraLink.depth_meters 换算成米。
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
# 深度灰度范围的还原系数：真实灰度 = 读数 × 219 / 255 + 16（见 CameraLink.depth_meters）
_GRAY_SCALE = 219.0 / 255.0
_GRAY_OFFSET = 16.0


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

    def depth_meters(self, depth_image: np.ndarray) -> np.ndarray:
        """把深度灰度图换算成以米为单位的深度图 (高, 宽)。

        每个像素的深度是「沿相机正前方量出的距离」（垂直于画面的距离），
        不是斜着量到相机的直线距离——目标在画面中间附近时两者几乎相等。
        没有拍到东西的像素（如天空）等于量程上限，见 no_hit_depth。

        解码得到的灰度需要先还原：引擎按 0–255 写入灰度，接收端解码时
        却按 16–235 的范围做了拉伸（2026-12-10 实测：0.86–4.22 m 的 14 个
        已知距离样本，还原后误差在 −0.09 ~ +0.04 m，不还原则偏低
        0.12–1.13 m）。两端在解码时被截掉：小于约 0.78 m 的像素读作 0，
        还原后是约 0.75 m；超过量程上限的像素都读作同一个上限值——这是
        当前版本接收端的问题，不是相机真的量不到。

        Args:
            depth_image: capture() 取回的 "depth" 灰度图。
        """
        gray = np.asarray(depth_image)
        if gray.ndim == 3:
            gray = gray[..., 0]
        restored = np.clip(gray.astype(np.float64) * _GRAY_SCALE + _GRAY_OFFSET, 0.0, 255.0).astype(np.uint8)
        recorder = self._env.get_recorder_manager().get_recorder(self._camera_name, "depth")
        return recorder.grayscale_to_depth(restored)

    @property
    def no_hit_depth(self) -> float:
        """没有拍到东西的像素的深度读数（量程上限，米）。"""
        return float(self.depth_meters(np.full((1, 1), 255, dtype=np.uint8))[0, 0])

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


def camera_pose(env: OrcaGymEulerEnv, camera_name: str) -> tuple[np.ndarray, np.ndarray]:
    """查询相机的位置和朝向，返回 (位置 (3,), 朝向 (3, 3))。

    朝向矩阵的列依次是相机的右、上、后方向：视线方向是 -朝向[:, 2]。

    相机自身的位姿没有查询接口，所以配套资产在相机的位置放了一个同朝向的
    标记点，名字是相机名加 _frame（如 camera_head_frame），这里读的是它。

    Raises:
        LookupError: 场景里没有这台相机的标记点（相机所在的资产不是配套的新版模型）。
    """
    suffix = f"{camera_name}_frame"
    site_names = [name for name in env.model.get_site_dict() if name.endswith(suffix)]
    if not site_names:
        raise LookupError(f"场景里没有与相机 {camera_name} 配套的标记点（名字以 {suffix} 结尾）。")
    return (
        np.asarray(env.data.site_xpos(site_names[0])).copy(),
        np.asarray(env.data.site_xmat(site_names[0])).reshape(3, 3).copy(),
    )


def save_rgb(image: np.ndarray, path: str | pathlib.Path) -> pathlib.Path:
    """把 RGB 图像存成 PNG 文件，返回文件路径。"""
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(output)
    return output


def yellow_score(image: np.ndarray) -> np.ndarray:
    """每个像素「有多黄」：红、绿通道的较小值减去蓝通道。越黄越大，不黄为负。"""
    red, green, blue = (image[..., k].astype(int) for k in range(3))
    return np.minimum(red, green) - blue


def depth_to_image(depth_m: np.ndarray, near_m: float, far_m: float) -> np.ndarray:
    """把米制深度图变成便于观看的灰度图 (高, 宽)：近处亮、远处暗。

    near_m 以内全白，far_m 及以外全黑；没有拍到东西的像素（远裁剪距离）也是黑。

    Args:
        depth_m: CameraLink.depth_meters 换算出的深度图。
        near_m: 显示范围的下限（米）。
        far_m: 显示范围的上限（米）。
    """
    ratio = (far_m - np.asarray(depth_m, dtype=np.float64)) / (far_m - near_m)
    return (np.clip(ratio, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_gray(image: np.ndarray, path: str | pathlib.Path) -> pathlib.Path:
    """把单通道灰度图存成 PNG 文件，返回文件路径。"""
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").save(output)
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
