"""第 37 课：拍第一张照片 — 机器人「看到的世界」。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，在已登记的
相机里选一台；没有相机就加 --default-scene 兜底（地面 + G1 + 黄色小方块）。

本课新知识：**相机与图像**。
    图像是一张网格，每个格子（像素）记着三个 0–255 的数：红、绿、蓝。
    机器人头上的相机每拍一次，交回来一张这样的网格。

    三幕演出：
    幕 1 拍照——连上相机，拍一张，存成 PNG
    幕 2 认识图像——读出分辨率和像素总数；找出「最黄的像素」，
        看它在画面的什么位置、颜色是多少
    幕 3 照片拍的是现场——把黄色小方块挪走再拍一张，「最黄的像素」
        跟着换了位置

载体是 G1 人形机器人，它不加控制会倒下，所以拍照安排在开场 1 秒内。

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_37_capture_rgb.run --default-scene

验证点（默认配方）:
    1. 拍到图像：(高, 宽, 3) 的 uint8 数组
    2. 不是空白，而且看得到黄色小方块：画面里有很多种颜色；最黄的像素
       红、绿比蓝高出不少
    3. 对应现场：挪动小方块后再拍，「最黄的像素」在画面里的位置移动了
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import BOX_BLUE, CUBE_SMALL, FLOOR, G1_CAMERA_ROBOT
from examples.euler.beginner._common.camera_link import CameraLink, find_camera, save_rgb
from examples.euler.beginner._common.discovery import find_body
from examples.euler.beginner._common.scene_recipe import (
    FLOOR_Z_OFFSET,
    ActorSpec,
    clear_scene,
    report_rundata,
    setup_console_logging,
    spawn_recipe,
)

_logger = get_orca_logger()

_ROBOT = "g1_camera"
_TARGET_KEYWORD = "cube_small"  # 黄色小方块的 body 名关键词

# ======================= 配方区（改这里） =======================
CAMERA = "camera_head"  # 用哪个相机拍照：camera_head / camera_left / camera_right
FIRST_PHOTO_FRAME = 8  # 第几拍拍第一张
MOVE_FRAME = 16  # 第几拍挪动小方块
SECOND_PHOTO_FRAME = 24  # 第几拍拍第二张
TARGET_START = (1.6, -0.4, 0.1)  # 小方块的初始位置（米）
TARGET_SHIFT_Y = 0.8  # 挪动小方块时沿 y 轴移动的距离（米）
# 判定参数
MIN_COLORS = 200  # 画面里不同颜色的最少种数（再少就是近乎空白）
YELLOW_MARGIN = 40  # 最黄的像素：红、绿至少比蓝高出这么多
MIN_SHIFT_PX = 20  # 挪动小方块后，最黄像素的位置至少移动这么多像素
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + G1（带相机）+ 蓝色方块 + 黄色小方块。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name=_ROBOT, asset_path=G1_CAMERA_ROBOT, position=(0.0, 0.0, 0.0)),
        ActorSpec(name="box_blue", asset_path=BOX_BLUE, position=(1.2, 0.0, 0.15)),  # 正前方，避开小方块的移动路线
        ActorSpec(name=_TARGET_KEYWORD, asset_path=CUBE_SMALL, position=TARGET_START),
    ]


def yellow_score(image: np.ndarray) -> np.ndarray:
    """每个像素「有多黄」：红、绿通道的较小值减去蓝通道。越黄越大，不黄为负。"""
    red, green, blue = image[..., 0].astype(int), image[..., 1].astype(int), image[..., 2].astype(int)
    return np.minimum(red, green) - blue


def find_yellowest(image: np.ndarray) -> tuple[int, int, np.ndarray, int]:
    """找出画面里最黄的像素，返回 (横坐标 x, 纵坐标 y, 它的 RGB, 有多黄)。"""
    score = yellow_score(image)
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(x), int(y), image[y, x].copy(), int(score[y, x])


def move_target(env: OrcaGymEulerEnv, qadr: int, shift_y: float) -> None:
    """把自由物体沿 y 轴挪动指定距离（高度保持不变），并立刻更新画面状态。"""
    qpos = np.asarray(env.data.qpos).copy()
    qpos[qadr + 1] += shift_y
    env.set_joint_qpos(qpos)
    env.mj_forward()


def resolve_target(env: OrcaGymEulerEnv, body: str) -> int:
    """解析小方块的自由关节，返回它的 qpos 起始地址（前 3 个数是位置 xyz）。"""
    joint, qadr = sim_link.resolve_free_joint(env, body)
    if joint is None:
        raise RuntimeError(f"{body} 没有自由关节，无法挪动——请换用 cube_small。")
    return qadr


def run_lesson(env: OrcaGymEulerEnv, camera_name: str, target_body: str, output_dir: pathlib.Path) -> int:
    """三幕：拍照 → 认识图像 → 照片对应现场。返回退出码（0 = 全部验证通过）。"""
    all_ok = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        all_ok &= ok
        _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

    qadr = resolve_target(env, target_body)
    photo_frames = {FIRST_PHOTO_FRAME: "photo_1", SECOND_PHOTO_FRAME: "photo_2"}
    photos: dict[str, np.ndarray] = {}

    _logger.info(f"[相机] 用 {camera_name} 拍照：先登记要第几帧，再推进一拍并渲染，最后取回图像")
    camera = CameraLink(env, camera_name)
    camera.start()
    try:
        for frame in range(SECOND_PHOTO_FRAME + 1):
            if frame == MOVE_FRAME:
                move_target(env, qadr, TARGET_SHIFT_Y)
                _logger.info(f"[现场] 第 {frame} 拍：把小方块沿 y 轴挪动 {TARGET_SHIFT_Y:+.1f} m")
            image = camera.capture(sim_link.zero_ctrl(env))["color"]
            if frame in photo_frames:
                if image is None:
                    _logger.error(f"[拍照] 第 {frame} 拍没有取到图像")
                    return 1
                name = photo_frames[frame]
                photos[name] = image
                path = save_rgb(image, output_dir / f"{name}.png")
                _logger.info(f"[拍照] 第 {frame} 拍：{image.shape[0]}×{image.shape[1]}，已存到 {path}")
    finally:
        camera.close()

    photo = photos["photo_1"]
    height, width = photo.shape[0], photo.shape[1]
    check(
        "幕 1 拍到图像",
        photo.ndim == 3 and photo.shape[2] == 3 and photo.dtype == np.uint8,
        f"数组形状 {photo.shape}（高 × 宽 × 3 个颜色通道），每个数 0–255",
    )

    colors = len(np.unique(photo.reshape(-1, 3), axis=0))
    x1, y1, rgb1, yellow1 = find_yellowest(photo)
    corner = photo[0, 0]
    _logger.info(
        f"[图像] 分辨率 {width}×{height}，共 {height * width:,} 个像素；"
        f"左上角像素的 RGB = {tuple(int(v) for v in corner)}"
    )
    _logger.info(f"[图像] 最黄的像素在 (x={x1}, y={y1})，RGB = {tuple(int(v) for v in rgb1)}")
    visible1 = yellow1 > YELLOW_MARGIN
    check(
        "幕 2 看到小方块",
        colors >= MIN_COLORS and visible1,
        f"画面里有 {colors} 种颜色（≥ {MIN_COLORS}）；最黄的像素红、绿比蓝高出 {yellow1}"
        f"（{'>' if visible1 else '未超过'} {YELLOW_MARGIN}）"
        f"——{'看得到' if visible1 else '这台相机朝向别处，看不到'}黄色小方块",
    )

    x2, y2, rgb2, yellow2 = find_yellowest(photos["photo_2"])
    shift = float(np.hypot(x2 - x1, y2 - y1))
    _logger.info(f"[图像] 挪动后再拍：最黄的像素在 (x={x2}, y={y2})，RGB = {tuple(int(v) for v in rgb2)}")
    # 小方块不在画面里时，「最黄的像素」只是噪声，它的位置移动没有意义
    visible2 = yellow2 > YELLOW_MARGIN
    check(
        "幕 3 对应现场",
        visible1 and visible2 and shift >= MIN_SHIFT_PX,
        f"最黄的像素从 ({x1}, {y1}) 移到 ({x2}, {y2})，移动了 {shift:.0f} 像素（≥ {MIN_SHIFT_PX}）"
        if visible1 and visible2
        else f"画面里看不到黄色小方块（最黄的像素只比蓝高出 {min(yellow1, yellow2)}），无法追踪它的位置",
    )
    _logger.info(
        "[解释] 打开 outputs 目录里的两张 PNG 对比：照片是「拍到那一刻」的画面。"
        "机器人要看世界，靠的就是这样一张一张不断更新的图像。"
    )
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 37 课：拍第一张照片（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，地面 + G1 + 黄色小方块）；不指定则使用你自己的场景",
    )
    parser.add_argument("--output", default="outputs/lesson_37", help="照片的保存目录")
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 37 课：拍第一张照片 — 机器人「看到的世界」")
    _logger.info(f"  相机 {CAMERA}；照片存到 {pathlib.Path(args.output)}")
    _logger.info("=" * 60)

    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（地面 + G1 + 黄色小方块）")
        clear_scene(args.addr)
        spawn_recipe(args.addr, build_default_recipe())  # 不关闭：教学场景保持存活到仿真结束

    env = sim_link.connect_simulation_env(args.addr)
    camera_name = find_camera(env, CAMERA)
    target_body = find_body(env, _TARGET_KEYWORD)
    if camera_name is None or target_body is None:
        _logger.error(
            "本课需要一台带相机的机器人（如 G1：g1_omnipicker_usda）和一个 cube_small 小方块。"
            "把它们拖入场景，或加 --default-scene 运行默认配方。"
        )
        env.close()
        return 1
    try:
        return run_lesson(env, camera_name, target_body, pathlib.Path(args.output))
    finally:
        env.close()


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
