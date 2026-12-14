"""第 38 课：看物体有多远 — 深度图。

层 3（用户主导）：场景无关设计——连上 OrcaLab 当前场景，在已登记的
相机里选一台；没有相机就加 --default-scene 兜底（地面 + 相机支架 + 一个放在
蓝色方块上的黄色小方块）。

本课新知识：**深度图**。
    彩色图里每个像素是「什么颜色」，深度图里每个像素是「离相机多远」。
    深度的单位是米；没有拍到东西的像素（比如天空）读数是量程上限。

    深度换算分两步（本课核心，写在下方 depth_meters() 里）：
    ① 还原灰度——引擎按 0-255 写入深度灰度，接收端解码时却按
      16-235 的范围做了拉伸，先逆着还原：真实灰度 = 读数×219/255+16
      （实测：不还原深度整体偏低 0.12-1.13 m）
    ② 换算成米——SDK 按量程把还原后的灰度换成米
      （camera_link.gray_to_depth，链路杂务）

    三幕演出：
    幕 1 深度图——拍一张彩色图和一张深度图，把深度图存成灰度图
        （近处亮、远处暗），对照两张图里的方块轮廓
    幕 2 读出距离——取方块所在像素的深度，得到它离相机多远；
        再按方块和相机各自的位置算出沿视线方向的距离，两者对照
    幕 3 挪远再量——把方块挪远 1 米，深度读数跟着变大

用法:
    python -m examples.euler.beginner.stage7_perception.lesson_38_capture_depth.run --default-scene

验证点（默认配方）:
    1. 深度图与彩色图尺寸相同；近处地面的读数小于远处地面；天空读数是量程上限
    2. 方块处的深度读数与「按位置算出的视线方向距离」相差不到 0.2 m
    3. 挪远 1 米后再量：读数变大，仍与按位置算出的距离相差不到 0.2 m
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
from orca_gym.environment.euler.orca_gym_euler_env import OrcaGymEulerEnv
from orca_gym.log.orca_log import get_orca_logger

from examples.euler.beginner._common import sim_link
from examples.euler.beginner._common.assets import BOX_BLUE, CUBE_SMALL, FLOOR, CAMERA_STAND
from examples.euler.beginner._common.camera_link import (
    CameraLink,
    camera_pose,
    depth_to_image,
    find_camera,
    save_gray,
    save_rgb,
    yellow_score,
)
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

_STAND = "camera_stand"
_TARGET_KEYWORD = "cube_small"  # 要量的目标：黄色小方块
_PEDESTAL_KEYWORD = "box_blue"  # 目标脚下的蓝色方块（让目标离开地面，在深度图里更清楚）
_MOVE_KEYWORDS = (_TARGET_KEYWORD, _PEDESTAL_KEYWORD)  # 挪动目标时，连同脚下的方块一起挪

# ======================= 配方区（改这里） =======================
CAMERA = "camera_head"  # 用哪个相机的深度图：相机支架上的 camera_head
TARGET_START_X = 1.2  # 目标（和脚下的方块）离相机多远（米）
PEDESTAL_Z = 0.005  # 蓝色方块的生成高度（米）：生成点在方块底面，贴着地面放
TARGET_START_Z = 0.31  # 目标的生成高度（米）：底面正好落在蓝色方块的顶面上，放下就稳
TARGET_HALF_M = 0.05  # 目标的半个边长（cube_small 边长 0.1 m）
TARGET_SHIFT_X = 1.0  # 挪动目标时沿 x 轴移动的距离（米，正值是挪远）
# 拍照时刻：第 12 拍和第 24 拍（支架不会动，这两拍只是让方块落稳之后再量）
FIRST_FRAME = 12  # 第几拍拍第一张
MOVE_FRAME = 16  # 第几拍挪动目标
SECOND_FRAME = 24  # 第几拍拍第二张
VIEW_NEAR_M = 0.5  # 深度灰度图的显示范围（米）：这么近全白
VIEW_FAR_M = 6.0  # 这么远全黑
# 判定参数
# 深度读数与按位置算出的视线方向距离的允许差（米）。读不出来得更细：深度流每个灰度级是一档，
# 1.2 m 附近一档约 0.06 m、2 m 附近约 0.09 m，视频压缩还会让整块区域差一档
DEPTH_TOL_M = 0.2
YELLOW_MARGIN = 20  # 像素算作「目标」的门槛：红、绿至少比蓝高出这么多（目标离得远时颜色会变淡）
# ================================================================


def build_default_recipe() -> list[ActorSpec]:
    """默认配方兜底：地面 + 相机支架（带相机）+ 蓝色方块 + 放在它上面的黄色小方块。"""
    return [
        ActorSpec(name="ground", asset_path=FLOOR, position=(0.0, 0.0, FLOOR_Z_OFFSET)),
        ActorSpec(name=_STAND, asset_path=CAMERA_STAND, position=(0.0, 0.0, 0.0)),
        ActorSpec(name=_PEDESTAL_KEYWORD, asset_path=BOX_BLUE, position=(TARGET_START_X, 0.0, PEDESTAL_Z)),
        ActorSpec(name=_TARGET_KEYWORD, asset_path=CUBE_SMALL, position=(TARGET_START_X, 0.0, TARGET_START_Z)),
    ]


# 深度换算第一步（本课核心知识）：接收端把引擎 0-255 的深度灰度按 16-235
# 的范围做了拉伸，先逆着还原回去。不还原的话深度整体偏低（实测 0.86-4.22 m
# 的已知样本偏低 0.12-1.13 m）；还原后误差 -0.09 ~ +0.04 m
GRAY_SCALE = 219.0 / 255.0  # 拉伸的比例：灰度范围 235-16 = 219
GRAY_OFFSET = 16.0  # 拉伸的起点


def depth_meters(camera: CameraLink, depth_image: np.ndarray) -> np.ndarray:
    """把深度灰度图换算成米：先还原被拉伸的灰度，再交给 SDK 换算（两步都是本课知识点）。"""
    gray = np.asarray(depth_image)
    if gray.ndim == 3:
        gray = gray[..., 0]
    restored = np.clip(gray.astype(np.float64) * GRAY_SCALE + GRAY_OFFSET, 0.0, 255.0).astype(np.uint8)
    return camera.gray_to_depth(restored)


def erode(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """把 True 的区域向内收缩 radius 个像素，去掉目标边缘混入的背景像素。"""
    core = mask.copy()
    height, width = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = np.zeros_like(mask)
            shifted[max(dy, 0) : height + min(dy, 0), max(dx, 0) : width + min(dx, 0)] = mask[
                max(-dy, 0) : height + min(-dy, 0), max(-dx, 0) : width + min(-dx, 0)
            ]
            core &= shifted
    return core


def read_target_depth(rgb: np.ndarray, depth_m: np.ndarray) -> float | None:
    """目标（黄色像素）所在区域的深度中位数（米）；画面里没有目标时返回 None。

    先把目标区域向内收缩 2 个像素，去掉边缘混入的背景；目标离得远、在
    画面里很小时收缩后可能什么都不剩，这时直接用整个目标区域。
    取中位数而不是平均值：个别像素的深度跳变不会把结果带偏。
    """
    mask = yellow_score(rgb) > YELLOW_MARGIN
    core = erode(mask, 2)
    if not core.any():
        core = mask
    if not core.any():
        return None
    return float(np.median(depth_m[core]))


def region_depth(depth_m: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> float:
    """读一块矩形区域（行范围、列范围）的深度中位数（米）。"""
    return float(np.median(depth_m[rows[0] : rows[1], cols[0] : cols[1]]))


def move_targets(env: OrcaGymEulerEnv, bodies: list[str], shift_x: float) -> None:
    """把几个自由物体一起沿 x 轴挪动指定距离（保持相对位置），并立刻更新画面状态。

    挪动的同时清零它们的速度：只改位置的话，原来叠在一起的物体会各自带着
    原来的速度继续运动，拍第二张时还没稳定。
    """
    qpos = np.asarray(env.data.qpos).copy()
    qvel = np.asarray(env.data.qvel).copy()
    for body in bodies:
        joint, qadr = sim_link.resolve_free_joint(env, body)
        qpos[qadr] += shift_x
        dof = env.jnt_dofadr(joint)  # dof 地址查 MuJoCo 官方表（与 18 课同款公共 API）
        qvel[dof : dof + 6] = 0.0
    env.set_joint_qpos(qpos)
    env.set_joint_qvel(qvel)
    env.mj_forward()


def run_lesson(env: OrcaGymEulerEnv, camera_name: str, target_body: str, output_dir: pathlib.Path) -> int:
    """三幕：深度图 → 读出距离 → 挪远再量。返回退出码（0 = 全部验证通过）。"""
    all_ok = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        all_ok &= ok
        _logger.info(f"[验证] {name}：{detail} {'✓' if ok else '✗'}")

    moving = [body for body in env.model.get_body_names() if any(keyword in body for keyword in _MOVE_KEYWORDS)]
    shot_frames = {FIRST_FRAME: "shot_1", SECOND_FRAME: "shot_2"}
    shots: dict[str, dict[str, np.ndarray]] = {}

    _logger.info(f"[相机] 用 {camera_name} 同时取彩色图和深度图")
    camera = CameraLink(env, camera_name, capture_depth=True)
    camera.start()
    try:
        for frame in range(SECOND_FRAME + 1):
            if frame == MOVE_FRAME:
                move_targets(env, moving, TARGET_SHIFT_X)
                _logger.info(f"[现场] 第 {frame} 拍：把目标沿 x 轴挪动 {TARGET_SHIFT_X:+.1f} m")
            images = camera.capture(sim_link.zero_ctrl(env))
            if frame in shot_frames:
                if images["color"] is None or images["depth"] is None:
                    _logger.error(f"[拍照] 第 {frame} 拍没有取到图像")
                    return 1
                # 位置要在拍照的这一拍记录：之后目标还会被挪动
                images["camera_pose"] = camera_pose(env, camera_name)
                images["target_pos"] = np.asarray(env.data.body_xpos(target_body)).copy()
                shots[shot_frames[frame]] = images
    finally:
        camera.close()

    results: list[tuple[str, float, float]] = []  # (名称, 深度读数, 视线方向距离)
    for name, images in shots.items():
        rgb = images["color"]
        depth_m = depth_meters(camera, images["depth"])
        heights = depth_m.shape
        save_rgb(rgb, output_dir / f"{name}_color.png")
        save_gray(depth_to_image(depth_m, VIEW_NEAR_M, VIEW_FAR_M), output_dir / f"{name}_depth.png")
        (camera_pos, camera_mat), target_pos = images["camera_pose"], images["target_pos"]
        reading = read_target_depth(rgb, depth_m)
        center_distance = float(np.linalg.norm(target_pos - camera_pos))
        # 深度是沿相机视线量的。深度量到的又是目标朝向相机的那一面：它比目标中心近半个边长。
        # 所以从目标中心朝相机退半个边长，取这个点，再把「相机 → 这个点」投影到视线上
        toward_camera = (camera_pos - target_pos) / center_distance
        facing_point = target_pos + TARGET_HALF_M * toward_camera
        distance = float((facing_point - camera_pos) @ (-camera_mat[:, 2]))  # 视线方向 = -朝向矩阵的第 3 列
        if reading is None:
            _logger.error(f"[{name}] 画面里找不到黄色目标，读不到它的深度")
            return 1
        results.append((name, reading, distance))
        _logger.info(
            f"[{name}] 目标处深度 {reading:.2f} m；按位置算，目标中心离相机 {center_distance:.2f} m，"
            f"它朝向相机的那一面在视线方向上约 {distance:.2f} m"
            f"（相机在 {np.round(camera_pos, 2)}，目标在 {np.round(target_pos, 2)}）"
        )

    first_rgb = shots["shot_1"]["color"]
    depth_m = depth_meters(camera, shots["shot_1"]["depth"])
    height, width = depth_m.shape
    no_hit = depth_meters(camera, np.full((1, 1), 255, dtype=np.uint8))[0, 0]  # 全白（没拍到东西）的读数 = 量程上限
    # 取样区域（行范围、列范围）：画面顶部是天空；下方中部是近处和远处的地面
    sky = region_depth(depth_m, (10, 60), (50, 250))
    floor_near = region_depth(depth_m, (height - 50, height - 20), (width // 2 - 20, width // 2 + 20))
    floor_far = region_depth(depth_m, (height // 2 + 25, height // 2 + 35), (width // 2 - 20, width // 2 + 20))
    _logger.info(
        f"[深度图] 天空 {sky:.0f} m；近处地面 {floor_near:.2f} m；远处地面 {floor_far:.2f} m；"
        f"深度图尺寸 {width}×{height}，已存到 {output_dir}"
    )
    check(
        "幕 1 深度图",
        heights == first_rgb.shape[:2] and sky >= 0.99 * no_hit and floor_near < floor_far,
        f"与彩色图尺寸相同；天空读数 {sky:.0f} m（没有拍到东西的像素 = 量程上限 {no_hit:.0f} m）；"
        f"近处地面 {floor_near:.2f} m < 远处地面 {floor_far:.2f} m",
    )

    (_, reading1, distance1), (_, reading2, distance2) = results
    check(
        "幕 2 读出距离",
        abs(reading1 - distance1) < DEPTH_TOL_M,
        f"深度读数 {reading1:.2f} m，按位置算约 {distance1:.2f} m，相差 {abs(reading1 - distance1):.2f} m（< {DEPTH_TOL_M}）",
    )
    check(
        "幕 3 挪远再量",
        reading2 > reading1 and abs(reading2 - distance2) < DEPTH_TOL_M,
        f"读数 {reading1:.2f} m → {reading2:.2f} m（挪远 {TARGET_SHIFT_X:+.1f} m）；"
        f"按位置算约 {distance2:.2f} m，相差 {abs(reading2 - distance2):.2f} m（< {DEPTH_TOL_M}）",
    )
    _logger.info(
        "[解释] 深度图不关心颜色：只要知道每个像素离相机多远，就能判断前方有没有东西、有多远。"
        "打开 outputs 目录里的彩色图和深度图对照看。"
    )
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="第 38 课：看物体有多远（阶段 7）")
    parser.add_argument("--addr", default="localhost:50051", help="OrcaLab gRPC 地址")
    parser.add_argument(
        "--default-scene",
        action="store_true",
        help="用脚本默认配方摆场景（兜底，地面 + 相机支架 + 蓝色方块上的黄色小方块）；不指定则使用你自己的场景",
    )
    parser.add_argument("--output", default="outputs/lesson_38", help="图像的保存目录")
    args = parser.parse_args()

    setup_console_logging()
    report_rundata(args.addr, "beginscene")  # 运行数据上报（旁路遥测，失败不阻断课程）

    _logger.info("=" * 60)
    _logger.info("第 38 课：看物体有多远 — 深度图")
    _logger.info(f"  相机 {CAMERA}；图像存到 {pathlib.Path(args.output)}")
    _logger.info("=" * 60)

    if args.default_scene:
        _logger.info("[兜底] 使用默认配方重建教学场景（地面 + 相机支架 + 蓝色方块上的黄色小方块）")
        clear_scene(args.addr)
        spawn_recipe(args.addr, build_default_recipe())  # 不关闭：教学场景保持存活到仿真结束

    env = sim_link.connect_simulation_env(args.addr)
    camera_name = find_camera(env, CAMERA)
    target_body = find_body(env, _TARGET_KEYWORD)
    if camera_name is None or target_body is None:
        _logger.error(
            "本课需要相机支架（camera_stand，自带 camera_head 相机）和一个 cube_small 小方块。"
            "把它们拖入场景，或加 --default-scene 运行默认配方。"
        )
        env.close()
        return 1
    try:
        camera_pose(env, camera_name)  # 课程的对照值要用的相机位置和视线方向
    except LookupError as exc:
        _logger.error(f"{exc}本课需要带 camera_head 相机的相机支架（camera_stand）。")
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
