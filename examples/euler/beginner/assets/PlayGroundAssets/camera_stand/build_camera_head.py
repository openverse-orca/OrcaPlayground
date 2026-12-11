"""用 sand3d 生成相机支架的相机头网格（日常相机外形：机身、手柄、取景器、镜头筒）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    python examples/euler/beginner/assets/PlayGroundAssets/camera_stand/build_camera_head.py

产物（与本脚本同目录）：
    camera_body.obj  机身 + 手柄 + 取景器 + 快门钮 + 模式转盘 + 镜头筒（一整个网格）
    lens_ring.obj    镜头前圈的装饰环

坐标约定：网格原点是相机位置，+X 是镜头朝向，+Y 向左，+Z 向上，单位是米。
相机位置离镜头前缘约 2 cm，整只相机头都在相机近裁剪面（0.2 m）以内，
所以不会出现在相机自己拍到的画面里。
"""

from __future__ import annotations

import pathlib

import sand3d as s3d

# 机身：宽 150 mm、高 95 mm、厚 60 mm；镜头筒直径 70 mm、长 58 mm。
# 机身在相机位置后方 40–100 mm，镜头筒伸到相机位置前方 18 mm。
_BODY_W = 150  # 机身宽度（沿 y）
_BODY_H = 95  # 机身高度（沿 z）
_BODY_D = 60  # 机身厚度（沿 x）
_BODY_X = -70  # 机身中心在 x 方向的位置
_BARREL_D = 70  # 镜头筒直径
_BARREL_L = 58  # 镜头筒长度

HERE = pathlib.Path(__file__).resolve().parent


def camera_body() -> object:
    """机身、手柄、取景器、快门钮、模式转盘和镜头筒，融合成一个实体。"""
    half_h = _BODY_H / 2
    body = s3d.soften(s3d.box("body", _BODY_D, _BODY_W, _BODY_H), 6)
    s3d.at(body, x=_BODY_X, z=-half_h)

    # 手柄：在机身的右手一侧（-Y），比机身略厚、略高
    grip = s3d.soften(s3d.box("grip", 74, 40, 100), 8)
    s3d.at(grip, x=_BODY_X + 2, y=-57, z=-50)

    # 取景器：机顶中央的凸起
    evf = s3d.soften(s3d.box("evf", 42, 40, 30), 5)
    s3d.at(evf, x=_BODY_X - 10, z=half_h)

    # 快门钮（手柄上方）和模式转盘（机身左肩）
    shutter = s3d.cylinder("shutter", 12, 4)
    s3d.at(shutter, x=_BODY_X + 25, y=-57, z=half_h)
    dial = s3d.cylinder("dial", 26, 5)
    s3d.at(dial, x=_BODY_X - 10, y=52, z=half_h)

    # 镜头筒：圆柱默认沿 z，绕 y 转 90° 后沿 x，从机身前脸伸到相机位置前方
    barrel = s3d.soften(s3d.cylinder("barrel", _BARREL_D, _BARREL_L), 3)
    s3d.at(barrel, x=_BODY_X + _BODY_D / 2, ry=90)

    return s3d.join(body, grip, evf, shutter, dial, barrel)


def lens_ring() -> object:
    """镜头前圈的装饰环：套在镜头筒外壁上。"""
    ring = s3d.tube("ring", _BARREL_D + 4, _BARREL_D - 1, 4)
    s3d.at(ring, x=10, ry=90)
    return ring


def _to_z_up(obj_path: pathlib.Path) -> None:
    """把 sand3d 导出的 Y-up 网格改回 Z-up：绕 x 轴转 -90°，并去掉法线和贴图坐标。"""
    lines = obj_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for line in lines:
        if line.startswith("v "):
            _, x, y, z = line.split()[:4]
            # Y-up 的 (x, y, z) 对应 Z-up 的 (x, -z, y)
            px, py, pz = float(x), -float(z), float(y)
            out.append(f"v {px:.6f} {py:.6f} {pz:.6f}")
            xs.append(px)
            ys.append(py)
            zs.append(pz)
        elif line.startswith("f "):
            out.append("f " + " ".join(part.split("/")[0] for part in line.split()[1:]))
    obj_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(
        f"{obj_path.name}: x {min(xs):.3f}..{max(xs):.3f}  "
        f"y {min(ys):.3f}..{max(ys):.3f}  z {min(zs):.3f}..{max(zs):.3f}"
    )


def main() -> None:
    """生成两个网格文件，并改写成 Z-up。"""
    s3d.empty_scene()
    for name, part in (("camera_body", camera_body()), ("lens_ring", lens_ring())):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
