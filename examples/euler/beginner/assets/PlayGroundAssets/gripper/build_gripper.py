"""用 sand3d 生成夹爪台座的视觉网格（底座 + 门型架 + 平台板 + 手指）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    <conda-base>/envs/sand3d/bin/python examples/euler/beginner/assets/PlayGroundAssets/gripper/build_gripper.py

产物（与本脚本同目录，单位米、Z 轴向上）：
    gripper_base.obj   立柱 + 底部法兰底座，原点 = 立柱底面中心（base 原点）
    gripper_frame.obj  门型架（双侧柱 + 顶梁一体），原点 = base 原点
    gripper_plate.obj  平台板 280×540×16 mm @ (0, 0, 508)
    finger_pad.obj     手指 40×30×276 mm，原点 = 指垫中心（finger body 原点）

网格只负责显示（gripper.xml 里设 contype="0" conaffinity="0"）：碰撞由
XML 的基本几何体承担（立柱/平台/侧柱/顶梁/指垫的隐形 box），物理与
36 课教学数字（开口、夹持力、停在物面）不受网格影响。

造型边界（XML 头部注释「门型架的几何边界」的硬约束，网格同样遵守）：
待夹物活动区 = x/y 各 ±150 mm、z 518–818 mm，网格不进入该区——
侧柱立在 y ±250，顶梁高出最高物 12 mm（z 830 > 818）。
"""

from __future__ import annotations

import pathlib

import sand3d as s3d

HERE = pathlib.Path(__file__).resolve().parent


def _to_z_up(obj_path: pathlib.Path) -> None:
    """把 sand3d 导出的 Y-up 网格改回 Z-up：绕 x 轴转 -90°，并去掉法线和贴图坐标。

    与 camera_stand/build_camera_head.py 的转换一致。
    """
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
    """生成四个网格文件，并改写成 Z-up。"""
    s3d.empty_scene()

    # 注：sand3d 的 box/cylinder 默认底面在原点（z 0..h、x/y 居中），at() 先
    # 旋转后平移——下面的定位都按此写，落位与 gripper.xml 原 geom 一一对应。

    # 立柱 120×120×500（从地面 z=0 到 z=500，默认落位即所需）+ 底部法兰
    # 180×180×12（坐地，增稳的视觉）
    column = s3d.soften(s3d.box("column", 120, 120, 500), 10)
    flange = s3d.soften(s3d.box("flange", 180, 180, 12), 5)
    base = s3d.join(column, flange)

    # 门型架：双侧柱 60×50×350（z 500..850，即原 pos z=675 半高 175）
    # + 顶梁 40×500×40（z 830..870，高出最高待夹物 12 mm），融合成一体
    post_l = s3d.soften(s3d.box("post_l", 60, 50, 350), 6)
    s3d.at(post_l, y=250, z=500)
    post_r = s3d.soften(s3d.box("post_r", 60, 50, 350), 6)
    s3d.at(post_r, y=-250, z=500)
    rail = s3d.soften(s3d.box("rail", 40, 500, 40), 8)
    s3d.at(rail, z=830)
    frame = s3d.join(post_l, post_r, rail)

    # 平台板：280×540×16，z 500..516（顶面 516，待夹物坐在上面）
    plate = s3d.soften(s3d.box("plate", 280, 540, 16), 6)
    s3d.at(plate, z=500)

    # 手指：圆角竖板 40×30×276，中心在原点（= 指垫中心，finger body 原点）
    finger = s3d.soften(s3d.box("finger", 40, 30, 276), 5)
    s3d.at(finger, z=-138)

    for name, part in (
        ("gripper_base", base),
        ("gripper_frame", frame),
        ("gripper_plate", plate),
        ("finger_pad", finger),
    ):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
