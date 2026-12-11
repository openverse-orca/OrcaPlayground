"""用 sand3d 生成差速小车的视觉网格（按 V1 设计稿造型）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    <conda-base>/envs/sand3d/bin/python examples/euler/beginner/assets/PlayGroundAssets/car_diff/build_car.py

设计稿（.trae_history/car_design_v1_teal.jpg）要点：
  低趴圆角楔形车身，车头端面内收斜切下压；车顶中央内凹圆角盖板
  （电池仓盖语义，与顶面齐平略凹）；车头一枚橙色圆角按钮块（FR-A07
  朝向标记）；超大圆盘轮——深灰近黑胎、封闭圆盘式毂盖（盘面极简、
  仅中心一枚小圆点）。白色丝印符号不做（第四轮视口实测：白色小件
  在过曝环境里读作歪胶布，已否决）。

产物（与本脚本同目录，单位米、Z 轴向上）：
    car_body.obj    楔形圆角车身 + 顶面凹槽，原点 = 车身中心（chassis 原点）
    car_lid.obj     内嵌盖板 140×80×3，顶面比车顶低 1 mm
    car_nose.obj    车头橙色按钮 24×90×14，凸出车头端面 7 mm
    wheel_tire.obj  轮胎 圆角圆柱 D100×60 mm，原点 = 轮心（轴向沿 y）
    wheel_hub.obj   封闭圆盘毂盖 D84×63 mm（盖面仅露轮胎 1.5 mm）
    hub_dot.obj     毂心小圆点 D12×66 mm（橙色，凸出盘面 1.5 mm）

网格只负责显示（car_diff.xml 里设 mass="0" contype="0"）：碰撞由
XML 的基本几何体承担（底盘盒 + 轮碰撞球），物理与教学数字不受网格
影响。配色沿用第四轮视口校色定稿（深鸭绿车身 + 焙茶橙点缀 + 近黑轮），
色值写在 XML 的 material 里。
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


def car_shell() -> object:
    """车身壳：楔形侧视轮廓挤出（车头斜切下压）+ 顶面凹槽（内嵌盖板让位）。

    侧视轮廓（x, 高度 mm）：全长 320、全高 60；车头端面高 16，斜面
    从 (160, 16) 升到 (115, 60)；车尾上收 (-150, 60) → (-160, 50)。
    """
    outline = s3d.poly([
        (-160, 0),   # 后底角
        (160, 0),    # 前底角
        (160, 16),   # 车头端面上部（斜切起点）
        (115, 60),   # 车顶前沿（斜面终点）
        (-150, 60),  # 车顶后沿
        (-160, 50),  # 车尾上收
    ])
    shell = s3d.extrude("shell", outline, 200, both=True)
    # extrude 的轮廓在 x-y 平面、沿 z 挤出；先旋转（轮廓高度 y → 立起为 z）
    # 再平移，让车身上下居中（z ±30）
    s3d.at(shell, rx=90, z=-30)
    # 顶面凹槽：车顶中央 150×90、深 4 mm，盖板嵌在里面（与顶面齐平略凹）
    cutter = s3d.soften(s3d.box("cutter", 150, 90, 6), 4)
    s3d.at(cutter, z=29)  # z 26..32：穿过顶面（30）往下 4 mm
    s3d.cut(shell, cutter)
    s3d.soften(shell, 10)
    return shell


def car_lid() -> object:
    """内嵌盖板：140×80×3，放在凹槽里、顶面比车顶低 0.5 mm。

    底面抬高 0.5 mm（z 26.5..29.5）：与凹槽底（26）和车顶（30）都不
    共面——底面若与凹槽底重合会 Z-fighting（视口实测：顶盖闪烁）。
    """
    lid = s3d.soften(s3d.box("lid", 140, 80, 3), 2)
    s3d.at(lid, z=26.5)  # box 底面在原点：平移后 z 26.5..29.5
    return lid


def car_nose() -> object:
    """车头橙色按钮块：凸出车头端面 7 mm（FR-A07 朝向标记）。"""
    nose = s3d.soften(s3d.box("nose", 24, 90, 14), 5)
    # box 底面在原点：平移 z=-28 → z -28..-14（车头端面 z -30..-14 内）
    s3d.at(nose, x=155, z=-28)
    return nose


def main() -> None:
    """生成六个网格文件，并改写成 Z-up。"""
    s3d.empty_scene()

    # 轮胎：D100×60，圆角 8；单次 at（先旋转后平移）使轴向沿 y 且轮心居中
    tire = s3d.soften(s3d.cylinder("tire", 100, 60), 8)
    s3d.at(tire, rx=90, y=30)

    # 封闭圆盘毂盖：D84×63，盖住轮胎外侧面、仅露头 1.5 mm（盘面极简）
    hub_cap = s3d.soften(s3d.cylinder("hub_cap", 84, 63), 2)
    s3d.at(hub_cap, rx=90, y=31.5)

    # 毂心小圆点：D12×66，凸出盘面 1.5 mm（盘面上唯一的图形元素）
    hub_dot = s3d.cylinder("hub_dot", 12, 66)
    s3d.at(hub_dot, rx=90, y=33)

    for name, part in (
        ("car_body", car_shell()),
        ("car_lid", car_lid()),
        ("car_nose", car_nose()),
        ("wheel_tire", tire),
        ("wheel_hub", hub_cap),
        ("hub_dot", hub_dot),
    ):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
