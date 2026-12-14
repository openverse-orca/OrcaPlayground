"""用 sand3d 生成速度伺服轮的视觉网格（阶段 5 课 28）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    <conda-base>/envs/sand3d/bin/python examples/euler/beginner/assets/PlayGroundAssets/wheel_velocity/build_wheel.py

背景（视口实测踩坑）：OrcaLab 对 MJCF cylinder 基本体只按 12 段镶嵌显示
（MjcfImporter.cpp CreateCylinderUsdMesh(12, 12)）——D600 的轮盘看起来
是 12 边形。本目录网格接管视觉，物理基本体在 XML 里转隐形（group=3，
只管显示分组、不动物理），质量/转动惯量/碰撞与 28 课教学数字逐项保留。
视口实测二：光秃秃两段轴头悬在半空很诡异——加双侧支架（轴承座咬住
轴头、立柱落地）把轮子「托起」；实测三：高支架（轴心 0.8 m）仍被读
成「机器人」（盘=头、柱=腿）——支架刻意做矮（轴心 0.4 m、脚板底
-0.39），让轮盘在视觉上压倒支架。轮盘仍离地 0.1 m（28 课纯旋转、无
地面接触的教学意图不变）；支架纯视觉（mass=0、无碰撞）、近黑色。

产物（与本脚本同目录，单位米、Z 轴向上）：
    wheel_disc.obj   轮盘 D600×100（r 300、半宽 50），圆角 4；原点 = 轮轴心
    wheel_spoke.obj  辐条横杆 560×104×40（凸出盘面 2 mm/侧），居中
    wheel_axle.obj   轴头 D30×34，原点 = 轴段中心（XML 里两个 geom 按 ±y72 镜像放）
    wheel_stand.obj  支架侧件（轴承座 + 立柱 + 底脚），原点 = 轴承孔中心
                     （= 轮轴心；XML 里两个 geom 按 ±y105 镜像放，脚板
                     底面 -0.39：spawn 轴心 0.4 m 时正好坐实地面 0.01）

配色（视口洗白 ×0.5 校色，同 car_diff 惯例）：盘 0.50 系灰→0.25、轴头
0.40 系灰→0.20（原值在视口被洗成近白）；辐条黄保持高饱和。色值在 XML。
"""

from __future__ import annotations

import math
import pathlib

import sand3d as s3d

HERE = pathlib.Path(__file__).resolve().parent


def _to_z_up(obj_path: pathlib.Path) -> None:
    """把 sand3d 导出的 Y-up 网格改回 Z-up（绕 x 轴转 -90°），并补写平滑法线。

    法线（vn）必须写进 OBJ——OrcaLab 的 MJCF→USD 导入器只认 OBJ 自带
    法线，缺失即整批丢弃、引擎退回平面着色，圆柱/圆角会显成多边棱面
    （视口实测：轮胎棱面感的根因；sand3d 的 OBJ 导出不写法线，需在此
    自补）。

    平滑规则同 Blender「按角度平滑」：同一顶点上法线夹角小于折角阈值
    （30°）的面归为一组、面积加权平均——圆柱 5.6°/圆角 ~12° 的微折角
    平滑过渡，盒子的 90° 真锐边各自成组、保持锐利。
    与 car_diff/build_car.py、gripper/build_gripper.py 一致。
    """
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            _, x, y, z = line.split()[:4]
            # Y-up 的 (x, y, z) 对应 Z-up 的 (x, -z, y)
            verts.append((float(x), -float(z), float(y)))
        elif line.startswith("f "):
            faces.append([int(tok.split("/")[0]) - 1 for tok in line.split()[1:]])

    # 每面面积加权法线（Newell）：保留非单位向量作组平均的权重
    face_n_raw: list[tuple[float, float, float]] = []
    for f in faces:
        nx = ny = nz = 0.0
        for k, i in enumerate(f):
            x1, y1, z1 = verts[i]
            x2, y2, z2 = verts[f[(k + 1) % len(f)]]
            nx += (y1 - y2) * (z1 + z2)
            ny += (z1 - z2) * (x1 + x2)
            nz += (x1 - x2) * (y1 + y2)
        face_n_raw.append((nx, ny, nz))
    face_n_unit = []
    for nx, ny, nz in face_n_raw:
        length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        face_n_unit.append((nx / length, ny / length, nz / length))

    # 顶点光滑组：[{面积加权和, vn 行号}]；与组平均夹角 <30° 的面并入
    cos_crease = math.cos(math.radians(30.0))
    groups: dict[int, list[tuple[list[float], int]]] = {}
    vn_list: list[tuple[float, float, float]] = []
    corner_vn: list[list[int]] = []
    for fi, f in enumerate(faces):
        fn, fn_raw = face_n_unit[fi], face_n_raw[fi]
        row: list[int] = []
        for i in f:
            gs = groups.setdefault(i, [])
            hit = -1
            for g in gs:
                gx, gy, gz = g[0]
                gl = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
                if (fn[0] * gx + fn[1] * gy + fn[2] * gz) / gl >= cos_crease:
                    g[0][0] += fn_raw[0]
                    g[0][1] += fn_raw[1]
                    g[0][2] += fn_raw[2]
                    hit = g[1]
                    break
            if hit < 0:
                vn_list.append(fn)  # 占位，收尾回填组平均
                gs.append(([fn_raw[0], fn_raw[1], fn_raw[2]], len(vn_list) - 1))
                hit = len(vn_list) - 1
            row.append(hit)
        corner_vn.append(row)
    for gs in groups.values():
        for g in gs:
            gx, gy, gz = g[0]
            gl = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
            vn_list[g[1]] = (gx / gl, gy / gl, gz / gl)

    out = ["# sand3d mesh, metres, Z up, smoothed normals"]
    out += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    out += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vn_list]
    out += [
        "f " + " ".join(f"{i + 1}//{j + 1}" for i, j in zip(f, cn))
        for f, cn in zip(faces, corner_vn)
    ]
    obj_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(
        f"{obj_path.name}: x {min(v[0] for v in verts):.3f}..{max(v[0] for v in verts):.3f}  "
        f"y {min(v[1] for v in verts):.3f}..{max(v[1] for v in verts):.3f}  "
        f"z {min(v[2] for v in verts):.3f}..{max(v[2] for v in verts):.3f}  "
        f"v={len(verts)} vn={len(vn_list)} f={len(faces)}"
    )


def main() -> None:
    """生成三个网格文件，并补写平滑法线改回 Z-up。"""
    s3d.empty_scene()

    # 注：sand3d 的 box/cylinder 默认底面在原点（z 0..h、x/y 居中），at() 是
    # 先旋转后平移且单次调用有效。尺寸与 XML 隐形物理 geom 逐位一致。

    # 轮盘：D600×100，圆角 4；单次 at 转轴向沿 y 且居中（z 0..100 → y ±50）
    disc = s3d.soften(s3d.cylinder("disc", 600, 100), 4)
    s3d.at(disc, rx=90, y=50)

    # 辐条：横杆 560×104×40，圆角 4；居中（box 的 z 0..40 → 平移 -20）
    spoke = s3d.soften(s3d.box("spoke", 560, 104, 40), 4)
    s3d.at(spoke, z=-20)

    # 轴头：D30×34（物理 size 的 0.017 是半长），圆角 1；原点 = 轴段中心
    # （z 0..34 → y ±17）
    axle = s3d.soften(s3d.cylinder("axle", 30, 34), 1)
    s3d.at(axle, rx=90, y=17)

    # 支架侧件（原点 = 轴承孔中心 = 轮轴心高度，两侧镜像摆）：
    # 轴承座先铣出 D32 贯通孔（轴头 D30 穿过，1 mm/侧视觉间隙），
    # 再与立柱、底脚拼成一件
    block = s3d.soften(s3d.box("block", 40, 44, 44), 3)
    s3d.at(block, z=-22)  # 轴承座 z -22..22，居中包住轮轴心
    bore = s3d.cylinder("bore", 32, 60)
    s3d.at(bore, rx=90, y=30)  # 贯通孔 y ±30（座深 y ±22），轴向沿 y
    s3d.cut(block, bore)
    post = s3d.soften(s3d.box("post", 30, 26, 356), 2)
    s3d.at(post, z=-378)  # 立柱 z -378..-22：轴承座底到脚板顶
    foot = s3d.soften(s3d.box("foot", 130, 90, 12), 2)
    s3d.at(foot, z=-390)  # 脚板 z -390..-378：底面 -0.39（spawn 0.4 → 地面 0.01）
    stand = s3d.join(block, post, foot)

    for name, part in (
        ("wheel_disc", disc),
        ("wheel_spoke", spoke),
        ("wheel_axle", axle),
        ("wheel_stand", stand),
    ):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
