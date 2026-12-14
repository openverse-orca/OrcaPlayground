"""用 sand3d 生成力矩旋臂的视觉网格（阶段 5 课 29/30：支柱 + 端球）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    <conda-base>/envs/sand3d/bin/python examples/euler/beginner/assets/PlayGroundAssets/rotor/build_rotor.py

背景（视口实测踩坑，同 wheel_velocity/、pendulum/）：OrcaLab 对 MJCF
cylinder/sphere 基本体只按 12 段/12×12 镶嵌显示（MjcfImporter.cpp）——
D60 支柱和 D140 端球的轮廓棱面可见。本目录网格接管视觉，物理基本体
在 XML 里转隐形（group=3），质量/惯量/碰撞与 29/30 课教学数字保留。
旋臂梁是盒子（12 段问题不存在），保持原样不网格化。

产物（与本脚本同目录，原点约定与原物理 geom 的 pos 对齐）：
    rotor_pillar.obj  支柱 D60×90，原点 = 柱段中心（XML 里 pos 0 0 -0.08）
    rotor_tip.obj     端球 D140，原点 = 球心（XML 里 pos 1.0 0 0）
"""

from __future__ import annotations

import math
import pathlib

import sand3d as s3d

HERE = pathlib.Path(__file__).resolve().parent


def _to_z_up(obj_path: pathlib.Path) -> None:
    """把 sand3d 导出的 Y-up 网格改回 Z-up（绕 x 轴转 -90°），并补写平滑法线。

    法线（vn）必须写进 OBJ——OrcaLab 的 MJCF→USD 导入器只认 OBJ 自带
    法线，缺失即整批丢弃、引擎退回平面着色，圆柱/球面会显成棱面
    （sand3d 的 OBJ 导出不写法线，需在此自补）。

    平滑规则同 Blender「按角度平滑」：同一顶点上法线夹角小于折角阈值
    （30°）的面归为一组、面积加权平均。
    与 car_diff/build_car.py、wheel_velocity/build_wheel.py 一致。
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
    """生成支柱与端球网格，并补写平滑法线改回 Z-up。"""
    s3d.empty_scene()

    # 注：sand3d 的 box/cylinder 默认底面在原点（z 0..h、x/y 居中），sphere
    # 底面搁在 Z=0（球心 d/2）。原点按产物注释的约定对齐物理 geom 的 pos。

    # 支柱：D60×90，圆角 2；原点 = 柱段中心（z 0..90 → 平移 -45）
    pillar = s3d.soften(s3d.cylinder("pillar", 60, 90), 2)
    s3d.at(pillar, z=-45)

    # 端球：D140；原点 = 球心（球心 z=70 → 平移 -70）
    tip = s3d.sphere("tip", 140)
    s3d.at(tip, z=-70)

    for name, part in (("rotor_pillar", pillar), ("rotor_tip", tip)):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
