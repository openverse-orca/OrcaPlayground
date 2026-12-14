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

import math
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
    """把 sand3d 导出的 Y-up 网格改回 Z-up（绕 x 轴转 -90°），并补写平滑法线。

    法线（vn）必须写进 OBJ——OrcaLab 的 MJCF→USD 导入器只认 OBJ 自带
    法线，缺失即整批丢弃、引擎退回平面着色，圆柱/圆角会显成多边棱面
    （视口实测的棱面感根因；sand3d 的 OBJ 导出不写法线，需在此自补）。

    平滑规则同 Blender「按角度平滑」：同一顶点上法线夹角小于折角阈值
    （30°）的面归为一组、面积加权平均——圆柱/圆角的微折角平滑过渡，
    盒子的 90° 真锐边各自成组、保持锐利。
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
    """生成两个网格文件，并改写成 Z-up。"""
    s3d.empty_scene()
    for name, part in (("camera_body", camera_body()), ("lens_ring", lens_ring())):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)


if __name__ == "__main__":
    main()
