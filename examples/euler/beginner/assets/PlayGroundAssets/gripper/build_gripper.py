"""用 sand3d 生成夹爪台座的视觉网格（变体 A：工业铝型材龙门风）。

运行环境：sand3d conda 环境（Python 3.11 + Blender 运行库），在仓库根目录执行：
    <conda-base>/envs/sand3d/bin/python examples/euler/beginner/assets/PlayGroundAssets/gripper/build_gripper.py

设计（变体 A：工业铝型材龙门风）：
  真实龙门夹爪的机械结构——侧柱是固定的升降导轨柱（加高到
  z≈1050），**横梁是升降动子**（挂在两柱之间、随 lift 上下），
  手指再挂横梁底面、沿 y 合拢。梁端滑套贴柱前脸滑、指顶滑块贴
  梁底——力的传递链全程有实体支撑，不再有「悬空滑动」。

产物（与本脚本同目录，单位米、Z 轴向上）：
    gripper_base.obj        底板 + 铝型材立柱，原点 = 立柱底面中心（base 原点）
    gripper_base_slots.obj  立柱四面深色型材槽条，原点同上
    gripper_frame.obj       双侧导轨柱（固定，z 500..1050），原点 = base 原点
    gripper_beam.obj        升降横梁 + 梁端滑套 + 前脸槽条（动子，随 lift），
                            原点 = lifter 原点（= base 原点 + lift）
    gripper_plate.obj       工作台板 300×560×16 @ z 500..516
    finger_assembly.obj     指板 + 贴梁底滑块（ALU），原点 = 指垫中心（finger body 原点）
    finger_sleeve.obj       橙色橡胶箍 42×30×220（原点同上；内侧面 = 夹持面 |y|=175）

网格只负责显示（gripper.xml 里设 mass="0" contype="0"）；碰撞由 XML 的
基本几何体承担。升降（lifter）物理在 XML：横梁碰撞盒挂在 lifter 上
（mass 0.4 当配重），梁端与柱的贴合滑动用 contact exclude 排除（理想
导轨语义）。
"""

from __future__ import annotations

import math
import pathlib

import sand3d as s3d

HERE = pathlib.Path(__file__).resolve().parent


def _to_z_up(obj_path: pathlib.Path) -> None:
    """把 sand3d 导出的 Y-up 网格改回 Z-up（绕 x 轴转 -90°），并补写平滑法线。

    法线（vn）必须写进 OBJ——OrcaLab 的 MJCF→USD 导入器只认 OBJ 自带
    法线，缺失即整批丢弃、引擎退回平面着色，圆角会显成棱面（sand3d 的
    OBJ 导出不写法线，需在此自补）。

    平滑规则同 Blender「按角度平滑」：同一顶点上法线夹角小于折角阈值
    （30°）的面归为一组、面积加权平均——圆角 ~12° 的微折角平滑过渡，
    盒子的 90° 真锐边各自成组、保持锐利。
    与 car_diff/build_car.py、camera_stand/build_camera_head.py 一致。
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
    """生成七个网格文件，并改写成 Z-up。"""
    s3d.empty_scene()

    # 注：sand3d 的 box/cylinder 默认底面在原点（z 0..h、x/y 居中），at() 是
    # 先旋转后平移且单次调用有效（多次调用不叠加）。

    # 底板 + 立柱（ALU）：底板 200×200×12 坐地；立柱 120×120×500 从底板顶起
    plate0 = s3d.soften(s3d.box("mount", 200, 200, 12), 6)
    column = s3d.soften(s3d.box("column", 120, 120, 500), 4)
    s3d.at(column, z=12)
    base = s3d.join(plate0, column)

    # 立柱四面深色型材槽条（DARK）：22×22，嵌在四面中央（±48）
    slots = []
    for dx, dy in ((48, 0), (-48, 0), (0, 48), (0, -48)):
        slot = s3d.soften(s3d.box("slot", 22, 22, 486), 3)
        s3d.at(slot, x=dx, y=dy, z=13)
        slots.append(slot)
    base_slots = s3d.join(*slots)

    # 双侧导轨柱（ALU，固定）：60×60×550 @ y ±252、z 500..1050——
    # 横梁沿柱前脸的导轨面升降，柱顶（1050）高于梁最高位（1040）
    post_l = s3d.soften(s3d.box("post_l", 60, 60, 550), 4)
    s3d.at(post_l, y=252, z=500)
    post_r = s3d.soften(s3d.box("post_r", 60, 60, 550), 4)
    s3d.at(post_r, y=-252, z=500)
    frame = s3d.join(post_l, post_r)

    # 升降横梁（ALU，动子——mesh 原点 = lifter 原点）：
    # 梁 60×440×60 @ z 830..890（梁端 y ±220 止于柱内侧面 222 前，
    # 留 2 mm 装配缝）；梁端滑套（DARK，跨过梁端卡在柱身 y 向导轨
    # 上，凸出柱前脸 5 mm 贴面滑——「滑块卡轨」的装配重叠是恒定
    # 的，随梁同步升降不产生动态穿模）；梁前脸中央槽条（DARK）
    beam = s3d.soften(s3d.box("beam", 60, 440, 60), 6)
    s3d.at(beam, z=830)
    shoes = []
    for sy in (1, -1):
        shoe = s3d.soften(s3d.box(f"shoe_{sy}", 70, 46, 90), 5)
        s3d.at(shoe, y=sy * 225, z=815)
        shoes.append(shoe)
    slot = s3d.soften(s3d.box("beam_slot", 10, 420, 20), 3)
    s3d.at(slot, x=30, z=850)

    # 工作台板（STEEL）：300×560×16，顶面 z=516（待夹物坐在上面）
    plate = s3d.soften(s3d.box("plate", 300, 560, 16), 4)
    s3d.at(plate, z=500)

    # 手指组件（ALU，原点 = 指垫中心）：铝指板 40×24×300（z 相对 -138..162，
    # 即世界 530..830）+ 贴梁底滑块 56×40×20（世界 810..830，指顶贴在
    # 升降梁底面上，沿 y 合拢时贴梁底滑）
    finger_board = s3d.soften(s3d.box("finger_board", 40, 24, 300), 5)
    s3d.at(finger_board, z=-138)
    carriage = s3d.soften(s3d.box("carriage", 56, 40, 20), 5)
    s3d.at(carriage, z=142)
    finger_assembly = s3d.join(finger_board, carriage)

    # 橙色橡胶箍（ORANGE）：42×30×220，套在指板中下段（世界 z 530..750）；
    # y ±15 → 内侧面 |y| = 175 mm，与碰撞盒夹持面齐平（方块接触看得见的橙面）
    sleeve = s3d.soften(s3d.box("sleeve", 42, 30, 220), 2)
    s3d.at(sleeve, z=-138)

    for name, part in (
        ("gripper_base", base),
        ("gripper_base_slots", base_slots),
        ("gripper_frame", frame),
        ("gripper_beam", beam),
        ("gripper_beam_trims", s3d.join(*shoes, slot)),
        ("gripper_plate", plate),
        ("finger_assembly", finger_assembly),
        ("finger_sleeve", sleeve),
    ):
        target = HERE / f"{name}.obj"
        s3d.export(part, str(target))
        _to_z_up(target)

    # 清掉上一版的旧网格文件（改名后不再被 XML 引用）
    for stale in ("gripper_frame_slots.obj",):
        target = HERE / stale
        if target.exists():
            target.unlink()


if __name__ == "__main__":
    main()
