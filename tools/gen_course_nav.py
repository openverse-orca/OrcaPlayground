"""课程导航生成器 — 从 42 份 example.yaml 自动生成新手导航总表。

单一数据源是各课 example.yaml：本脚本扫描全部课程元数据，
生成 docs/beginner/START_HERE.md（课程总表 + 安装 + 第一课
命令；资产订阅总表）。

禁止手工双写：改了 example.yaml 后重跑本脚本，导航随之同步。

> OrcaLab 启动菜单曾一并生成于 .orcalab/config.toml，
> 2026-12-14 用户裁决移除：42 项菜单过长、OrcaLab 内不便查找，
> 课程入口由 START_HERE 承担。将来需要精简菜单（如按阶段入口）时
> 从本文件 git 历史找回 render_orcalab_toml。

用法:
    python tools/gen_course_nav.py          # 生成（幂等，每次全量重写）
    python tools/gen_course_nav.py --check  # 只校验产物是否与元数据一致（不写文件）

退出码: 0 成功 / 1 产物过期或元数据异常（--check 模式下产物过期即 1）。
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# 脚本方式运行时 sys.path[0] 是 tools/，仓库根需自举（与 smoke_test_lessons.py 同款）
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_BEGINNER_DIR = _REPO_ROOT / "examples" / "euler" / "beginner"
_START_HERE = _REPO_ROOT / "docs" / "beginner" / "START_HERE.md"

# 阶段短句（与阶段标题同一套措辞）
_STAGE_TITLES = {
    1: ("场景基础", "第一次看见自己的场景"),
    2: ("场景编辑", "像搭积木一样编辑场景"),
    3: ("仿真时间", "让时间开始流动"),
    4: ("物理交互", "体验真实的物理交互"),
    5: ("单关节控制", "从一个关节开始控制"),
    6: ("机器人控制", "控制完整机器人"),
    7: ("感知", "让机器人读到世界"),
}

# 场景模式的导航话术（渐进式场景主导权）
_SCENE_MODE_HINT = {
    "spawn": "脚本配方——改配方区参数做实验",
    "flexible": "自己的场景，或 `--default-scene` 兜底",
    "prepared": "课程备好的场景",
}

_CHALLENGE_TYPE_ZH = {"swap": "替换", "combine": "组合", "predict": "先猜再验证"}

_PREREQ_RE = re.compile(r"lesson_(\d+)_\w+")


def load_lessons() -> list[dict[str, object]]:
    """扫描并解析全部课程元数据，按 (stage, id) 排序返回。

    Raises:
        SystemExit: 找不到任何 example.yaml（目录结构异常）。
    """
    lessons: list[dict[str, object]] = []
    for path in sorted(_BEGINNER_DIR.glob("stage*/lesson_*/example.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["_module"] = path.parent.name  # lesson_01_hello_world（模块名 = 目录名）
        data["_dir"] = path.parent.parent.name  # stage1_scene_basics
        lessons.append(data)
    if not lessons:
        print(f"[ERROR] 未在 {_BEGINNER_DIR} 下发现任何 stage*/lesson_*/example.yaml", file=sys.stderr)
        raise SystemExit(1)
    return sorted(lessons, key=lambda d: (int(d["stage"]), int(d["id"])))


def _prereq_ids(lesson: dict[str, object]) -> str:
    """前置课程渲染为编号列表（lesson_30_pd_control → 30）。"""
    ids = []
    for item in lesson.get("prerequisites") or []:
        match = _PREREQ_RE.match(str(item))
        ids.append(match.group(1) if match else str(item))
    return "、".join(ids) if ids else "无"


def render_start_here(lessons: list[dict[str, object]]) -> str:
    """渲染 START_HERE.md 全文（总表与订阅表的结构与话术）。"""
    first = lessons[0]
    lines: list[str] = []
    add = lines.append

    add("# START_HERE — 新手村导航")
    add("")
    add("> 本页由 `tools/gen_course_nav.py` 从各课 `example.yaml` **自动生成**")
    add("> （单一数据源，勿手工编辑）。改了课程元数据后重新运行生成器。")
    add("")
    add(f"会一点 Python 但没碰过机器人仿真？从这里出发：42 节课（01–42 已交付、")
    add("43–48 规划中）带你从往场景里放一个方块，走到让机器人为你动起来。")
    add("")
    add("## 第一步：跑起第一课")
    add("")
    add("环境与资产按下面「安装」备好后，一条命令开始：")
    add("")
    add("```bash")
    add(str(first["entry"]))
    add("```")
    add("")
    add(f"终端出现「场景已就绪」、视口出现地面和方块——恭喜，链路全通（预期效果：{first['expected_result']}）。")
    add("之后每课只是换一个模块名运行。")
    add("")
    add("## 安装（从零到跑起第一课）")
    add("")
    add("1. 拿到本仓库源码：`git clone https://github.com/openverse-orca/OrcaPlayground.git`")
    add("   （源码包直接可读可改，不装进 site-packages）")
    add("2. 准备 Python 环境：`conda activate orca`（还没有？先克隆安装 OrcaGym 开发版")
    add("   https://github.com/openverse-orca/OrcaGym ，再回来）")
    add("3. 启动 OrcaLab 客户端并进入 Studio 视口（课程经 localhost:50051 与它通信）")
    add("4. 在资产库 https://simassets.orca3d.cn/ 订阅下表资产包，并在 OrcaLab 顶栏")
    add("   「资产 → 同步资产」（或重启 OrcaLab）")
    add("5. 回到「第一步」跑起第一课。遇到报错：先看[第 01 课 README](")
    add("   ../../examples/euler/beginner/stage1_scene_basics/lesson_01_hello_world/README.md) 的常见问题表")
    add("")
    add("## 资产包订阅总表")
    add("")

    packages: dict[str, list[int]] = collections.defaultdict(list)
    for lesson in lessons:
        for package in lesson.get("asset_packages") or []:
            packages[package].append(int(lesson["id"]))
    add("| 订阅状态 | 使用课程 |")
    add("|---|---|")
    for package in sorted(packages):
        used = packages[package]
        span = f"{min(used):02d}–{max(used):02d}" if len(used) > 1 else f"{used[0]:02d}"
        add(f"| ✅ 已在 OrcaLab 资产库中订阅 **{package}** 资产包 | 第 {span} 课 |")
    add("")
    add("## 课程总表（按阶段）")
    add("")

    for stage, group in _group_by_stage(lessons):
        short, slogan = _STAGE_TITLES[stage]
        add(f"### 阶段 {stage} · {short} —— {slogan}")
        add("")
        add("| 课 | 标题 | 场景 | 小挑战 | 前置 | 运行 |")
        add("|---|---|---|---|---|---|")
        for lesson in group:
            mode_hint = _SCENE_MODE_HINT[str(lesson["scene_mode"])]
            challenge_zh = _CHALLENGE_TYPE_ZH.get(str(lesson["challenge_type"]), str(lesson["challenge_type"]))
            if "stage_challenge" in lesson:
                challenge_zh += "，**阶段毕业挑战**"
            add(
                f"| {int(lesson['id']):02d} | {lesson['title']} | {mode_hint} "
                f"| {challenge_zh} | {_prereq_ids(lesson)} | `{lesson['entry']}` |"
            )
        add("")

    add("## 毕业挑战一览（阶段末课）")
    add("")
    add("| 阶段 | 毕业课 | 挑战 |")
    add("|---|---|---|")
    for lesson in lessons:
        if "stage_challenge" in lesson:
            summary = str(lesson["stage_challenge"]).split("：", 1)[-1]
            summary = summary.split("。")[0]
            add(f"| {int(lesson['stage'])} | {int(lesson['id']):02d} {lesson['title']} | {summary} |")
    add("")
    add("## 学完之后")
    add("")
    add("- 阶段 8（43–48，任务实践）规划中；完成后在此更新导航")
    add("- 进阶路线：待公布")
    add("")
    return "\n".join(lines) + "\n"


def _group_by_stage(lessons: list[dict[str, object]]) -> list[tuple[int, list[dict[str, object]]]]:
    """按 stage 聚合（保持 stage 升序），供总表分节。"""
    grouped: dict[int, list[dict[str, object]]] = collections.defaultdict(list)
    for lesson in lessons:
        grouped[int(lesson["stage"])].append(lesson)
    return sorted(grouped.items())


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 START_HERE.md")
    parser.add_argument("--check", action="store_true", help="只校验产物是否最新（不写文件）")
    args = parser.parse_args()

    lessons = load_lessons()
    start_here = render_start_here(lessons)

    if args.check:
        if not _START_HERE.exists() or _START_HERE.read_text(encoding="utf-8") != start_here:
            print(
                f"[FAIL] 产物与 example.yaml 不同步，请重新运行生成器：{_START_HERE.relative_to(_REPO_ROOT)}",
                file=sys.stderr,
            )
            return 1
        print(f"[OK] 42 课导航产物均为最新（{len(lessons)} 份 example.yaml）")
        return 0

    _START_HERE.parent.mkdir(parents=True, exist_ok=True)
    _START_HERE.write_text(start_here, encoding="utf-8")
    print(f"[OK] 已生成 {len(lessons)} 课导航：{_START_HERE.relative_to(_REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
