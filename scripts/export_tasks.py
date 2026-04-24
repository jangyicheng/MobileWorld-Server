#!/usr/bin/env python3
"""
Export mobile_world tasks to JSON (and optional Markdown).

Usage:
  uv run python scripts/export_tasks.py --out tasks_report.json --mdjson --md

The script discovers tasks via TaskRegistry when possible, falling back
to a per-file import scan. It records for each task:
- task_name
- app_names
- goal
- task_tags
- file_path (repo-relative when possible)
- has_mcp (bool)
- has_ask_user (bool)

Note: the script does not run tasks; it only inspects task classes.
"""
from __future__ import annotations

import argparse
import json
import sys
import inspect
import importlib.util
from pathlib import Path


def ensure_src_on_path(repo_root: Path) -> None:
    src = repo_root / "src"
    if src.exists():
        sys.path.insert(0, str(src))
    elif (repo_root / "mobile_world").exists():
        sys.path.insert(0, str(repo_root))


def safe_get_sourcefile(cls) -> str | None:
    try:
        return inspect.getsourcefile(cls) or inspect.getfile(cls)
    except Exception:
        return None


def task_info_from_instance(task_instance, repo_root: Path) -> dict:
    info: dict = {}
    cls = type(task_instance)
    info["task_name"] = getattr(task_instance, "name", cls.__name__)

    try:
        apps = task_instance.app_names
        info["app_names"] = list(apps) if apps is not None else []
    except Exception:
        info["app_names"] = []

    try:
        info["goal"] = (
            str(task_instance.goal)
            if getattr(task_instance, "goal", None) is not None
            else ""
        )
    except Exception:
        info["goal"] = ""

    try:
        tags = task_instance.task_tags
        info["task_tags"] = list(tags) if tags is not None else []
    except Exception:
        info["task_tags"] = []

    srcfile = safe_get_sourcefile(cls)
    if srcfile:
        spath = Path(srcfile).resolve()
        try:
            info["file_path"] = str(spath.relative_to(repo_root))
        except Exception:
            info["file_path"] = str(spath)
        try:
            content = spath.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            content = ""
    else:
        info["file_path"] = None
        content = ""

    info["has_mcp"] = "mcp" in content
    info["has_ask_user"] = "ask_user" in content
    return info


def load_registry(definitions_path: Path):
    from mobile_world.tasks.registry import TaskRegistry

    return TaskRegistry(task_set_path=str(definitions_path))


def fallback_scan_and_load(definitions_path: Path, repo_root: Path) -> list[dict]:
    tasks: list[dict] = []
    try:
        from mobile_world.tasks.base import BaseTask
    except Exception:
        BaseTask = None

    for py in definitions_path.rglob("*.py"):
        if py.name == "__init__.py":
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                str(py.with_suffix("")), str(py)
            )
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            if BaseTask is None:
                try:
                    from mobile_world.tasks.base import BaseTask as BT

                    BaseTask = BT
                except Exception:
                    BaseTask = None

            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    BaseTask is not None
                    and issubclass(obj, BaseTask)
                    and obj is not BaseTask
                    and obj.__module__ == module.__name__
                ):
                    try:
                        inst = obj()
                        info = task_info_from_instance(inst, repo_root)
                        if not info.get("file_path"):
                            try:
                                info["file_path"] = str(py.relative_to(repo_root))
                            except Exception:
                                info["file_path"] = str(py)
                        tasks.append(info)
                    except Exception:
                        # skip classes that fail to instantiate
                        continue
        except Exception:
            # skip modules that fail to import
            continue

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Export mobile_world tasks to JSON/MD")
    parser.add_argument(
        "--definitions",
        "-d",
        default="src/mobile_world/tasks/definitions",
        help="path to definitions dir",
    )
    parser.add_argument(
        "--out", "-o", default="tasks_report.json", help="output JSON file path"
    )
    parser.add_argument(
        "--md", action="store_true", help="also output Markdown summary"
    )
    args = parser.parse_args()

    repo_root = Path.cwd()
    definitions = Path(args.definitions)
    if not definitions.exists():
        definitions = repo_root / args.definitions
    if not definitions.exists():
        print(f"Definitions path not found: {args.definitions}", file=sys.stderr)
        raise SystemExit(1)

    ensure_src_on_path(repo_root)

    tasks_list: list[dict] = []
    try:
        registry = load_registry(definitions)
        for tname, tinst in registry.tasks.items():
            try:
                info = task_info_from_instance(tinst, repo_root)
                tasks_list.append(info)
            except Exception:
                # skip tasks that fail inspection
                continue
    except Exception:
        # fallback to file-by-file import & instantiation
        tasks_list = fallback_scan_and_load(definitions, repo_root)

    all_tasks = sorted(tasks_list, key=lambda x: x.get("task_name", ""))
    filtered = [
        t for t in all_tasks if not t.get("has_mcp") and not t.get("has_ask_user")
    ]

    out = {"all_tasks": all_tasks, "filtered_tasks": filtered}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_tasks)} tasks ({len(filtered)} filtered) to {out_path}")

    if args.md:
        md_path = out_path.with_suffix(".md")
        with md_path.open("w", encoding="utf-8") as mf:
            mf.write("# Tasks Report\n\n")
            mf.write(f"- Total tasks: {len(all_tasks)}\n")
            mf.write(
                f"- Filtered tasks (no 'mcp' and no 'ask_user'): {len(filtered)}\n\n"
            )
            mf.write("## Filtered tasks\n\n")
            for t in filtered:
                mf.write(f"### {t['task_name']}\n")
                mf.write(f"- Apps: {', '.join(t.get('app_names') or [])}\n")
                mf.write(f"- Tags: {', '.join(t.get('task_tags') or [])}\n")
                mf.write(f"- Path: {t.get('file_path')}\n")
                mf.write(f"- Goal: {t.get('goal')}\n\n")
            mf.write("## All tasks (summary)\n\n")
            for t in all_tasks:
                mf.write(
                    f"- {t['task_name']} — apps: {', '.join(t.get('app_names') or [])} — tags: {', '.join(t.get('task_tags') or [])} — path: {t.get('file_path')}\n"
                )
        print(f"Wrote markdown {md_path}")


if __name__ == "__main__":
    main()
