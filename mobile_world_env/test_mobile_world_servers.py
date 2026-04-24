#!/usr/bin/env python3
"""Smoke test MobileWorld proxy/worker servers and MobileWorldEvalEnv directly.

Usage examples:

1) Print reset task list:
   python mobile_world_env/test_mobile_world_servers.py list-tasks

2) Run server smoke tests (proxy + worker):
   python mobile_world_env/test_mobile_world_servers.py smoke

3) Run direct MobileWorldEvalEnv smoke test:
   python mobile_world_env/test_mobile_world_servers.py smoke-env

4) Run both direct env and server tests:
   python mobile_world_env/test_mobile_world_servers.py smoke-all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mobile_world.runtime.client import AndroidEnvClient
from mobile_world.runtime.utils.docker import discover_backends
from mobileworld_eval_env import MobileWorldEvalEnv


def _parse_aw_urls(raw_values: list[str] | None) -> list[str]:
    if not raw_values:
        return []
    values: list[str] = []
    for item in raw_values:
        for part in item.split(","):
            candidate = part.strip()
            if candidate:
                values.append(candidate)
    return values


def _resolve_backend_urls(
    aw_urls: list[str] | None,
    env_image: str,
    env_name_prefix: str,
) -> list[str]:
    if aw_urls:
        return _parse_aw_urls(aw_urls)
    discovered, _ = discover_backends(image_filter=env_image, prefix=env_name_prefix)
    return discovered


def get_reset_task_list(
    *,
    base_url: str,
    device: str,
    suite_family: str,
    enable_mcp: bool,
    step_wait_time: float,
) -> list[str]:
    """Return the exact task names accepted by MobileWorldEvalEnv.reset(task=...)."""
    client = AndroidEnvClient(url=base_url, device=device, step_wait_time=step_wait_time)
    client.switch_suite_family(suite_family)
    return client.get_suite_task_list(enable_mcp=enable_mcp, enable_user_interaction=True)


def _request_json(
    method: str,
    url: str,
    *,
    timeout: float,
    json_payload: dict[str, Any] | None = None,
) -> tuple[int, Any, float]:
    start = time.perf_counter()
    response = requests.request(method, url, json=json_payload, timeout=timeout)
    elapsed = time.perf_counter() - start

    try:
        payload: Any = response.json()
    except ValueError:
        payload = response.text

    return response.status_code, payload, elapsed


def _check_openapi(server_name: str, base_url: str) -> None:
    status, payload, elapsed = _request_json(
        "GET",
        f"{base_url.rstrip('/')}/openapi.json",
        timeout=10.0,
    )
    if status != 200:
        raise RuntimeError(
            f"{server_name} openapi check failed: status={status}, payload={payload}"
        )
    print(f"[OK] {server_name} openapi reachable in {elapsed:.2f}s")


def _build_env_config(
    args: argparse.Namespace,
    *,
    console_port: int,
    grpc_port: int,
    backend_url: str,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "console_port": console_port,
        "grpc_port": grpc_port,
        "max_steps": args.max_steps,
        "adb_path": args.adb_path,
        "max_image_tokens": args.max_image_tokens,
        "enable_timing": args.enable_timing,
        "enable_mcp": args.enable_mcp,
        "suite_family": args.suite_family,
        "device": args.device,
        "step_wait_time": args.step_wait_time,
        "env_image": args.env_image,
        "env_name_prefix": args.env_name_prefix,
        "aw_urls": args.aw_urls,
    }
    if args.env_auto_bind:
        config["base_url"] = None
    else:
        config["base_url"] = backend_url
    return config


def _run_single_server_smoke(
    *,
    server_name: str,
    server_url: str,
    console_port: int,
    grpc_port: int,
    task_name: str,
    config: argparse.Namespace,
) -> None:
    init_payload = _build_env_config(
        config,
        console_port=console_port,
        grpc_port=grpc_port,
        backend_url=config.backend_url,
    )
    close_payload = {"console_port": console_port}

    try:
        status, payload, elapsed = _request_json(
            "POST",
            f"{server_url.rstrip('/')}/init",
            timeout=config.init_timeout,
            json_payload=init_payload,
        )
        if status != 200:
            raise RuntimeError(f"/init failed: status={status}, payload={payload}")
        print(f"[OK] {server_name} /init in {elapsed:.2f}s")

        status, payload, elapsed = _request_json(
            "POST",
            f"{server_url.rstrip('/')}/reset",
            timeout=config.reset_timeout,
            json_payload={
                "console_port": console_port,
                "go_home": True,
                "task": task_name,
            },
        )
        if status != 200:
            raise RuntimeError(f"/reset failed: status={status}, payload={payload}")
        task_info = payload.get("task", {}) if isinstance(payload, dict) else {}
        print(
            "[OK]"
            f" {server_name} /reset in {elapsed:.2f}s"
            f" (task={task_info.get('name', task_name)})"
        )

        status, payload, elapsed = _request_json(
            "POST",
            f"{server_url.rstrip('/')}/step",
            timeout=config.step_timeout,
            json_payload={
                "console_port": console_port,
                "action": {
                    "action_type": "wait",
                },
            },
        )
        if status != 200:
            raise RuntimeError(f"/step failed: status={status}, payload={payload}")
        done = payload.get("done") if isinstance(payload, dict) else None
        score = payload.get("score") if isinstance(payload, dict) else None
        print(f"[OK] {server_name} /step in {elapsed:.2f}s (done={done}, score={score})")

    finally:
        try:
            status, payload, elapsed = _request_json(
                "POST",
                f"{server_url.rstrip('/')}/close",
                timeout=30.0,
                json_payload=close_payload,
            )
            if status == 200:
                print(f"[OK] {server_name} /close in {elapsed:.2f}s")
            else:
                print(
                    f"[WARN] {server_name} /close non-200: "
                    f"status={status}, payload={payload}"
                )
        except Exception as exc:
            print(f"[WARN] {server_name} /close raised: {exc}")


def cmd_list_tasks(args: argparse.Namespace) -> int:
    backend_urls = _resolve_backend_urls(args.aw_urls, args.env_image, args.env_name_prefix)
    if not backend_urls:
        print("[ERROR] No backend URLs available. Provide --aw-url or run docker backends first.")
        return 2

    backend_url = backend_urls[0]
    print(f"Using backend: {backend_url}")

    tasks = get_reset_task_list(
        base_url=backend_url,
        device=args.device,
        suite_family=args.suite_family,
        enable_mcp=args.enable_mcp,
        step_wait_time=args.step_wait_time,
    )

    if args.json:
        print(json.dumps(tasks, ensure_ascii=False, indent=2))
    else:
        print(
            "\n".join(
                [f"Total reset tasks: {len(tasks)}"]
                + [f"{idx:03d}. {name}" for idx, name in enumerate(tasks)]
            )
        )
    return 0


def cmd_smoke_env(args: argparse.Namespace) -> int:
    backend_urls = _resolve_backend_urls(args.aw_urls, args.env_image, args.env_name_prefix)
    if not backend_urls:
        print("[ERROR] No backend URLs available. Provide --aw-url or run docker backends first.")
        return 2

    backend_url = backend_urls[0]
    print(f"Using backend: {backend_url}")

    tasks = get_reset_task_list(
        base_url=backend_url,
        device=args.device,
        suite_family=args.suite_family,
        enable_mcp=args.enable_mcp,
        step_wait_time=args.step_wait_time,
    )
    if not tasks:
        print("[ERROR] Empty task list, cannot run smoke-env test.")
        return 3

    selected_task = args.task or tasks[0]
    print(f"Selected task for smoke-env: {selected_task}")

    config = _build_env_config(
        args,
        console_port=args.console_port,
        grpc_port=args.grpc_port,
        backend_url=backend_url,
    )

    env = MobileWorldEvalEnv(config)
    stage = "init"
    try:
        result = env.init()
        if result.get("status") != "ok":
            raise RuntimeError(f"init returned unexpected payload: {result}")
        print(f"[OK] env.init status=ok base_url={result.get('base_url')}")

        stage = "reset"
        reset_result = env.reset(go_home=True, task=selected_task)
        if reset_result.get("status") != "ok":
            raise RuntimeError(f"reset returned unexpected payload: {reset_result}")
        print(f"[OK] env.reset task={reset_result.get('task', {}).get('name')}")

        stage = "step"
        step_result = env.step({"action_type": "wait"})
        if step_result.get("status") != "ok":
            raise RuntimeError(f"step returned unexpected payload: {step_result}")
        print(
            f"[OK] env.step done={step_result.get('done')} score={step_result.get('score')}"
        )

        stage = "close"
        close_result = env.close()
        print(f"[OK] env.close status={close_result.get('status')}")
        return 0

    except Exception as exc:
        print(f"[FAIL] smoke-env failed at stage={stage}: {type(exc).__name__}: {exc}")
        print(
            "[DIAG] config snapshot: "
            f"console_port={config.get('console_port')}, "
            f"grpc_port={config.get('grpc_port')}, "
            f"base_url={config.get('base_url')}, "
            f"enable_mcp={config.get('enable_mcp')}, "
            f"suite_family={config.get('suite_family')}"
        )
        return 1

    finally:
        try:
            env.close()
        except Exception:
            pass


def cmd_smoke(args: argparse.Namespace) -> int:
    backend_urls = _resolve_backend_urls(args.aw_urls, args.env_image, args.env_name_prefix)
    if not backend_urls:
        print("[ERROR] No backend URLs available. Provide --aw-url or run docker backends first.")
        return 2

    args.backend_url = backend_urls[0]
    print(f"Using backend: {args.backend_url}")

    tasks = get_reset_task_list(
        base_url=args.backend_url,
        device=args.device,
        suite_family=args.suite_family,
        enable_mcp=args.enable_mcp,
        step_wait_time=args.step_wait_time,
    )
    if not tasks:
        print("[ERROR] Empty task list, cannot run smoke test.")
        return 3

    selected_task = args.task or tasks[0]
    print(f"Selected task for smoke test: {selected_task}")

    failed = False

    if not args.skip_proxy:
        try:
            _check_openapi("proxy", args.proxy_url)
            _run_single_server_smoke(
                server_name="proxy",
                server_url=args.proxy_url,
                console_port=args.console_port,
                grpc_port=args.grpc_port,
                task_name=selected_task,
                config=args,
            )
        except Exception as exc:
            failed = True
            print(f"[FAIL] proxy smoke test failed: {exc}")

    if not args.skip_worker:
        try:
            _check_openapi("worker", args.worker_url)
            _run_single_server_smoke(
                server_name="worker",
                server_url=args.worker_url,
                console_port=args.console_port + 1,
                grpc_port=args.grpc_port + 1,
                task_name=selected_task,
                config=args,
            )
        except Exception as exc:
            failed = True
            print(f"[FAIL] worker smoke test failed: {exc}")

    return 1 if failed else 0


def cmd_smoke_all(args: argparse.Namespace) -> int:
    print("[INFO] Running smoke-env...")
    env_code = cmd_smoke_env(args)

    print("[INFO] Running server smoke...")
    server_code = cmd_smoke(args)

    if env_code == 0 and server_code == 0:
        print("[OK] smoke-all passed")
        return 0

    print(f"[FAIL] smoke-all failed (smoke-env={env_code}, smoke={server_code})")
    return 1


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--aw-url", dest="aw_urls", action="append", default=None)
    parser.add_argument("--env-image", default="mobile_world")
    parser.add_argument("--env-name-prefix", default="mobile_world_env")
    parser.add_argument("--device", default="emulator-5554")
    parser.add_argument("--suite-family", default="mobile_world")
    parser.add_argument("--enable-mcp", action="store_true")
    parser.add_argument("--step-wait-time", type=float, default=1.0)


def _add_smoke_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--console-port", type=int, default=5554)
    parser.add_argument("--grpc-port", type=int, default=8554)
    parser.add_argument("--task", default=None)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-image-tokens", type=int, default=600)
    parser.add_argument("--adb-path", default="/root/android-sdk/platform-tools/adb")
    parser.add_argument("--enable-timing", action="store_true")
    parser.add_argument("--init-timeout", type=float, default=360.0)
    parser.add_argument("--reset-timeout", type=float, default=300.0)
    parser.add_argument("--step-timeout", type=float, default=240.0)
    parser.add_argument(
        "--env-auto-bind",
        action="store_true",
        help="For smoke-env or server init payload, do not pass base_url and let env auto-bind backend.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smoke test MobileWorld servers and MobileWorldEvalEnv."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser(
        "list-tasks",
        help="Print complete task list accepted by reset(task=...).",
    )
    _add_common_args(p_list)
    p_list.add_argument("--json", action="store_true", help="Print as JSON array")
    p_list.set_defaults(func=cmd_list_tasks)

    p_smoke_env = subparsers.add_parser(
        "smoke-env",
        help="Directly smoke-test MobileWorldEvalEnv (init/reset/step/close).",
    )
    _add_common_args(p_smoke_env)
    _add_smoke_runtime_args(p_smoke_env)
    p_smoke_env.set_defaults(func=cmd_smoke_env)

    p_smoke = subparsers.add_parser(
        "smoke",
        help="Run smoke tests for proxy and worker servers.",
    )
    _add_common_args(p_smoke)
    _add_smoke_runtime_args(p_smoke)
    p_smoke.add_argument("--proxy-url", default="http://127.0.0.1:8000")
    p_smoke.add_argument("--worker-url", default="http://127.0.0.1:8001")
    p_smoke.add_argument("--skip-proxy", action="store_true")
    p_smoke.add_argument("--skip-worker", action="store_true")
    p_smoke.set_defaults(func=cmd_smoke)

    p_smoke_all = subparsers.add_parser(
        "smoke-all",
        help="Run smoke-env followed by server smoke and output combined summary.",
    )
    _add_common_args(p_smoke_all)
    _add_smoke_runtime_args(p_smoke_all)
    p_smoke_all.add_argument("--proxy-url", default="http://127.0.0.1:8000")
    p_smoke_all.add_argument("--worker-url", default="http://127.0.0.1:8001")
    p_smoke_all.add_argument("--skip-proxy", action="store_true")
    p_smoke_all.add_argument("--skip-worker", action="store_true")
    p_smoke_all.set_defaults(func=cmd_smoke_all)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
