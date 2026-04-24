import asyncio
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Union

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
"""
uv run mw env list
uv run mw logs view --log_dir 

apt update && apt install -y openssh-server
/app/bin/sshdctl start

source /app/bin/proxy.sh
/app/ubuntu/bin/apt-get update
/app/ubuntu/bin/apt-get install tmux

ssh -fN -L 18000:localhost:8000 -p 45052 hitsz_xdeng_2@proxy.nscc-gz.cn
yes
OKrobot0428
curl localhost:18000/v1/models -H "Authorization: Bearer sk-vllm"

uv run mw eval --agent_type qwen3vl --task ALL --max_round 50 --model_name Qwen3-VL-8B-Instruct --llm_base_url http://localhost:18000/v1 \
--api_key sk-vllm  --step_wait_time 5 --log_file_root traj_logs/qwen3vl_16 --max_concurrency 16

uv run mw eval --agent_type gui_owl_1_5 --task ALL --max_round 50 --model_name GUI-Owl-1.5-2B-Instruct --llm_base_url http://localhost:18000/v1 \
--api_key sk-vllm  --step_wait_time 5 --log_file_root traj_logs/gui_owl_1_5 --max_concurrency 15

uv run mw eval --agent_type gui_owl_1_5 --task ALL --max_round 30 --model_name GUI-Owl-1.5-8B-Instruct --llm_base_url http://localhost:18000/v1 \
--api_key sk-vllm  --step_wait_time 5 --log_file_root traj_logs/gui_owl_1_5_8B --max_concurrency 16



for port in {6800..6831}; do
    url="http://localhost:${port}/health"
    response=$(curl -s --max-time 5 -w "\n%{http_code}" "$url")
    http_code=$(echo "$response" | tail -n1)
    body=$(echo "$response" | sed '$d')
    
    if [ "$http_code" -ge 200 ] && [ "$http_code" -lt 400 ]; then
        if echo "$body" | grep -q '"ok":true' && echo "$body" | grep -q '"emulator-5554":true'; then
            echo "✅ Port $port -> $url -> OK (设备状态符合)"
        else
            echo "⚠️  Port $port -> $url -> HTTP $http_code 但内容不符"
        fi
    else
        echo "❌ Port $port -> $url -> HTTP $http_code"
    fi
done

for i in {16..31}; do
    env_name="mobile_world_env_$i"
    echo "正在重启环境: $env_name"
    uv run mw env restart "$env_name"
    
    # 可选：如果希望即使某个环境不存在也继续执行，可以添加:
    # uv run mw env rm "$env_name" || echo "警告：$env_name 删除失败或不存在，继续执行..."
    echo "--------------------------------"
done
echo "所有环境重启操作已完成。"

for i in {16..31}; do
    env_name="mobile_world_env_$i"
    echo "正在删除环境: $env_name"
    uv run mw env rm "$env_name"
    
    # 可选：如果希望即使某个环境不存在也继续执行，可以添加:
    # uv run mw env rm "$env_name" || echo "警告：$env_name 删除失败或不存在，继续执行..."
    echo "--------------------------------"
done
echo "所有环境删除操作已完成。"
"""

"""
cd /HOME/hitsz_xdeng/hitsz_xdeng_2/HDD_POOL/Models
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen3-VL-8B-Instruct --host 0.0.0.0 --port 8000 --api-key sk-vllm --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --limit-mm-per-prompt '{"image": 1}'
CUDA_VISIBLE_DEVICES=0 vllm serve GUI-Owl-1.5-8B-Instruct --host 0.0.0.0 --port 8000 --api-key sk-vllm --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --limit-mm-per-prompt '{"image": 1}'
"""

# uv run mw logs view --log_dir traj_logs/qwen3vl_16 

# Ensure repo root is importable when running this file directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from mobileworld_eval_env import MobileWorldEvalEnv
except ImportError:
    from mobile_world_env.mobileworld_eval_env import MobileWorldEvalEnv

from utils import get_logger

logger = get_logger()

# --- Global config ---
NUM_WORKERS = 1
START_PORT = 8001
SUB_PORTS = list(range(START_PORT, START_PORT + NUM_WORKERS))


class InitConfig(BaseModel):
    console_port: int
    grpc_port: int
    max_steps: int = 10
    adb_path: str = "/root/android-sdk/platform-tools/adb"
    max_image_tokens: int = 600
    enable_timing: bool = False
    enable_mcp: bool = False
    suite_family: str = "mobile_world"
    device: str = "emulator-5554"
    step_wait_time: float = 1.0
    base_url: Optional[str] = None
    env_image: str = "mobile_world"
    env_name_prefix: str = "mobile_world_env"
    aw_urls: Optional[list[str]] = None


class ActionRequest(BaseModel):
    console_port: int
    action: Optional[Union[str, Dict]] = None
    raw_output: Optional[str] = None


class ResetRequest(BaseModel):
    console_port: int
    go_home: bool = True
    task: Optional[Union[str, int]] = None


class CloseRequest(BaseModel):
    console_port: int


def _normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if base_url is None:
        return None
    cleaned = base_url.strip()
    return cleaned or None


def _normalize_aw_urls(aw_urls: Optional[list[str]]) -> tuple[str, ...]:
    if not aw_urls:
        return ()
    return tuple(url.strip() for url in aw_urls if isinstance(url, str) and url.strip())


def _config_signature_from_model(config: InitConfig) -> tuple:
    """Key config fields that define whether an env can be safely reused."""
    return (
        config.adb_path,
        config.grpc_port,
        _normalize_base_url(config.base_url),
        config.device,
        config.suite_family,
        config.enable_mcp,
        float(config.step_wait_time),
        config.env_image,
        config.env_name_prefix,
        _normalize_aw_urls(config.aw_urls),
    )


def _config_signature_from_env(env: "MobileWorldEvalEnv") -> tuple:
    return (
        getattr(env, "adb_path", None),
        getattr(env, "grpc_port", None),
        _normalize_base_url(getattr(env, "base_url", None)),
        getattr(env, "device", None),
        getattr(env, "suite_family", None),
        bool(getattr(env, "enable_mcp", False)),
        float(getattr(env, "step_wait_time", 0.0)),
        getattr(env, "env_image", None),
        getattr(env, "env_name_prefix", None),
        _normalize_aw_urls(getattr(env, "aw_urls", None)),
    )


# --- Worker App ---
def create_worker_app():
    app = FastAPI()
    active_envs: Dict[int, "MobileWorldEvalEnv"] = {}
    env_locks: Dict[int, asyncio.Lock] = {}
    master_lock = asyncio.Lock()

    async def get_env_lock(port: int) -> asyncio.Lock:
        async with master_lock:
            if port not in env_locks:
                env_locks[port] = asyncio.Lock()
            return env_locks[port]

    @app.post("/init")
    async def init_env(config: InitConfig):
        port = config.console_port
        port_lock = await get_env_lock(port)

        async with port_lock:
            existing_env = active_envs.get(port)
            if existing_env is not None:
                old_sig = _config_signature_from_env(existing_env)
                new_sig = _config_signature_from_model(config)

                if old_sig == new_sig:
                    existing_env.episode_counter = 0
                    existing_env.max_steps = config.max_steps
                    existing_env.max_image_tokens = config.max_image_tokens
                    setattr(existing_env, "_enable_timing", config.enable_timing)
                    logger.info(f"Env already exists on port {port}, reusing it.")
                    return {
                        "status": "ok",
                        "port": port,
                        "mode": "reused",
                    }

                logger.warning(
                    "Env config changed on port %s. Rebuilding env. old=%s new=%s",
                    port,
                    old_sig,
                    new_sig,
                )
                try:
                    await asyncio.to_thread(existing_env.close)
                except Exception as exc:
                    logger.exception(
                        "Failed to close old env on port %s during rebuild: %s",
                        port,
                        exc,
                    )
                async with master_lock:
                    active_envs.pop(port, None)

            logger.info(f"Initializing Env on port {port}")
            env = await asyncio.to_thread(MobileWorldEvalEnv, config.model_dump())
            await asyncio.to_thread(env.init)
            setattr(env, "_enable_timing", config.enable_timing)
            async with master_lock:
                active_envs[port] = env

            return {
                "status": "ok",
                "port": port,
                "mode": "created",
            }

    @app.post("/reset")
    async def reset_env(req: ResetRequest):
        port = req.console_port
        if port not in active_envs:
            raise HTTPException(status_code=404, detail="Env not found")
        env = active_envs[port]

        port_lock = await get_env_lock(port)
        async with port_lock:
            start_time = time.perf_counter()
            result = await asyncio.to_thread(env.reset, req.go_home, req.task)
            if getattr(env, "_enable_timing", False):
                duration = time.perf_counter() - start_time
                logger.info(f"[Timer] Env {port} RESET took: {duration:.4f}s")

            try:
                safe_params = jsonable_encoder(env.task.params)
            except (TypeError, ValueError):
                safe_params = str(env.task.params)

            result["task"] = {
                "name": env.task.name,
                "goal": env.task.goal,
                "params": safe_params,
                "initialized": env.task.initialized,
                "max_steps": env.max_steps,
            }
            return result

    @app.post("/step")
    async def step_env(req: ActionRequest):
        port = req.console_port
        if port not in active_envs:
            raise HTTPException(status_code=404, detail="Env not found")
        env = active_envs[port]
        port_lock = await get_env_lock(port)

        async with port_lock:
            start_time = time.perf_counter()
            step_input = req.raw_output if req.raw_output is not None else req.action
            if step_input is None:
                raise HTTPException(
                    status_code=400,
                    detail="Either 'raw_output' or 'action' is required",
                )
            result = await asyncio.to_thread(env.step, step_input)
            if getattr(env, "_enable_timing", False):
                duration = time.perf_counter() - start_time
                logger.info(f"[Timer] Env {port} STEP took: {duration:.4f}s")
                if isinstance(result, dict):
                    result["execution_time"] = duration
            return result

    @app.post("/close")
    async def close_env(req: CloseRequest):
        port = req.console_port
        port_lock = await get_env_lock(port)

        async with port_lock:
            async with master_lock:
                env = active_envs.pop(port, None)
            if env:
                await asyncio.to_thread(env.close)
                return {"status": "closed", "port": port}
        return {"status": "not_found"}

    return app


# --- Worker bootstrap ---
def start_worker(sub_port: int):
    app = create_worker_app()
    uvicorn.run(app, host="127.0.0.1", port=sub_port, log_level="info")


# --- Proxy App ---
proxy_app = FastAPI()

env_to_worker: Dict[int, int] = {}
worker_load: Dict[int, int] = {p: 0 for p in SUB_PORTS}
proxy_master_lock = asyncio.Lock()


async def _rollback_worker_load(worker_port: int) -> None:
    async with proxy_master_lock:
        worker_load[worker_port] = max(0, worker_load.get(worker_port, 0) - 1)


@proxy_app.post("/init")
async def proxy_init(config: InitConfig):
    port = config.console_port
    is_new = False

    async with proxy_master_lock:
        if port in env_to_worker:
            worker_port = env_to_worker[port]
        else:
            if not worker_load:
                raise HTTPException(status_code=503, detail="No available workers")
            min_load = min(worker_load.values())
            candidates = [p for p, load in worker_load.items() if load == min_load]
            worker_port = min(candidates)
            worker_load[worker_port] = worker_load.get(worker_port, 0) + 1
            is_new = True

    target_url = f"http://127.0.0.1:{worker_port}/init"
    logger.info(
        "[Proxy] Forwarding /init for console_port=%s -> worker %s",
        port,
        worker_port,
    )

    timeout = httpx.Timeout(connect=8.0, read=300.0, write=30.0, pool=30.0)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            start_ts = time.time()
            response = await client.post(
                target_url,
                json=config.model_dump(),
                headers={"X-Request-Source": "proxy-master"},
            )
            elapsed = time.time() - start_ts
            logger.info(
                "[Proxy] Worker %s init in %.2fs, status=%s",
                worker_port,
                elapsed,
                response.status_code,
            )

            if response.status_code != 200:
                if is_new:
                    await _rollback_worker_load(worker_port)
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Worker failed: {response.text}",
                )

            result = response.json()

    except httpx.ConnectTimeout:
        if is_new:
            await _rollback_worker_load(worker_port)
        raise HTTPException(
            status_code=504,
            detail=f"Worker {worker_port} connect timeout (probably not running)",
        )
    except httpx.ReadTimeout:
        if is_new:
            await _rollback_worker_load(worker_port)
        raise HTTPException(
            status_code=504,
            detail=(
                f"Worker {worker_port} read timeout after {timeout.read}s - "
                "possibly still initializing or deadlocked"
            ),
        )
    except httpx.RequestError as exc:
        if is_new:
            await _rollback_worker_load(worker_port)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to reach worker {worker_port}: {str(exc)}",
        )

    if result.get("status") == "ok" and is_new:
        async with proxy_master_lock:
            env_to_worker[port] = worker_port
            logger.info(
                "[Proxy] Assigned console_port %s -> worker %s (load now %s)",
                port,
                worker_port,
                worker_load[worker_port],
            )

    return result


@proxy_app.post("/reset")
async def proxy_reset(req: ResetRequest):
    start_ts = time.time()
    port = req.console_port

    async with proxy_master_lock:
        if port not in env_to_worker:
            raise HTTPException(status_code=404, detail="Env not found")
        worker_port = env_to_worker[port]

    url = f"http://127.0.0.1:{worker_port}/reset"
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(url, json=req.model_dump())
            elapsed = time.time() - start_ts
            logger.info(
                "[Proxy] Worker %s reset task %s in %.2fs, status=%s",
                worker_port,
                req.task,
                elapsed,
                response.status_code,
            )

            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.text)
            return response.json()
    except httpx.ReadTimeout:
        logger.error(
            "[Proxy] Timeout on Reset! port=%s, worker=%s, task=%s",
            port,
            worker_port,
            req.task,
        )
        raise HTTPException(
            status_code=504,
            detail=f"Worker {worker_port} reset timeout.",
        )


@proxy_app.post("/step")
async def proxy_step(req: ActionRequest):
    port = req.console_port

    async with proxy_master_lock:
        if port not in env_to_worker:
            raise HTTPException(status_code=404, detail="Env not found")
        worker_port = env_to_worker[port]

    url = f"http://127.0.0.1:{worker_port}/step"
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            response = await client.post(url, json=req.model_dump())
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=response.text)
            return response.json()
    except httpx.ReadTimeout:
        logger.error(
            "[Proxy] Timeout on Step! port=%s, worker=%s, action=%s",
            port,
            worker_port,
            req.action,
        )
        raise HTTPException(
            status_code=504,
            detail=f"Worker {worker_port} step timeout.",
        )


@proxy_app.post("/close")
async def proxy_close(req: CloseRequest):
    port = req.console_port

    async with proxy_master_lock:
        if port not in env_to_worker:
            return {"status": "not_found"}
        worker_port = env_to_worker[port]

    url = f"http://127.0.0.1:{worker_port}/close"
    async with httpx.AsyncClient(timeout=90.0) as client:
        response = await client.post(url, json=req.model_dump())
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=response.text)
        result = response.json()

    if result.get("status") == "closed":
        async with proxy_master_lock:
            env_to_worker.pop(port, None)
            worker_load[worker_port] = max(0, worker_load.get(worker_port, 0) - 1)

    return result


if __name__ == "__main__":
    processes: list[multiprocessing.Process] = []
    for sub_port in SUB_PORTS:
        proc = multiprocessing.Process(target=start_worker, args=(sub_port,))
        proc.start()
        processes.append(proc)

    uvicorn.run(proxy_app, host="0.0.0.0", port=8000)

    for proc in processes:
        proc.join()
