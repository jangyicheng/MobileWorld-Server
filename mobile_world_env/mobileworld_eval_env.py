import base64
import json
import threading
from io import BytesIO
from types import SimpleNamespace
from typing import Any

from mobile_world.agents.implementations.qwen3vl import (
    parse_action_to_structure_output,
    parsing_response_to_andoid_world_env_action,
)
from mobile_world.runtime.client import AndroidEnvClient, AndroidMCPEnvClient
from mobile_world.runtime.utils.docker import discover_backends
from mobile_world.runtime.utils.models import MCP
from mobile_world.runtime.utils.models import ANSWER, ENV_FAIL, FINISHED, JSONAction, UNKNOWN

# cd /home/jyc/MobileWorld && uv run python mobile_world_env/mobile_world_server.py

class MobileWorldEvalEnv:
    """MobileWorld evaluation environment adapter with AndroidEnvBackend-like APIs."""

    _pool_lock = threading.Lock()
    _backend_to_console: dict[str, int] = {}
    _console_to_backend: dict[int, str] = {}

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

        raw_base_url = self.config.get("base_url")
        if isinstance(raw_base_url, str):
            raw_base_url = raw_base_url.strip()
        self.base_url = raw_base_url or None

        self.device = self.config.get("device", "emulator-5554")
        self.suite_family = self.config.get("suite_family", "mobile_world")
        self.enable_mcp = bool(self.config.get("enable_mcp", False))
        self.step_wait_time = float(self.config.get("step_wait_time", 5.0))
        self.max_steps = int(self.config.get("max_steps", 50))
        self.done_on_score = bool(self.config.get("done_on_score", False))
        self.success_threshold = float(self.config.get("success_threshold", 0.99))

        self.console_port = int(self.config.get("console_port", 0))
        self.grpc_port = int(self.config.get("grpc_port", 0))
        self.adb_path = self.config.get("adb_path", "")
        self.max_image_tokens = int(self.config.get("max_image_tokens", 600))
        self.env_image = self.config.get("env_image", "mobile_world")
        self.env_name_prefix = self.config.get("env_name_prefix", "mobile_world_env")

        raw_aw_urls = self.config.get("aw_urls", None)
        if isinstance(raw_aw_urls, str):
            raw_aw_urls = [raw_aw_urls]
        if raw_aw_urls:
            self.aw_urls = [u.strip() for u in raw_aw_urls if isinstance(u, str) and u.strip()]
        else:
            self.aw_urls = None

        self._client: AndroidEnvClient | AndroidMCPEnvClient | None = None
        self._initialized = False
        self._current_task: str | None = None
        self._last_score: float | None = None
        self._last_reason: str | None = None
        self._task_id_to_name: dict[int, str] = {}
        self._task_name_to_id: dict[str, int] = {}
        self._last_observation: dict[str, Any] | None = None
        self._backend_bound_by_pool = False

        self.episode_counter = 0
        self.task = SimpleNamespace(
            name=None,
            goal=None,
            params={},
            initialized=False,
        )
        
        print(f"init MobileWorldEvalEnv with config: {self.config}")

    def init(self) -> dict[str, Any]:
        if self.base_url is None:
            self.base_url = self._bind_idle_backend()
            self._backend_bound_by_pool = True
        else:
            self._backend_bound_by_pool = False

        if self.enable_mcp:
            self._client = AndroidMCPEnvClient(
                self.base_url,
                self.device,
                step_wait_time=self.step_wait_time,
            )
        else:
            self._client = AndroidEnvClient(
                self.base_url,
                self.device,
                step_wait_time=self.step_wait_time,
            )

        self._client.switch_suite_family(self.suite_family)
        self._refresh_task_mappings()
        self._initialized = True
        return {
            "status": "ok",
            "base_url": self.base_url,
            "device": self.device,
            "suite_family": self.suite_family,
            "console_port": self.console_port,
        }

    def reset(self, go_home: bool = True, task: str | int | None = None) -> dict[str, Any]:
        if not self._initialized or self._client is None:
            self.init()

        if task is None:
            raise ValueError("task is required for reset")

        try:
            task_name = self._resolve_task_name(task)
        except ValueError as exc:
            raise ValueError(
                f"Failed to resolve task '{task}' (enable_mcp={self.enable_mcp}, "
                f"available_tasks={len(self._task_name_to_id)})"
            ) from exc

        # 清理上一个任务，避免残留配置影响新任务
        if self._current_task is not None:
            try:
                self._client.tear_down_task(task_type=self._current_task)
            except Exception:
                pass
            finally:
                self._current_task = None
                self.task = SimpleNamespace(name=None, goal=None, params={}, initialized=False)

        self.episode_counter = 0
        self._last_score = None
        self._last_reason = None
        self._current_task = task_name

        try:
            self._client.reset(go_home=go_home)

            goal = self._client.get_task_goal(task_type=task_name)
            metadata = self._client.get_task_metadata(task_type=task_name)

            if self.enable_mcp and isinstance(self._client, AndroidMCPEnvClient):
                self._client.reset_tools(task_type=task_name)

            obs = self._client.initialize_task(task_name=task_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize task '{task_name}' "
                f"(enable_mcp={self.enable_mcp}, suite_family={self.suite_family})"
            ) from exc

        obs_dict = self._serialize_observation(obs)
        self._last_observation = obs_dict

        self.task.name = task_name
        self.task.goal = goal
        self.task.params = metadata
        self.task.initialized = True

        return {
            "status": "ok",
            "observation": obs_dict,
            "task": {
                "name": self.task.name,
                "id": self._task_name_to_id.get(self.task.name),
                "goal": self.task.goal,
                "params": self.task.params,
                "initialized": self.task.initialized,
                "max_steps": self.max_steps,
            },
        }

    def step(self, action: str | dict[str, Any] | JSONAction) -> dict[str, Any]:
        if not self._initialized or self._client is None:
            raise RuntimeError("Environment not initialized. Call init first.")
        if not self._current_task:
            raise RuntimeError("Task not initialized. Call reset with a task first.")

        parsed_action = self._normalize_action(action)

        try:
            # Adapter-level termination: do not forward FINISHED to backend /step.
            if parsed_action.action_type == FINISHED:
                obs_dict = self._last_observation
                if obs_dict is None:
                    screenshot = self._client.get_screenshot(wait_to_stabilize=True)
                    fallback_obs = SimpleNamespace(
                        screenshot=screenshot,
                        ask_user_response=None,
                        tool_call=None,
                    )
                    obs_dict = self._serialize_observation(fallback_obs)
                    self._last_observation = obs_dict
            else:
                obs = self._client.execute_action(parsed_action)
                obs_dict = self._serialize_observation(obs)
                self._last_observation = obs_dict

            self.episode_counter += 1

            done = (
                parsed_action.action_type in {ENV_FAIL, FINISHED, UNKNOWN, ANSWER}
                or self.episode_counter >= self.max_steps
            )

            # 仅在任务结束时统一取分（与 runner 的末尾评分语义对齐）
            score = self._last_score
            reason = self._last_reason
            if done:
                score, reason = self._client.get_task_score(task_type=self._current_task)
                self._last_score = score
                self._last_reason = reason

            # 避免 score 为 None 时比较报错
            if self.done_on_score and score is not None and score >= self.success_threshold:
                done = True

        except Exception:
            return {"status": "fail"}

        return {
            "status": "ok",
            "observation": obs_dict,
            "done": done,
            "score": score,
            "reason": reason,
            "step": self.episode_counter,
            "task": self._current_task,
            "action_type": parsed_action.action_type,
        }

    def close(self) -> dict[str, Any]:
        if not self._initialized or self._client is None:
            return {"status": "closed", "message": "Environment already closed"}

        if self._current_task is not None:
            try:
                self._client.tear_down_task(task_type=self._current_task)
            except Exception:
                pass

        if self._backend_bound_by_pool:
            self._release_backend_binding()

        self.task = SimpleNamespace(name=None, goal=None, params={}, initialized=False)
        self._current_task = None
        self._initialized = False
        self._last_observation = None

        return {
            "status": "closed",
            "score": self._last_score,
            "reason": self._last_reason,
        }

    def _normalize_action(self, action: str | dict[str, Any] | JSONAction) -> JSONAction:
        if isinstance(action, JSONAction):
            return action

        if isinstance(action, str):
            try:
                action_obj = json.loads(action)
                if isinstance(action_obj, dict):
                    return JSONAction(**action_obj)
            except json.JSONDecodeError:
                return self._parse_qwen_raw_output(action)

        if isinstance(action, dict):
            if "raw_output" in action and isinstance(action["raw_output"], str):
                return self._parse_qwen_raw_output(action["raw_output"])
            return JSONAction(**action)

        raise ValueError("Unsupported action format")

    def _parse_qwen_raw_output(self, raw_output: str) -> JSONAction:
        if self._client is None:
            raise RuntimeError("Environment not initialized. Cannot parse raw output.")

        screenshot = self._client.get_screenshot(wait_to_stabilize=False)
        structured_response = parse_action_to_structure_output(raw_output)

        if structured_response["action_name"] == "mobile_use":
            action_dict = parsing_response_to_andoid_world_env_action(
                structured_response,
                screenshot.height,
                screenshot.width,
            )
            return JSONAction(**action_dict)

        return JSONAction(
            action_type=MCP,
            action_name=structured_response["action_name"],
            action_json=structured_response["action_json"],
        )

    def _resolve_task_name(self, task: str | int) -> str:
        if not self._task_id_to_name:
            self._refresh_task_mappings()

        if isinstance(task, int):
            if task in self._task_id_to_name:
                return self._task_id_to_name[task]
            raise ValueError(f"Invalid task_id: {task}")

        if isinstance(task, str) and task.isdigit():
            task_id = int(task)
            if task_id in self._task_id_to_name:
                return self._task_id_to_name[task_id]
            raise ValueError(f"Invalid task_id: {task}")

        if isinstance(task, str) and task in self._task_name_to_id:
            return task

        preview = list(self._task_name_to_id.keys())[:8]
        raise ValueError(
            f"Task not found: {task}. enable_mcp={self.enable_mcp}, "
            f"available_tasks={len(self._task_name_to_id)}, preview={preview}"
        )

    def _refresh_task_mappings(self) -> None:
        if self._client is None:
            return
        task_names = self._client.get_suite_task_list(
            enable_mcp=self.enable_mcp,
            enable_user_interaction=True,
        )
        self._task_id_to_name = {idx: name for idx, name in enumerate(task_names)}
        self._task_name_to_id = {name: idx for idx, name in self._task_id_to_name.items()}

    def _validate_pool_binding_inputs(self) -> None:
        if self.console_port <= 0:
            raise ValueError(
                "console_port must be > 0 when base_url is not provided "
                "(required for backend pool binding)"
            )

    def _bind_idle_backend(self) -> str:
        self._validate_pool_binding_inputs()

        with MobileWorldEvalEnv._pool_lock:
            if self.console_port in MobileWorldEvalEnv._console_to_backend:
                return MobileWorldEvalEnv._console_to_backend[self.console_port]

            candidate_urls: list[str] = []
            if self.aw_urls:
                candidate_urls = [u.strip() for u in self.aw_urls if u and u.strip()]
            else:
                discovered_urls, _ = discover_backends(
                    image_filter=self.env_image,
                    prefix=self.env_name_prefix,
                )
                candidate_urls = discovered_urls

            if not candidate_urls:
                raise RuntimeError(
                    "No dockerized backends available "
                    f"(image_filter={self.env_image}, prefix={self.env_name_prefix})"
                )

            for backend_url in candidate_urls:
                if backend_url not in MobileWorldEvalEnv._backend_to_console:
                    MobileWorldEvalEnv._backend_to_console[backend_url] = self.console_port
                    MobileWorldEvalEnv._console_to_backend[self.console_port] = backend_url
                    return backend_url

            raise RuntimeError("No idle dockerized backend available")

    def _release_backend_binding(self) -> None:
        with MobileWorldEvalEnv._pool_lock:
            backend_url = MobileWorldEvalEnv._console_to_backend.pop(self.console_port, None)
            if backend_url:
                MobileWorldEvalEnv._backend_to_console.pop(backend_url, None)

    def _serialize_observation(self, obs: Any) -> dict[str, Any]:
        screenshot_b64 = None
        if getattr(obs, "screenshot", None) is not None:
            buffer = BytesIO()
            obs.screenshot.save(buffer, format="PNG")
            screenshot_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "screenshot_b64": screenshot_b64,
            "ask_user_response": getattr(obs, "ask_user_response", None),
            "tool_call": getattr(obs, "tool_call", None),
        }
