# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose between the Python and Rust frontends for `vllm serve`.

`VLLM_USE_RUST_FRONTEND=1` forces Rust, `0` forces Python, and `auto` uses Rust
when it can serve the configuration. What the Rust frontend reads, it judges
itself through `vllm-rs frontend --dry-run`; this module only gates what the
Rust frontend never sees (Python-only features) and the rollout scope.
"""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Literal

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# A warm dry run takes under a second; a cold Hugging Face cache adds the
# download of the tokenizer files. Past this, fall back rather than hold the start.
DRY_RUN_TIMEOUT_S = 120


class FrontendUnsupported(ValueError):
    """The Rust frontend is forced or required, but cannot serve the
    configuration."""


class DryRunError(RuntimeError):
    """The Rust dry run broke, rather than judging the configuration."""


@dataclass(frozen=True)
class FrontendDecision:
    frontend: Literal["rust", "python"]
    mode: Literal["forced", "required", "auto"]
    # Why Rust is required, or why `auto` chose Python.
    reason: str | None = None


@dataclass(frozen=True)
class ModelFacts:
    """What the decision needs to know about the model."""

    runner_type: str
    supports_transcription: bool
    supports_multimodal_inputs: bool
    # Declared by the model's multimodal processor, and only while media input
    # is on.
    requires_rust_frontend: bool
    # For the dry run's arguments.
    model_config: "ModelConfig | None" = None


def _as_served(args: argparse.Namespace) -> argparse.Namespace:
    """A copy of `args` with the positional model applied, which
    `ServeSubcommand.cmd` does only after the decision."""
    args = argparse.Namespace(**vars(args))
    args.model = getattr(args, "model_tag", None) or args.model
    return args


def lookup_model_facts(args: argparse.Namespace) -> ModelFacts:
    """Look the model up with a throwaway `ModelConfig`; the real one is built
    after the decision."""
    from vllm.engine.arg_utils import AsyncEngineArgs

    args = _as_served(args)
    model_config = AsyncEngineArgs.from_cli_args(args).create_model_config()
    supports_mm = model_config.supports_multimodal_inputs
    return ModelFacts(
        runner_type=model_config.runner_type,
        supports_transcription=model_config._model_info.supports_transcription,
        supports_multimodal_inputs=supports_mm,
        requires_rust_frontend=supports_mm and _processor_requires_rust(model_config),
        model_config=model_config,
    )


def _processor_requires_rust(model_config: "ModelConfig") -> bool:
    from vllm.model_executor.model_loader import get_model_architecture

    model_cls, _ = get_model_architecture(model_config)
    processor = model_cls._processor_factory.processor
    return getattr(processor, "requires_rust_frontend", False)


def requires_rust(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """An input only the Rust frontend implements."""
    if getattr(args, "grpc_port", None) is not None:
        return "grpc-port"
    if facts.requires_rust_frontend:
        return "rust-only-model"
    return None


def _plugins(group: str, *, allowlist_only: bool = False) -> list[str]:
    """The third-party plugins of `group` that would load, as the plugin
    loaders filter them by `VLLM_PLUGINS`, without loading them."""
    allowed = envs.VLLM_PLUGINS
    if allowed is None and allowlist_only:
        return []
    return [
        plugin.name
        for plugin in entry_points(group=group)
        if (allowed is None or plugin.name in allowed)
        and not (plugin.dist is not None and plugin.dist.name == "vllm")
    ]


def python_only_feature(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """A feature the Rust frontend never reads, so it cannot refuse it (rule
    2)."""
    from vllm.plugins import ENDPOINT_PLUGINS_GROUP, STAT_LOGGER_PLUGINS_GROUP

    if facts.runner_type != "generate":
        return f"runner-{facts.runner_type}"
    if facts.supports_transcription:
        return "transcription-model"
    if any(name.startswith("SAGEMAKER_") for name in os.environ):
        return "sagemaker"
    # Endpoint plugins load only when `VLLM_PLUGINS` names them.
    if plugins := _plugins(ENDPOINT_PLUGINS_GROUP, allowlist_only=True):
        return f"endpoint-plugin: {', '.join(plugins)}"
    if plugins := _plugins(STAT_LOGGER_PLUGINS_GROUP):
        return f"stat-logger-plugin: {', '.join(plugins)}"
    return None


def outside_rollout_scope(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """A configuration the Rust frontend could serve but `auto` does not route
    to it yet (rule 3)."""
    from vllm.plugins import DEFAULT_PLUGINS_GROUP

    if (args.api_server_count or 0) > 1:
        return "api-server-count"
    # Dev mode turns scale-out on by default, which does not count.
    if args.tokens_only or (args.enable_scale_out and not envs.VLLM_SERVER_DEV_MODE):
        return "scale-out"
    if plugins := _plugins(DEFAULT_PLUGINS_GROUP):
        return f"general-plugin: {', '.join(plugins)}"
    if facts.supports_multimodal_inputs:
        return "multimodal"
    return None


def rust_dry_run(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """Ask the Rust frontend whether it can serve `args`: None if it can, else
    its reason. Raise `DryRunError` if the dry run itself breaks."""
    from vllm.v1.utils import rust_frontend_args

    try:
        binary = envs.VLLM_RUST_FRONTEND_PATH
    except FileNotFoundError as e:
        raise DryRunError(e) from e
    assert binary is not None
    args_dict = rust_frontend_args(_as_served(args), facts.model_config)
    args_json = json.dumps(args_dict, sort_keys=True)
    try:
        result = subprocess.run(
            [binary, "frontend", "--dry-run", "--args-json", args_json],
            capture_output=True,
            text=True,
            timeout=DRY_RUN_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise DryRunError(e) from e
    if result.returncode != 0:
        stderr = result.stderr.strip().splitlines()
        raise DryRunError(
            f"exit status {result.returncode}: {stderr[-1] if stderr else ''}"
        )
    try:
        verdict = json.loads(result.stdout)
        return None if verdict["supported"] else verdict["reason"]
    except (ValueError, KeyError, TypeError) as e:
        raise DryRunError(f"unreadable verdict {result.stdout!r}") from e


def resolve_frontend(args: argparse.Namespace) -> FrontendDecision:
    forced = envs.VLLM_USE_RUST_FRONTEND
    if forced is False:
        return FrontendDecision("python", "forced")
    facts = lookup_model_facts(args)
    required = requires_rust(args, facts)
    if forced or required:
        if reason := python_only_feature(args, facts):
            why = "VLLM_USE_RUST_FRONTEND=1" if forced else f"required by {required}"
            raise FrontendUnsupported(
                f"The Rust frontend ({why}) cannot serve this configuration: "
                f"{reason}. Set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend."
            )
        return FrontendDecision("rust", "forced" if forced else "required", required)
    if reason := python_only_feature(args, facts):
        return FrontendDecision("python", "auto", reason)
    if reason := outside_rollout_scope(args, facts):
        return FrontendDecision("python", "auto", reason)
    try:
        reason = rust_dry_run(args, facts)
    except DryRunError as e:
        return FrontendDecision("python", "auto", f"dry-run-error: {e}")
    if reason is not None:
        return FrontendDecision("python", "auto", reason)
    return FrontendDecision("rust", "auto")


def select_frontend(args: argparse.Namespace) -> None:
    """Resolve the frontend once and write it back to `VLLM_USE_RUST_FRONTEND`
    as `0` or `1`, which every later reader and child process sees."""
    decision = resolve_frontend(args)
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1" if decision.frontend == "rust" else "0"
    # A headless start launches no frontend; whatever starts the frontend that
    # serves these engines reports its decision, such as `vllm-rs serve`, which
    # passes `VLLM_USE_RUST_FRONTEND=1` to its engine.
    if args.headless:
        return
    # A broken dry run hides a Rust bug behind the fallback.
    broken = (decision.reason or "").startswith("dry-run-error")
    log = logger.warning if broken else logger.info
    log(
        "Frontend selection: frontend=%s mode=%s%s",
        decision.frontend,
        decision.mode,
        f" reason={decision.reason}" if decision.reason else "",
    )
