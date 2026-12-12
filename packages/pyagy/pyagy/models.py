"""Antigravity (agy 1.5.30) model catalog and generationConfig resolution."""

from dataclasses import dataclass
from decimal import Decimal
import os
import re
from types import MappingProxyType
import typing


AGY_USER_AGENT = (
    "google-genai-sdk/1.82.0 gl-go/go1.28-20261207-RC00 "
    "cl/1038649476 +747bcf6f41 "
    "X:fieldtrack,boringcrypto,nogolistexportnewformat,noruntimecgopurego"
)

_LEVEL_DISPLAY = MappingProxyType(
    {
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "xhigh": "XHigh",
    }
)

_EFFORT_NORMALIZATION = MappingProxyType(
    {
        "none": "low",
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "high",
    }
)

_KNOWN_BASES = MappingProxyType(
    {
        "gemini-4-neon": ("gemini-4-neon", "Gemini 4 Neon", 65536, "level", 32768, 512000, 1048576),
        "gemini-4-carbon": ("gemini-4-carbon", "Gemini 4 Carbon", 65536, "level", 32768, 512000, 1048576),
        "gemini-4-hydrogen": ("gemini-4-hydrogen", "Gemini 4 Hydrogen", 65536, "level", 16384, 512000, 1048576),
        "gemini-4-argon": ("gemini-4-argon", "Gemini 4 Argon", 65536, "level", 16384, 512000, 1048576),
        "gemini-3.8-flash": ("gemini-3.8-flash", "Gemini 3.8 Flash", 65536, "level", 16384, 512000, 1048576),
        "gemini-3.7-flash": ("gemini-3.7-flash", "Gemini 3.7 Flash", 65536, "level", 16384, 512000, 1048576),
        "gemini-3.6-flash": ("gemini-3.6-flash", "Gemini 3.6 Flash", 65536, "level", 16384, 512000, 1048576),
        "gemini-3.1-flash-lite": ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite", 65536, "budget_unlimited", 16384, 512000, 1048576),
        "gemini-3.1-pro": ("gemini-3.1-pro-preview", "Gemini 3.1 Pro", 65535, "budget", 16384, 512000, 1048576),
        "gemini-3.1-pro-preview": ("gemini-3.1-pro-preview", "Gemini 3.1 Pro", 65535, "budget", 16384, 512000, 1048576),
        "claude-opus-5-5": ("claude-opus-5-5", "Claude Opus 5.5", 128000, "tiered_level", 32768, 500000, 1000000),
        "claude-sonnet-5-5": ("claude-sonnet-5-5", "Claude Sonnet 5.5", 128000, "tiered_level", 32768, 500000, 1000000),
    }
)

_CLAUDE_BASE_ALIASES = MappingProxyType(
    {
        "opus": "claude-opus-5-5",
        "claude-opus": "claude-opus-5-5",
        "claude-opus-5.5": "claude-opus-5-5",
        "sonnet": "claude-sonnet-5-5",
        "claude-sonnet": "claude-sonnet-5-5",
        "claude-sonnet-5.5": "claude-sonnet-5-5",
    }
)

_XHIGH_BASES = frozenset({"gemini-4-neon", "gemini-4-hydrogen"})

OFFICIAL_CLAUDE_MODELS: "typing.Tuple[typing.Tuple[str, str], ...]" = (
    ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
    ("claude-opus-5-5-medium", "Claude Opus 5.5 (Medium)"),
    ("claude-opus-5-5-low", "Claude Opus 5.5 (Low)"),
    ("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)"),
    ("claude-sonnet-5-5-medium", "Claude Sonnet 5.5 (Medium)"),
    ("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
)

OFFICIAL_MODELS: "typing.Tuple[typing.Tuple[str, str], ...]" = (
    ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
    ("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
    ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
    ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
    ("gemini-4-carbon-high", "Gemini 4 Carbon (High)"),
    ("gemini-4-carbon-medium", "Gemini 4 Carbon (Medium)"),
    ("gemini-4-carbon-low", "Gemini 4 Carbon (Low)"),
    ("gemini-4-hydrogen-high", "Gemini 4 Hydrogen (High)"),
    ("gemini-4-hydrogen-xhigh", "Gemini 4 Hydrogen (XHigh)"),
    ("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
    ("gemini-4-hydrogen-low", "Gemini 4 Hydrogen (Low)"),
    ("gemini-4-argon-high", "Gemini 4 Argon (High)"),
    ("gemini-4-argon-medium", "Gemini 4 Argon (Medium)"),
    ("gemini-4-argon-low", "Gemini 4 Argon (Low)"),
    ("gemini-3.8-flash-high", "Gemini 3.8 Flash (High)"),
    ("gemini-3.8-flash-medium", "Gemini 3.8 Flash (Medium)"),
    ("gemini-3.8-flash-low", "Gemini 3.8 Flash (Low)"),
    ("gemini-3.7-flash-high", "Gemini 3.7 Flash (High)"),
    ("gemini-3.7-flash-medium", "Gemini 3.7 Flash (Medium)"),
    ("gemini-3.7-flash-low", "Gemini 3.7 Flash (Low)"),
    ("gemini-3.6-flash-high", "Gemini 3.6 Flash (High)"),
    ("gemini-3.6-flash-medium", "Gemini 3.6 Flash (Medium)"),
    ("gemini-3.6-flash-low", "Gemini 3.6 Flash (Low)"),
    ("gemini-3.1-pro-high", "Gemini 3.1 Pro (High)"),
    ("gemini-3.1-pro-low", "Gemini 3.1 Pro (Low)"),
)


@dataclass(frozen=True)
class AgyModelSpec:
    requested_model: "str"
    api_model: "str"
    display_name: "str"
    max_output_tokens: "int"
    thinking_config: "typing.Dict[str, object]"
    compaction_max_output_tokens: "int" = 32768
    auto_compact_threshold: "typing.Optional[int]" = None
    context_window: "int" = 1000000

    def generation_config(self) -> "typing.Dict[str, object]":
        return {
            "maxOutputTokens": self.max_output_tokens,
            "thinkingConfig": dict(self.thinking_config),
        }

    def compaction_generation_config(self) -> "typing.Dict[str, object]":
        return {
            "maxOutputTokens": self.compaction_max_output_tokens,
            "thinkingConfig": dict(self.thinking_config),
        }

    def resolve_auto_compact_threshold(
        self,
        env_override: "typing.Optional[str]" = None,
    ) -> "typing.Optional[int]":
        raw = (
            env_override
            if env_override is not None
            else os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE")
        )
        if raw is None or not str(raw).strip():
            return self.auto_compact_threshold
        spec = str(raw).strip()
        if spec.endswith("%"):
            num_text = spec[:-1].strip()
            if not num_text.isdigit():
                raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
            pct = int(num_text)
            if pct < 1 or pct > 100:
                raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
            return (pct * self.context_window) // 100
        if spec[-1] in ("k", "K", "m", "M"):
            mult = 1000 if spec[-1] in ("k", "K") else 1000000
            num_str = spec[:-1].strip()
            if not re.fullmatch(r"\d+(?:\.\d+)?", num_str):
                raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
            product = Decimal(num_str) * mult
            val = int(product)
            if product != val or val <= 0 or val > 0xFFFFFFFF:
                raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
            return val
        if not spec.isdigit():
            raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
        val = int(spec)
        if val <= 0 or val > 0xFFFFFFFF:
            raise ValueError(f"invalid AGY_CLI_AUTO_COMPACT_OVERRIDE: {raw!r}")
        return val


def normalize_effort_level(effort: "typing.Optional[str]", default: "str" = "high") -> "str":
    if effort is None or not str(effort).strip():
        return default
    raw = str(effort).strip().lower()
    if raw not in _EFFORT_NORMALIZATION:
        raise ValueError(f"unsupported reasoning effort: {effort!r}")
    return _EFFORT_NORMALIZATION[raw]


def _split_known_suffix(model: "str") -> "typing.Tuple[str, typing.Optional[str]]":
    norm = re.sub(
        r"^(claude-(?:opus|sonnet))-5\.5(?=$|-)",
        r"\1-5-5",
        model.strip(),
        flags=re.IGNORECASE,
    )
    low_norm = norm.lower()
    if low_norm in _CLAUDE_BASE_ALIASES:
        return _CLAUDE_BASE_ALIASES[low_norm], None
    for suffix in ("xhigh", "max", "high", "medium", "low"):
        token = "-" + suffix
        if low_norm.endswith(token):
            cand_base = norm[: -len(token)]
            cand_low = cand_base.lower()
            eff_suffix = "high" if suffix == "max" else suffix
            if cand_low in _CLAUDE_BASE_ALIASES:
                return _CLAUDE_BASE_ALIASES[cand_low], eff_suffix
            if cand_low in _KNOWN_BASES:
                return cand_low, eff_suffix
    if low_norm in _KNOWN_BASES:
        return low_norm, None
    return model, None


def resolve_agy_model(
    model: "str",
    config_effort: "typing.Optional[str]" = None,
    explicit_effort: "typing.Optional[str]" = None,
) -> "AgyModelSpec":
    raw_model = str(model or "").strip() or "gemini-3.1-pro-high"
    model_part, route_sep, route_suffix = raw_model.partition(":")
    base, suffix_level = _split_known_suffix(model_part)

    if base in _KNOWN_BASES:
        (
            api_model,
            display_base,
            max_tokens,
            mode,
            compaction_max_tokens,
            auto_compact_threshold,
            context_window,
        ) = _KNOWN_BASES[base]
        if explicit_effort is not None:
            level = normalize_effort_level(explicit_effort)
        elif suffix_level is not None:
            level = suffix_level
        else:
            level = normalize_effort_level(config_effort, default="high")

        if mode == "budget_unlimited":
            effective_api_model = (
                f"{api_model}:{route_suffix}" if route_sep and route_suffix else api_model
            )
            return AgyModelSpec(
                requested_model=raw_model,
                api_model=effective_api_model,
                display_name=display_base,
                max_output_tokens=max_tokens,
                thinking_config={
                    "includeThoughts": True,
                    "thinkingBudget": -1,
                },
                compaction_max_output_tokens=compaction_max_tokens,
                auto_compact_threshold=auto_compact_threshold,
                context_window=context_window,
            )

        if mode == "budget":
            effective_api_model = (
                f"{api_model}:{route_suffix}" if route_sep and route_suffix else api_model
            )
            is_low = level == "low"
            budget = 1024 if is_low else -1
            label = "Low" if is_low else "High"
            return AgyModelSpec(
                requested_model=raw_model,
                api_model=effective_api_model,
                display_name=f"{display_base} ({label})",
                max_output_tokens=max_tokens,
                thinking_config={
                    "includeThoughts": True,
                    "thinkingBudget": budget,
                },
                compaction_max_output_tokens=compaction_max_tokens,
                auto_compact_threshold=auto_compact_threshold,
                context_window=context_window,
            )

        if level == "xhigh" and base not in _XHIGH_BASES:
            level = "high"
        wire_base = f"{api_model}-{level}" if mode == "tiered_level" else api_model
        effective_api_model = (
            f"{wire_base}:{route_suffix}" if route_sep and route_suffix else wire_base
        )
        title_level = _LEVEL_DISPLAY[level]
        return AgyModelSpec(
            requested_model=raw_model,
            api_model=effective_api_model,
            display_name=f"{display_base} ({title_level})",
            max_output_tokens=max_tokens,
            thinking_config={
                "includeThoughts": True,
                "thinkingLevel": level.upper(),
            },
            compaction_max_output_tokens=compaction_max_tokens,
            auto_compact_threshold=auto_compact_threshold,
            context_window=context_window,
        )

    effective_level = normalize_effort_level(
        explicit_effort if explicit_effort is not None else config_effort,
        default="high",
    )
    return AgyModelSpec(
        requested_model=raw_model,
        api_model=raw_model,
        display_name=raw_model,
        max_output_tokens=65536,
        thinking_config={
            "includeThoughts": True,
            "thinkingLevel": effective_level.upper(),
        },
        compaction_max_output_tokens=32768,
        auto_compact_threshold=None,
    )


def resolve_subagent_model(
    tier: "typing.Optional[str]",
    parent_model: "str",
) -> "str":
    normalized = (tier or "inherit").strip().lower()
    if normalized in ("", "inherit"):
        return parent_model
    if normalized == "flash_lite":
        return "gemini-3.1-flash-lite"
    if normalized == "flash":
        return "gemini-3.8-flash-medium"
    if normalized == "pro":
        return "gemini-4-argon-high"
    raise ValueError(f"unsupported subagent Model tier: {tier!r}")
