"""vLLM Prometheus metric capture and prefix-cache counter deltas."""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

_SAMPLE_PATTERN = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?\s+"
    r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)"
)
_LABEL_PATTERN = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=("(?:\\.|[^"])*")')

_COUNTER_ALIASES: dict[str, tuple[str, ...]] = {
    "prefix_cache_queries": (
        "vllm:prefix_cache_queries",
        "vllm:prefix_cache_queries_total",
    ),
    "prefix_cache_hits": (
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_hits_total",
    ),
    "prompt_tokens": ("vllm:prompt_tokens", "vllm:prompt_tokens_total"),
    "prompt_tokens_cached": (
        "vllm:prompt_tokens_cached",
        "vllm:prompt_tokens_cached_total",
    ),
    "num_preemptions": (
        "vllm:num_preemptions",
        "vllm:num_preemptions_total",
    ),
}


@dataclass(frozen=True, slots=True)
class PrometheusSample:
    """One parsed Prometheus exposition sample."""

    name: str
    labels: dict[str, str]
    value: float


@dataclass(frozen=True, slots=True)
class VLLMCacheConfig:
    """Cache settings reported by vLLM's cache-config info metric."""

    enable_prefix_caching: bool
    block_size: int
    cache_dtype: str | None = None
    gpu_memory_utilization: float | None = None
    labels: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class VLLMMetricsSnapshot:
    """Raw and parsed vLLM metrics captured at one instant."""

    captured_at: str
    raw_text: str
    samples: tuple[PrometheusSample, ...]

    def counter(self, logical_name: str) -> float | None:
        """Return an aggregated counter by stable logical name."""
        aliases = _COUNTER_ALIASES[logical_name]
        for alias in aliases:
            values = [sample.value for sample in self.samples if sample.name == alias]
            if values:
                return sum(values)
        return None

    def gauge(self, *names: str) -> float | None:
        """Return the maximum reported gauge value for any supplied name."""
        values = [sample.value for sample in self.samples if sample.name in names]
        return max(values) if values else None

    def histogram_count_above(self, name: str, threshold: float) -> float | None:
        """Return how many histogram observations exceed one bucket boundary.

        Prometheus buckets are cumulative, so this is the total count minus the
        bucket at ``threshold``. The threshold must be an exact boundary because
        counts inside a bucket cannot be split.
        """
        buckets: dict[float, float] = {}
        for sample in self.samples:
            if sample.name == f"{name}_bucket" and "le" in sample.labels:
                boundary = float(sample.labels["le"])
                buckets[boundary] = buckets.get(boundary, 0.0) + sample.value
        if not buckets:
            return None
        if threshold not in buckets or math.inf not in buckets:
            raise ValueError(f"{name} has no exact bucket boundary at {threshold}")
        return buckets[math.inf] - buckets[threshold]

    def cache_config(self) -> VLLMCacheConfig:
        """Extract one internally consistent active cache configuration."""
        candidates = [
            sample
            for sample in self.samples
            if sample.name in {"vllm:cache_config_info", "vllm:cache_config"}
            and sample.value == 1.0
        ]
        if not candidates:
            raise ValueError("vLLM metrics do not expose an active cache_config_info")

        parsed = [_cache_config_from_labels(sample.labels) for sample in candidates]
        first = parsed[0]
        if any(
            item.enable_prefix_caching != first.enable_prefix_caching
            or item.block_size != first.block_size
            or item.cache_dtype != first.cache_dtype
            or item.gpu_memory_utilization != first.gpu_memory_utilization
            for item in parsed[1:]
        ):
            raise ValueError("vLLM metrics expose conflicting active cache configs")
        return first

    def summary(self) -> dict[str, Any]:
        """Return stable cache-relevant values for JSON persistence."""
        config = self.cache_config()
        return {
            "captured_at": self.captured_at,
            "cache_config": asdict(config),
            "counters": {key: self.counter(key) for key in _COUNTER_ALIASES},
            "kv_cache_usage": self.gauge(
                "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"
            ),
        }


@dataclass(frozen=True, slots=True)
class PrefixCacheMetricsDelta:
    """Cache observations restricted to one measured benchmark window."""

    prefix_cache_query_tokens: float | None
    prefix_cache_hit_tokens: float | None
    observed_prefix_cache_hit_fraction: float | None
    prompt_tokens: float | None
    cached_prompt_tokens: float | None
    preemptions: float | None
    kv_cache_usage_before: float | None
    kv_cache_usage_after: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_prometheus_text(text: str) -> tuple[PrometheusSample, ...]:
    """Parse the subset of Prometheus text exposition needed by E007."""
    samples: list[PrometheusSample] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_PATTERN.match(line)
        if match is None:
            continue
        value = float(match.group("value"))
        if not math.isfinite(value):
            continue
        labels_text = match.group("labels") or ""
        labels = {
            label_match.group(1): json.loads(label_match.group(2))
            for label_match in _LABEL_PATTERN.finditer(labels_text)
        }
        samples.append(
            PrometheusSample(
                name=match.group("name"),
                labels=labels,
                value=value,
            )
        )
    return tuple(samples)


async def fetch_vllm_metrics(
    base_url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 30.0,
) -> VLLMMetricsSnapshot:
    """Fetch and parse one snapshot from the vLLM ``/metrics`` endpoint."""
    close_client = client is None
    if client is None:
        client = httpx.AsyncClient()
    try:
        response = await client.get(
            f"{base_url.rstrip('/')}/metrics", timeout=timeout_seconds
        )
        response.raise_for_status()
        raw_text = response.text
    finally:
        if close_client:
            await client.aclose()
    return VLLMMetricsSnapshot(
        captured_at=datetime.now(timezone.utc).isoformat(),
        raw_text=raw_text,
        samples=parse_prometheus_text(raw_text),
    )


def compute_prefix_cache_delta(
    before: VLLMMetricsSnapshot,
    after: VLLMMetricsSnapshot,
) -> PrefixCacheMetricsDelta:
    """Compute non-negative counter deltas for one measured request window."""
    deltas = {
        name: _counter_delta(before.counter(name), after.counter(name), name)
        for name in _COUNTER_ALIASES
    }
    queries = deltas["prefix_cache_queries"]
    hits = deltas["prefix_cache_hits"]
    hit_fraction = None
    if queries is not None and queries > 0 and hits is not None:
        hit_fraction = hits / queries
    return PrefixCacheMetricsDelta(
        prefix_cache_query_tokens=queries,
        prefix_cache_hit_tokens=hits,
        observed_prefix_cache_hit_fraction=hit_fraction,
        prompt_tokens=deltas["prompt_tokens"],
        cached_prompt_tokens=deltas["prompt_tokens_cached"],
        preemptions=deltas["num_preemptions"],
        kv_cache_usage_before=before.gauge(
            "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"
        ),
        kv_cache_usage_after=after.gauge(
            "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"
        ),
    )


_GAUGES: dict[str, tuple[str, ...]] = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}


@dataclass(frozen=True, slots=True)
class VLLMGaugeSummary:
    """Peak and mean scheduler gauges sampled during one measured window."""

    samples: int
    failed_polls: int
    interval_seconds: float
    peak: dict[str, float | None]
    mean: dict[str, float | None]


def extract_vllm_gauges(text: str) -> dict[str, float | None]:
    """Read the running, waiting and KV-usage gauges from ``/metrics`` text.

    Request counts are summed across engines; KV usage is the fullest engine.
    Only lines for these gauges are parsed, which keeps polling cheap.
    """
    wanted = {alias: key for key, aliases in _GAUGES.items() for alias in aliases}
    found: dict[str, list[float]] = {}
    for raw_line in text.splitlines():
        if not raw_line.startswith("vllm:"):
            continue
        match = _SAMPLE_PATTERN.match(raw_line.strip())
        if match is None or match.group("name") not in wanted:
            continue
        value = float(match.group("value"))
        if math.isfinite(value):
            found.setdefault(wanted[match.group("name")], []).append(value)
    result: dict[str, float | None] = {}
    for key in _GAUGES:
        values = found.get(key)
        if not values:
            result[key] = None
        elif key == "kv_cache_usage":
            result[key] = max(values)
        else:
            result[key] = sum(values)
    return result


class VLLMGaugePoller:
    """Poll scheduler gauges in the background during a measured window.

    Final counters cannot show how full the KV cache got or how many requests
    queued, because those are instantaneous values. Polling records their peaks.
    Parsing runs in a worker thread so it never delays the event loop that
    timestamps streamed tokens.
    """

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        interval_seconds: float = 1.0,
        timeout_seconds: float = 10.0,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.base_url = base_url.rstrip("/")
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._owns_client = client is None
        self._samples: list[dict[str, float | None]] = []
        self._failed = 0
        self._task: asyncio.Task[None] | None = None
        self._stopping: asyncio.Event | None = None

    def start(self) -> None:
        """Begin polling. Call from inside the running event loop."""
        if self._task is not None:
            raise RuntimeError("poller already started")
        if self._client is None:
            self._client = httpx.AsyncClient()
        self._stopping = asyncio.Event()
        self._task = asyncio.create_task(self._loop())

    async def _poll_once(self) -> None:
        assert self._client is not None
        try:
            response = await self._client.get(
                f"{self.base_url}/metrics", timeout=self.timeout_seconds
            )
            response.raise_for_status()
            sample = await asyncio.to_thread(extract_vllm_gauges, response.text)
        except (httpx.HTTPError, ValueError):
            self._failed += 1
            return
        self._samples.append(sample)

    async def _loop(self) -> None:
        assert self._stopping is not None
        while not self._stopping.is_set():
            await self._poll_once()
            try:
                await asyncio.wait_for(
                    self._stopping.wait(), timeout=self.interval_seconds
                )
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> VLLMGaugeSummary:
        """Stop polling, take one final sample and summarize the window."""
        if self._task is None or self._stopping is None:
            raise RuntimeError("poller was never started")
        self._stopping.set()
        await self._task
        try:
            # One closing sample, so even a window shorter than the interval
            # has a reading taken after requests ran.
            await self._poll_once()
        finally:
            if self._owns_client and self._client is not None:
                await self._client.aclose()
        peak: dict[str, float | None] = {}
        mean: dict[str, float | None] = {}
        for key in _GAUGES:
            values = [
                value for item in self._samples if (value := item[key]) is not None
            ]
            peak[key] = max(values) if values else None
            mean[key] = sum(values) / len(values) if values else None
        return VLLMGaugeSummary(
            samples=len(self._samples),
            failed_polls=self._failed,
            interval_seconds=self.interval_seconds,
            peak=peak,
            mean=mean,
        )


def compute_histogram_count_above_delta(
    before: VLLMMetricsSnapshot,
    after: VLLMMetricsSnapshot,
    name: str,
    threshold: float,
) -> float | None:
    """Count observations above ``threshold`` within one measured window."""
    return _counter_delta(
        before.histogram_count_above(name, threshold),
        after.histogram_count_above(name, threshold),
        name,
    )


def validate_cache_server_config(
    snapshot: VLLMMetricsSnapshot,
    *,
    expected_enabled: bool,
    expected_block_size: int,
) -> VLLMCacheConfig:
    """Fail fast when the live server disagrees with the E007 condition."""
    config = snapshot.cache_config()
    if config.enable_prefix_caching != expected_enabled:
        raise ValueError(
            "live vLLM prefix-caching state does not match the benchmark config: "
            f"expected {expected_enabled}, observed {config.enable_prefix_caching}"
        )
    if config.block_size != expected_block_size:
        raise ValueError(
            "live vLLM cache block size does not match prompt_reuse metadata: "
            f"expected {expected_block_size}, observed {config.block_size}"
        )
    return config


def validate_pristine_cache_state(snapshot: VLLMMetricsSnapshot) -> None:
    """Require zero prefix-cache activity before an isolated cache-ON run."""
    queries = snapshot.counter("prefix_cache_queries")
    hits = snapshot.counter("prefix_cache_hits")
    if queries not in {None, 0.0} or hits not in {None, 0.0}:
        raise ValueError(
            "E007 cache-ON condition requires a fresh vLLM server with zero "
            f"prefix-cache counters; observed queries={queries}, hits={hits}"
        )


def persist_cache_metric_artifacts(
    run_dir: Path | str,
    *,
    preflight: VLLMMetricsSnapshot,
    before: VLLMMetricsSnapshot,
    after: VLLMMetricsSnapshot,
    delta: PrefixCacheMetricsDelta,
) -> None:
    """Persist auditable raw snapshots and add cache data to ``summary.json``."""
    path = Path(run_dir)
    (path / "cache_metrics_preflight.prom").write_text(
        preflight.raw_text, encoding="utf-8"
    )
    (path / "cache_metrics_before.prom").write_text(before.raw_text, encoding="utf-8")
    (path / "cache_metrics_after.prom").write_text(after.raw_text, encoding="utf-8")
    server_config = asdict(preflight.cache_config())
    (path / "server_cache_config.json").write_text(
        json.dumps(server_config, indent=2), encoding="utf-8"
    )
    delta_data = delta.to_dict()
    (path / "cache_metrics_delta.json").write_text(
        json.dumps(delta_data, indent=2), encoding="utf-8"
    )
    summary_path = path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["server_cache_config"] = server_config
    summary["cache"] = delta_data
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _counter_delta(
    before: float | None,
    after: float | None,
    name: str,
) -> float | None:
    if before is None and after is None:
        return None
    if before is None or after is None:
        raise ValueError(f"metric {name} was present in only one snapshot")
    delta = after - before
    if delta < 0:
        raise ValueError(f"metric {name} reset during the measured window")
    return delta


def _cache_config_from_labels(labels: dict[str, str]) -> VLLMCacheConfig:
    try:
        enabled_text = labels["enable_prefix_caching"].strip().lower()
        if enabled_text not in {"true", "false"}:
            raise ValueError("enable_prefix_caching is not boolean")
        enabled = enabled_text == "true"
        block_size = int(labels["block_size"])
    except (KeyError, ValueError) as exc:
        raise ValueError("cache_config_info is missing valid required labels") from exc
    cache_dtype = labels.get("cache_dtype")
    raw_utilization = labels.get("gpu_memory_utilization")
    utilization = float(raw_utilization) if raw_utilization is not None else None
    return VLLMCacheConfig(
        enable_prefix_caching=enabled,
        block_size=block_size,
        cache_dtype=cache_dtype,
        gpu_memory_utilization=utilization,
        labels=dict(labels),
    )


_SPEC_DECODE_COUNTERS: dict[str, tuple[str, ...]] = {
    "drafts": ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_drafts_total"),
    "draft_tokens": (
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_draft_tokens_total",
    ),
    "accepted_tokens": (
        "vllm:spec_decode_num_accepted_tokens",
        "vllm:spec_decode_num_accepted_tokens_total",
    ),
    "generation_tokens": (
        "vllm:generation_tokens",
        "vllm:generation_tokens_total",
    ),
}
_ACCEPTED_PER_POSITION = (
    "vllm:spec_decode_num_accepted_tokens_per_pos",
    "vllm:spec_decode_num_accepted_tokens_per_pos_total",
)


@dataclass(frozen=True, slots=True)
class SpecDecodeDelta:
    """Speculative-decoding counters over one measured window.

    A draft is one guess of up to k tokens for one request in one step. The
    target model checks the guess and keeps the longest correct prefix, then
    adds one token of its own, so a step emits ``1 + accepted`` tokens.
    ``None`` counters mean the server does not expose them (speculation off).
    """

    drafts: float | None
    draft_tokens: float | None
    accepted_tokens: float | None
    generation_tokens: float | None
    accepted_per_position: tuple[float, ...]

    @property
    def acceptance_rate(self) -> float | None:
        """Share of proposed tokens the target model kept."""
        if not self.draft_tokens or self.accepted_tokens is None:
            return None
        return self.accepted_tokens / self.draft_tokens

    @property
    def mean_accepted_per_draft(self) -> float | None:
        if not self.drafts or self.accepted_tokens is None:
            return None
        return self.accepted_tokens / self.drafts

    @property
    def accepted_share_of_output(self) -> float | None:
        """Share of all generated tokens that came from accepted guesses."""
        if not self.generation_tokens or self.accepted_tokens is None:
            return None
        return self.accepted_tokens / self.generation_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "drafts": self.drafts,
            "draft_tokens": self.draft_tokens,
            "accepted_tokens": self.accepted_tokens,
            "generation_tokens": self.generation_tokens,
            "accepted_per_position": list(self.accepted_per_position),
            "acceptance_rate": self.acceptance_rate,
            "mean_accepted_per_draft": self.mean_accepted_per_draft,
            "accepted_share_of_output": self.accepted_share_of_output,
        }


def _summed(snapshot: VLLMMetricsSnapshot, names: tuple[str, ...]) -> float | None:
    for name in names:
        values = [sample.value for sample in snapshot.samples if sample.name == name]
        if values:
            return sum(values)
    return None


def _per_position(snapshot: VLLMMetricsSnapshot) -> dict[int, float]:
    for name in _ACCEPTED_PER_POSITION:
        found: dict[int, float] = {}
        for sample in snapshot.samples:
            if sample.name == name and "position" in sample.labels:
                position = int(sample.labels["position"])
                found[position] = found.get(position, 0.0) + sample.value
        if found:
            return found
    return {}


def compute_spec_decode_delta(
    before: VLLMMetricsSnapshot, after: VLLMMetricsSnapshot
) -> SpecDecodeDelta:
    """Difference the speculative-decoding counters across one window."""
    values = {
        key: _counter_delta(_summed(before, names), _summed(after, names), key)
        for key, names in _SPEC_DECODE_COUNTERS.items()
    }
    start, end = _per_position(before), _per_position(after)
    if set(start) - set(end):
        raise ValueError("spec-decode per-position counters disappeared")
    positions = tuple(
        float(_counter_delta(start.get(index, 0.0), end[index], "accepted_per_pos"))
        for index in sorted(end)
    )
    return SpecDecodeDelta(
        drafts=values["drafts"],
        draft_tokens=values["draft_tokens"],
        accepted_tokens=values["accepted_tokens"],
        generation_tokens=values["generation_tokens"],
        accepted_per_position=positions,
    )
