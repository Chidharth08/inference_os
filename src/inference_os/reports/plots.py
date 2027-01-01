"""Matplotlib plot generation for E001-A scaling experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_e001a_plots(
    sweep_data: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate publication-quality plots for E001-A input length scaling sweep.

    Plots generated:
    1. ttft_vs_input_tokens.png: TTFT (mean + std dev, P50) vs prompt tokens
    2. e2e_vs_input_tokens.png: End-to-end latency vs prompt tokens
    3. tpot_vs_input_tokens.png: Time per output token vs prompt tokens
    4. gpu_memory_vs_input_tokens.png: Peak and Avg VRAM vs prompt tokens

    Args:
        sweep_data: List of point summary dicts, each containing:
            - "param_value" (int): prompt_tokens count
            - "benchmark" (dict): BenchmarkSummary as dict
            - "gpu" (dict | None): Optional GPUSummary as dict
        output_dir: Target directory to write PNG images to.

    Returns:
        List of generated image file Paths.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sorted_points = sorted(sweep_data, key=lambda p: p["param_value"])
    prompt_tokens = [p["param_value"] for p in sorted_points]

    ttft_means = []
    ttft_stds = []
    ttft_p50s = []

    e2e_means = []
    e2e_stds = []
    e2e_p50s = []

    tpot_means = []
    tpot_stds = []
    tpot_p50s = []

    peak_vram_mb = []
    avg_vram_mb = []

    for pt in sorted_points:
        bench = pt.get("benchmark", {})
        ttft_s = bench.get("ttft_stats")
        e2e_s = bench.get("e2e_latency_stats")
        tpot_s = bench.get("tpot_stats")
        gpu_s = pt.get("gpu")

        if ttft_s:
            ttft_means.append(ttft_s["mean"] * 1000.0)
            ttft_stds.append(ttft_s["std_dev"] * 1000.0)
            ttft_p50s.append(ttft_s["p50"] * 1000.0)
        else:
            ttft_means.append(0.0)
            ttft_stds.append(0.0)
            ttft_p50s.append(0.0)

        if e2e_s:
            e2e_means.append(e2e_s["mean"] * 1000.0)
            e2e_stds.append(e2e_s["std_dev"] * 1000.0)
            e2e_p50s.append(e2e_s["p50"] * 1000.0)
        else:
            e2e_means.append(0.0)
            e2e_stds.append(0.0)
            e2e_p50s.append(0.0)

        if tpot_s:
            tpot_means.append(tpot_s["mean"] * 1000.0)
            tpot_stds.append(tpot_s["std_dev"] * 1000.0)
            tpot_p50s.append(tpot_s["p50"] * 1000.0)
        else:
            tpot_means.append(0.0)
            tpot_stds.append(0.0)
            tpot_p50s.append(0.0)

        if gpu_s and "peak_memory_used_mb" in gpu_s:
            peak_vram_mb.append(gpu_s["peak_memory_used_mb"])
            avg_mem = gpu_s.get("avg_memory_used_mb", gpu_s["peak_memory_used_mb"])
            avg_vram_mb.append(avg_mem)
        else:
            peak_vram_mb.append(0.0)
            avg_vram_mb.append(0.0)

    generated_plots: list[Path] = []

    # Plot 1: TTFT vs Input Length
    p1 = out_path / "ttft_vs_input_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        prompt_tokens,
        ttft_means,
        yerr=ttft_stds,
        fmt="o-",
        capsize=4,
        color="#1f77b4",
        label="Mean TTFT (±1σ)",
        linewidth=2,
    )
    ax.plot(prompt_tokens, ttft_p50s, "s--", color="#ff7f0e", label="P50 TTFT")
    ax.set_title(
        "E001-A: Time to First Token (TTFT) vs Input Length",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Input Prompt Tokens", fontsize=10)
    ax.set_ylabel("TTFT (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated_plots.append(p1)

    # Plot 2: E2E vs Input Length
    p2 = out_path / "e2e_vs_input_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        prompt_tokens,
        e2e_means,
        yerr=e2e_stds,
        fmt="o-",
        capsize=4,
        color="#2ca02c",
        label="Mean E2E Latency (±1σ)",
        linewidth=2,
    )
    ax.plot(prompt_tokens, e2e_p50s, "s--", color="#d62728", label="P50 E2E")
    ax.set_title(
        "E001-A: End-to-End Latency vs Input Length (Fixed Output=128)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Input Prompt Tokens", fontsize=10)
    ax.set_ylabel("E2E Latency (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated_plots.append(p2)

    # Plot 3: TPOT vs Input Length
    p3 = out_path / "tpot_vs_input_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        prompt_tokens,
        tpot_means,
        yerr=tpot_stds,
        fmt="o-",
        capsize=4,
        color="#9467bd",
        label="Mean TPOT (±1σ)",
        linewidth=2,
    )
    ax.plot(prompt_tokens, tpot_p50s, "s--", color="#8c564b", label="P50 TPOT")
    ax.set_title(
        "E001-A: Time Per Output Token (TPOT) vs Input Length",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Input Prompt Tokens", fontsize=10)
    ax.set_ylabel("TPOT (ms / token)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated_plots.append(p3)

    # Plot 4: GPU Memory vs Input Length
    if any(v > 0 for v in peak_vram_mb):
        p4 = out_path / "gpu_memory_vs_input_tokens.png"
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            prompt_tokens,
            peak_vram_mb,
            "o-",
            color="#e377c2",
            label="Peak VRAM",
            linewidth=2,
        )
        ax.plot(
            prompt_tokens,
            avg_vram_mb,
            "s--",
            color="#7f7f7f",
            label="Avg VRAM",
            linewidth=1.5,
        )
        ax.set_title(
            "E001-A: GPU Memory Usage vs Input Length",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Input Prompt Tokens", fontsize=10)
        ax.set_ylabel("VRAM Usage (MiB)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(p4, dpi=200)
        plt.close(fig)
        generated_plots.append(p4)

    return generated_plots


def generate_e001b_plots(
    sweep_data: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate publication-quality plots for E001-B output length scaling sweep.

    Plots generated:
    1. ttft_vs_output_tokens.png: TTFT (mean + std dev, P50) vs output tokens
    2. e2e_vs_output_tokens.png: End-to-end latency vs output tokens
    3. tpot_vs_output_tokens.png: Time per output token vs output tokens
    4. gpu_memory_vs_output_tokens.png: Peak and Avg VRAM vs output tokens

    Args:
        sweep_data: List of point summary dicts, each containing:
            - "param_value" (int): max_output_tokens count
            - "benchmark" (dict): BenchmarkSummary as dict
            - "gpu" (dict | None): Optional GPUSummary as dict
        output_dir: Target directory to write PNG images to.

    Returns:
        List of generated image file Paths.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sorted_points = sorted(sweep_data, key=lambda p: p["param_value"])
    output_tokens = [p["param_value"] for p in sorted_points]

    ttft_means = []
    ttft_stds = []
    ttft_p50s = []

    e2e_means = []
    e2e_stds = []
    e2e_p50s = []

    tpot_means = []
    tpot_stds = []
    tpot_p50s = []

    peak_vram_mb = []
    avg_vram_mb = []

    for pt in sorted_points:
        bench = pt.get("benchmark", {})
        ttft_s = bench.get("ttft_stats")
        e2e_s = bench.get("e2e_latency_stats")
        tpot_s = bench.get("tpot_stats")
        gpu_s = pt.get("gpu")

        if ttft_s:
            ttft_means.append(ttft_s["mean"] * 1000.0)
            ttft_stds.append(ttft_s["std_dev"] * 1000.0)
            ttft_p50s.append(ttft_s["p50"] * 1000.0)
        else:
            ttft_means.append(0.0)
            ttft_stds.append(0.0)
            ttft_p50s.append(0.0)

        if e2e_s:
            e2e_means.append(e2e_s["mean"] * 1000.0)
            e2e_stds.append(e2e_s["std_dev"] * 1000.0)
            e2e_p50s.append(e2e_s["p50"] * 1000.0)
        else:
            e2e_means.append(0.0)
            e2e_stds.append(0.0)
            e2e_p50s.append(0.0)

        if tpot_s:
            tpot_means.append(tpot_s["mean"] * 1000.0)
            tpot_stds.append(tpot_s["std_dev"] * 1000.0)
            tpot_p50s.append(tpot_s["p50"] * 1000.0)
        else:
            tpot_means.append(0.0)
            tpot_stds.append(0.0)
            tpot_p50s.append(0.0)

        if gpu_s and "peak_memory_used_mb" in gpu_s:
            peak_vram_mb.append(gpu_s["peak_memory_used_mb"])
            avg_mem = gpu_s.get("avg_memory_used_mb", gpu_s["peak_memory_used_mb"])
            avg_vram_mb.append(avg_mem)
        else:
            peak_vram_mb.append(0.0)
            avg_vram_mb.append(0.0)

    generated_plots: list[Path] = []

    # Plot 1: TTFT vs Output Length
    p1 = out_path / "ttft_vs_output_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        output_tokens,
        ttft_means,
        yerr=ttft_stds,
        fmt="o-",
        capsize=4,
        color="#1f77b4",
        label="Mean TTFT (±1σ)",
        linewidth=2,
    )
    ax.plot(output_tokens, ttft_p50s, "s--", color="#ff7f0e", label="P50 TTFT")
    ax.set_title(
        "E001-B: Time to First Token (TTFT) vs Output Length (Fixed Input=128)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Output Tokens", fontsize=10)
    ax.set_ylabel("TTFT (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated_plots.append(p1)

    # Plot 2: E2E vs Output Length
    p2 = out_path / "e2e_vs_output_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        output_tokens,
        e2e_means,
        yerr=e2e_stds,
        fmt="o-",
        capsize=4,
        color="#2ca02c",
        label="Mean E2E Latency (±1σ)",
        linewidth=2,
    )
    ax.plot(output_tokens, e2e_p50s, "s--", color="#d62728", label="P50 E2E")
    ax.set_title(
        "E001-B: End-to-End Latency vs Output Length (Fixed Input=128)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Output Tokens", fontsize=10)
    ax.set_ylabel("E2E Latency (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated_plots.append(p2)

    # Plot 3: TPOT vs Output Length
    p3 = out_path / "tpot_vs_output_tokens.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        output_tokens,
        tpot_means,
        yerr=tpot_stds,
        fmt="o-",
        capsize=4,
        color="#9467bd",
        label="Mean TPOT (±1σ)",
        linewidth=2,
    )
    ax.plot(output_tokens, tpot_p50s, "s--", color="#8c564b", label="P50 TPOT")
    ax.set_title(
        "E001-B: Time Per Output Token (TPOT) vs Output Length",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Output Tokens", fontsize=10)
    ax.set_ylabel("TPOT (ms / token)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated_plots.append(p3)

    # Plot 4: GPU Memory vs Output Length
    if any(v > 0 for v in peak_vram_mb):
        p4 = out_path / "gpu_memory_vs_output_tokens.png"
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            output_tokens,
            peak_vram_mb,
            "o-",
            color="#e377c2",
            label="Peak VRAM",
            linewidth=2,
        )
        ax.plot(
            output_tokens,
            avg_vram_mb,
            "s--",
            color="#7f7f7f",
            label="Avg VRAM",
            linewidth=1.5,
        )
        ax.set_title(
            "E001-B: GPU Memory Usage vs Output Length",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Output Tokens", fontsize=10)
        ax.set_ylabel("VRAM Usage (MiB)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(p4, dpi=200)
        plt.close(fig)
        generated_plots.append(p4)

    return generated_plots


def generate_e002_plots(
    sweep_data: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate publication-quality plots for E002 concurrency scaling sweep.

    Plots generated:
    1. throughput_requests_vs_concurrency.png: Request throughput (req/s)
    2. throughput_tokens_vs_concurrency.png: Output token throughput (tok/s)
    3. latency_vs_concurrency.png: TTFT, TPOT, and E2E latency percentiles
    4. gpu_metrics_vs_concurrency.png: GPU utilization (%) and VRAM (MiB)

    Args:
        sweep_data: List of point summary dicts.
        output_dir: Target directory to write PNG images to.

    Returns:
        List of generated image file Paths.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sorted_points = sorted(sweep_data, key=lambda p: p["param_value"])
    concurrency_values = [p["param_value"] for p in sorted_points]

    req_throughputs = []
    tok_throughputs = []

    ttft_p50s = []
    ttft_p95s = []

    tpot_p50s = []
    tpot_p95s = []

    e2e_p50s = []
    e2e_p95s = []

    peak_vram_mb = []
    avg_vram_mb = []
    peak_gpu_util = []
    avg_gpu_util = []

    for pt in sorted_points:
        bench = pt.get("benchmark", {})
        req_throughputs.append(bench.get("request_throughput", 0.0))
        tok_throughputs.append(bench.get("output_token_throughput", 0.0))

        ttft_s = bench.get("ttft_stats")
        if ttft_s:
            ttft_p50s.append(ttft_s["p50"] * 1000.0)
            ttft_p95s.append(ttft_s["p95"] * 1000.0)
        else:
            ttft_p50s.append(0.0)
            ttft_p95s.append(0.0)

        tpot_s = bench.get("tpot_stats")
        if tpot_s:
            tpot_p50s.append(tpot_s["p50"] * 1000.0)
            tpot_p95s.append(tpot_s["p95"] * 1000.0)
        else:
            tpot_p50s.append(0.0)
            tpot_p95s.append(0.0)

        e2e_s = bench.get("e2e_latency_stats")
        if e2e_s:
            e2e_p50s.append(e2e_s["p50"] * 1000.0)
            e2e_p95s.append(e2e_s["p95"] * 1000.0)
        else:
            e2e_p50s.append(0.0)
            e2e_p95s.append(0.0)

        gpu_s = pt.get("gpu")
        if gpu_s:
            peak_vram_mb.append(gpu_s.get("peak_memory_used_mb", 0))
            avg_vram_mb.append(gpu_s.get("avg_memory_used_mb", 0.0))
            peak_gpu_util.append(gpu_s.get("peak_utilization_gpu_pct", 0))
            avg_gpu_util.append(gpu_s.get("avg_utilization_gpu_pct", 0.0))
        else:
            peak_vram_mb.append(0)
            avg_vram_mb.append(0.0)
            peak_gpu_util.append(0)
            avg_gpu_util.append(0.0)

    generated_plots: list[Path] = []

    # Plot 1: Concurrency vs Requests / sec
    p1 = out_path / "throughput_requests_vs_concurrency.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        concurrency_values,
        req_throughputs,
        "o-",
        color="#1f77b4",
        linewidth=2,
        markersize=6,
        label="Request Throughput",
    )
    ax.set_title(
        "E002: Request Throughput vs Concurrency",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Client Concurrency (in-flight requests)", fontsize=10)
    ax.set_ylabel("Throughput (req/s)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated_plots.append(p1)

    # Plot 2: Concurrency vs Output Tokens / sec
    p2 = out_path / "throughput_tokens_vs_concurrency.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        concurrency_values,
        tok_throughputs,
        "s-",
        color="#2ca02c",
        linewidth=2,
        markersize=6,
        label="Output Token Throughput",
    )
    ax.set_title(
        "E002: Output Token Throughput vs Concurrency",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Client Concurrency (in-flight requests)", fontsize=10)
    ax.set_ylabel("Throughput (tokens/s)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated_plots.append(p2)

    # Plot 3: Concurrency vs Latency Percentiles (TTFT, TPOT, E2E)
    p3 = out_path / "latency_vs_concurrency.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Subplot 3a: TTFT
    axes[0].plot(concurrency_values, ttft_p50s, "o-", color="#1f77b4", label="TTFT P50")
    axes[0].plot(
        concurrency_values, ttft_p95s, "s--", color="#ff7f0e", label="TTFT P95"
    )
    axes[0].set_title("Time to First Token (TTFT)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Concurrency", fontsize=10)
    axes[0].set_ylabel("Latency (ms)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(loc="upper left")

    # Subplot 3b: TPOT
    axes[1].plot(concurrency_values, tpot_p50s, "o-", color="#2ca02c", label="TPOT P50")
    axes[1].plot(
        concurrency_values, tpot_p95s, "s--", color="#d62728", label="TPOT P95"
    )
    axes[1].set_title("Time Per Output Token (TPOT)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Concurrency", fontsize=10)
    axes[1].set_ylabel("Latency (ms/token)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(loc="upper left")

    # Subplot 3c: E2E
    axes[2].plot(concurrency_values, e2e_p50s, "o-", color="#9467bd", label="E2E P50")
    axes[2].plot(concurrency_values, e2e_p95s, "s--", color="#8c564b", label="E2E P95")
    axes[2].set_title("End-to-End Latency (E2E)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Concurrency", fontsize=10)
    axes[2].set_ylabel("Latency (ms)", fontsize=10)
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(loc="upper left")

    fig.suptitle(
        "E002: Latency Percentiles vs Concurrency", fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated_plots.append(p3)

    # Plot 4: Concurrency vs GPU Utilization / Memory
    if any(v > 0 for v in peak_vram_mb) or any(u > 0 for u in peak_gpu_util):
        p4 = out_path / "gpu_metrics_vs_concurrency.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 4a: GPU Compute Utilization
        axes[0].plot(
            concurrency_values,
            avg_gpu_util,
            "o-",
            color="#17becf",
            label="Avg GPU Util %",
        )
        axes[0].plot(
            concurrency_values,
            peak_gpu_util,
            "^--",
            color="#bcbd22",
            label="Peak GPU Util %",
        )
        axes[0].set_title("GPU Compute Utilization", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Concurrency", fontsize=10)
        axes[0].set_ylabel("Utilization (%)", fontsize=10)
        axes[0].set_ylim(0, 105)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend(loc="lower right")

        # 4b: GPU Memory
        axes[1].plot(
            concurrency_values,
            peak_vram_mb,
            "o-",
            color="#e377c2",
            label="Peak VRAM",
        )
        axes[1].plot(
            concurrency_values,
            avg_vram_mb,
            "s--",
            color="#7f7f7f",
            label="Avg VRAM",
        )
        axes[1].set_title("GPU Memory (VRAM) Usage", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Concurrency", fontsize=10)
        axes[1].set_ylabel("Memory (MiB)", fontsize=10)
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend(loc="upper left")

        fig.suptitle("E002: GPU Metrics vs Concurrency", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(p4, dpi=200)
        plt.close(fig)
        generated_plots.append(p4)

    return generated_plots


def generate_e003_plots(
    profile_results: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate comparison plots for E003 application-shaped profiles."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    successful = [
        item
        for item in profile_results
        if item.get("benchmark", {}).get("successful_requests", 0) > 0
    ]
    if not successful:
        return []

    names = [str(item["profile_name"]) for item in successful]

    def benchmark_value(item: dict[str, Any], key: str) -> float:
        return float(item.get("benchmark", {}).get(key, 0.0))

    def percentile(item: dict[str, Any], metric: str, key: str) -> float:
        stats = item.get("benchmark", {}).get(metric)
        return float(stats.get(key, 0.0)) * 1000.0 if stats else 0.0

    generated: list[Path] = []

    # Latency profiles use separate panels because TTFT and E2E have different scales.
    latency_path = out_path / "latency_by_profile.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    latency_metrics = (
        ("ttft_stats", "TTFT", "ms"),
        ("tpot_stats", "TPOT", "ms/token"),
        ("e2e_latency_stats", "E2E Latency", "ms"),
    )
    positions = list(range(len(names)))
    width = 0.36
    for ax, (metric, title, unit) in zip(axes, latency_metrics):
        p50 = [percentile(item, metric, "p50") for item in successful]
        p95 = [percentile(item, metric, "p95") for item in successful]
        ax.bar([p - width / 2 for p in positions], p50, width, label="P50")
        ax.bar([p + width / 2 for p in positions], p95, width, label="P95")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(positions, names, rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E003: Latency by Synthetic Workload Profile", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)

    throughput_path = out_path / "throughput_by_profile.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(
        names, [benchmark_value(item, "request_throughput") for item in successful]
    )
    axes[0].set_title("Request Throughput", fontweight="bold")
    axes[0].set_ylabel("requests/s")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    token_metrics = (
        ("input_token_throughput", "Input"),
        ("output_token_throughput", "Output"),
        ("total_token_throughput", "Total"),
    )
    token_width = 0.24
    for offset, (key, label) in zip((-1, 0, 1), token_metrics):
        axes[1].bar(
            [p + offset * token_width for p in positions],
            [benchmark_value(item, key) for item in successful],
            token_width,
            label=label,
        )
    axes[1].set_title("Token Throughput", fontweight="bold")
    axes[1].set_ylabel("tokens/s")
    axes[1].set_xticks(positions, names, rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()
    fig.suptitle("E003: Throughput by Synthetic Workload Profile", fontweight="bold")
    fig.tight_layout()
    fig.savefig(throughput_path, dpi=200)
    plt.close(fig)
    generated.append(throughput_path)

    shape_path = out_path / "workload_shape_by_profile.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in (
        (axes[0], "target_input_tokens", "Target Input Length"),
        (axes[1], "max_output_tokens", "Maximum Output Length"),
    ):
        means = [float(item["workload"][key]["mean"]) for item in successful]
        p95s = [float(item["workload"][key]["p95"]) for item in successful]
        ax.bar([p - width / 2 for p in positions], means, width, label="Mean")
        ax.bar([p + width / 2 for p in positions], p95s, width, label="P95")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("tokens")
        ax.set_xticks(positions, names, rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E003: Realized Workload Shapes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(shape_path, dpi=200)
    plt.close(fig)
    generated.append(shape_path)

    if any(item.get("gpu") for item in successful):
        gpu_path = out_path / "gpu_by_profile.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        gpu_util = [
            float((item.get("gpu") or {}).get("avg_utilization_gpu_pct", 0.0))
            for item in successful
        ]
        peak_memory = [
            float((item.get("gpu") or {}).get("peak_memory_used_mb", 0.0))
            for item in successful
        ]
        axes[0].bar(names, gpu_util)
        axes[0].set_title("Average GPU Utilization", fontweight="bold")
        axes[0].set_ylabel("utilization (%)")
        axes[0].set_ylim(0, 105)
        axes[0].tick_params(axis="x", rotation=15)
        axes[0].grid(axis="y", linestyle="--", alpha=0.5)
        axes[1].bar(names, peak_memory)
        axes[1].set_title("Peak GPU Memory", fontweight="bold")
        axes[1].set_ylabel("MiB")
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].grid(axis="y", linestyle="--", alpha=0.5)
        fig.suptitle(
            "E003: GPU Metrics by Synthetic Workload Profile", fontweight="bold"
        )
        fig.tight_layout()
        fig.savefig(gpu_path, dpi=200)
        plt.close(fig)
        generated.append(gpu_path)

    return generated


def generate_e004_plots(
    profile_results: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate fixed-versus-variable workload comparison plots for E004."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    successful = [
        item
        for item in profile_results
        if item.get("benchmark", {}).get("successful_requests", 0) > 0
    ]
    if not successful:
        return []

    names = [str(item["profile_name"]) for item in successful]
    positions = list(range(len(names)))
    generated: list[Path] = []

    def benchmark_value(item: dict[str, Any], key: str) -> float:
        return float(item.get("benchmark", {}).get(key, 0.0))

    def percentile(item: dict[str, Any], metric: str, key: str) -> float:
        stats = item.get("benchmark", {}).get(metric)
        return float(stats.get(key, 0.0)) if stats else 0.0

    # Configured means and standard deviations make the controlled mean and
    # independent variance visible in one figure.
    distribution_path = out_path / "distribution_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in (
        (axes[0], "target_input_tokens", "Input-Length Distribution"),
        (axes[1], "max_output_tokens", "Output-Cap Distribution"),
    ):
        configured = [
            item["workload"]["configured_distributions"][key] for item in successful
        ]
        means = [float(summary["mean"]) for summary in configured]
        std_devs = [float(summary["std_dev"]) for summary in configured]
        ax.bar(names, means, yerr=std_devs, capsize=6)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("tokens (mean ± population σ)")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle("E004: Matched Means, Different Variance", fontweight="bold")
    fig.tight_layout()
    fig.savefig(distribution_path, dpi=200)
    plt.close(fig)
    generated.append(distribution_path)

    latency_path = out_path / "latency_percentiles_by_profile.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    width = 0.24
    for ax, metric, title, multiplier, unit in (
        (axes[0], "ttft_stats", "Time to First Token", 1000.0, "ms"),
        (axes[1], "e2e_latency_stats", "End-to-End Latency", 1.0, "seconds"),
    ):
        for offset, quantile in zip((-1, 0, 1), ("p50", "p95", "p99")):
            ax.bar(
                [position + offset * width for position in positions],
                [
                    percentile(item, metric, quantile) * multiplier
                    for item in successful
                ],
                width,
                label=quantile.upper(),
            )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(positions, names)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E004: Aggregate Latency Tails", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)

    throughput_path = out_path / "throughput_by_profile.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(
        names, [benchmark_value(item, "request_throughput") for item in successful]
    )
    axes[0].set_title("Request Throughput", fontweight="bold")
    axes[0].set_ylabel("requests/s")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    token_width = 0.24
    for offset, (key, label) in zip(
        (-1, 0, 1),
        (
            ("input_token_throughput", "Input"),
            ("output_token_throughput", "Output"),
            ("total_token_throughput", "Total"),
        ),
    ):
        axes[1].bar(
            [position + offset * token_width for position in positions],
            [benchmark_value(item, key) for item in successful],
            token_width,
            label=label,
        )
    axes[1].set_title("Token Throughput", fontweight="bold")
    axes[1].set_ylabel("tokens/s")
    axes[1].set_xticks(positions, names)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()
    fig.suptitle("E004: Throughput by Workload Variance", fontweight="bold")
    fig.tight_layout()
    fig.savefig(throughput_path, dpi=200)
    plt.close(fig)
    generated.append(throughput_path)

    variable = max(
        successful,
        key=lambda item: float(
            item["workload"]["configured_distributions"]["target_input_tokens"][
                "std_dev"
            ]
        ),
    )
    fixed = min(
        successful,
        key=lambda item: float(
            item["workload"]["configured_distributions"]["target_input_tokens"][
                "std_dev"
            ]
        ),
    )
    bucket_path = out_path / "length_bucket_latency.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    bucket_panels = (
        (
            axes[0, 0],
            "input_length_buckets",
            "ttft_stats",
            "TTFT by Target Input Length",
            1000.0,
            "ms",
        ),
        (
            axes[0, 1],
            "input_length_buckets",
            "e2e_latency_stats",
            "E2E by Target Input Length",
            1.0,
            "seconds",
        ),
        (
            axes[1, 0],
            "output_length_buckets",
            "tpot_stats",
            "TPOT by Maximum Output Length",
            1000.0,
            "ms/token",
        ),
        (
            axes[1, 1],
            "output_length_buckets",
            "e2e_latency_stats",
            "E2E by Maximum Output Length",
            1.0,
            "seconds",
        ),
    )
    for ax, bucket_key, metric, title, multiplier, unit in bucket_panels:
        buckets = variable.get(bucket_key, [])
        lengths = [int(bucket["token_length"]) for bucket in buckets]
        for quantile, style in (("p50", "o-"), ("p95", "s--"), ("p99", "^:")):
            values = [
                float((bucket.get(metric) or {}).get(quantile, 0.0)) * multiplier
                for bucket in buckets
            ]
            ax.plot(lengths, values, style, label=f"Variable {quantile.upper()}")
        fixed_value = percentile(fixed, metric, "p95") * multiplier
        ax.axhline(
            fixed_value,
            color="#d62728",
            linestyle="-.",
            label="Fixed aggregate P95",
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("tokens")
        ax.set_ylabel(unit)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle(
        "E004: Variable-Workload Length Buckets and Fixed Baseline",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(bucket_path, dpi=200)
    plt.close(fig)
    generated.append(bucket_path)

    if any(item.get("gpu") for item in successful):
        gpu_path = out_path / "gpu_by_profile.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].bar(
            names,
            [
                float((item.get("gpu") or {}).get("avg_utilization_gpu_pct", 0.0))
                for item in successful
            ],
        )
        axes[0].set_title("Average GPU Utilization", fontweight="bold")
        axes[0].set_ylabel("utilization (%)")
        axes[0].set_ylim(0, 105)
        axes[0].grid(axis="y", linestyle="--", alpha=0.5)
        axes[1].bar(
            names,
            [
                float((item.get("gpu") or {}).get("peak_memory_used_mb", 0.0))
                for item in successful
            ],
        )
        axes[1].set_title("Peak GPU Memory", fontweight="bold")
        axes[1].set_ylabel("MiB")
        axes[1].grid(axis="y", linestyle="--", alpha=0.5)
        fig.suptitle("E004: GPU Metrics by Workload Variance", fontweight="bold")
        fig.tight_layout()
        fig.savefig(gpu_path, dpi=200)
        plt.close(fig)
        generated.append(gpu_path)

    return generated


def generate_e005_plots(
    load_points: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate throughput, SLO, latency, and pressure plots for E005."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    points = sorted(load_points, key=lambda point: float(point["offered_rate"]))
    if not points:
        return []

    rates = [float(point["offered_rate"]) for point in points]
    throughput = [float(point["benchmark"]["request_throughput"]) for point in points]
    goodput = [float(point["slo"]["goodput"]) for point in points]
    generated: list[Path] = []

    capacity_path = out_path / "throughput_and_goodput_vs_offered_rate.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rates, rates, "k:", label="Ideal: achieved = offered")
    ax.plot(rates, throughput, "o-", label="Completed throughput")
    ax.plot(rates, goodput, "s-", label="SLO goodput")
    ax.set_title("E005: Capacity and Useful Throughput", fontweight="bold")
    ax.set_xlabel("Offered rate (requests/s)")
    ax.set_ylabel("Measured rate (requests/s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(capacity_path, dpi=200)
    plt.close(fig)
    generated.append(capacity_path)

    latency_path = out_path / "latency_vs_offered_rate.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title, unit_scale, unit in (
        (axes[0], "ttft_stats", "Time to First Token", 1000.0, "ms"),
        (axes[1], "e2e_latency_stats", "End-to-End Latency", 1.0, "seconds"),
    ):
        for quantile, style in (("p50", "o-"), ("p95", "s--"), ("p99", "^:")):
            values = [
                float((point["benchmark"].get(metric) or {}).get(quantile, 0.0))
                * unit_scale
                for point in points
            ]
            ax.plot(rates, values, style, label=quantile.upper())
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Offered rate (requests/s)")
        ax.set_ylabel(unit)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E005: Latency Growth Under Open-Loop Load", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)

    pressure_path = out_path / "pressure_and_slo_vs_offered_rate.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(
        rates,
        [float(point["load"]["max_observed_in_flight"]) for point in points],
        "o-",
    )
    axes[0].set_title("Peak In-Flight Requests", fontweight="bold")
    axes[0].set_xlabel("Offered rate (requests/s)")
    axes[0].set_ylabel("requests")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[1].plot(
        rates,
        [float(point["slo"]["compliance_rate"]) * 100.0 for point in points],
        "o-",
        label="SLO compliance",
    )
    axes[1].plot(
        rates,
        [float(point["benchmark"]["error_rate"]) * 100.0 for point in points],
        "s--",
        label="Error/drop rate",
    )
    axes[1].set_title("Service Quality", fontweight="bold")
    axes[1].set_xlabel("Offered rate (requests/s)")
    axes[1].set_ylabel("requests (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()
    fig.suptitle("E005: Queue Pressure and SLO Health", fontweight="bold")
    fig.tight_layout()
    fig.savefig(pressure_path, dpi=200)
    plt.close(fig)
    generated.append(pressure_path)
    return generated


def generate_e006_plots(
    economics_points: Sequence[dict[str, Any]],
    output_dir: Path | str,
    *,
    currency: str,
) -> list[Path]:
    """Generate request, token, and cost-quality plots for E006."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    points = sorted(economics_points, key=lambda point: float(point["offered_rate"]))
    if not points:
        return []

    rates = [float(point["offered_rate"]) for point in points]
    metrics = [point["cost_metrics"] for point in points]
    generated: list[Path] = []

    request_path = out_path / "cost_per_1000_requests_vs_offered_rate.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        rates,
        [float(item["cost_per_1000_completed_requests"]) for item in metrics],
        "o-",
        label="Completed requests",
    )
    ax.plot(
        rates,
        [float(item["cost_per_1000_slo_compliant_requests"]) for item in metrics],
        "s--",
        label="Individually SLO-compliant requests",
    )
    ax.set_title("E006: Estimated Request Cost", fontweight="bold")
    ax.set_xlabel("Offered rate (requests/s)")
    ax.set_ylabel(f"{currency} per 1,000 requests")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(request_path, dpi=200)
    plt.close(fig)
    generated.append(request_path)

    token_path = out_path / "cost_per_million_tokens_vs_offered_rate.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label, style in (
        ("cost_per_million_input_tokens", "Input tokens", "o-"),
        ("cost_per_million_output_tokens", "Output tokens", "s--"),
        ("cost_per_million_total_tokens", "Total tokens", "^:"),
    ):
        ax.plot(rates, [float(item[key]) for item in metrics], style, label=label)
    ax.set_title("E006: Estimated Token Cost", fontweight="bold")
    ax.set_xlabel("Offered rate (requests/s)")
    ax.set_ylabel(f"{currency} per one million tokens")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(token_path, dpi=200)
    plt.close(fig)
    generated.append(token_path)

    tradeoff_path = out_path / "cost_quality_tradeoff.png"
    fig, left = plt.subplots(figsize=(8, 5))
    right = left.twinx()
    left.plot(
        rates,
        [float(item["cost_per_1000_completed_requests"]) for item in metrics],
        "o-",
        color="#1f77b4",
        label="Cost / 1,000 completed",
    )
    right.plot(
        rates,
        [float(point["slo_compliance_rate"]) * 100.0 for point in points],
        "s--",
        color="#d62728",
        label="Individual SLO compliance",
    )
    left.set_title("E006: Cost and Service-Quality Trade-off", fontweight="bold")
    left.set_xlabel("Offered rate (requests/s)")
    left.set_ylabel(f"{currency} per 1,000 completed requests", color="#1f77b4")
    right.set_ylabel("Individually compliant requests (%)", color="#d62728")
    right.set_ylim(0, 105)
    left.grid(True, linestyle="--", alpha=0.5)
    lines = left.get_lines() + right.get_lines()
    left.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(tradeoff_path, dpi=200)
    plt.close(fig)
    generated.append(tradeoff_path)
    return generated


def generate_e007_plots(
    conditions: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Generate latency and observed-cache comparisons for E007."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if not conditions:
        return []

    ordered_keys = (
        "unique_prefix_cache_off",
        "unique_prefix_cache_on",
        "shared_prefix_cache_off",
        "shared_prefix_cache_on",
    )
    by_key = {str(item["condition"]): item for item in conditions}
    ordered = [by_key[key] for key in ordered_keys if key in by_key]
    labels = [
        str(item["condition"]).replace("_prefix", "").replace("_cache_", "\ncache ")
        for item in ordered
    ]
    generated: list[Path] = []

    latency_path = out_path / "latency_by_condition.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title, scale, unit in (
        (axes[0], "ttft_stats", "Time to First Token", 1000.0, "ms"),
        (axes[1], "e2e_latency_stats", "End-to-End Latency", 1000.0, "ms"),
        (axes[2], "tpot_stats", "Time per Output Token", 1000.0, "ms/token"),
    ):
        p50 = [
            float((item["benchmark"].get(metric) or {}).get("p50", 0.0)) * scale
            for item in ordered
        ]
        p95 = [
            float((item["benchmark"].get(metric) or {}).get("p95", 0.0)) * scale
            for item in ordered
        ]
        positions = list(range(len(ordered)))
        width = 0.36
        ax.bar(
            [position - width / 2 for position in positions], p50, width, label="P50"
        )
        ax.bar(
            [position + width / 2 for position in positions], p95, width, label="P95"
        )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(positions, labels)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E007: Prefix-Caching Mechanism Validation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)

    cache_path = out_path / "cache_observations_by_condition.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    hit_fractions = [
        float(item.get("cache", {}).get("observed_prefix_cache_hit_fraction") or 0.0)
        * 100.0
        for item in ordered
    ]
    hit_tokens = [
        float(item.get("cache", {}).get("prefix_cache_hit_tokens") or 0.0)
        for item in ordered
    ]
    axes[0].bar(labels, hit_fractions)
    axes[0].set_title("Observed Prefix-Cache Hit Fraction", fontweight="bold")
    axes[0].set_ylabel("queried prompt tokens hit (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].bar(labels, hit_tokens)
    axes[1].set_title("Prefix-Cache Hit Tokens", fontweight="bold")
    axes[1].set_ylabel("tokens")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle("E007: Verified Cache Activity", fontweight="bold")
    fig.tight_layout()
    fig.savefig(cache_path, dpi=200)
    plt.close(fig)
    generated.append(cache_path)
    return generated


def generate_e008_plots(
    points: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    """Plot paired latency and verified reuse across the E008 fraction sweep."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        points, key=lambda point: float(point["requested_shared_fraction_percent"])
    )
    if not ordered:
        return []

    fractions = [float(point["requested_shared_fraction_percent"]) for point in ordered]
    generated: list[Path] = []

    ttft_path = out_path / "ttft_vs_shared_fraction.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    for cache_key, label, p50_style, p95_style in (
        ("cache_off", "Cache OFF", "o-", "o--"),
        ("cache_on", "Cache ON", "s-", "s--"),
    ):
        p50 = [
            float(
                (point[cache_key]["benchmark"].get("ttft_stats") or {}).get("p50", 0.0)
            )
            * 1000.0
            for point in ordered
        ]
        p95 = [
            float(
                (point[cache_key]["benchmark"].get("ttft_stats") or {}).get("p95", 0.0)
            )
            * 1000.0
            for point in ordered
        ]
        ax.plot(fractions, p50, p50_style, label=f"{label} P50")
        ax.plot(fractions, p95, p95_style, alpha=0.7, label=f"{label} P95")
    ax.set_title("E008: TTFT vs Reusable Prefix", fontweight="bold")
    ax.set_xlabel("Requested shared-prefix fraction (%)")
    ax.set_ylabel("TTFT (ms)")
    ax.set_xticks(fractions)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ttft_path, dpi=200)
    plt.close(fig)
    generated.append(ttft_path)

    relationship_path = out_path / "reuse_vs_ttft_improvement.png"
    fig, left = plt.subplots(figsize=(8, 5))
    right = left.twinx()
    observed = [
        float(point.get("observed_cache_hit_fraction") or 0.0) * 100.0
        for point in ordered
    ]
    steady = [
        float(point.get("steady_state_observed_hit_fraction") or 0.0) * 100.0
        for point in ordered
    ]
    improvement = [
        -float(point.get("ttft_p50_change_percent") or 0.0) for point in ordered
    ]
    left.plot(fractions, observed, "o-", label="Measured-window hit fraction")
    left.plot(fractions, steady, "s--", label="Steady-state hit fraction")
    right.plot(
        fractions,
        improvement,
        "^-",
        color="#d62728",
        label="TTFT P50 reduction",
    )
    left.set_title("E008: Observed Reuse and TTFT Benefit", fontweight="bold")
    left.set_xlabel("Requested shared-prefix fraction (%)")
    left.set_ylabel("Observed cache-hit fraction (%)")
    right.set_ylabel("TTFT P50 reduction (%)", color="#d62728")
    left.set_xticks(fractions)
    left.grid(True, linestyle="--", alpha=0.5)
    lines = left.get_lines() + right.get_lines()
    left.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(relationship_path, dpi=200)
    plt.close(fig)
    generated.append(relationship_path)

    latency_path = out_path / "e2e_tpot_vs_shared_fraction.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title, unit in (
        (axes[0], "e2e_latency_stats", "End-to-End Latency", "ms"),
        (axes[1], "tpot_stats", "Time per Output Token", "ms/token"),
    ):
        for cache_key, label, style in (
            ("cache_off", "Cache OFF P50", "o-"),
            ("cache_on", "Cache ON P50", "s-"),
        ):
            values = [
                float((point[cache_key]["benchmark"].get(metric) or {}).get("p50", 0.0))
                * 1000.0
                for point in ordered
            ]
            ax.plot(fractions, values, style, label=label)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Requested shared-prefix fraction (%)")
        ax.set_ylabel(unit)
        ax.set_xticks(fractions)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E008: Latency Components", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)
    return generated


def generate_e009_plots(
    profiles: Sequence[dict[str, Any]], output_dir: Path | str
) -> list[Path]:
    """Plot controlled application-shaped cache comparisons."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not profiles:
        return []
    labels = [str(item["profile"]).replace("_", "\n") for item in profiles]
    positions = list(range(len(profiles)))
    generated: list[Path] = []

    latency_path = out / "latency_by_application_profile.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in (
        (axes[0], "ttft_stats", "Time to First Token"),
        (axes[1], "e2e_latency_stats", "End-to-End Latency"),
    ):
        off = [
            float(item["cache_off"]["benchmark"][metric]["p50"]) * 1000.0
            for item in profiles
        ]
        on = [
            float(item["cache_on"]["benchmark"][metric]["p50"]) * 1000.0
            for item in profiles
        ]
        width = 0.36
        ax.bar([x - width / 2 for x in positions], off, width, label="Cache OFF")
        ax.bar([x + width / 2 for x in positions], on, width, label="Cache ON")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("ms")
        ax.set_xticks(positions, labels)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E009: Application-Shaped Latency", fontweight="bold")
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)

    benefit_path = out / "cache_reuse_and_ttft_benefit.png"
    fig, left = plt.subplots(figsize=(9, 5))
    right = left.twinx()
    hit = [
        float(item.get("observed_cache_hit_fraction") or 0.0) * 100.0
        for item in profiles
    ]
    reduction = [
        -float(item.get("ttft_p50_change_percent") or 0.0) for item in profiles
    ]
    width = 0.36
    left.bar(
        [x - width / 2 for x in positions],
        hit,
        width,
        label="Observed hit fraction",
    )
    right.bar(
        [x + width / 2 for x in positions],
        reduction,
        width,
        color="#d62728",
        alpha=0.75,
        label="TTFT P50 reduction",
    )
    left.set_title("E009: Verified Reuse and TTFT Benefit", fontweight="bold")
    left.set_ylabel("Cache-hit fraction (%)")
    right.set_ylabel("TTFT P50 reduction (%)", color="#d62728")
    left.set_xticks(positions, labels)
    left.grid(axis="y", linestyle="--", alpha=0.5)
    lines = [*left.containers, *right.containers]
    left.legend(lines, [item.get_label() for item in lines], loc="upper left")
    fig.tight_layout()
    fig.savefig(benefit_path, dpi=200)
    plt.close(fig)
    generated.append(benefit_path)

    sequence_path = out / "cacheable_prefix_by_sequence_index.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    for item in profiles:
        values = item["cache_on"]["reuse_plan"]["cacheable_tokens_by_sequence_index"]
        x = sorted(int(key) for key in values)
        y = [float(values[str(key)]) for key in x]
        ax.plot(x, y, "o-", label=str(item["profile"]).replace("_", " "))
    ax.set_title("E009: Reusable Prefix Across Turns or Calls", fontweight="bold")
    ax.set_xlabel("Turn, call, or request index")
    ax.set_ylabel("Mean cacheable prefix tokens")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(sequence_path, dpi=200)
    plt.close(fig)
    generated.append(sequence_path)
    return generated


def generate_e009_load_plots(
    profiles: Sequence[dict[str, Any]], output_dir: Path | str
) -> list[Path]:
    """Plot selected E009 open-loop throughput, goodput, and latency."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not profiles:
        return []
    labels = [str(item["profile"]).replace("_", "\n") for item in profiles]
    positions = list(range(len(profiles)))
    width = 0.36
    generated: list[Path] = []

    capacity_path = out / "throughput_and_goodput_by_rag_layout.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in (
        (axes[0], "request_throughput", "Completed Throughput"),
        (axes[1], "goodput", "SLO Goodput"),
    ):
        source = "benchmark" if key == "request_throughput" else "slo"
        off = [float(item["cache_off"][source][key]) for item in profiles]
        on = [float(item["cache_on"][source][key]) for item in profiles]
        ax.bar([x - width / 2 for x in positions], off, width, label="Cache OFF")
        ax.bar([x + width / 2 for x in positions], on, width, label="Cache ON")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("requests/s")
        ax.set_xticks(positions, labels)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E009: Selected Open-Loop RAG Cases", fontweight="bold")
    fig.tight_layout()
    fig.savefig(capacity_path, dpi=200)
    plt.close(fig)
    generated.append(capacity_path)

    latency_path = out / "open_loop_latency_by_rag_layout.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    off = [
        float(item["cache_off"]["benchmark"]["ttft_stats"]["p95"]) * 1000.0
        for item in profiles
    ]
    on = [
        float(item["cache_on"]["benchmark"]["ttft_stats"]["p95"]) * 1000.0
        for item in profiles
    ]
    ax.bar([x - width / 2 for x in positions], off, width, label="Cache OFF")
    ax.bar([x + width / 2 for x in positions], on, width, label="Cache ON")
    ax.set_title("E009: Open-Loop TTFT P95", fontweight="bold")
    ax.set_ylabel("ms")
    ax.set_xticks(positions, labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(latency_path, dpi=200)
    plt.close(fig)
    generated.append(latency_path)
    return generated


def generate_e010_plots(
    rates: Sequence[dict[str, Any]], output_dir: Path | str
) -> list[Path]:
    """Plot chunked prefill OFF versus ON for each offered rate."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not rates:
        return []
    items = sorted(rates, key=lambda item: float(item["offered_rate"]))
    labels = [f"{float(item['offered_rate']):g}" for item in items]
    positions = list(range(len(items)))
    conditions = (("chunked_off", "Chunked OFF"), ("chunked_on", "Chunked ON"))
    width = 0.36
    generated: list[Path] = []

    def paired_bars(ax: Any, title: str, ylabel: str, value: Any) -> None:
        for offset, (key, label) in zip((-width / 2, width / 2), conditions):
            bars = ax.bar(
                [x + offset for x in positions],
                [value(item[key]) for item in items],
                width,
                label=label,
            )
            value_format = "%.0f" if ylabel == "ms" else "%.2f"
            ax.bar_label(bars, fmt=value_format, padding=2, fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Offered rate (requests/s)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(positions, labels)
        ax.margins(y=0.3)  # Keep the legend clear of the value labels.
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        ax.legend()

    def class_ms(request_class: str, metric: str, quantile: str) -> Any:
        def value(point: dict[str, Any]) -> float:
            data = point["classes"].get(request_class) or {}
            if metric == "worst_gap_stats":
                data = data.get("itl") or {}
            return float((data.get(metric) or {}).get(quantile, 0.0)) * 1000.0

        return value

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / name, dpi=200)
        plt.close(fig)
        generated.append(out / name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, quantile in zip(axes, ("p50", "p95")):
        paired_bars(
            ax,
            f"{quantile.upper()} Across Short Requests",
            "ms",
            class_ms("short", "worst_gap_stats", quantile),
        )
    fig.suptitle("E010: Longest Pause Inside Each Short Response", fontweight="bold")
    save(fig, "worst_token_gap_vs_offered_rate.png")

    fig, axes = plt.subplots(
        1,
        len(items),
        figsize=(5 * len(items), 5),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ax, item, label in zip(axes[0], items, labels):
        for (key, name), style in zip(conditions, ("o-", "s--")):
            itl = item[key]["itl"]
            total = (itl["gap_stats"] or {}).get("count", 0)
            edges = [float(edge) * 1000.0 for edge in itl["gaps_above_edge"]]
            counts = list(itl["gaps_above_edge"].values())
            ax.plot(
                edges,
                # Zero cannot be drawn on a log axis, so the line simply ends there.
                [100.0 * count / total if count else None for count in counts],
                style,
                label=name,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = (25, 50, 100, 200, 500, 1000, 2500)
        ax.set_xticks(ticks, [str(tick) for tick in ticks])
        ax.set_xticks([], minor=True)
        ax.set_title(f"{label} requests/s", fontweight="bold")
        ax.set_xlabel("Gap length (ms)")
        ax.set_ylabel("Token gaps longer than this (%)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    fig.suptitle("E010: Distribution of Waits Between Tokens", fontweight="bold")
    save(fig, "token_gap_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, request_class in zip(axes, ("short", "long")):
        paired_bars(
            ax,
            f"{request_class.capitalize()} Prompts",
            "ms",
            class_ms(request_class, "ttft_stats", "p50"),
        )
    fig.suptitle("E010: Time to First Token (P50)", fontweight="bold")
    save(fig, "ttft_by_prompt_class.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    paired_bars(
        axes[0],
        "Completed Throughput",
        "requests/s",
        lambda point: float(point["benchmark"]["request_throughput"]),
    )
    paired_bars(
        axes[1],
        "SLO Goodput",
        "requests/s",
        lambda point: float(point["slo"]["goodput"]),
    )
    fig.suptitle("E010: Capacity", fontweight="bold")
    save(fig, "throughput_and_goodput_vs_offered_rate.png")
    return generated


def generate_e011_plots(summary: dict[str, Any], output_dir: Path | str) -> list[Path]:
    """Plot BF16 versus 4-bit AWQ: KV capacity, speed, load sweep and accuracy."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = (("bf16", "BF16"), ("awq_int4", "AWQ INT4"))
    names = [label for _, label in conditions]
    colors = ("C0", "C1")
    generated: list[Path] = []

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / name, dpi=200)
        plt.close(fig)
        generated.append(out / name)

    def bars(ax: Any, values: list[float], title: str, ylabel: str, fmt: str) -> Any:
        drawn = ax.bar(names, values, color=colors, width=0.5)
        ax.bar_label(drawn, fmt=fmt, padding=2, fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.margins(y=0.2)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        return drawn

    memory = summary["memory"]
    fig, ax = plt.subplots(figsize=(6, 5))
    tokens = [
        float(memory[key]["kv_cache_tokens"] or 0) / 1000.0 for key, _ in conditions
    ]
    drawn = bars(ax, tokens, "KV Cache Capacity", "Thousand tokens", "%.0fk")
    request_tokens = memory["bf16"]["capacity_request_tokens"]
    for bar, (key, _) in zip(drawn, conditions):
        fits = memory[key]["max_concurrent_capacity_requests"]
        if fits is not None:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                f"fits {fits} requests\nof {request_tokens} tokens",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
            )
    fig.suptitle("E011: Memory Freed by 4-bit Weights", fontweight="bold")
    save(fig, "kv_cache_capacity.png")

    speed = summary["speed"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    bars(
        axes[0],
        [float(speed[key]["decode_tpot_p50"] or 0) * 1000.0 for key, _ in conditions],
        "Time per Output Token (P50)\n256 in / 256 out",
        "ms",
        "%.1f",
    )
    bars(
        axes[1],
        [float(speed[key]["prefill_ttft_p50"] or 0) * 1000.0 for key, _ in conditions],
        "Time to First Token (P50)\n4,096-token prompt",
        "ms",
        "%.0f",
    )
    fig.suptitle("E011: Single-Request Speed", fontweight="bold")
    save(fig, "single_request_speed.png")

    capacity = sorted(summary["capacity"], key=lambda item: int(item["concurrency"]))
    users = [int(item["concurrency"]) for item in capacity]
    panels = (
        ("output_token_throughput", "Output Throughput", "tokens/s", 1.0),
        ("ttft_p95", "Time to First Token (P95)", "s", 1.0),
        ("tpot_p50", "Time per Output Token (P50)", "ms", 1000.0),
        ("peak_running", "Requests Running at Once (peak)", "requests", 1.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for ax, (metric, title, ylabel, scale) in zip(axes.flat, panels):
        for (key, label), style in zip(conditions, ("o-", "s--")):
            ax.plot(
                users,
                [
                    None
                    if item[key][metric] is None
                    else float(item[key][metric]) * scale
                    for item in capacity
                ],
                style,
                label=label,
            )
        if metric == "peak_running":
            ax.plot(users, users, ":", color="gray", label="Requests sent")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(users)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    for ax in axes[1]:
        ax.set_xlabel("Concurrent requests (4,096 in / 128 out)")
    fig.suptitle("E011: Capacity Under Load", fontweight="bold")
    save(fig, "capacity_vs_concurrency.png")

    quality = summary["quality"]
    paired = quality["paired"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    accuracy = [float(quality[key]["accuracy"]) * 100.0 for key, _ in conditions]
    errors = [
        [
            acc - float(quality[key]["ci_low"]) * 100.0
            for acc, (key, _) in zip(accuracy, conditions)
        ],
        [
            float(quality[key]["ci_high"]) * 100.0 - acc
            for acc, (key, _) in zip(accuracy, conditions)
        ],
    ]
    drawn = axes[0].bar(
        names, accuracy, color=colors, width=0.5, yerr=errors, capsize=6
    )
    axes[0].bar_label(drawn, fmt="%.1f%%", padding=8, fontsize=9)
    low = min(float(quality[key]["ci_low"]) for key, _ in conditions) * 100.0
    axes[0].set_ylim(max(0.0, low - 10.0), 100.0)
    axes[0].set_title(
        f"GSM8K Accuracy ({paired['count']} questions)\n95% intervals",
        fontweight="bold",
    )
    axes[0].set_ylabel("Correct (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].set_axisbelow(True)
    bars(
        axes[1],
        [float(paired["baseline_only"]), float(paired["candidate_only"])],
        f"Questions Only One Got Right\nMcNemar {_format_p(paired['mcnemar_p_value'])}",
        "questions",
        "%.0f",
    )
    axes[1].set_xticks([0, 1], ["Only BF16 right", "Only AWQ right"])
    fig.suptitle("E011: Answer Quality", fontweight="bold")
    save(fig, "gsm8k_accuracy.png")
    return generated


def _format_p(value: float) -> str:
    """Report tiny p-values as a bound instead of a misleading 0.000."""
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def generate_e011b_plots(summary: dict[str, Any], output_dir: Path | str) -> list[Path]:
    """Plot BF16 versus AWQ when long outputs make the KV cache the limit."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = (("bf16", "BF16", "o-", "C0"), ("awq_int4", "AWQ INT4", "s--", "C1"))
    points = sorted(summary["points"], key=lambda item: int(item["concurrency"]))
    users = [int(item["concurrency"]) for item in points]
    shape = summary["workload"]
    shape_label = f"{shape['prompt_tokens']:,} in / {shape['output_tokens']:,} out"
    panels = (
        ("output_token_throughput", "Output Throughput", "tokens/s", 1.0),
        ("tpot_p50", "Time per Output Token (P50)", "ms", 1000.0),
        ("peak_running", "Requests Running at Once (peak)", "requests", 1.0),
        ("preemptions", "Preemptions (requests evicted and recomputed)", "count", 1.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for ax, (metric, title, ylabel, scale) in zip(axes.flat, panels):
        for key, label, style, color in conditions:
            ax.plot(
                users,
                [
                    None
                    if item[key][metric] is None
                    else float(item[key][metric]) * scale
                    for item in points
                ],
                style,
                color=color,
                label=label,
            )
        if metric == "preemptions":
            # Counts cannot be negative; keep zero at the bottom when all are 0.
            ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1.0))
        if metric == "peak_running":
            ax.plot(users, users, ":", color="gray", label="Requests sent")
            for key, label, _, color in conditions:
                fits = summary["memory"][key]["max_concurrent_requests"]
                if fits is not None and fits <= max(users) * 1.5:
                    ax.axhline(fits, color=color, alpha=0.4, linewidth=1)
                    ax.annotate(
                        f"{label} KV cache fits {fits}",
                        (users[0], fits),
                        textcoords="offset points",
                        xytext=(0, 4),
                        fontsize=8,
                        color=color,
                    )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(users)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    for ax in axes[1]:
        ax.set_xlabel(f"Concurrent requests ({shape_label})")
    fig.suptitle("E011B: Generation-Heavy Load", fontweight="bold")
    fig.tight_layout()
    path = out / "decode_capacity_vs_concurrency.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return [path]


def generate_e012_plots(summary: dict[str, Any], output_dir: Path | str) -> list[Path]:
    """Plot n-gram speculation: speedup, latency, throughput and acceptance."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = {"code_edit": "Code edit (copy-heavy)", "gsm8k": "GSM8K (low-copy)"}
    styles = {"code_edit": ("o-", "C2"), "gsm8k": ("s--", "C3")}
    workloads = summary["workloads"]
    generated: list[Path] = []

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / name, dpi=200)
        plt.close(fig)
        generated.append(out / name)

    def levels(name: str) -> list[dict[str, Any]]:
        return sorted(workloads[name]["points"], key=lambda item: item["concurrency"])

    def log_x(ax: Any, users: list[int]) -> None:
        ax.set_xscale("log", base=2)
        ax.set_xticks(users, [str(item) for item in users])
        ax.minorticks_off()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, item in workloads.items():
        points = levels(name)
        users = [point["concurrency"] for point in points]
        style, color = styles.get(name, ("o-", None))
        ax.plot(
            users,
            [point["tpot_speedup"] for point in points],
            style,
            color=color,
            label=labels.get(name, name),
        )
        for user, point in zip(users, points):
            if point["tpot_speedup"] is not None:
                ax.annotate(
                    f"x{point['tpot_speedup']:.2f}",
                    (user, point["tpot_speedup"]),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                )
        log_x(ax, users)
    ax.axhline(1.0, color="gray", linestyle=":", label="No change")
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("TPOT speedup (off / n-gram, P50)")
    ax.set_title("Speedup per Output Token", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.margins(y=0.15)
    ax.legend()
    fig.suptitle("E012: When Does N-gram Speculation Pay Off?", fontweight="bold")
    save(fig, "speedup_vs_concurrency.png")

    for metric, title, ylabel, scale, filename in (
        (
            "tpot_p50",
            "Time per Output Token (P50)",
            "ms",
            1000.0,
            "tpot_vs_concurrency.png",
        ),
        (
            "output_token_throughput",
            "Output Throughput",
            "tokens/s",
            1.0,
            "throughput_vs_concurrency.png",
        ),
    ):
        fig, axes = plt.subplots(1, len(workloads), figsize=(12, 5), squeeze=False)
        for ax, name in zip(axes[0], workloads):
            points = levels(name)
            users = [point["concurrency"] for point in points]
            for key, label, style, color in (
                ("spec_off", "Speculation off", "o-", "C0"),
                ("ngram", "N-gram (k=4)", "s--", "C1"),
            ):
                ax.plot(
                    users,
                    [
                        None
                        if point[key][metric] is None
                        else float(point[key][metric]) * scale
                        for point in points
                    ],
                    style,
                    color=color,
                    label=label,
                )
            log_x(ax, users)
            ax.set_title(labels.get(name, name), fontweight="bold")
            ax.set_xlabel("Concurrent requests")
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()
        fig.suptitle(f"E012: {title}", fontweight="bold")
        save(fig, filename)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name in workloads:
        points = levels(name)
        users = [point["concurrency"] for point in points]
        style, color = styles.get(name, ("o-", None))
        rates = [point["acceptance"]["acceptance_rate"] for point in points]
        axes[0].plot(
            users,
            [None if rate is None else rate * 100.0 for rate in rates],
            style,
            color=color,
            label=labels.get(name, name),
        )
        log_x(axes[0], users)
    axes[0].set_title("Guessed Tokens Accepted", fontweight="bold")
    axes[0].set_xlabel("Concurrent requests")
    axes[0].set_ylabel("Accepted / proposed (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()
    width = 0.8 / max(len(workloads), 1)
    for offset, name in enumerate(workloads):
        first = levels(name)[0]["acceptance"]
        drafts = first["drafts"] or 0
        per_position = first["accepted_per_position"] or []
        shares = [value / drafts * 100.0 if drafts else 0.0 for value in per_position]
        positions = [
            index + 1 + (offset - (len(workloads) - 1) / 2) * width
            for index in range(len(shares))
        ]
        _, color = styles.get(name, ("o-", None))
        drawn = axes[1].bar(
            positions, shares, width=width, color=color, label=labels.get(name, name)
        )
        axes[1].bar_label(drawn, fmt="%.0f%%", padding=2, fontsize=8)
    axes[1].set_title(
        "Drafts Whose Guess Survived to Position k\n(lowest concurrency)",
        fontweight="bold",
    )
    longest = max(
        (len(levels(name)[0]["acceptance"]["accepted_per_position"] or []))
        for name in workloads
    )
    axes[1].set_xticks(range(1, longest + 1))
    axes[1].set_xlabel("Guessed token position")
    axes[1].set_ylabel("Share of drafts (%)")
    axes[1].set_ylim(0, 125)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].set_axisbelow(True)
    axes[1].legend(loc="upper right", ncols=2, fontsize=8)
    fig.suptitle("E012: How Often the Guesses Were Right", fontweight="bold")
    save(fig, "acceptance.png")
    return generated
