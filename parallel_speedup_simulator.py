"""Parallel Processing and Speedup Simulator.

Compares serial and parallel execution for configurable core counts and
workload fractions, and checks the results against Amdahl's Law.

Two models are run side by side:

1. SIMULATION  - a deterministic task model with its own core scheduler
                 (round-robin, greedy, or LPT). No timing noise.
2. REAL RUN    - an actual CPU-bound workload on ProcessPoolExecutor,
                 measured with wall-clock time.

Outputs: console tables, a CSV file, and speedup/efficiency graphs (PNG).

Windows compatible (uses `if __name__ == "__main__":` for process spawning).

Examples:
    python parallel_speedup_simulator.py
    python parallel_speedup_simulator.py --mode simulate --fraction 0.9
    python parallel_speedup_simulator.py --mode real --iterations 20000000 --repeats 3
    python parallel_speedup_simulator.py --policy lpt --skew --tasks 16
    python parallel_speedup_simulator.py --test
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Amdahl's Law
# ---------------------------------------------------------------------------
def amdahl_speedup(cores: int, parallel_fraction: float) -> float:
    """Theoretical speedup: S(N) = 1 / ((1 - p) + p / N)."""
    return 1.0 / ((1.0 - parallel_fraction) + (parallel_fraction / cores))


# ---------------------------------------------------------------------------
# Task model and core scheduler (simulation)
# ---------------------------------------------------------------------------
def build_tasks(parallel_work: float, num_tasks: int, skew: bool = False,
                seed: int = 42) -> List[float]:
    """Split parallel work into num_tasks task costs (in time units).

    skew=False -> equal tasks.
    skew=True  -> uneven tasks (seeded, so results are repeatable) which
                  makes the choice of scheduling policy matter.
    """
    if num_tasks < 1:
        raise ValueError("num_tasks must be >= 1")
    if not skew:
        return [parallel_work / num_tasks] * num_tasks
    rng = random.Random(seed)
    weights = [rng.uniform(0.5, 2.0) for _ in range(num_tasks)]
    total = sum(weights)
    return [parallel_work * w / total for w in weights]


def schedule_tasks(tasks: List[float], cores: int,
                   policy: str = "greedy") -> Tuple[float, List[float], List[List[int]]]:
    """Assign tasks to cores and return (makespan, per-core load, assignment).

    policy:
      round_robin - task i goes to core i % N, in the given order
      greedy      - each task goes to the currently least-loaded core
      lpt         - greedy, but tasks are sorted longest-first
    """
    loads = [0.0] * cores
    assignment: List[List[int]] = [[] for _ in range(cores)]

    if policy == "round_robin":
        order = list(range(len(tasks)))
        for k, idx in enumerate(order):
            c = k % cores
            loads[c] += tasks[idx]
            assignment[c].append(idx)
    elif policy in ("greedy", "lpt"):
        order = list(range(len(tasks)))
        if policy == "lpt":
            order.sort(key=lambda i: tasks[i], reverse=True)
        for idx in order:
            c = loads.index(min(loads))
            loads[c] += tasks[idx]
            assignment[c].append(idx)
    else:
        raise ValueError(f"unknown policy: {policy}")

    return max(loads), loads, assignment


def simulate(cores: int, parallel_fraction: float, num_tasks: int,
             policy: str = "greedy", total_work: float = 1000.0,
             overhead: float = 0.0, skew: bool = False) -> Dict[str, float]:
    """Simulate one run in abstract time units.

    serial part   : (1 - p) * W, runs on one core
    parallel part : tasks scheduled over N cores, time = makespan
    overhead      : fixed cost per extra core (models process startup)
    """
    serial_work = total_work * (1.0 - parallel_fraction)
    parallel_work = total_work - serial_work

    if cores == 1:
        # Baseline: everything runs on one core, no overhead.
        return {"serial": serial_work, "parallel": parallel_work,
                "total": total_work, "utilisation": 100.0}

    tasks = build_tasks(parallel_work, num_tasks, skew)
    makespan, loads, _ = schedule_tasks(tasks, cores, policy)
    parallel_time = makespan + overhead * cores if parallel_work > 0 else 0.0
    total = serial_work + parallel_time
    util = (sum(loads) / (cores * makespan) * 100.0) if makespan > 0 else 100.0
    return {"serial": serial_work, "parallel": parallel_time,
            "total": total, "utilisation": util}


# ---------------------------------------------------------------------------
# Real CPU-bound benchmark
# ---------------------------------------------------------------------------
def cpu_work_chunk(iterations: int) -> float:
    """Real CPU-bound floating-point work."""
    acc = 0.0
    for i in range(1, iterations + 1):
        acc += math.sqrt(i) * math.sin(i * 0.001)
    return acc


def run_realtime_trial(cores: int, total_iterations: int,
                       parallel_fraction: float,
                       num_tasks: int) -> Tuple[float, float, float]:
    """One real trial. Returns (serial_time, parallel_time, total_time)."""
    serial_iters = int(round(total_iterations * (1.0 - parallel_fraction)))
    parallel_iters = total_iterations - serial_iters

    start_total = time.perf_counter()

    t0 = time.perf_counter()
    if serial_iters > 0:
        cpu_work_chunk(serial_iters)
    serial_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    if parallel_iters > 0:
        base, rem = divmod(parallel_iters, num_tasks)
        chunks = [base + (1 if i < rem else 0) for i in range(num_tasks)]
        if cores == 1:
            for c in chunks:
                cpu_work_chunk(c)
        else:
            with ProcessPoolExecutor(max_workers=cores) as executor:
                list(executor.map(cpu_work_chunk, chunks))
    parallel_time = time.perf_counter() - t1

    return serial_time, parallel_time, time.perf_counter() - start_total


def run_real_median(cores: int, iterations: int, fraction: float,
                    tasks: int, repeats: int) -> Tuple[float, float, float]:
    """Run a trial `repeats` times and return the median of each timing."""
    runs = [run_realtime_trial(cores, iterations, fraction, tasks)
            for _ in range(repeats)]
    return (statistics.median(r[0] for r in runs),
            statistics.median(r[1] for r in runs),
            statistics.median(r[2] for r in runs))


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
def run_tests() -> bool:
    """Fixed test cases with expected outputs. Returns True if all pass."""
    cases = []

    def check(name: str, got: float, expected: float, tol: float = 1e-6):
        cases.append((name, got, expected, abs(got - expected) <= tol))

    # Amdahl's Law known values
    check("Amdahl p=0.0 N=8 (fully serial)", amdahl_speedup(8, 0.0), 1.0)
    check("Amdahl p=1.0 N=8 (fully parallel)", amdahl_speedup(8, 1.0), 8.0)
    check("Amdahl p=0.5 N=2", amdahl_speedup(2, 0.5), 4.0 / 3.0)
    check("Amdahl p=0.8 N=4", amdahl_speedup(4, 0.8), 2.5)
    check("Amdahl p=0.9 N=10", amdahl_speedup(10, 0.9), 1.0 / 0.19)

    # Scheduler: tasks [5,3,3,2,2] on 2 cores
    t = [5.0, 3.0, 3.0, 2.0, 2.0]
    check("Scheduler round_robin makespan", schedule_tasks(t, 2, "round_robin")[0], 10.0)
    check("Scheduler lpt makespan", schedule_tasks(t, 2, "lpt")[0], 8.0)

    # Simulation with equal tasks should match Amdahl when tasks divide evenly
    s1 = simulate(1, 0.8, 4)["total"]
    s4 = simulate(4, 0.8, 4)["total"]
    check("Simulated speedup p=0.8 N=4 tasks=4", s1 / s4, 2.5)
    check("Simulated speedup p=0.0 N=4", simulate(1, 0.0, 4)["total"] / simulate(4, 0.0, 4)["total"], 1.0)

    # Uneven split: 6 equal tasks on 4 cores -> makespan 2 chunks, so below Amdahl
    s4_uneven = simulate(1, 1.0, 6)["total"] / simulate(4, 1.0, 6)["total"]
    check("Simulated p=1.0 N=4 tasks=6 (6 tasks / 4 cores)", s4_uneven, 3.0)

    print("TEST CASES")
    print(f"{'Test':<48} | {'Got':>8} | {'Expected':>8} | Result")
    print("-" * 80)
    for name, got, exp, ok in cases:
        print(f"{name:<48} | {got:>8.4f} | {exp:>8.4f} | {'PASS' if ok else 'FAIL'}")
    all_ok = all(c[3] for c in cases)
    print(f"\n{sum(c[3] for c in cases)}/{len(cases)} tests passed\n")
    return all_ok


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path: str, cores: List[int], fraction: float,
                 sim: Optional[List[float]], real: Optional[List[float]],
                 sim_eff: Optional[List[float]], real_eff: Optional[List[float]],
                 policy: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amdahl = [amdahl_speedup(n, fraction) for n in cores]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(cores, cores, "k:", label="Ideal (linear)")
    ax1.plot(cores, amdahl, "b-o", label=f"Amdahl's Law (p={fraction:.2f})")
    if sim:
        ax1.plot(cores, sim, "g--s", label=f"Simulated ({policy})")
    if real:
        ax1.plot(cores, real, "r-^", label="Measured (real)")
    ax1.set_xlabel("Number of cores")
    ax1.set_ylabel("Speedup S(N)")
    ax1.set_title("Speedup vs cores")
    ax1.grid(alpha=0.3)
    ax1.legend()

    amdahl_eff = [a / n * 100 for a, n in zip(amdahl, cores)]
    ax2.plot(cores, amdahl_eff, "b-o", label="Amdahl's Law")
    if sim_eff:
        ax2.plot(cores, sim_eff, "g--s", label=f"Simulated ({policy})")
    if real_eff:
        ax2.plot(cores, real_eff, "r-^", label="Measured (real)")
    ax2.set_xlabel("Number of cores")
    ax2.set_ylabel("Efficiency (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Efficiency vs cores")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    detected = os.cpu_count() or 4

    ap = argparse.ArgumentParser(description="Parallel Processing and Speedup Simulator")
    ap.add_argument("--mode", choices=["simulate", "real", "both"], default="both")
    ap.add_argument("--cores", type=int, nargs="+", default=list(range(1, detected + 1)),
                    help=f"Core counts to test (default: 1..{detected})")
    ap.add_argument("--fraction", type=float, default=0.80,
                    help="Parallelizable fraction p in [0, 1] (default 0.80)")
    ap.add_argument("--iterations", type=int, default=50_000_000,
                    help="Total loop iterations for the real run")
    ap.add_argument("--tasks", type=int, default=detected,
                    help=f"Number of parallel task chunks (default {detected})")
    ap.add_argument("--policy", choices=["round_robin", "greedy", "lpt"], default="greedy",
                    help="Scheduler policy for the simulation")
    ap.add_argument("--skew", action="store_true",
                    help="Use uneven task sizes in the simulation")
    ap.add_argument("--overhead", type=float, default=0.0,
                    help="Simulated per-core startup overhead (time units, default 0)")
    ap.add_argument("--repeats", type=int, default=3,
                    help="Repeats per core count for the real run; median is used")
    ap.add_argument("--csv", default="speedup_results.csv", help="CSV output path")
    ap.add_argument("--plot", default="speedup_graphs.png", help="Graph output path")
    ap.add_argument("--test", action="store_true", help="Run test cases only and exit")
    ap.add_argument("--no-test", action="store_true", help="Skip the test cases")
    args = ap.parse_args()

    if args.test:
        raise SystemExit(0 if run_tests() else 1)
    if not args.no_test:
        run_tests()

    if not 0.0 <= args.fraction <= 1.0:
        raise ValueError("fraction must be between 0.0 and 1.0")
    if args.iterations < 1 or args.tasks < 1 or args.repeats < 1:
        raise ValueError("iterations, tasks and repeats must be >= 1")

    cores = sorted(set(args.cores) | {1})
    do_sim = args.mode in ("simulate", "both")
    do_real = args.mode in ("real", "both")

    print(f"Detected logical CPU cores: {detected}")
    print(f"p = {args.fraction:.2f} | tasks = {args.tasks} | mode = {args.mode}")
    if do_sim:
        print(f"Scheduler policy = {args.policy} | skew = {args.skew} | overhead = {args.overhead}")
    print()

    rows: List[Dict[str, object]] = []
    sim_s: List[float] = []
    sim_e: List[float] = []
    real_s: List[float] = []
    real_e: List[float] = []

    # ---- Simulation ----
    if do_sim:
        print("SIMULATION (abstract time units, total work = 1000)")
        h = (f"{'Cores':>5} | {'Serial':>8} | {'Parallel':>8} | {'Total':>8} | "
             f"{'Sim S(N)':>8} | {'Amdahl':>8} | {'Sim Eff':>7} | {'Core Util':>9}")
        print(h)
        print("-" * len(h))
        base = simulate(1, args.fraction, args.tasks, args.policy,
                        overhead=args.overhead, skew=args.skew)["total"]
        for n in cores:
            r = simulate(n, args.fraction, args.tasks, args.policy,
                         overhead=args.overhead, skew=args.skew)
            s = base / r["total"]
            e = s / n * 100.0
            sim_s.append(s)
            sim_e.append(e)
            print(f"{n:>5d} | {r['serial']:>8.2f} | {r['parallel']:>8.2f} | {r['total']:>8.2f} | "
                  f"{s:>8.3f} | {amdahl_speedup(n, args.fraction):>8.3f} | {e:>6.1f}% | "
                  f"{r['utilisation']:>8.1f}%")
            rows.append({"model": "simulated", "cores": n, "serial": round(r["serial"], 4),
                         "parallel": round(r["parallel"], 4), "total": round(r["total"], 4),
                         "speedup": round(s, 4),
                         "amdahl": round(amdahl_speedup(n, args.fraction), 4),
                         "efficiency_pct": round(e, 2)})
        print()

    # ---- Real run ----
    if do_real:
        print(f"REAL RUN (seconds, median of {args.repeats} runs, "
              f"iterations = {args.iterations:,})")
        h = (f"{'Cores':>5} | {'Serial(s)':>9} | {'Parallel(s)':>11} | {'Total(s)':>8} | "
             f"{'Real S(N)':>9} | {'Amdahl':>8} | {'Real Eff':>8}")
        print(h)
        print("-" * len(h))
        baseline: Optional[float] = None
        for n in cores:
            s_t, p_t, tot = run_real_median(n, args.iterations, args.fraction,
                                            args.tasks, args.repeats)
            if n == 1:
                baseline = tot
            assert baseline is not None
            s = baseline / tot
            e = s / n * 100.0
            real_s.append(s)
            real_e.append(e)
            print(f"{n:>5d} | {s_t:>9.3f} | {p_t:>11.3f} | {tot:>8.3f} | "
                  f"{s:>9.3f} | {amdahl_speedup(n, args.fraction):>8.3f} | {e:>7.1f}%",
                  flush=True)
            rows.append({"model": "real", "cores": n, "serial": round(s_t, 4),
                         "parallel": round(p_t, 4), "total": round(tot, 4),
                         "speedup": round(s, 4),
                         "amdahl": round(amdahl_speedup(n, args.fraction), 4),
                         "efficiency_pct": round(e, 2)})
        print()

    write_csv(args.csv, rows)
    plot_results(args.plot, cores, args.fraction,
                 sim_s or None, real_s or None, sim_e or None, real_e or None,
                 args.policy)
    max_s = 1.0 / (1.0 - args.fraction) if args.fraction < 1.0 else float("inf")
    print(f"Amdahl's maximum possible speedup (N -> infinity): {max_s:.2f}x")
    print(f"Saved results to {args.csv} and graphs to {args.plot}")


if __name__ == "__main__":
    main()
