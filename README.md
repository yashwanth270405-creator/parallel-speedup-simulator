# Parallel Processing and Speedup Simulator

A Python tool that measures how much faster a program gets when its work is spread over more CPU cores, and checks the answer against Amdahl's Law.

It runs two models side by side:

- **Simulation**: a deterministic task model with its own scheduler (round-robin, greedy or longest-processing-time first). No timing noise, so it shows exactly how much speedup is lost to uneven task splits.
- **Real run**: actual CPU-bound work on a `ProcessPoolExecutor`, timed with a wall clock.

Built as an MSc Digital Forensics and Information Security assignment, Jain University.

## Files

```
parallel_speedup_simulator.py   The simulator (standard library + matplotlib)
results/speedup_results.csv     Results from a 1-14 core run
results/speedup_graphs.png      Speedup and efficiency graphs from that run
docs/Technical_Report.docx      Full write-up
```

## How to run

```
pip install -r requirements.txt
python parallel_speedup_simulator.py                      # simulation + real run, 1..CPU count
python parallel_speedup_simulator.py --test               # 10 built-in test cases only
python parallel_speedup_simulator.py --mode simulate --fraction 0.9
python parallel_speedup_simulator.py --policy lpt --skew --tasks 16
python parallel_speedup_simulator.py --mode real --iterations 20000000
```

Works on Windows, Linux and macOS. Each run writes `speedup_results.csv` and `speedup_graphs.png` to the current folder.

| Option | Default | Meaning |
|---|---|---|
| `--mode` | both | simulate, real, or both |
| `--cores` | 1..CPU count | Core counts to test |
| `--fraction` | 0.80 | Parallel fraction p |
| `--tasks` | CPU count | Number of parallel chunks |
| `--policy` | greedy | round_robin, greedy or lpt |
| `--skew` | off | Uneven task sizes in the simulation |
| `--overhead` | 0 | Simulated start-up cost per core |
| `--iterations` | 50,000,000 | Loop iterations in the real run |
| `--repeats` | 3 | Real trials per core count (median kept) |

## Amdahl's Law

```
S(N) = 1 / ((1 - p) + p / N)
```

With p = 0.80, the speedup can never pass 5x, however many cores you add.

## Results (p = 0.80, 14 tasks, 1-14 cores)

![Speedup and efficiency graphs](results/speedup_graphs.png)

- The simulation matches Amdahl's Law exactly at 1, 2, 7 and 14 cores, the divisors of 14. In between it forms a staircase: from 7 to 13 cores the speedup stays at 3.18x, because the busiest core still has two tasks to run.
- The real run peaked at 1.90x on 9 cores, against a theoretical 3.89x at 14. The Karp-Flatt metric puts the effective serial fraction at about 0.45-0.53 instead of the configured 0.20.
- The likely causes are Windows process start-up, hyper-threads counted as cores, mixed performance and efficiency cores, and the laptop's shared power limit. The report goes through these in detail.
