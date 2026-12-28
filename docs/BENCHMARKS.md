# AETHER DAW 3 — Measured Benchmarks & 30-Minute Endurance Log

## Hardware & Environment
- **Machine**: Apple M3 Max MacBook Pro (16-inch, `arm64`, 16 CPU cores / 12 P-cores, `128 GB` unified memory)
- **OS**: macOS `27.3.1` (`26C91`)
- **Compiler**: Apple Clang `21.0.0` (`-O2`, C++20)
- **Audio Device Detected on Smoke Launch**: `Nothing Headphone (1) Pro` (zero autoplay)

## Block Size Matrix (`48 kHz`, 3× 16-voice `PolySynth` + automation + master soft limiter)
| Block Size | Budget | Avg | p99 | Max | CPU | Xruns | RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 frames | 1.3333 ms | 0.0946 ms | 0.1310 ms | 0.3897 ms | 7.09% | 0 | 4.16 → 4.17 MB |
| 128 frames | 2.6667 ms | 0.1866 ms | 0.2516 ms | 0.3115 ms | 7.00% | 0 | 4.17 → 4.17 MB |
| 256 frames | 5.3333 ms | 0.3729 ms | 0.4950 ms | 0.5380 ms | 6.99% | 0 | 4.17 → 4.17 MB |
| 512 frames | 10.6667 ms | 0.7529 ms | 0.9711 ms | 1.0499 ms | 7.06% | 0 | 4.17 → 4.17 MB |

## Full 30-Minute Endurance Test (`337,500 × 256-frame blocks = 86,400,000 stereo frames @ 48 kHz`)
- **Average block time**: `0.4524 ms` (`8.48%` of `5.3333 ms` budget)
- **p99 block time**: `0.5380 ms`
- **Max block time**: `3.0925 ms` (zero overruns!)
- **Xruns**: `0`
- **Total wall clock**: `152.70 s` (`11.79×` faster than realtime)
- **RSS memory**: `4.19 MB → 6.77 MB` (`+2.59 MB` across 30 min — bounded timing vector reservation, zero DSP leak)

## Unverified / Manual Checks
- Live sustained 30-minute physical audio playback + human blinded listening preference test remain **manual/unverified** (automated tests cannot certify perceived musical quality).
- `AI ON` concurrent heavy LLM inference + realtime audio load test is unverified until an authorized local model snapshot is enabled in `workers/supervisor.py`.
