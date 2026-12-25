---
name: brim-bridge-threshold-unvalidated
description: signal.py's FALLING_CENTS_PER_DAY = -0.5 is reasoned, not measured, and lands on the median of the drift distribution — the least stable place to cut.
metadata:
  type: project
---

`fuel_signal/signal.py`'s `FALLING_CENTS_PER_DAY = -0.5` decides brim (fill up) or bridge
(buy the minimum) in the CLI and in `api_v1`'s recommendation. It was reasoned, not
measured. The 7-day drift of the Sydney average over 3287 days:

| p1 | p5 | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---:|---:|----:|----:|----:|----:|----:|----:|----:|
| -2.67 | -2.03 | -1.64 | -1.12 | **-0.47** | +1.24 | +2.49 | +2.96 | +3.68 |

The cut sits on the median and splits days 49/51, so the verdict flips on noise: -0.75
bridges on 39.9% of days, -0.50 on 49.0%, -0.25 on 55.6%.

**Don't re-tune it by eye.** That swaps one unmeasured number for another. Either derive it
from the distribution (p25 = -1.12 means "genuinely falling", about 30% of days by the
constant's own comment), or better, score brim-vs-bridge policies against realised CPL with
the tank engine in `backtest.py`, the bar every other lock parameter had to clear.
