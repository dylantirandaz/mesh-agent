# Local editing on Mesh 0.9.1-rc3

This study compares the original RC3 (`1d159a0`) with its local file editing
update (`9ba1152`). Both builds report the same package version. Use commit
IDs or the executable hashes below to tell them apart.

Each scripted assistant turn updates a tab-separated catalog. Independent
edits are separate tool calls against the same document. The ordered control
puts eight replacements in one call. The original RC3 already saved ordered
edits once, so the biggest gains occur on separate calls.

## Correctness and timing

The update passed 384 of 384 cases. The original RC3 passed 380. Four original
runs reported Windows file access errors and failed the final file check.
These failures are counted and excluded from paired timing. No failed
observation was replaced.

Both time columns give medians in milliseconds. The ratio is the median
of updated time divided by original time in the same successful pair.
Below 1 means faster. Each interval is a two-sided 95% sign interval for
the median paired ratio, assuming independent pairs, without adjustment
for comparisons across cases.

| Platform | Catalog and changes | Valid pairs | RC3 ms | Updated ms | Ratio | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Windows | 128 rows, 1 edit | 24/24 | 4.588 | 5.210 | 1.142 | 1.053–1.231 |
| Windows | 128 rows, 4 independent edits | 24/24 | 12.289 | 6.570 | 0.542 | 0.462–0.596 |
| Windows | 128 rows, 8 independent edits | 20/24 | 24.123 | 8.609 | 0.352 | 0.335–0.396 |
| Windows | 128 rows, 8 ordered hunks | 24/24 | 4.587 | 5.195 | 1.119 | 0.978–1.213 |
| Windows | 4096 rows, 1 edit | 24/24 | 15.993 | 16.678 | 1.048 | 0.968–1.112 |
| Windows | 4096 rows, 4 independent edits | 24/24 | 59.437 | 18.193 | 0.304 | 0.295–0.327 |
| Windows | 4096 rows, 8 independent edits | 24/24 | 116.155 | 20.515 | 0.173 | 0.167–0.179 |
| Windows | 4096 rows, 8 ordered hunks | 24/24 | 17.108 | 16.987 | 0.978 | 0.932–1.069 |
| Ubuntu WSL | 128 rows, 1 edit | 24/24 | 0.623 | 0.743 | 1.158 | 1.038–1.240 |
| Ubuntu WSL | 128 rows, 4 independent edits | 24/24 | 1.962 | 0.957 | 0.446 | 0.392–0.514 |
| Ubuntu WSL | 128 rows, 8 independent edits | 24/24 | 3.596 | 1.049 | 0.289 | 0.262–0.333 |
| Ubuntu WSL | 128 rows, 8 ordered hunks | 24/24 | 0.687 | 0.875 | 1.305 | 1.053–1.510 |
| Ubuntu WSL | 4096 rows, 1 edit | 24/24 | 1.332 | 1.687 | 1.208 | 1.105–1.410 |
| Ubuntu WSL | 4096 rows, 4 independent edits | 24/24 | 4.849 | 1.809 | 0.353 | 0.333–0.426 |
| Ubuntu WSL | 4096 rows, 8 independent edits | 24/24 | 9.780 | 2.246 | 0.233 | 0.210–0.253 |
| Ubuntu WSL | 4096 rows, 8 ordered hunks | 24/24 | 2.319 | 1.962 | 0.861 | 0.751–1.011 |

Single edits add 0.12 to 0.69 ms in these runs. For eight independent edits
on the 4,096-row document the update was faster in all 24 pairs on each
platform. A separate check with eight adjacent edits found seven obsolete
values in original intermediate previews. The update showed all eight final
values and no obsolete ones. Normalized result text fell from 2,332 to
996 UTF-8 bytes.

Windows with Python 3.12.13 and Ubuntu WSL with Python 3.12.3 share one computer.
Each pair uses fresh interpreters with alternating launch order, an excluded
warmup on each side, and the same shuffled case order. The timer includes
`MeshAgent.run`, session logging and local I/O. Setup, fixture creation and
checking are excluded. The responses are scripted. Results do not establish
changes in model accuracy, total task runtime, or provider cost.

## Reproduce offline

Use a separate stock checkout so that both runs never refer to the updated
branch. The scripts require Python 3.11 or later and the standard library.

```sh
git worktree add --detach ../mesh-agent-rc3-stock 1d159a01712d6d338113317f639ce739b5da1b46
python -IB scripts/bench_local_edits.py ../mesh-agent-rc3-stock . --pairs 24 > results.json
python -IB scripts/check_local_previews.py ../mesh-agent-rc3-stock
python -IB scripts/check_local_previews.py .
```

The JSON includes every observation, per-case failures, and fingerprints
of both source trees. Windows passed 375 tests with 22 skips. Ubuntu passed
395 with two skips. The macOS exclusive rename interface has simulated
coverage only. The original zipapp SHA-256 was
`154e0942f431c56b52d01b99e130a425d3fa3f75d5c493875de284aacc5c8d1d`.
The integrated zipapp built identically on Windows and Ubuntu with SHA-256
`1f6638bf0c0d23dd1cbde2325610189b622a2216cfb87c6240f7762da2dab7ea`.
