<h1 align="center">KoszulZak</h1>
<p align="center"><strong>Bookkeeping vs. Periodic Inference: Where Squeezing Gains Actually Come From in Bosonic qLDPC Codes</strong></p>

<p align="center">
  <a href="paper/manuscript.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
  <a href="koszulzak/cpp/spacetime_zakkalman_core.cpp"><img src="https://img.shields.io/badge/Core-C%2B%2B17-00599C.svg" alt="C++17 Core"></a>
  <a href="results/pytest_report.txt"><img src="https://img.shields.io/badge/Tests-15%2F15%20Passing-brightgreen.svg" alt="Tests: 15/15"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://orcid.org/0009-0007-7995-7655"><img src="https://img.shields.io/badge/ORCID-0009--0007--7995--7655-A6CE39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <img src="paper/figures/fig1_hero.png" alt="KoszulZak Overview: Cross-Talk Elimination, Primary Fixed-10% LER Squeezing, and Noisy Inner-EC Sensitivity" width="100%">
</p>

**KoszulZak** is a fast Python and C++17 decoder library for Gottesman--Kitaev--Preskill (GKP) bosonic qubits concatenated with quantum LDPC and surface codes. It combines integer-symplectic gate-sign lifts ($S_X S_Z^T = 0$ over $\mathbb{Z}$), a radix-2 $Q=16$ periodic Zak-Fourier BP kernel (`FastFFT16`), and a temporal Kalman-Zak smoother (`PeriodicGaussLUT`). The front-end outputs calibrated soft priors for unmodified outer decoders (`ldpc` BP-OSD, `relay-bp`, or `PyMatching`).

## Key Takeaways

- **Half the gap is one-line bookkeeping:** Folding `rem_yX[t] + rem_p[t+1] @ H_X.T` mod $\sqrt{\pi}$ on the unmodified unsigned circuit recovers `1.84–2.74 dB` vs. Yao *et al.* (`arXiv:2609.35282`) with zero inference.
- **Periodic Zak-Fourier BP adds `-1.45` to `-2.09 dB` beyond relabeling:** Compiled C++17 `FastFFT16` lowers fixed-10% and fixed-1% LER squeezing on `BB144` and `Tri108`, with matching `-1.54` to `-2.08 dB` gains under IBM gross-code 601-leg Relay-BP-5.
- **Matched hybrid isolates the sign lift's narrow role:** Paired with relabeling (`Unsigned_Relabel_Zak`), the sign lift ties on BB (`+/-0.05 dB`) and loses at noisy inner readout `ec=1.0` (`+0.05` to `+0.31 dB` at 10% LER; `+0.29` to `+0.42 dB` at 1% LER). It keeps a modest edge on 3D tricycle codes (`-0.14 dB` on `Tri108`; `3/4` `Tri48` cells significant, `10` vs. `20` BP iterations).
- **Passive 3D surface-GKP gains survive bidirectional back-action:** Under `13 dB` Steane photon loss, unified Kalman-Zak cuts $d=9$ LER `8.5x–12.0x` (unidirectional) and `3.5x–4.4x` (bidirectional) vs. matched passive independent soft.

---

## Minimal Python Example

```python
import numpy as np
from koszulzak import (
    SQRT_PI, DualGraphCSR, build_bb_code,
    verify_symplectic_lift, zak_dual_ancilla_bp_cpp,
)

# 1. Build the [[144, 12, 12]] gross BB code and its integer-symplectic lift (S_X S_Z^T = 0 over Z)
H_X, H_Z, L_X, L_Z, S_X, S_Z = build_bb_code(12, 6, (3, 1, 2), (3, 1, 2))
assert verify_symplectic_lift(H_X, H_Z, S_X, S_Z)

# 2. Infer shared X-ancilla shifts on R / sqrt(pi) Z with the compiled C++17 FastFFT16 engine
rng = np.random.default_rng(0)
sigma = 0.25
q_anc = sigma * rng.standard_normal((16, S_X.shape[0]))
q_data = (q_anc @ S_X) + 0.35 * sigma * rng.standard_normal((16, S_X.shape[1]))
rem_q = q_data - np.rint(q_data / SQRT_PI) * SQRT_PI

s_hat, var_s, p_clean, flips = zak_dual_ancilla_bp_cpp(
    rem_q, DualGraphCSR(S_X), sigma_sh=sigma, sigma_ind=0.35 * sigma, n_iters=10, damp=0.45
)
# Feed p_clean and syndrome-adjusted flips directly into ldpc BP-OSD, relay-bp, or PyMatching
```

---

## Key Benchmark Results

| Benchmark (Paired Shots) | Strongest Baseline | KoszulZak / Hybrid | Verified Delta (95% CI or Fisher $p$) | Backing JSON |
|---|---|---|---|---|
| **BB144 ($T=6$, `ec=0`, $N=2\mathrm{k}$)** | `8.81 dB` (`Unsigned_Relabel_Analog`) / `10.96 dB` (`ExactYao`) | **`7.36 dB`** (10% LER) / **`7.99 dB`** (1% LER) | **`-1.45 dB [-1.50, -1.39]`** vs. relabel (`-3.60 dB` vs. `ExactYao`) | [results_v2_qldpc_main.json](results/results_v2_qldpc_main.json) |
| **BB144 ($T=d=12$, `ec=0`, $N=2\mathrm{k}$)** | `9.10 dB` (`Unsigned_Relabel_Analog`) / `11.84 dB` (`ExactYao`) | **`7.60 dB`** (10% LER) / **`8.27 dB`** (1% LER) | **`-1.50 dB [-1.56, -1.43]`** vs. relabel (`-4.24 dB` vs. `ExactYao`) | [results_v2_qldpc_main.json](results/results_v2_qldpc_main.json) |
| **Tri108 ($T=d=6$, `ec=0`, $N=2\mathrm{k}$)** | `12.52 dB` (`Unsigned_Relabel_Analog`) / `14.36 dB` (`ExactYao`) | **`10.62 dB`** (10% LER) / **`11.30 dB`** (1% LER) | **`-1.90 dB [-1.97, -1.81]`** vs. relabel (`-2.09 dB` at 1% LER) | [results_v2_qldpc_main.json](results/results_v2_qldpc_main.json) |
| **Sign Lift vs. `Unsigned_Relabel_Zak` (Tri108 / Tri48, $N=2\mathrm{k}$)** | `10.78 dB` (`Rel+Zak`, Tri108 10%) | **`10.64 dB`** (`KoszulZak`, Tri108 10%) | **`-0.14 dB [-0.20, -0.09]`** (`p=2.7e-6` at $\sigma=0.22$); `3/4` Tri48 cells sig. (`-0.09` to `-0.69 dB`, `10` vs. `20` BP iters; 1% rests on `5–26/2,000` fails) | [results_v2_1_hybrid.json](results/results_v2_1_hybrid.json) |
| **Sign Lift vs. `Unsigned_Relabel_Zak` (BB `ec=1.0`, $N=2\mathrm{k}$)** | **`10.87 dB`** (BB144) / **`11.10 dB`** (BB72) `Rel+Zak` | `10.92 dB` (BB144) / `11.41 dB` (BB72) `KoszulZak` | **Hybrid wins:** `+0.05 to +0.31 dB` at 10% LER; `+0.29 to +0.42 dB` at 1% LER | [results_v2_1_hybrid.json](results/results_v2_1_hybrid.json) |
| **Passive 3D Surface $d=9$ (Unidirectional Steane, $N=10\mathrm{k}$)** | `6.02%` (`IndSoft_3D_Passive` at $\gamma=3.0\%$) | **`0.60%`** (`Passive_Spacetime_KalmanZak_3D`) | **`10.0x`** lower (`p=8.0e-117`; `8.5x–12.0x` across `2.4–3.0%`; `d3/d9` crossing failed `1.5%` floor) | [results_v2_surface_loss.json](results/results_v2_surface_loss.json) |
| **Passive 3D Surface $d=9$ (Bidirectional Steane, $N=5\mathrm{k}$)** | `4.92%` (`IndSoft_3D_Passive_Bidir` at $\gamma=1.6\%$) | **`1.26%`** (`Passive_Spacetime_KalmanZak_3D_Bidir`) | **`3.9x`** lower (`p=1.9e-27`; `3.5x–4.4x` across `1.4–1.8%`; $\gamma=2.0\%$ unified LER rises `0.01% -> 3.62%`) | [results_v2_1_surface_bidir.json](results/results_v2_1_surface_bidir.json) |
| **Single-Core Apple M4 Latency (Dual-Branch $q+p$)** | `0.047 ms/rd` (outer BP-OSD) / `0.148 ms/rd` (Gross Relay-5) | **`1.60 ms/rd`** (BB144 10-iter Zak) / **`0.619 ms/rd`** (Surface $d=9$ e2e) | `+0.35 ms/rd` optional BB144 Kalman $K=25$ add-on (`4.65–6.21 ms/rd` on 1 x86_64 vCPU) | [results_v2_m4_latency.json](results/results_v2_m4_latency.json) |

---

## Installation & Reproducibility

Requires Python 3.10+ and a C++17 compiler (`clang++` or `g++`; the shared library compiles on first import).

```bash
git clone https://github.com/krisselberg/KoszulZak.git
cd KoszulZak
pip install -e ".[dev,plotting,relay]"

# 1. Run all 15 unit & C++17-vs-NumPy parity tests
pytest -v --no-header tests/test_koszulzak.py

# 2. Regenerate every LaTeX table and publication figure from results/*.json
python3 paper/generate_tables_and_figs.py

# 3. Verify all 24 SHA-256 provenance digests (results JSONs, frozen plans, C++ core, manuscript)
python3 -c 'import json,hashlib,pathlib; p=json.loads(pathlib.Path("results/provenance_sha256.json").read_text()); assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in p.items()); print(f"Verified {len(p)}/{len(p)} SHA-256 digests.")'
```

## Repository Structure

| Path | Contents |
|---|---|
| `koszulzak/` | Python package + C++17 `FastFFT16` Zak-Fourier BP & `PeriodicGaussLUT` Kalman-Zak core (`koszulzak/cpp/spacetime_zakkalman_core.cpp`) |
| `benchmarks/` | Pre-registered analysis plans (`plan_v2_*.json`) and paired-shot circuit, photon-loss, control, and latency benchmark scripts |
| `results/` | Immutable raw JSON outputs, SHA-256 provenance manifest (`provenance_sha256.json`), and test report (`pytest_report.txt`) |
| `paper/` | Manuscript source (`manuscript.tex`, `references.bib`), compiled PDF (`manuscript.pdf`), figures, and table/figure generator (`generate_tables_and_figs.py`) |
| `tests/` | 15 unit tests verifying integer-symplectic lifts, modular gauge invariance, and C++17 vs. NumPy parity (`test_koszulzak.py`) |

## Citation

```bibtex
@misc{selberg2026koszulzak,
  title  = {Bookkeeping vs. Periodic Inference: Where Squeezing Gains Actually Come From in Bosonic qLDPC Codes},
  author = {Selberg, Kristoffer},
  year   = {2026},
  url    = {https://github.com/krisselberg/KoszulZak},
  note   = {Preprint and MIT-licensed software repository KoszulZak}
}
```

## License

MIT License. See [LICENSE](LICENSE).
