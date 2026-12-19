# Topology-Free Lie-ReLU MEC Stack: HD Cells, Multi-Scale Hex Grids, Place Coupling & Group-Theoretic Audits

Self-supervised emergence of 1D Head-Direction (HD) rings, multi-scale 2D hexagonal grid cells, zero-gradient episodic anchoring on unseen worlds, and causal bidirectional coupling with `GRU-Expansion` place cells — trained with **zero `(x, y)` labels, zero `theta` labels, zero room IDs, and zero hardcoded ring/hex/torus priors**.

---

## 1. Package Modules & Tests

| Component | Package Module | Test Suite |
|---|---|---|
| Topology-free `Lie1D` HD ring, `Lie2D` hex grid, shared zero-ID anchors, `MultiScaleLieMEC` cascade | `src/placecell_research/spatial_model/lie_mec.py` | `tests/test_lie_mec.py` |
| 3-term isotropic emergence objectives (`A4_shell5_r52` & `Lie1D`) + within-walk variance | `src/placecell_research/spatial_model/lie_mec_objectives.py` | `tests/test_episodic_mec_anchor.py` |
| Zero-gradient 3-step kinematic episodic Hopfield anchoring (`1D HD` & `2D Grid`) | `src/placecell_research/spatial_model/episodic_mec_anchor.py` | `tests/test_episodic_mec_anchor.py` |
| Zero-dependency exact `Z_2` Vietoris-Rips persistent homology (`H0, H1, H2`) | `src/placecell_research/analysis/manifold_topology.py` | `tests/test_operator_audits.py`, `tests/test_representation_geometry_metrics.py` |
| Circulant cosine/sine connectivity & off-manifold attractor contraction audits | `src/placecell_research/analysis/operator_audits.py` | `tests/test_operator_audits.py` |

---

## 2. Core Verified Results (8 Known Worlds `W0..W7` & 4 Unseen Worlds `NW0..NW3`)

### Emergent 1D HD Ring & 2D Hex Grid Operators (Zero Topology Priors)

- **1D `FreeLieReLU1DOperator` (`2,112` params, `d=32`):** Emerges cleanly on `5/5` independent seeds (`42..46`, `0.56°–1.04°` synthetic circle error, `closure_cos = 0.990`). Anchored across all `8` worlds simultaneously with one shared visual anchor (`0` room IDs) and `0`-parameter conflict fusion: **`31.0/31` active units on `8/8` worlds, `2.40°` light (`pos_inv = 0.997`), `12.80°` Dark-50 (Bayes `12.30°`), `16.42°` Dark-100 (Bayes `17.39°`), `4.85°` 1-step reset after `120°` shock**. Continual learning on unseen `NW2` (`35%` replay on fixed 32-unit ring): `32/32 (1.2°)` + `2.75°` retention across `W0..W7` (`288/288` over `9/9` worlds).
- **2D `FreeLieReLU2DOperator` (`1,776` params, `d=24`, `A4_shell5_r52`):** 5 isotropic radial shells up to `r = 5.2`, random `SO(2)` compass rotation, and early `leaky_relu -> ReLU` annealing lift spontaneous hexagonal emergence to **`9/10` independent seeds (`9/9 = 100%` self-supervised converged seeds, `0/10` squares, random orientations `6.2°–56.5°`, mean gridness `0.938`)**. A non-42 seed (`s45`, `26.5°`) transfers directly without retraining into the 8-world `RawCam` pipeline (`119/192 > 0.3`, `90/192 > 0.5`, `stab = 0.950`, `8/8` worlds beat Dark-40 null). End-to-end zero-ID MEC (`Zero-ID HD -> A4 s45 g100`): `104/192 > 0.3`, `88/192 > 0.5`, `stab = 0.959`, `7/8` worlds `d40 > Null`.
- **Three Emergent Scales Without Retraining:** Scaling velocity gain `(1.00, 0.70, 0.45)` on the same frozen `1,776`-parameter operator yields three wavelengths (`lambda ~ 7.0 / 10.0 / 15.6`, ratio `~1.43 ~ sqrt(2)`).

### Bidirectional `Place <-> 3-Scale Grid` Coupling

| Direction & Anchor Source | Grid Yield (`g100` / `g070`) | Light L2 (RMSE) | Dark-40 L2 (RMSE) | Causal Gain vs. Control |
|---|---|---:|---:|---|
| `Place -> 3S Grid` (`Dense128` frozen, CRT-MLP) | **`154/192`** / **`141/192`** (`8/8W`) | **`1.46`** | **`3.66`** (`8/8W < 5.81`) | `1S 7.45 -> 2S 5.90 -> 3S 3.66` |
| `Place -> 3S Grid` (`Sparse128` frozen, CRT-MLP) | `73/192` / `81/192` (max `1.281`) | `2.78` | `5.03` (`6/8W < 5.81`) | `g070` rescues Nyquist rooms `W0/W4` |
| `3S RawCam Grid -> GRU-Expansion Place` (linear Ridge) | Zero-circularity `RawCam` grids | **`3.62`** (`3.16`) | **`5.68`** (`4.73`) | **`-1.32`** cells vs. `Frozen-Grid` (`7.00`), `cos40` **`+18.7` pp** (`8/8` worlds) |

### Zero-Shot 0-Gradient Episodic Anchoring on Unseen `NW0..NW3`

- **1D HD (`RawCam64`, 3-step kinematic consistency):** **`14.4°`** median error across `NW0..NW3` (`18.8°, 9.1°, 18.5°, 11.4°`), `100%` lock in `11.2` steps, rescues `NW0` from fixed-MLP `81.1°`, `13.6°` shock reset.
- **2D Grid (`Dense128` / Conjunctive keys):** `43/96 > 0.3` (`18/24` on symmetric `NW2`, `19/24` on `NW3`); `100%` end-to-end zero-shot `RawCam HD -> Dense128 Grid`: `10/24` on `NW1` (`gmax = 0.739`, `stab = 0.839`, `4/4` worlds `d40 > Null`).

### Group-Theoretic & Topological Verification (Kunin et al., 2026 Audits)

- **Emergent Circulant Connectivity (zero topology priors):** `Lie1D` `A` (`sym = 0.859`, `cos1-3 R^2 = 0.541`) and `Bw` (`antisym = 0.780`, **`sin1-3 R^2 = 0.771`**); `A4` 2D grid wavevectors at `119.6° / 121.6°`, `A ~ K_hex` (`r = 0.737`, `R^2 = 0.543`), orthogonal `Bx/By` sine kernels (`0.0%–0.2%` cross-talk).
- **Exact `Z_2` Persistent Homology:** `Lie1D` synthetic (`H1 = [1.121], H2 = 0`) and live `W0` (`H1 = [0.663], H2 = 0`) verify `S^1`; `A4` synthetic (`H1 = [0.665, 0.652], H2 = [0.380]`, `7.6x` gap) and live binned `W1` (`H1 = [0.402, 0.388], H2 = [0.086]`, `3.8x` gap) verify `T^2`; planar `W6` control yields `H1 <= 0.182, H2 <= 0.056` (`b1 = b2 = 0`).
- **Continuous Attractor Contraction (solving Kunin Prop. C.5):** Off-manifold noise (`sigma = 0.05..0.50`) contracts by **`-92.6%` to `-97.5%`** on `Lie1D S^1` and **`-78.5%` to `-87.7%`** on `A4 T^2` (vs. `0.0%` in Kunin linear-bilinear RNNs). Over `2,000` steps with `4%` RMS hidden-state noise per step, 3-scale CRT L2 stays at **`1.775`** cells (vs. `1.736` noiseless; `CAN_dM = 0.139` flat vs. `0.560` linear radial drift).
- **Negative Ablations Confirming Our Factorized `Lie-ReLU` Design:** Irrep selectivity `IS` ranks bands (`4.27`) and single place fields (`3.70`) above hex grids (`2.50`); `Squared-ReLU` collapses 2D grids to 1D stripes (`0/3` hex) and degrades 1D HD (`2.14°` vs. `0.56°`); purely additive RNNs trail multiplicative `ReLU` by `10x–18x` in 1D (`5.42° / 10.25°`) and fail in 2D (`0/3` hex); monolithic `SE(2)` (`D=48`, `7,008` params) collapses (`0/48`, `87°–113°` chance error) compared to our factorized `Lie1D -> A4` cascade (`3,888` params, `1.72°` clean / `10.57°` noisy at `t=50`).
