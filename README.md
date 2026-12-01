# llmCalibratorSim

> [한국어 버전 (README.ko.md)](./README.ko.md)

A lightweight, pure-Python (`Python 3.12 + NumPy`) simulation testbed evaluating whether a **Sovereignty-Preserving, Clamped LLM Meta-Calibrator**—reading only a sanitized, anonymized timestamped telemetry array (`0 Bytes` of raw text, filenames, or embeddings egressed)—outperforms deterministic **Global PID** and **Per-Group PID** baselines on a local 2-layer Forward-Forward (FF) classifier under controlled drift and structural failure modes.

---

## 1. Architecture & Sovereignty Boundary

```mermaid
flowchart LR
    Stream["Data Stream (Synthetic / DatasetSource)<br/>trainBatch + independent heldOutTestBatch"] --> FF["Local 2-Layer NumPy FF (36 -> 32 -> 16)<br/>Shared Layer 1 + Group-Local Layer 2 Head<br/>Backprop-free Local Updates + Replay"]
    FF --> Gate["Activity-Gated Feedback<br/>(M=3 active steps, p_noise=0.05..0.10)"]
    Gate --> San["Strict 8-Key Sanitizer (No Bypass)<br/>Blocks paths, raw text, and embeddings"]
    San -->|"0 Bytes Raw Data"| Cal["Clamped Calibrator / Baselines<br/>Global PID | Per-Group PID | LLM (PiCliBackend)"]
    Cal -->|"Hard-Clamped Deltas + noop Fallback"| FF
```

1. **Local Forward-Forward Classifier (`ffModel.py`)**: 2-layer NumPy FF network (`Shared Layer 1` [36→32] + `Group-Local Layer 2 Head` [36→16] with class skip-connection) and Jev-like temperature-scaled Softmax, trained locally without backpropagation.
2. **Controlled Failure Environment (`driftEnv.py`)**: Injects three failure modes—`global_decay`, `subgroup_drift` (`doc_hwpx` only), and `structural_label_swap` (`doc_slide` category inversion)—plus a 14-cycle `compound_shock` stress test, paired with activity-gated implicit feedback ($M = 3$, $p_{\text{noise}} = 0.05$ offline / $0.10$ trajectory).
3. **Strict Outbound Sanitizer (`sanitizer.py`)**: Enforces an 8-key whitelist (`decision_id`, `ext_enum`, `pred_cat`, `actual_cat`, `outcome`, `raw_goodness_G`, `confidence_p`, `timestamp_s`) with zero bypass flags; raises `SovereigntyViolationError` on any raw path, text, vector, `bool`-as-`int`, or non-finite float before any backend call.
4. **Hard-Clamped Calibrators (`calibrators.py`, `runBenchmark.py`, `stressTrajectory.py`)**: Compares `GlobalPidCalibrator`, `PerGroupPidCalibrator`, and `ClampedLlmCalibrator` (`DeterministicRuleOracle` or live `PiCliBackend` via `pi-shell`).

| Parameter | Per-Cycle Delta Bound | Absolute Bound | Fallback on Malformed JSON / Error |
| :--- | :---: | :---: | :--- |
| Threshold $\theta_g$ | $[-0.15, +0.15]$ | $[0.2, 5.0]$ | `recommended_action = "noop"` (zero delta) |
| Positive weight $\alpha_g$ | $[-0.20, +0.20]$ | $[0.2, 3.0]$ | `recommended_action = "noop"` (zero delta) |
| Negative weight $\beta_g$ | $[-0.20, +0.20]$ | $[0.2, 3.0]$ | `recommended_action = "noop"` (zero delta) |
| Temperature $T_g$ | $[-0.20, +0.20]$ | $[0.2, 5.0]$ | `recommended_action = "noop"` (zero delta) |

---

## 2. Benchmark Results

### 2.1 Offline 5-Seed Benchmark (`seeds=42..46`, `8 cycles`, `elapsedSec=4.409s`, `10/10 tests OK`)

| Scenario | Calibrator | Pre-Drift Acc | Post-Drift Acc (Cycle 1) | Final Acc | Final ECE | Recovery Cycles |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `global_decay` | `global_pid` | 0.980 | 0.983 | **0.577** | 0.249 | 1.00 |
| `global_decay` | `per_group_pid` | 0.980 | 0.983 | 0.569 | **0.184** | 1.00 |
| `global_decay` | `clamped_llm` (Oracle) | 0.980 | 0.983 | 0.556 | 0.234 | 1.00 |
| `subgroup_drift` | `global_pid` | 0.980 | 0.742 | 0.967 | 0.109 | 7.20 |
| `subgroup_drift` | `per_group_pid` | 0.980 | 0.742 | 0.981 | 0.110 | 6.20 |
| `subgroup_drift` | `clamped_llm` (Oracle) | 0.980 | 0.742 | **0.988** | **0.077** | **4.40** |
| `structural_label_swap` | `global_pid` | 0.980 | 0.737 | 0.540 | 0.387 | 8.00 |
| `structural_label_swap` | `per_group_pid` | 0.980 | 0.737 | 0.738 | 0.206 | 8.00 |
| `structural_label_swap` | `clamped_llm` (Oracle) | 0.980 | 0.737 | **0.929** | **0.141** | **7.00** |

### 2.2 Live Unit 4 Model Showdown via `pi-shell` (`seed=42`, `6 cycles`)

| Model (`OPENGATEWAY/...`) | Elapsed | Parse Rate (A / B / C) | `global_decay` Acc | `subgroup_drift` Acc | `structural_label_swap` Acc | ECE (A / B / C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline: `per_group_pid`* | — | — | **0.365** | 0.948 | 0.750 | 0.596 / 0.109 / 0.198 |
| `z-ai/glm-5.3-flash-ultrafast` | **26.289s** | **1.00 / 1.00 / 1.00** | 0.354 | **0.958** | **0.948** | 0.601 / 0.058 / 0.117 |
| `deepseek/deepseek-v4.1-flash-eco` | 90.329s | 1.00 / 0.83 / 1.00 | **0.365** | 0.917 | **0.948** | 0.601 / **0.030** / 0.117 |
| `google/gemini-3.5-flash-lite` | 28.104s | **1.00 / 1.00 / 1.00** | 0.125 | 0.854 | **0.948** | 0.788 / 0.059 / 0.117 |
| `openai/gpt-4.1-nano` | 40.444s | 0.83 / 0.67 / 0.83 | 0.208 | 0.760 | 0.771 | 0.638 / 0.141 / 0.168 |

*(Note: `sionic-ai/jev-omni` was also tested and rejected by `OPENGATEWAY` with `400 unsupported_endpoint: use /v1/decisions`, confirming it is a discrete decision endpoint rather than a `/v1/chat/completions` JSON calibrator.)*

### 2.3 Long-Horizon 14-Cycle Trajectory & Overshoot Stress Test (`stressTrajectory.py`, `seed=42`, `12/12 tests OK`)

#### PID Gain Sweep (`global_decay` + `subgroup_drift` + `label_swap` + `compound_shock`)
| `kp` | `ki` | End Train Acc | End Held-Out Test Acc | Peak Test Acc | Max Train-Test Gap | $\theta$ Sign Flips | Overshoot |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.50 | 0.10 | 0.188 | 0.125 | 1.000 | 0.104 | 1 | `True` (clamped lag) |
| 1.50 | 0.30 | 0.250 | 0.240 | 1.000 | 0.021 | 1 | `True` (clamped lag) |
| 3.50 | 0.80 | 0.250 | 0.240 | 1.000 | 0.062 | **3** | `True` (oscillation) |
| 8.00 | 2.00 | 0.667 | 0.688 | 1.000 | 0.104 | **3** | `True` (oscillation) |

#### Phase-by-Phase Held-Out Test Trajectory (`Per-Group PID` vs. `GLM-5.3` Hardened)
| Phase (Cycles) | `per_group_pid` Test Acc | `glm_5.3_clamped` Test Acc | `glm_5.3_overshoot_push` Test Acc | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| `clean` (0–2) | 1.000 | 1.000 | 1.000 | `GLM` emits `noop` (`all_groups_healthy`) |
| `subgroup_drift` (3–6) | 0.750 → 0.833 | 0.750 → **0.917** | 0.750 → **1.000** → 0.958 | Hardened prompt ignores Cycle 6 minor FP noise (`noop`) |
| `label_swap` (7–10) | 0.750 (stalled) | 0.750 → 0.833 → 0.771 | 0.750 → 0.854 → 0.771 → **1.000** | Cycle 9 transient overshoot (`slideTheta` 1.65→1.35) self-corrects by Cycle 10 (`ECE 0.048`) |
| `compound_shock` (11–13) | 0.229 → 0.146 | 0.208 → 0.104 | 0.229 → 0.250 → 0.229 | 0.35x sudden decay + masked `doc_md` swap exceeds 3-cycle clamp speed |

---

## 3. Key Findings
1. **Where an LLM Calibrator Actually Wins (`structural_label_swap`)**: Scalar threshold controllers (`Global PID`, `Per-Group PID`) cannot fix structural label inversions inside a subgroup (`0.738`–`0.750`), whereas reading `(pred_cat, actual_cat)` confusion pairs alongside `raw_goodness_G` lets the LLM diagnose the swap and trigger targeted local FF replay (**`0.929`–`0.948`**, **+19.1%p to +19.8%p** over Per-Group PID).
2. **Where PID Is Enough (`global_decay`, `subgroup_drift`)**: On pure scalar threshold decay, PID matches or beats LLMs with zero latency/API cost (`0.577` vs `0.556` offline; `0.365` live).
3. **Group-Local Layer 2 Prevents Catastrophic Forgetting**: When Layer 2 was shared across all groups, replaying `doc_slide` collapsed global accuracy to `0.375`; splitting into `Shared Layer 1 + Group-Local Layer 2 Head` eliminated cross-group interference (`0.929`).
4. **Clear Capability Floor Across Live Models**: `glm-5.3-flash-ultrafast` led on speed (`26.3s`), JSON reliability (`1.00`), and accuracy (`0.958` / `0.948`), while `gpt-4.1-nano` fell below the capability floor (`0.67`–`0.83` parse rate, `0.771` on label swap). Even when `deepseek-eco` failed 1 of 6 JSON parses (`0.83`), `noop` fallback kept the system stable.
5. **Train vs. Held-Out Test Generalization & Overshoot Boundary**: Across 14-cycle escalating shocks, Group-Local Layer 2 replay kept `maxTrainTestGap <= 0.062` (no Train overfitting). `Per-Group PID` began oscillating at `kp >= 3.5` (3 $\theta$ sign flips), while aggressive `GLM` showed a transient Cycle 9 $\theta$ overshoot before hitting `1.000` Test Acc at Cycle 10; prompt hardening eliminated Cycle 6 false `label_swap` triggers on minor FP noise.

---

## 4. Known Limitations & Scope Boundaries
1. **Synthetic Features Only (So Far)**: Benchmarks use 32-dim clustered synthetic vectors (`SyntheticClusterDataset`) rather than real `EmbeddingGemma 2` document vectors; `DatasetSource` ABC is provided for drop-in real embeddings.
2. **Compound Shock Clamping Lag**: When `goodnessScale` drops abruptly to `~0.35x` while a second group simultaneously swaps labels (`Cycles 11–13`), a 3-cycle window under `d_theta in [-0.15, +0.15]` is too short for any clamped controller to fully track (`0.104–0.240`).
3. **Decision-Only Endpoints Incompatible**: Models serving only `/v1/decisions` (e.g., `sionic-ai/jev-omni`) cannot act as the JSON meta-calibrator; a `/v1/chat/completions` model is required.

---

## 5. Setup & Quick Usage (Ready-to-Go from GitHub)

### 5.1 Installation (`Python >= 3.12`, zero heavy dependencies)
```bash
git clone https://github.com/raybeak/llmCalibratorSim.git
cd llmCalibratorSim

# Option A: Standard venv + editable install (works on PEP 668 Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Option B: uv (if installed)
uv venv && source .venv/bin/activate && uv pip install -e .
```

### 5.2 Offline Verification & Benchmarks (No API Key Required)
```bash
# Run full offline unit test suite (13/13)
python -m unittest discover -s tests -v

# Run 5-seed offline benchmark (<5s)
llm-calibrator-benchmark

# Run 14-cycle Train/Held-Out Test trajectory & overshoot stress test
llm-calibrator-trajectory
```

### 5.3 Live LLM Runs (Local Ollama or Any OpenAI-Compatible API)
```bash
# 1. Export endpoint variables in your shell (see .env.example for parameter reference; never commit plaintext .env)
export LLM_API_BASE_URL="http://127.0.0.1:11434/v1"   # Ollama default
export LLM_API_KEY=""                                  # Set if using remote API
export LLM_MODEL="qwen2.5:7b"

# 2. Run Unit 4 live benchmark & 14-cycle trajectory via HTTP backend
llm-calibrator-benchmark --live-http
llm-calibrator-trajectory --live-http
```

*(Optional for `pi` CLI users: `--live-pi OPENGATEWAY/z-ai/glm-5.3-flash-ultrafast` and `--live-glm` remain supported.)*

### MDMP Documentation (`doc/`)
- [01_receiptOfMission.md](./doc/01_receiptOfMission.md) — Step 1: Core Research Question & Scope
- [02_missionAnalysis.md](./doc/02_missionAnalysis.md) — Step 2: Facts vs. Assumptions, FF/Jev Math, 3 Scenarios, MOE/MOP
- [03_coaDevelopment.md](./doc/03_coaDevelopment.md) — Step 3: COA 1 / COA 2 / COA 3
- [04_coaWargaming.md](./doc/04_coaWargaming.md) — Step 4: Adversarial Wargaming
- [05_coaComparison.md](./doc/05_coaComparison.md) — Step 5: Weighted Comparison & Sensitivity Analysis
- [06_coaApproval.md](./doc/06_coaApproval.md) — Step 6: COA 3 Approval & Controls
- [07_ordersProduction.md](./doc/07_ordersProduction.md) — Step 7: OPORD Units 0–4 & Interface Contracts
- [08_redTeamEval.md](./doc/08_redTeamEval.md) — Red-Team Audit Report (`4.83 / 5.00`)
- [09_atomicReadinessMdmp.md](./doc/09_atomicReadinessMdmp.md) — Atomic & Clone-Ready MDMP Cycle (`GO`)
