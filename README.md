# Reinforcement Learning: Blackjack and CartPole

Code and retained experimental records for the supplied `paper/RL_Report_lchen743.pdf`. The study compares VI, PI, SARSA, tabular Q-Learning, DQN, and Double DQN. See `REPRO.md` for the protocol and `REPRO_RL_lchen743.pdf` for the submission-oriented reproducibility sheet. Run every command from this directory.

## Before sharing

This package has **not** been pushed to GitHub. Use Georgia Tech Enterprise GitHub and Enterprise Overleaf as required by the course. After committing the final code, record the exact commit SHA and the Overleaf **Edit Link** in REPRO, export the final REPRO PDF, and check that staff can access both. The archive preserves existing results rather than claiming to have recreated them.

To complete the supplied REPRO PDF, fill the metadata fields in `REPRO.md`, then run `python build_repro_pdf.py` to regenerate `REPRO_RL_lchen743.pdf`. Fill in only facts that you can verify. The link and SHA should point to the final submitted Overleaf project and code revision.

**Evidence status:** the supplied archive did not contain the original finer-angle Part 1 model-level data. A later user-run experiment using `cartpole_part1_fine_angle_reconstructed.py` produced 342.95224 ± 152.88233 across five models, matching the paper to two decimals. Its model-level and evaluation CSVs are included, but they are a rerun and do not establish the original experiment's provenance. The first archive's CartPole SARSA sensitivity CSVs contained headers only; complete CSVs supplied later contain 25 model rows and five configurations matching the paper after rounding. Their original-versus-rerun provenance has not been confirmed. Exact Python, NumPy and Matplotlib versions, total original wall-clock, machine details, final commit SHA and Overleaf edit link were not supplied. Do not present reconstructed or re-run data as original historical evidence.

## 1. Environment

The original DQN config reports Gymnasium 1.4.0 and PyTorch 2.14.0; the original Python/NumPy/Matplotlib versions were not recorded in the supplied data. `requirements.txt` pins those two recorded versions but leaves other packages unpinned. Verify package availability for your Python/platform and record the installed versions. Linux commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python --version
python -m pip freeze > installed_versions.txt
python verify_reference_results.py
python test_cartpole_discretization.py
```

The last two commands respectively verify available saved CSV aggregates and check bin endpoints/clipping. Full-run reproducibility may depend on package, OS, CPU and BLAS versions; timing is machine/load dependent. `torch` is only required for DQN and its plot regeneration.

## 2. Protect the submitted evidence

Original data are copied to `reference_results/`; the same expected input/output paths also exist at the repository root for scripts that require them. **Many experiments overwrite files at these working paths**. Before executing, work in a fresh copy, preserve `reference_results/`, and do not substitute new timing values for the original run. Avoid committing newly generated runtime logs containing sensitive paths or secrets.

## 3. Ordered reproduction commands

### A. CartPole discretization (Part 1)

```bash
python cartpole_part1_grid_comparison.py
python cartpole_part1_fine_angle_reconstructed.py
```

The original runner evaluates coarse `(3,3,6,12)` and fine velocity `(3,5,6,12)` over seeds 42–46, 20,000 training episodes, α=0.1, γ=0.99, and 15,000-episode epsilon decay, then evaluates seeds 1000–1004 for 500 episodes each. The separate **reconstructed** fine-angle `(3,3,8,12)` runner applies the same available code/settings but writes separate CSVs. Its outcomes are new measurements and must be checked against the historical paper claim.

### B. Blackjack VI/PI model, convergence, sensitivity and figures

```bash
python blackjack_transition_model.py
python blackjack_dp_experiment.py
python blackjack_dp_parameters.py
python plot_blackjack_dp.py
```

The model enumerates card draws and has 280 nonterminal states plus one absorbing state. VI and PI use γ=0.99, tolerance 1e-6, zero values and default PI action 0. `blackjack_dp_experiment.py` evaluates seeds 200–204 for 10,000 episodes each and writes the saved policy and traces. The parameter script studies γ={0.90,0.95,0.99} and tolerance={1e-2,1e-4,1e-6}, with evaluation seeds 500–504. The exact Blackjack model construction is deterministic; five artificial model seeds are not used.

### C. CartPole VI/PI multiseed, sensitivity and figures

```bash
python cartpole_dp_multiseed.py
python plot_cartpole_dp_multiseed.py
python cartpole_dp_parameters.py
```

Multiseed runs build coarse/fine-velocity models from trajectory seeds 42–46 and stratified-sampling seeds 142–146, then use evaluation seeds 2000–2004, 500 episodes each. Each model uses 5,000 random-policy episodes and 20 stratified one-step samples per action in each cell. `build_transition_model` starts timing before trajectory collection, and stops after stratified sampling, arrays and probability/model checks; planning and rollout evaluations are outside its construction timer. VI: γ=0.99, ΔV<1e-6. PI: γ=0.99, inner tolerance 1e-6 and zero policy changes. Sensitivity runs use coarse grid and evaluation seeds 3000–3004; inspect the script for its shorter 100-episode evaluation protocol.

### D. Blackjack SARSA/Q-Learning sensitivity and final experiment

```bash
python blackjack_learning_rate_experiment.py
python blackjack_sarsa_tuning.py
python blackjack_epsilon_experiment.py
python blackjack_sarsa_epsilon_experiment.py
python blackjack_checkpoint_comparison.py
python compare_blackjack_model_free_vi.py
```

The first four scripts print sensitivity results rather than creating CSVs. Capture output externally if desired (`set -o pipefail` before a `python ... | tee ...` pipeline). A previously supplied full sensitivity transcript is preserved at `reference_results/blackjack_hyperparameter_original_log.txt`. The checkpoint experiment trains each algorithm for 200,000 episodes, α=0.01, γ=0.99, epsilon 1.0→0.05 linearly over 50,000 episodes; seeds 51–55. Checkpoint evaluation is every 10,000 episodes with seeds 700–701 and 2,000 episodes/seed; final evaluation uses 300–304 and 10,000 episodes/seed. Policy agreement compares all 280 represented states equally and uses the saved model/state ordering.

### E. CartPole SARSA/Q-Learning sensitivity, final models and figures

```bash
python cartpole_q_sensitivity_40k.py
python cartpole_sarsa_sensitivity.py
python cartpole_q_extended_final.py
python cartpole_sarsa_extended_final.py
python evaluate_cartpole_q_tuned.py
python evaluate_cartpole_sarsa_tuned.py
python plot_cartpole_tuned_results.py
```

Sensitivity scripts use seeds 42–46 and evaluate 5000–5004, 100 episodes/seed. Their shared reference is α=0.01, epsilon decay 15,000; α sensitivity varies {0.01,0.05,0.1}, and decay sensitivity varies {5k,10k,15k}. Complete SARSA sensitivity CSVs supplied after the initial archive are preserved in `reference_results/cartpole_sarsa_sensitivity_results/`; the initial header-only files are kept separately under `reference_results/initial_archive_header_only/`. Their source (original run or rerun) is not confirmed. A rerun creates new records rather than recovering original timing. Final Q-Learning and SARSA use coarse grid, 40,000 episodes, α=0.05, γ=0.99, epsilon 1→0.05 over 15,000 episodes, and training seeds 51–55. Checkpoint evaluation is seed 13000 and 100 episodes every 2,000 training episodes. Final evaluation is seeds 12000–12004, 500 episodes/seed. Training-time fields may include checkpoint callbacks; see the experiment scripts' explicit checkpoint subtraction.

### F. DQN and Double DQN extra credit

```bash
# Short dependency check; this is not the reported result.
python cartpole_dqn_comparison.py --steps 1000 --eval-every 500 --checkpoint-episodes 2 --final-episodes 2 --seeds 51 --output smoke_test
# Full reported budget; default output is the working 500k directory.
python cartpole_dqn_comparison.py --steps 500000 --eval-every 10000 --output cartpole_dqn_500k
# Or recreate the figure from already-saved checkpoints without retraining:
python replot_dqn_results.py
```

Both use continuous observations, 4–64–64–2 ReLU networks, Adam 0.0005, γ=0.99, replay 50,000, batch 64, warmup 1,000 steps, updates every 4 steps, target sync 1,000 steps, epsilon 1→0.05 over 20,000 steps, and seeds 51–55. Final evaluation seeds 12000–12004 have 500 episodes each. Smoke test's first checkpoint can warn about missing TD statistics before learning starts. DQN saved outputs are from the original archive; runtime and convergence should not be inferred from syntax validation alone.

## Contents and limitations

- `reference_results/`: preserved user-provided records; fine-angle files are a later reconstructed rerun, and complete SARSA sensitivity CSVs were supplied after the original archive. Working copies exist in root for script compatibility.
- `paper/RL_Report_lchen743.pdf`: supplied paper snapshot; not LaTeX source and not an editable Overleaf project.
- `REPRO.md`: detailed provenance, seed/protocol summary, reporting limitations.
- `REPRO_RL_lchen743.pdf`: submission-oriented sheet with intentionally blank fields for the Overleaf link, final SHA, hardware and unrecorded timings.
- Model-free CSVs and figures are included only for the reported final configurations; no claim is made that reruns are bitwise identical.

**Unverified:** the source archive lacked a dependency lockfile and LaTeX source, and contained no complete original output for every result. This package was syntax-checked and its supplied CSVs were checked against major report numbers, but full experiments were not run in the packaging environment because Gymnasium and PyTorch were unavailable.
