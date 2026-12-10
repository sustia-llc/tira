# `aif` coverage: paper reproduction + canonical active inference

*Two questions, one document. **Axis 1**: how completely does tira implement Waade et al.,
"As One and Many" (Entropy 2025, 27, 143; DOI [10.3390/e27020143](https://doi.org/10.3390/e27020143))
— section by section, equation by equation, experiment by experiment? **Axis 2**: how much of the
canonical discrete active-inference (POMDP) specification does the `aif` engine cover — i.e. "is
`aif` a full AIF backend?" A paper summary lives in [abstract.md](abstract.md); the full text is
open access at [doi.org/10.3390/e27020143](https://doi.org/10.3390/e27020143) (CC BY). Local
copies of both source papers — PDFs plus markdown conversions used for equation-level
anchoring — are kept outside this repository and are not tracked here.*

Legend: ✅ implemented · ⚠️ partial / deviates (documented) · ❌ not implemented · ➕ beyond the source.

---

## Axis 1 — paper → code coverage

### §2.1 Active inference for Multi-Armed Bandit tasks

| Paper element | Status | Where (`crates/aif/src/...`) |
|---|---|---|
| POMDP generative model, matrices A–E (Fig 1) | ✅ | `agent.rs` `POMDPAgent::new` — A: `(2 × n_states)`, columns `[p, 1−p]`; B: one deterministic `(n × n)` per action; C: `ln`-transformed 2-element preference prior; D: state prior (uniform or caller override); E: uniform policy prior |
| Variational free energy F, Eq. (1) | ✅ | Surfaced since 0.7.0: `variational_free_energy()` — one-step `−ln p(o_t)` under the default MeanField path (exact for single-factor models — the paper's class; multi-factor uses the mean-field-factorized prior, an approximation), window F under MMP (shared across policies — observed-τ only, per Eq. 19/20). Extension 11 (extensivity study) **run** — see `docs/extension11-extensivity.md` |
| Expected free energy G, Eq. (2) = info gain + pragmatic value | ✅ | `agent.rs::efe_step` — pragmatic value `E_q(o|π)[ln p(o|C)]`; epistemic term as exact mutual information `H[q(o|π)] − E_q(s′)[H(o|s′)]` |
| Epistemic term reachability | ✅ | Computed exactly; **live since 0.6.0** for any stochastic B supplied via `GenerativeModel`/`from_model`. Remains zero for `new()`/`with_params()` MAB constructions (deterministic B) — paper-faithful (§2.1 "action selection is driven only by the pragmatic value") |
| Policy machinery: enumerate → γ-softmax posterior × E → marginalize → α-softmax | ✅ | `enumerate_policies` / `policy_posterior` / `infer_policies`; softmax over neg-G with `γ`, then action-marginal power-softmax with `α` |
| α vs γ kept separate (γ = 16 default) | ✅ | `gamma` (policy precision, default 16.0) and `alpha` (action precision) are distinct fields applied at distinct stages — many implementations conflate them |
| Policy length 2 | ⚠️ | Engine supports arbitrary `policy_depth` via `with_params`, but all experiment construction sites use `new()` → **depth 1**. Provably equivalent here: deterministic B makes step-2 value independent of step-1 action, so the action marginal is unchanged — and since #8 the claim is **executably pinned** by `test_depth1_depth2_action_marginal_equivalence_mab` (agent.rs; marginals agree < 1e-12 over a 12-step replay). Recovery replays with the same depth-1 model, so generation and inference are consistent. Documented deviation |
| 3-arm bandit, outcome-1 probs (0.8, 0.2, 0.2); C = (0.7, 0.3); uniform D, E | ✅ | `reproduce::simulation` `BANDIT_PROBS`/`PREFERENCES` constants; builder defaults match |
| No parameter learning in the baseline (agents get accurate A) | ✅ | `learn_a: false` everywhere in the reproduction; pA machinery exists but is off, matching §2.1 |

### §2.2 Computational cognitive modelling (fitting)

| Paper element | Status | Where |
|---|---|---|
| Fit POMDP model to behaviour (blanket states), estimate α | ✅ | `reproduce::simulation::log_likelihood` — fresh model per candidate α, replays the observation/action sequence, sums `ln P(a_t | o_{1:t}, α)`; replay path is exactly the generation path (`action_probabilities` + `record_action`) |
| Half-normal(0, SD 4) prior over α | ✅ | `recover_alpha` adds `−α²/(2·4²)` log-prior |
| Bayesian estimation via MCMC (Turing.jl), posterior **median** | ✅ | Both estimators ship. `recover_alpha` is a **grid MAP** over α ∈ [0.00, 5.00] step 0.01 (fast default, faithful for α < 1). `recover_alpha_mcmc` (extension 1 / #25) is **Metropolis-Hastings** returning the posterior **median** under the same objective (`log_likelihood + half_normal_log_prior`); it reproduces the paper's degenerate-region (α > 1) posterior-median clustering — median ≈ 3.2, between the prior-only 2.7 and the paper's ~4 (Fig 4's high-α band) — which the point-MAP cannot (it saturates at 1.35). Validated by `bin/extension1.rs` / `docs/extension1-mcmc.md` |
| Parameter recovery check (Fig 4) | ✅ | `parameter_recovery_single`, true α ∈ 0.05–2.00 → `plots/figure4_recovery.png` |

### §2.3 Cognitive modelling for collective agents

| Paper element | Status | Where |
|---|---|---|
| Markov blanket group: sensory → internal → active (Fig 3) | ✅ | `group.rs::GroupAgent` — slots generic since #39 with paper-faithful defaults: `CopyAgent` sensory (information transfer), `Vec<POMDPAgent>` internal, `VotingAgent` active |
| Sensory agent = simple copy; active agent = probabilistic vote aggregator | ✅ | `CopyAgent::act` returns its observation; `VotingAgent::aggregate` samples ∝ vote counts (`VotingMode::Probabilistic`) |
| Group blanket states = sensory observations + active actions, used for fitting | ✅ | `run_group_simulation` records exactly the group-level (observation, action) pairs; `GroupAgent` implements `Agent`, so recovery code is identical for single agents and groups |
| Same generative model at both scales | ✅ | recovery scores group data against the same MAB-POMDP (`recover_alpha`) |

### §2.4 + §3 Simulation experiments and results

All experiments: group sizes **4 / 8 / 16 / 100**, internal α ∈ 0.05–1.00 (step 0.05), 300 trials,
rayon-parallelized in `crates/reproduce/src/bin/reproduce.rs`; ~16 s release build.

Environments live in `crates/reproduce` (not the engine): `BanditEnvironment` ✅ is the paper's
probabilistic MAB; `SharedBanditEnvironment` ➕ (multi-agent, competitive/non-competitive modes
with per-round `agents_acted` tracking) and the `Environment`/`MultiAgentEnvironment` traits are
beyond-paper scaffolding for the multi-agent extensions.

| Experiment (paper) | Status | Where / notes |
|---|---|---|
| 1 — identical internal α; group α ≈ identity (Fig 5A) | ✅ | `experiment_identical` |
| 2 — Dirichlet-varying α (sufficient statistic 1.5, scaled to target mean); sub-linear group α (Fig 5B) | ✅ | `experiment_varying_alpha` + `dirichlet_alphas` |
| 3 — deterministic voting; super-linear α inflation (Fig 5C) | ✅ | `experiment_deterministic`, `VotingMode::Deterministic` |
| 4 — Beta(0.8, 0.8)-varying preferences; crushed group α (Fig 5D) | ✅ | `experiment_varying_preferences` + `beta_preferences`; data generated from heterogeneous preferences but scored against the canonical C — the paper's intended method, not a bug |
| Fig 4 parameter recovery | ✅ | `plots/figure4_recovery.png` |
| Fig 5 four-panel | ✅ | `plots/figure5_experiments.png` |
| Appendix Fig A1 (internal-α distributions) | ❌ | not reproduced (diagnostic plot only; the Dirichlet construction it visualizes is implemented and unit-tested). **No issue — deliberate**: reproducing a diagnostic plot adds no coverage the unit tests do not already give |
| Fig 5 shape claims regression-tested | ✅ | seeded foundations from issue #2 (bit-reproducibility `test_seeded_runs_are_bit_reproducible`; Ext-5/Fig-6 matched-seed assertion `test_certainty_weighted_more_faithful_than_probabilistic`); issue #8 completed the set — `test_experiment_shape_ordering_seeded` pins the per-panel ordering (Exp4 crushed < Exp2 sub-linear < Exp3 inflated, straddling the true mean; robustness noted at 4 seeds), and each experiment smoke test carries a seeded recovered-α band |

### §4 Discussion — extension coverage

Numbering below **defines** the "extension N" scheme used across tira docs (mirrored in
CLAUDE.md §"Possible extensions"); the paper lists these in prose in §4.

| # | Extension (paper §4 / natural next step) | Status |
|---|---|---|
| 1 | MCMC parameter estimation (replace grid MAP; posterior median) | ✅ **implemented** (#25) — `recover_alpha_mcmc[_learning]` (Metropolis-Hastings, reflected-at-0 symmetric RW, `McmcConfig`/`McmcResult` with Gelman-Rubin R-hat), same objective as the grid MAP. Reproduces the degenerate-region posterior-median clustering (≈ 3.2, R-hat ≈ 1.00 via a burn-in-adaptive proposal) the point-MAP cannot. `bin/extension1.rs`, report `docs/extension1-mcmc.md` |
| 2 | Recover additional parameters (γ, matrix contents, learning rates) | ✅ **study run** (#29) **+ revisited** (#30 — identifiability settled per joint) — `recover_mcmc_vec` (vector MH; scalar #25 is its dim-1 case) now mode-selected via `ProposalMode`: `JointScale` (the #29 diagonal sampler, default) vs `Covariance` (#30 — Haario-style adaptive covariance in log/logit-transformed space, in-kernel Jacobian); `ModelParams`/`log_likelihood_params`, `bin/extension2.rs` (two matched arms + Q2 4× probe), report `docs/extension2-multiparam.md`. #29 finding stands: the diagonal sampler cannot mix on the (α,γ)/(α,p) anti-correlated ridges (structural, not budget). #30 findings: **(α,γ) partially identifiable — CLOSED** (covariance arm mixes, worst R-hat 16.4 → 1.46; the **product α·γ recovered within 5% in all cells** while factor marginals stay prior-shaped — the data constrain one temperature, not two); **(α,p) not marginally identifiable — CLOSED negative** (4× probe near-converges, R-hat 1.081, onto tight-but-wrong marginals: rec p ≈ 0.36/0.50 vs true 0.8; genuine non-multiplicative degeneracy); **(η,ω) weakly identifiable, not sampler-limited** (covariance does not help; ω → 1 boundary pathology, unfixed by either proposal tested). All guard-pinned in the binary. **β₀/ψ correction**: they are NOT well-posed under `PrecisionDynamics` on this MAB — rank-1 B ⇒ B† uniform ⇒ F_π policy-constant ⇒ the γ/β loop is provably inert (test-pinned); **measured in extension 2b (#33)** on the positional foraging model (live loop): β₀ partially identifiable (rank-ordered, prior-shrunk), ψ prior-dominated (an in-step rate constant — 16 damped Table-2 iterations exhaust its transient per timestep), no β₀–ψ ridge, sampler fully converged — `docs/extension2b-stochastic-b.md` |
| 3 | Parameter learning in group experiments (temporal dynamics) | ✅ **study run** — `crates/reproduce/src/bin/extension3.rs`, report `docs/extension3-learning.md`. `ExperimentOpts { seed, learn_a }` opts the factories into `learn_a`; `recover_alpha_learning` is the learning-aware grid MAP (shares `recover_alpha_with` with `recover_alpha`). Finding: individual A-learning shifts the recovered **group** α sharply downward (mean aware 0.083 vs fixed-A 0.597 at matched seeds, falling further with n — diffuse early A flattens members' action distributions), but mis-specified fixed-A recovery barely biases the *point* α (mean gap ≈ +0.01) even though the aware model is a strictly better *fit*. Interval-level claims now available via `recover_alpha_mcmc_learning` (extension 1 / #25) |
| 4 | Sensory/active agents as proper AIF agents | ✅ study run (#40, 2026-08-01) — `SensoryFilter` (S1 exact-Bayes relay) + `AgreementAggregator` (A1 two-factor EFE announcer) in the #39 generic slots; **the active slot dominates the blanket identity** (recovered α ~10× toward true member α; sensory distortion second-order; effects don't compose). Report `docs/extension4-pomdp-blanket.md` |
| 5 | Certainty-weighted voting (§4: "certainty-weighted Bayesian model average") | ➕✅ implemented **and evaluated** — `VotingMode::CertaintyWeighted`, weights `exp(−H(P_i))`, mixture `Σ w_i P_i / Σ w_i`; Figure 6 (`plots/figure6_certainty_weighted.png`) shows CW tracks the identity line closer than probabilistic voting, confirming the paper's prediction. Beyond-paper: the paper proposes but does not simulate this |
| 6 | Network communication structures | ✅ study run (#46, 2026-09-16, `aif-v0.14.0`) — `Topology` + `RoutedAggregator` (`topology.rs`, default build, no channel): a member-indexed row-stochastic adjacency routes member votes/distributions before any `Aggregator`; `all_to_active` is byte-identical to the bare aggregator in every mode. **Finding: topology moves recovered α only under `Deterministic` (majority) voting, and there it scales with readout size** — CONTESTED path (readout 1) 0.530 vs all-to-active 1.555 (0.34×), layered (4) 0.815, ring (16) 1.240, strictly ordered. Under `Probabilistic` α is topology-invariant (ratios 0.96–1.04) while the emitted stream moves up to 60% of steps — structural: the tally draws one member's vote and routing only reweights that draw. Under `CertaintyWeighted` routing is the exact identity for identical fixed-A members (any row-stochastic mix of identical distributions is the input); heterogeneous or learning rosters not measured. `communication.rs` stays the optional carrier for a message-passing variant (default-off feature; received messages have no decision effect). Report `docs/extension6-topology.md` |
| 7 | Game-theoretic inter-group competition | ❌ **#47** (closed as not planned) — two `GroupAgent`s facing each other; needs a `GroupCompetitionEnvironment` (`SharedBanditEnvironment` is a starting point but shares one bandit rather than pitting two blankets against each other) and payoffs encoded in each group's observation/preference model. Note the recovery pipeline assumes a stationary environment: a learning opponent is the first setting here where `recover_alpha` may not be measuring the same quantity |
| 8 | Greater-than-two-scale nesting (groups of groups) | ✅ study run (#41, 2026-08-01) — `InternalAgent for GroupAgent<S, I, VotingAgent>` (aif 0.12.0) + instrumented meta loop; **recovery is scale-free** (meta α ≈ inner α ≈ true α at every nesting shape, both fixtures; CW meta = the one systematic scale effect, ≈ +12% α). Report `docs/extension8-nesting.md` |
| 9 | Dynamically emerging Markov blankets | ❌ **#48** (closed as not planned) — `GroupAgent`'s internal-agent vector is fixed at construction. Needs dynamic add/remove plus a membership criterion (proximity/synchrony/free-energy). Two open questions: does recovered α track true member α under membership churn, or does turnover read as low precision (the ext-3 shape)? And is a self-selected group's α different from an imposed one's at matched headcount? Sharp edge is seeding — the builder derives internal streams at `s + 1 + i`, so a member joining at step *t* has no defined stream (same hazard class as the ext-8 aliasing finding) |
| 10 | Evolutionary selection (group vs individual pressure) | ❌ **#49** (closed as not planned) — the one §4 extension carrying a **directional prediction** from the paper (group-level selection → altruistic preferences; individual-level → self-oriented), so it is falsifiable rather than exploratory. Fitness surfaces already exist: `variational_free_energy()` on the replayed blanket stream (group) and via `internal_agents()` (individual), both as in `bin/extension11.rs`. ⚠ Design hazard from ext-11: group F is **intensive**, not the sum of member Fs, so the two selection regimes' fitnesses are not on a common scale — normalization is a design decision, not a detail |
| 11 | Free energy extensivity (sum of individual F vs group F) | ✅ **study run** — `crates/reproduce/src/bin/extension11.rs`, report `docs/extension11-extensivity.md`. Finding: group F is NOT the sum of individual Fs (strict extensivity fails ~1/n: F_grp intensive ~150, F_sum extensive O(n)); the group is instead ~intensive — `R_mean = F_grp/F_mean ≈ 0.98` at α=0.7 (group ≈ typical member) and ≈0.70 at α=0.3 (group F below the member mean; the blanket averages out members' exploration noise). Precision-controlled, not size-controlled |
| 12 | Continuous state-space models | ❌ **#50** (closed as not planned) — the only unbuilt extension that is a **new engine** rather than a study over the existing one: continuous generalized coordinates, gradient descent on F instead of discrete belief updating, so almost none of `agent.rs` transfers (the reusable seams are the surfaced-F contract, the EFE sign convention, and the seeding discipline). It is also the only way to learn which findings here are artifacts of the discrete encoding — every result in this document is stated over discrete factors and enumerated policies. nalgebra 0.35 is already a workspace dependency |

The paper's §4 additionally floats renormalization-group detection of Markov blankets at slower
timescales and application to systems with unknown generative models (animals, artificial systems,
organoids/"dishbrains"); these are noted for completeness but not tracked as numbered tira
extensions.

**Beyond the paper (tira additions):** coalition value layer (`coalition.rs`, Axis 2 below),
certainty-weighted voting evaluation (extension 5), seeded/reproducible group path across
**all** voting modes (`GroupAgentBuilder::seed` reseeds every internal `POMDPAgent`, so
Probabilistic, Deterministic, and CertaintyWeighted groups are all deterministic under a
builder seed), input validation with typed errors (`AifError`).

---

## Axis 2 — canonical discrete-AIF parity

`aif` reimplements the paper's MAB-POMDP slice. Scored against the canonical spec — Smith,
Friston & Whyte (2022) *J. Math. Psychol.* [10.1016/j.jmp.2021.102632](https://doi.org/10.1016/j.jmp.2021.102632)
(the equation-by-equation checklist; paper ref [61]; "Smith Eq. N" below refers to its
equation numbering — a local full-text conversion is kept outside this repository, since
the paper is CC BY-NC-ND and the DOI is the public pointer),
Parr, Pezzulo & Friston (2022) *Active
Inference* (MIT Press; ref [1]), `pymdp` (Heins et al. 2022, JOSS), and `ActiveInference.jl`
(Nehrer et al.; ref [57], the library the paper uses):

| Capability (per Smith 2022 / pymdp) | Status | Notes |
|---|---|---|
| Generative matrices A, B, C, D, E | ✅ | `agent.rs::POMDPAgent::from_model` (general) / `new` (MAB convenience) |
| Multiple hidden-state **factors** | ✅ | 0.6.0 (#12): `GenerativeModel` per-factor B/D, mean-field inference across factors, little-endian joint flattening (factor 0 fastest) |
| Multiple observation **modalities** | ✅ | 0.6.0 (#12): per-modality A/C, `act_multi`/`action_probabilities_multi`; `n_actions` decoupled from `n_states` (= Π per-factor control counts); B injectable (validated column-stochastic). `new()`/`with_params()` remain the paper's 1-factor/1-modality bandit family, numerics bit-identical |
| State inference (perception) | ✅ | mode-selected since 0.7.0 (#15): `MeanField` default (within-timestep exact Bayes / mean-field across factors) or opt-in `MarginalMessagePassing` (per-policy trajectory beliefs, Smith Eq. 23 fixed point). **Documented approximation**: the Eq. 23 fixed point is variational, not the exact forward–backward smoother (the exact posterior is not a fixed point of the update) — tests pin the exact reference, the deviation, and the true smoothing property |
| Retrospective inference (smoothing) | ✅ | MMP mode (0.7.0): later observations revise earlier-τ beliefs, strictly toward the exact posterior (tested); variational, not exact smoothing (see row above) |
| Policy inference: γ-softmax posterior → marginalize → α-softmax | ✅ | `policy_posterior` / `infer_policies`, α/γ separate (Smith Eq. 22, 28) |
| Bayesian model average over policies (X = Σ_π π·q(s\|π)) | ✅ | `bma_state_belief()` (0.7.0, MMP mode; Smith MDP.X) |
| Occam-window policy pruning | ❌ | all enumerated policies scored every step (Smith `mdp.zeta`); irrelevant at MAB scale, needed for deep-policy spaces. **No issue — deliberate**: file one if a deep-policy consumer ever makes enumeration the bottleneck |
| EFE — pragmatic value | ✅ | `efe_step` |
| EFE — state info gain (salience) | ✅ | exact MI, summed per modality; live for stochastic injectable B since 0.6.0 (zero for deterministic-B constructions — see Axis 1 §2.1) |
| EFE — novelty / parameter info gain | ✅ | 0.8.0 (#13): opt-in `use_param_info_gain` (pymdp flag/default; SPM auto-enables — documented deviation, default-off preserves numerics). A-novelty per Smith Eq. 39–40: `As′·(W s′)` added to neg-G, `W = ½(pa^{⊙−1} − pa_sums^{⊙−1})` masked to `pa > 0` (pymdp mask — structural zeros contribute nothing, no 1e-10 floor); paper's worked anchors (0.505 / 0.00505) pinned as tests. B-novelty ✅ **0.10.0** ([#21](https://github.com/sustia-llc/tira/issues/21)): opt-in `use_b_info_gain` — a **separate** flag from `use_param_info_gain` (documented divergence from pymdp's single flag, so A/B novelty toggle independently). pymdp `calc_pB_info_gain` form `W_B = ½(pb^{⊙−1} − colsum^{⊙−1})` masked to `pb > 0`, contracted against the predicted transition coincidence `s′ ⊗ s`, ½ factor per Eq. 39/40 convention (no explicit paper form — Smith §4.2, after Eq. 40). Zero-mask semantics: a deterministic B gives **exactly 0** (each nonzero entry equals its column sum); anchor 0.505 pinned as a test |
| Per-policy EFE decomposition | ✅ | `policy_efe()` → `Vec<PolicyEfe>` (0.15.0, [#57](https://github.com/sustia-llc/tira/issues/57)), index-aligned with the enumerated policy space: `neg_g` (bit-identical to the value the policy posterior softmaxes) plus its `pragmatic` / `epistemic` / `a_novelty` / `b_novelty` terms summed over the policy's steps. Rolls from the shared current belief, or under `PrecisionDynamics` from each policy's own smoothed current-node belief (the one the γ/β loop scored). Components sum to `neg_g` up to floating-point reassociation, bit-identically with both novelty flags off at depth 1 |
| Per-policy predicted states and outcomes | ✅ | `policy_predictions()` → `Vec<PolicyPrediction>` (0.16.0, [#62](https://github.com/sustia-llc/tira/issues/62)), index-aligned with `policy_efe()`: the policy's `actions`, the belief it rolls from (`start`, `[factor]`), the predicted state of each factor after each step (`states`, `[step][factor]`) and the predicted observation distribution of each modality at each step (`outcomes`, `[step][modality]`). The outcomes are the vectors `policy_efe()` scores: its `pragmatic` is `Σ_step Σ_modality outcomes · ln C` over them, with each entry of `C` floored at `1e-10` before the log. The start belief follows the rule of `policy_efe` |
| Action selection | ✅ | `act` samples the α-softmaxed marginal |
| Policy precision (γ/β) dynamics | ✅ | 0.9.0 (#14): opt-in `PrecisionDynamics { beta_prior, psi, iters }` on `AgentParams` (fixed γ = 16 stays the default). The Smith Table 2 loop `π ← σ(ln E − F − γG)`, `β ← β − (β − β₀ + G_error)/ψ`, γ = 1/β, iterated per timestep; β persists across steps, resets at `reset_window()`. Requires MMP (per-policy F); `gamma` is ignored under dynamics (γ starts at 1/β₀ — note the 1-vs-16 magnitude change). The paper's §3.2 worked example of the Table 2 update pinned as a test anchor (β→0.82165, γ→1.21706). `beta()` / `gamma_trajectory()` (MDP.wn analog) surfaced. Deterministic-B MAB ⇒ F_π constant ⇒ loop provably inert (tested — the engine analog of the paper's shallow-policy no-update, Smith §2.1) |
| Learning A (Dirichlet pA, posterior write-back) | ✅ | `update_a` at agent level; group wiring fixed in 0.8.0 (#4: builder precision plumbing + CW branch learns through the learning-aware `action_probabilities`). 0.10.1: read accessors `observation_model()` (learned A) / `pa()` (`Some` iff `learn_a`). 0.11.0: `AgentParams::initial_pa` full-count injection (structured pA at construction, `A ≡ normalize(pA)`; enables structured-A + `learn_a` agents) |
| Learning rate η / forgetting ω | ✅ | 0.8.0 (#13): `eta`/`omega` on `AgentParams` (defaults 1.0 = pre-0.8.0 bit-identical). ω applies **per step** (pymdp convention) — recovers the paper's trial-indexed Eq. 34 exactly for pD (one update/trial); pA/pB decay within-trial when ω < 1 (documented deviation from the trial-indexed form) |
| Learning B (pB), D (pD), E (pE) | ✅ | 0.8.0 (#13): Smith Eq. 34 and Eq. 37; B/E forms are pymdp/SPM conventions (§4.2 extends Eq. 37 to B and E with "Analogous update rules apply"): pB from `s_t ⊗ s_{t−1}` on the taken control, pD once per trial (MeanField: exact o₁-conditioned posterior; MMP: smoothed X₁), pE from q(π). Counts write back into A/B/D/E. MMP+learn_a construction error lifted. 0.10.1: read accessors `transition_model()` (learned B) / `state_prior()` (learned D) + `pb()` / `pd()` counts (`Some` iff the matching `learn_*`). 0.11.0: `AgentParams::initial_pb` full-count injection (`B ≡ normalize(pB)` at construction; mutually exclusive with the `initial_precision_b` scale path) |
| Temporal / policy depth | ✅ | configurable via `with_params` — full multi-step policy enumeration (Smith's deep-V planning), not single-step U (experiments run depth 1 — see Axis 1) |
| Input validation | ✅ | `AifError::{InvalidProbability, InvalidDistribution, InvalidLength, InvalidAction}` (`InvalidLength` carries `{expected, got}` for length/dimension mismatches; `InvalidAction` retained for genuine out-of-range action/vote values) |
| Variational free energy F accessor | ✅ | `variational_free_energy()` (0.7.0, #16): MeanField = one-step `−ln p(o_t)` (exact single-factor; mean-field-prior approximation multi-factor); MMP = window F (Eq. 11/19). `policy_free_energies()`: **genuinely per-policy since 0.9.0 under precision dynamics** (per-policy windows spanning observed + future τ; F sums observed τ only per Eq. 19/20, policy-dependent via backward messages from policy-specific futures — varies iff the controlled B is column-varying/non-rank-1; rank-1 controlled B (deterministic MAB, uniform slip) ⇒ B† uniform ⇒ policy-constant, while column-varying deterministic B suffices — the ext-2b rank-1 law, `reproduce/tests/ext2b_phase0.rs`); identical across policies under plain MMP (shared observed-only window, the 0.7.0 behavior, unchanged) |
| Free energy of parameters (Fa/Fb/Fd) | ✅ | 0.8.0 (#13): `parameter_free_energies()` → `ParameterFreeEnergies` — per-column Dirichlet KL(current ‖ trial-start) per Smith Table 3 (MDP.Fa/Fb/Fd/Fe); positive KL surfaced (SPM stores the negation — documented). Live mid-trial; trial boundary = `reset_window()` |

### Verdict

`aif` is a **correct discrete-AIF core with a general generative model** (since 0.6.0: multi-factor
states, multi-modality observations, injectable B, decoupled actions) — verified against the paper's
own conventions (α/γ separation, B×belief direction, EFE sign chain, replay consistency, MAB
numerics bit-identical through the generalization) — **plus** multi-scale group composition and a
coalition value layer that the reference implementations do not have. **The parity roadmap is
complete as of 0.9.0**: generalized generative model (0.6.0, #12), trajectory message passing + F
(0.7.0, #15/#16), full learning + novelty (0.8.0, #13/#4), and precision dynamics (0.9.0, #14).
Remaining ❌ rows split two ways, each documented in place. On **Axis 2** (canonical-AIF parity)
they are deliberate scope choices with no issue filed — Occam-window pruning (irrelevant at MAB
scale) and Appendix Fig A1 (a diagnostic plot). On **Axis 1** (extension coverage) the four
unbuilt extensions each have an issue, closed as not planned: #47 (ext-7) · #48 (ext-9) · #49 (ext-10) · #50 (ext-12);
ext-6 shipped in 0.14.0 (#46). B-novelty (transition-model parameter info gain) shipped in 0.10.0 (#21,
pymdp `calc_pB_info_gain` form — the paper gives no explicit B form).

### Roadmap to "full backend" (priority order)

1. ~~**Generalize the generative model** — injectable B, multi-factor states, multi-modality
   observations, decouple `n_actions` from `n_states`.~~ ✅ **Shipped in 0.6.0**
   (`GenerativeModel`/`from_model`; epistemic term live for stochastic B).
   ([#12](https://github.com/sustia-llc/tira/issues/12))
2. ~~**Full learning** — pB/pD/pE alongside pA (Smith Eq. 34 and Eq. 37, with η/ω); wire learning into the
   group path; add the novelty EFE term (Smith Eq. 38–40) so learning is drivable.~~
   ✅ **Shipped in 0.8.0** (learning surface + A-novelty + Fa/Fb/Fd/Fe + group wiring +
   learning replay). B-novelty followed in 0.10.0 ([#21](https://github.com/sustia-llc/tira/issues/21),
   pymdp `calc_pB_info_gain` form, opt-in `use_b_info_gain`).
   ([#13](https://github.com/sustia-llc/tira/issues/13),
   group wiring in [#4](https://github.com/sustia-llc/tira/issues/4))
3. ~~**Precision dynamics** (γ/β updates; Smith Table 2 loop).~~ ✅ **Shipped in 0.9.0**
   (opt-in `PrecisionDynamics`; per-policy future-τ MMP windows; §3.2 worked-example anchor test).
   ([#14](https://github.com/sustia-llc/tira/issues/14))
4. ~~**General state inference** (fixed-point / marginal message passing, Smith Eq. 23–26) for
   non-deterministic B.~~ ✅ **Shipped in 0.7.0** (opt-in `StateInference::MarginalMessagePassing`;
   variational, not exact smoothing — documented + test-enforced).
   ([#15](https://github.com/sustia-llc/tira/issues/15))
5. ~~**Surface F** (Eq. 1 accessor; Smith Eq. 1/11/19).~~ ✅ **Shipped in 0.7.0**
   (`variational_free_energy()` / `policy_free_energies()`; extension 11 unlocked).
   ([#16](https://github.com/sustia-llc/tira/issues/16))

**Dependency order** (the list above is priority order; the Smith math implies this build order):
**#12 → (#15 + #16 together) → #13 → #14.** Per-policy F is a *byproduct* of the
message-passing fixed point (Smith Eq. 19), so #15 and #16 pair naturally; the γ/β loop (#14)
consumes F (`π ← σ(ln E − F − γG)`), so it comes last and only matters with deep policies; the
novelty term (#13) is built from Dirichlet concentrations and pB presupposes injectable B, so
learning follows #12. #12 is foundational — it is what makes the ambiguity, salience, and
novelty terms non-trivial at all.

Both this parity roadmap (#12–#16) and engineering debt are tracked as
[GitHub issues](https://github.com/sustia-llc/tira/issues); the numbered research extensions
above are doc-tracked until picked up.

---

## Coalition formation (the AIF strategy surface)

`crates/aif/src/coalition.rs` packages the engine as a **coalition-formation value primitive** for
downstream multi-agent runtimes:

- **`competence_efe(c, params) -> Result<f64, AifError>`** — the supported bridge. Maps a scalar
  competence/coverage `c ∈ [0, 1]` to an observation precision `p = 0.5 + (max_precision − 0.5)·c`,
  builds a minimal 2-state/2-observation POMDP, and returns its expected free energy `G`
  (**lower = better**; wrap `−G` where higher-is-better is expected). `ObsPrecisionParams`
  configures `max_precision`, `success_preference`, and `alpha`. This is how a downstream coalition
  runtime scores "how good would this coalition be at the task?" as an active-inference quantity —
  the AIF arm in its A/B evaluation against a categorical (magnitude-based) strategy.
- **Belief structures** — `TrustBeliefs` (EMA-updated per-agent trust), `CompatibilityBeliefs`
  (symmetric pairwise), `CoalitionHistory` (membership-keyed performance), combined by
  `belief_weighted_preference()` into the 2-element preference prior.
- **`CoalitionEvaluator`** — **removed in 0.6.0** (issue #1). The earlier per-agent join/leave
  primitive's observation model was membership-blind: membership could only shift *preferences*,
  which a discriminative observation model routes around, while preference **sharpness** inflated
  join decisions. `competence_efe` avoids both problems by making membership vary the observation
  model. Prefer it.

Note for consumers: at the default `transition_noise = 0.0`, `G` from `competence_efe` is purely
pragmatic (deterministic B ⇒ zero info gain) and byte-identical to pre-0.6.0. Setting
`transition_noise ∈ (0, 0.5)` makes the info-gain term live, but net `G` **rises** with noise over
most of the competence range (the pragmatic term blurs faster than info gain credits) — competence
monotonicity is preserved, so within-arm *ranking* is stable. Default anchors:
`G(0) = 1.204, G(0.5) = 0.710, G(1) = 0.215` (the `0.511/0.121/0.017` figures in older koalisi
notes are stale v0.4.0-era measurements).
