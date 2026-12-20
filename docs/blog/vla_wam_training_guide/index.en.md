> **What this covers**: a training-side map of how a VLA (vision-language-action model) or WAM (world action model) goes from scratch to deployment. For each stage: what data it uses, how that data is processed, how precise it must be, what the stage produces and how to accept it. Then the full data path from raw capture into the model and from model output to the actuators; the RSI (recursive self-improvement) loop that wraps training; and a comparison of the attention structure and per-stage trained and frozen parts of π0.5, π1, GR00T N1.5–N1.7, GR00T 2 and Motus2, plus the approaches of two companies, Genesis AI and Liqing (厘清智能).
>
> **Caveats**: numbers given per stage are common industry magnitudes and design targets, not measurements from a specific paper. Paper numbers are quoted only where checked (see 10.4). Sections 14–16 state their sources and reliability at the top; company figures are company-reported or press-reported.

---

## 1. Overview

| Stage | Goal | Main data | Scale | Precision | Output |
|---|---|---|---|---|---|
| 0 Vision-language base | Understand images and language | Web image-text, video | Billions of image-text pairs | Low | General VLM |
| 1 Embodied understanding | Space, objects, task decomposition | Embodied QA, grounding and pointing, labeled egocentric video | Millions of samples | Medium (labels correct) | Embodied VLM, usable as planner |
| 2 Action pre-training | General action prior | Egocentric video with hand tracks, unlabeled video, cross-embodiment robot data, simulation | Tens of thousands of hours | Loose (tolerates cm-level noise) | Action base model, not deployable yet |
| 3 Aligned mid-training | Ground the prior on your own robot | Aligned human capture (gloves, UMI), own multi-task robot data | Tens to hundreds of hours | High (mm to cm, sync ≤ 10 ms) | Embodiment base model, adapts with few demos |
| 4 Task post-training | Make specific tasks work | Teleop and UMI demos per task | Tens to hundreds of episodes per task | Highest (robot-native, latency aligned) | Deployable task policy |
| 5 RL and continual improvement | Success rate, robustness, speed | Real-robot rollouts, human takeovers, sim RL | Keeps growing | Reliable success and failure labels, trustworthy value estimates | Higher success, self-recovery after failure |
| 6 Deployment optimization | Real-time inference | A little calibration data | Small | Outputs match the original model | Quantized or distilled on-device model |
| RSI loop | Provable improvement round after round | Rollouts with six-part evidence, plus targeted correction data | Per-round budget | Data exposure isolation, paired comparison, gates frozen in advance | A new version that does not regress, is reproducible and can be rolled back |

**Rule of thumb**: the later the stage, the less data and the higher the precision and consistency it needs. Early stages trade scale for priors; later stages trade precision for success rate.

---

## 2. Stage 0: vision-language base

- **Data**: web image-text pairs, interleaved documents, video captions, OCR, general QA.
- **Processing**: deduplication, filtering low-quality and unsafe content, resolution normalization, tokenization.
- **Precision**: image and text must roughly match; high noise tolerance.
- **Output**: a general VLM that can describe images and answer questions but does not understand robot spatial relations or actions.
- **Practice**: teams usually do not train this themselves and pick an open VLM (Qwen-VL, PaliGemma, Eagle and similar) as the backbone.

## 3. Stage 1: embodied understanding fine-tuning

- **Data**:
  - Spatial QA: left and right, front and back, near and far, whether something fits.
  - Grounding and pointing: boxes around objects, grasp and place points.
  - Affordances: where the handle is, where an object can be grasped.
  - Task decomposition: turning "clear the table" into a sequence of subtasks.
  - Success judgment: is this step done.
  - Egocentric video clips with narration or human descriptions, and language labels on robot data.
- **Processing**: unify into "image or video plus question, answer as text, coordinates or subtask list"; normalize coordinates to 0–1 or use discrete tokens; tag the camera in multi-view data.
- **Precision**: correct semantics; box and point error within a few to a dozen pixels; subtask boundary timestamps within 0.5 s.
- **Output**: an embodied VLM that can serve as a high-level planner (subtasks, target objects, points) and as the basis of success detectors and reward models. It is also the VLA backbone: the better its spatial understanding, the faster actions are learned.
- **Acceptance**: embodied QA and grounding benchmark scores, subtask decomposition accuracy, success-judgment accuracy.

## 4. Stage 2: action pre-training

### 4.1 Data

| Data | Source of action labels | What it teaches |
|---|---|---|
| Egocentric video with 3D hand tracks | SLAM for head pose, hand tracking for wrist and fingers | Where hands reach, how they approach objects, bimanual coordination, hand shape and grasp type |
| Unlabeled video | Latent actions, or inverse-dynamics pseudo-labels | Correspondence between visual change and action, task progress |
| Cross-embodiment robot data | Native joint and end-effector actions | Real robot action distributions and physical constraints |
| Simulation | Exact ground truth | Basic skills under wide variation, long-tail initial states |
| Generated video (optional) | Inverse-dynamics pseudo-labels | More scene and object diversity |

### 4.2 Processing

1. **Unified action representation**: arm actions as frame-to-frame relative end-effector motion `ΔT^t = (T^0)⁻¹ · T^t` [delta T superscript t equals the inverse of T superscript 0 times T superscript t], or future trajectories in the current camera frame; end effector as gripper opening or retargeted finger joints. Different embodiments use a unified action space with an embodiment mask, or small embodiment-specific MLPs at input and output.
2. **Retargeting**: human hand keypoints to robot hand joints by per-frame optimization with joint limits, warm-started from the previous frame, followed by temporal filtering.
3. **Resampling and chunking**: resample to 10–30 Hz; action chunk length H of 16–50 steps; require `k · Δt > T_inf` [k times delta t greater than inference time T sub inf], or the action stream breaks at deployment.
4. **Normalization**: compute statistics and z-score separately per embodiment and per data source. Never pool human and robot statistics.
5. **Quality filtering**: drop clips with low tracking confidence, lost SLAM, dropped frames or long occlusion; drop clips outside the robot's reachable workspace or joint limits; weight sampling by a quality score.
6. **Vision**: resize to around 224 or 256; optionally mask human hands and robot arms; keep camera intrinsics as metadata.
7. **Language**: one task instruction per clip; generate missing ones with a VLM and spot-check them.

### 4.3 Precision

| Item | Target |
|---|---|
| Wrist position | cm-level is acceptable; watch for systematic bias more than random noise |
| Wrist rotation | ≤ 5° |
| Finger joints | Noise within about ten degrees after retargeting is tolerable |
| Time sync | Video to pose ≤ 30 ms |
| Scale | SLAM scale must be correct; drop or correct monocular data without scale |

### 4.4 Output and acceptance

- **Output**: an action base model that produces plausible action trends from images and instructions, but cannot be deployed directly on the robot.
- **Acceptance**: held-out MSE of wrist and hand actions and its scaling curve with data volume (EgoScale reports a log-linear trend); periodically few-shot post-train a checkpoint and test on the real robot to confirm that offline loss tracks real performance.

## 5. Stage 3: aligned mid-training

### 5.1 Data

- **Aligned human capture**: glove plus tracker, or UMI and DexUMI. Camera model, viewpoint and intrinsics match the robot; scenes are laid out like the robot's workspace.
- **Own multi-task robot data**: teleoperated play data covering many sub-skills; not every episode has to be a complete task.
- **Mix**: mostly aligned human data with a little robot data (EgoScale: about 50 h of human data plus 4 h of robot data across 344 tasks).

### 5.2 Processing

1. Switch to the robot-native action space: end effector in the robot base or torso frame plus the flange-to-TCP offset; fingers in the robot hand's URDF joints.
2. Add proprioception (joint angles, gripper opening, end-effector pose). Human data uses a placeholder token or a state back-computed from retargeting.
3. Calibration: camera intrinsics, hand-eye extrinsics and tracker-to-camera extrinsics per batch of devices; calibrate the correspondence between exoskeleton or glove and robot hand.
4. Sync: one clock; record per-stream capture timestamps and transport latency.
5. Replay check: replay a sample of human-data actions open-loop on the real robot; check reachability, self-collision and contact consistency; re-check calibration for failing batches.

### 5.3 Precision

| Item | Target |
|---|---|
| Wrist or end-effector position | ≤ 1 cm, mm-level for fine tasks |
| Wrist rotation | 1°–2° |
| Finger joints | 0.5°–2° (exoskeleton encoders do better) |
| Time sync | ≤ 5–10 ms |
| Camera extrinsics | Reprojection error ≤ 1 pixel |
| Camera consistency | Same model, FOV and mounting pose as the robot |

### 5.4 Training, output, acceptance

- **Training**: usually freeze the VLM backbone and train only the vision encoder, the action expert and the embodiment adapters, so stage 1 language and spatial skills are not washed out.
- **Output**: an embodiment base model that already has many sub-skills (pick, place, push, open drawers, fold); new tasks adapt with tens of demos or even one.
- **Acceptance**: real-robot success after few-shot post-training on tasks unseen in mid-training; the gap with and without mid-training.

## 6. Stage 4: task post-training

### 6.1 Data

- Main: teleoperated demos of the target task, usually 20–100, a few hundred for hard tasks.
- Supplement: UMI data (actions are aligned, so it can be mixed in directly).
- Cover the deployment distribution: object positions, instances, lighting, backgrounds.

### 6.2 Processing

1. Keep only successful episodes; store failures separately for stage 5 and RSI.
2. Trim idle segments at the start and end; drop hesitation, backtracking and repeated adjustment, or label them as correction segments.
3. Strategy consistency: use one way of doing a task where possible, or the model learns the average of several.
4. Split long tasks into subtasks with instructions to connect to the high-level planner.
5. Latency compensation: record teleop link latency and align action and observation to the same instant, or the model learns lagged actions.
6. Split train and test by scene, not by random frames.

### 6.3 Precision

| Item | Requirement |
|---|---|
| Actions | Robot-native joint or end-effector commands, identical to the deployed control interface |
| Control rate | Same as deployment, e.g. joint targets at 100–200 Hz and action chunks at 10–30 Hz |
| Observations | Same exposure, resolution and cropping as deployment |
| Sync | ≤ 5 ms |
| Labels | Clear success and failure, accurate subtask boundaries |

### 6.4 Output and acceptance

- **Output**: a deployable task policy.
- **Acceptance**: real-robot success rate (at least tens of trials per condition), mean completion time, human takeover rate, failure-type distribution; generalization tests on new objects, positions, lighting and backgrounds.

## 7. Stage 5: RL and continual improvement

- **Data**: full real-robot episodes (successes and failures); human takeover segments (the DAgger and HG-DAgger idea); sim RL trajectories; success detectors, value models and human scores.
- **Processing**:
  1. Label each episode with success or failure, failure cause and time.
  2. Mark takeover segments with context before and after.
  3. Estimate per-step advantage with a value model; up-weight good actions and down-weight bad ones (RECAP in π\*0.6 is in this family).
  4. Domain-randomize sim data and correct sim parameters with a little real data.
- **Precision**: reliable success and failure labels with human spot checks of automatic judgments; a value model that correlates with real success, otherwise prefer human labels; accurate takeover timestamps, or the wrong actions just before a takeover become positives.
- **Output**: higher success, self-recovery (regrasp, re-pose), faster and smoother motion, a data flywheel.
- **Acceptance**: success, takeover rate and completion time before and after each iteration, and recovery rate under unseen disturbances.

## 8. Stage 6: deployment optimization

- **Processing**: quantization (FP8, INT8), distillation to a smaller model, fewer diffusion or flow sampling steps, KV caching; decouple action-chunk output from low-level interpolation and control.
- **Precision**: action error and real-robot success on the same test set must not drop noticeably; measure backbone latency, action-head latency and end-to-end latency separately.
- **Output**: an on-device model that runs in real time and keeps `k · Δt > T_inf` [k times delta t greater than T sub inf] so chunks never run dry.

---

## 9. The RSI loop

### 9.1 Where it sits

RSI (recursive self-improvement) is not another training stage after stage 6. It is an **outer iteration loop around stages 4 and 5**: each round runs the current version, finds the earliest failing link, changes one component, and promotes the candidate only if it passes gates written down in advance.

| | Stage 5 RL | RSI loop |
|---|---|---|
| What is optimized | Policy weights | The whole system: weights, planner, prompts, skill library, controller, data recipe |
| Signal | Reward and value | Evidence chain plus failure attribution |
| Who decides it got better | Training metrics | A harness, using frozen gates and paired comparison |
| Output | A better policy | A new version that provably does not regress, is reproducible and can be rolled back |

RL can be one way to generate candidates inside RSI. Roles: the harness owns the process, the evidence and the gates; a large model only attributes failures and proposes changes; the WAM produces actions and can pre-screen candidates with imagined rollouts, but imagined results are never acceptance evidence.

### 9.2 Eight steps per round

| Step | Data | Processing | Precision | Output |
|---|---|---|---|---|
| 0 Freeze parent and evaluation contract | Split data into development, validation and sealed acceptance sets | Freeze the whole parent; replay fixed inputs after a cold load | Write the gates first: main metric, minimum gain, allowed loss on must-keep tasks, intervention budget, stop rule | Data allocation table, gate contract |
| 1 Collect rollouts and evidence | Sim and real rollouts of the current version | Log six parts per episode: observation, subgoal, proposed action, accepted command, measured state, score; log the executed offset in each chunk | 100% evidence completeness; measurable events per stage; independent episodes and retries counted separately | Evidence store |
| 2 Failure attribution | Evidence store | Rules keep a per-stage ledger; the model walks the chain to the earliest divergence and attaches a falsifiable experiment | Conclusions cite evidence IDs; mark "insufficient for causal attribution" when evidence is thin | Earliest failing link and a control experiment |
| 3 Decide what to change | Attribution result | One component per candidate; 2×2 controls when two components change | One component per candidate | Change proposal |
| 4 Design and collect correction data | Mostly frequent or costly failures, plus near-successes and already solved cases | Define the sampling unit, deduplicate and group, hold out validation before labeling; use labels by source | As in stage 4: robot-native actions, sync ≤ 5 ms; accurate takeover timestamps; compare with uniform sampling at the same budget | Correction dataset |
| 5 Generate candidates | Correction data | Fine-tune or change prompts and skills; at least one retention mechanism (restart from base, weight interpolation, frozen backbone with LoRA, co-training with demos) | Reloaded artifacts give identical outputs; data recipe hash bound to the code commit; loss is not success | Candidate version |
| 6 Staged validation | Validation set | WAM pre-screen → simulation (RoboTwin and similar) → recorded replay → controlled real robot with double-blind paired A/B | WAM only ranks candidates relative to each other, after its correlation is calibrated; full four-cell pairing; report must-keep losses | Paired gain and must-keep losses |
| 7 Promote and freeze | Sealed acceptance set | Decide by the gates; keep the parent if a must-keep task regresses; freeze the whole package | Once acceptance results are used for tuning they become development data; compare against a one-shot collection baseline at equal budget | Reproducible new version, per-round curves |

Stage ledger: for strictly nested stages `P_total = ∏ pᵢ` [P sub total equals the product of conditional stage pass rates p sub i]. After an upstream fix, more hard cases reach downstream stages, so a downstream conditional pass rate can fall while end-to-end success rises; do not blame the downstream stage for that.

### 9.3 Which training stage a finding sends you back to

| Finding | What to change | Back to |
|---|---|---|
| Execution or scoring bug (controller, timing, scorer) | Fix the code | No training |
| Wrong subgoal or task decomposition | Prompts, planner, skill library | Stage 1 |
| One task lacks action skill | Correction data | Stage 4 |
| Cannot recover after failure | Takeover and recovery data, or RL | Stage 5 |
| A skill missing across many tasks | Multi-task aligned data | Stage 3 |
| Inference latency breaks the action stream | Inference and chunk configuration | Stage 6 |

Stage 2 pre-training is usually not touched in an RSI round; it is too expensive and is redone only for major versions.

Use correction labels according to their source:

| Evidence | Use |
|---|---|
| Expert query on the same observation | Imitation target |
| Operator takeover segment | Recovery imitation from the continuous expert window, keeping the intervention start and hand-back points |
| Failure clip with an outcome but no target action | Train outcome estimators only; never behavior-clone it directly |
| WAM-imagined transition | Mark as synthetic; check contact-related parts against real data |

---

## 10. Human data: UMI, egocentric video with hand tracks, unlabeled egocentric video

### 10.1 How they differ

| Aspect | UMI (incl. DexUMI) | Egocentric with hand tracks | Unlabeled egocentric |
|---|---|---|---|
| End effector | Same gripper as the robot, or an exoskeleton matching the robot hand | Human hand | Human hand |
| Camera | Wrist fisheye, same model and mount as the robot | Head-mounted | Head-mounted |
| Action source | Wrist SLAM for 6D pose; markers or encoders for gripper or fingers | SLAM for head pose, hand tracking for wrist and fingers | None |
| Directly executable | Nearly, up to calibration and latency | No: needs retargeting, has noise and scale gaps | No |
| Grasp and contact | Real gripper opening; contact happens on the same end effector | Hand shape only, no gripper state or force | None |
| Scale | Hundreds of hours | Up to tens of thousands of hours | Largest |

### 10.2 What they teach and in which stage

| Stage | UMI | Egocentric with hand tracks | Unlabeled egocentric |
|---|---|---|---|
| 1 Embodied understanding | Rarely | Task segmentation, affordances | Task segmentation, narration, success judgment |
| 2 Action pre-training | Can be mixed in at scale | **Main**: wrist and hand action prior (EgoScale stage I) | Latent actions, video prediction, representation learning |
| 3 Aligned mid-training | **One of the main sources** | Only viewpoint-aligned high-quality data (EgoScale stage II) | Not used |
| 4 Task post-training | Usable directly as task data | Usually not; a few aligned demos can fill in for one-shot | Not used |
| Co-training | Same format as robot data, mixed directly | EgoMimic: shared trunk, shared pose head, joint head supervised by robot data only | Not used |

- **UMI teaches executable low-level actions**: action chunks of relative end-effector pose plus gripper opening, grasp timing and slowing down before contact; DexUMI reaches finger-joint level. The original UMI trained a Diffusion Policy directly and showed, on gripper tasks, deployment to different arms without robot data; new embodiments, dexterous hands or whole-body tasks still need alignment and a little robot data.
- **Egocentric data with hand tracks teaches action priors and task structure**: wrist motion priors, hand action priors (EgoScale shows log-linear gains with data volume), high-level trajectory plans (MimicPlay: human data trains a high-level latent plan, robot data the low level), task segmentation and affordances. It does not teach precise end-effector position, gripper timing, force or contact.

### 10.3 Uses of unlabeled egocentric video

| Route | How | What it gives | Examples |
|---|---|---|---|
| Visual representation pre-training | Contrastive, masked reconstruction, temporal alignment | Encoders that understand hand-object interaction; more stable few-shot imitation | R3M, VC-1, MVP |
| Latent actions | Infer latent actions between neighboring frames, pre-train on them, map to real actions with a little robot data | Action-level pre-training without labels, across embodiments | LAPA, UniVLA; GR00T N1 |
| Video prediction and world models | Predict future frames given an instruction | Task-progress and physics priors, video plans, the world-model part of a WAM | GR-1, GR-2 |
| Inverse-dynamics pseudo-labels | Train an inverse-dynamics model on a little robot data, label video with pseudo-actions | Turns unlabeled video into roughly labeled data | The VPT idea; DreamGen |
| Object point tracks | Track points on objects only | How objects should move, insensitive to embodiment differences | ATM, Track2Act, Im2Flow2Act |
| Task structure, reward, affordance | Subtask segmentation, value functions, grasp points | High-level planners, success detectors, RL rewards | VIP, LIV, VRB |

Limits: no supervision on action precision; less efficient transfer than data with hand labels; actions cannot be moved into the current camera frame, so the viewpoint gap is left to the model.

### 10.4 Checked paper numbers

- **EgoMimic** (arXiv 2410.24221): 2 h of robot data plus 1 h of human data scores 128, ACT with 3 h of robot data scores 74; one hour of human data gives about 1,400 demos versus about 135 for robot data; removing separate normalization drops the score from 128 to 79.
- **EgoScale** (arXiv 2602.16710): 20,854 h of pre-training data; mid-training on about 50 h of human data plus 4 h of robot data; average real-robot completion rises from 0.30 at 1k h to 0.71 at 20k h; one-shot shirt folding 0.88 and bottle-cap unscrewing 0.55; average success 54% higher than without pre-training.

---

## 11. Offline preprocessing pipeline

From device recordings on disk to data a trainer can read, in seven steps.

### 11.1 Flow

```
Raw capture (camera video, joint and end-effector logs, gloves or trackers, hand tracking, audio)
   │
   ▼
① Ingest and segment: cut into episodes, write episode metadata (embodiment, task, scene, operator, device serial, calibration version)
   │
   ▼
② Time sync: one clock, align streams by timestamp, interpolate to a common rate, record per-stream latency
   │
   ▼
③ Calibration and frames: undistort with intrinsics (or keep distortion parameters), apply extrinsics, move to the agreed frames
   │
   ▼
④ Action construction: absolute to relative, retargeting, gripper or finger mapping, dimension padding and masks
   │
   ▼
⑤ Quality filtering and labeling: drop bad clips; success and failure, subtasks, instructions, quality score
   │
   ▼
⑥ Statistics and normalization: per embodiment and source, mean, variance and quantiles, written to a stats file
   │
   ▼
⑦ Packing and indexing: one format (LeRobot-style: video shards plus Parquet), indexes and a data recipe
```

### 11.2 Notes per step

| Step | What | Output | Common pitfall |
|---|---|---|---|
| ① Ingest and segment | Cut episodes at task start and end; record metadata | Episode list and metadata table | Missing metadata makes it impossible to trace by device or calibration version later |
| ② Time sync | Hardware timestamps or PTP; interpolate low-rate signals and downsample high-rate ones to a common rate (e.g. 30 Hz); record latency | Aligned multi-stream series | Using receive time instead of capture time, which lags actions |
| ③ Calibration and frames | Intrinsics, hand-eye and tracker extrinsics; move to base, torso or current camera frame; keep optical and mechanical frames apart | Poses in unified frames | Mixing camera_link and the optical frame, wrong axes |
| ④ Action construction | Relative actions `ΔT^t = (T^0)⁻¹ · T^t` [delta T superscript t equals the inverse of T superscript 0 times T superscript t]; rotations as 6D or axis-angle; retarget human hands to robot joints; pad to a unified action space with masks | Action sequences and masks | Quaternion sign flips, Euler gimbal lock, retargeting past joint limits |
| ⑤ Filtering and labeling | Drop dropped frames, lost SLAM, low-confidence tracking, long idle and out-of-limit clips; label outcome, subtask boundaries, instructions; quality score | Clean data and labels | Failure episodes leaking into behavior-cloning data |
| ⑥ Statistics and normalization | Per embodiment and per source, mean and variance (or 1st and 99th percentiles); one stats file shared by training and deployment | Normalization stats file | Pooling human and robot stats; deploying with a different stats file |
| ⑦ Packing and indexing | Encode video in shards, low-dimensional data in Parquet; index by task, embodiment and quality; version the data recipe (per-source sampling weights) separately | Trainable dataset and recipe hash | Re-encoding video changes image quality relative to the deployed camera |

### 11.3 Normalization

- z-score: `x̂ = (x − μ) / σ` [x hat equals x minus mu, divided by sigma]
- Quantile scaling to −1..1: `x̂ = 2 · (x − q₀₁) / (q₉₉ − q₀₁) − 1` [x hat equals 2 times x minus q one, over q ninety-nine minus q one, minus 1], then clip to −1..1; more robust to outliers.
- Gripper opening is usually scaled to 0..1 rather than z-scored.
- The stats file ships with the model weights; de-normalization at deployment must use the same file.

---

## 12. Data flow inside the model

### 12.1 Training: from sample to loss

```
Sample by data recipe (pick episode and time t by source weight)
   │
   ▼
Window: observation o_t (multi-view images, proprioception), language l, future action chunk a_{t:t+H}
   │
   ├─ Images: decode → resize or crop to ~224 → augment (random crop, color jitter) → pixel normalization
   │          → vision encoder (ViT patches) → tens to hundreds of visual tokens per view → optional token compression
   │
   ├─ Language: tokenize → text tokens
   │
   ├─ Proprioception: normalize → embodiment-specific MLP → state token (learnable placeholder for human data)
   │
   ▼
VLM backbone: concatenate visual and text tokens, Transformer forward → vision-language features c
   │
   ▼
Action head (one of three common forms)
   ├─ Discrete tokens: bin each action dimension (e.g. 256 bins), predict autoregressively as text, cross-entropy
   ├─ Compressed tokens: DCT plus BPE over the chunk (FAST-style), predict autoregressively
   └─ Continuous generation: flow matching or diffusion DiT action expert conditioned on c
   │
   ▼
Loss only on valid action dimensions and time steps (action mask, padding mask), summed across sources by weight
```

Flow-matching objective for continuous generation:

- Sample noise ε and time τ and build `a_τ = τ · a + (1 − τ) · ε` [a sub tau equals tau times a, plus 1 minus tau times epsilon].
- The network predicts a velocity field with target `v = a − ε` [v equals a minus epsilon].
- Loss: `L = ‖v_θ(a_τ, τ, c) − (a − ε)‖²` [L equals the squared norm of v sub theta minus a minus epsilon].

Handling many embodiments and sources:

| Problem | Handling |
|---|---|
| Different action dimensions | Pad to a common maximum with an action mask; loss on valid dimensions only |
| Different camera counts | Empty tokens with masks for missing views, or random view dropout as augmentation |
| Missing proprioception (human data) | Learnable placeholder token |
| Kinematic differences | Embodiment-specific MLPs at input and output, shared trunk |
| Very different source sizes | Sample by recipe weight, not by raw hours |
| Different supervision for human and robot | Shared head supervises shared parts (e.g. end-effector pose); joint head supervised by robot data only |

### 12.2 Inference: from camera to actuator

```
Camera frames and proprioception (timestamped)
   │
   ▼
Same preprocessing as training: same resize, crop, pixel normalization; same stats for proprioception
   │
   ▼
VLM backbone forward (language and static parts can be cached)
   │
   ▼
Action head generates a chunk: flow or diffusion integrates from noise for a few steps (often 4–10); discrete tokens decode autoregressively
   │
   ▼
De-normalize (same stats file) → relative to absolute targets (add the current end-effector or joint state)
   │
   ▼
Chunk scheduling: skip steps that expired during inference; time-weighted blending where old and new chunks overlap
   │
   ▼
Safety layer: joint limits, velocity and acceleration limits, workspace constraints, collision checks, torque caps
   │
   ▼
Interpolate to control rate (joint space, e.g. 100–200 Hz) → low-level controller (impedance or position, ~1 kHz) → actuators
```

What must match training at inference:

| Item | Must match |
|---|---|
| Image preprocessing | Resolution, crop region, color space, camera order |
| Normalization stats | The same file, released with the model version |
| Action definition | Relative or absolute, frame, rotation representation, gripper direction |
| Timing | Chunk step and control rate, latency compensation |
| Model artifact | Weights, config, stats file and code commit packaged together with a hash check |

---

## 13. Precision by stage, and how WAMs differ

| Aspect | Stage 2 action pre-training | Stage 3 aligned mid-training | Stage 4 task post-training |
|---|---|---|---|
| Position precision | cm-level | 1 cm to mm-level | Robot-native |
| Time sync | ≤ 30 ms | ≤ 5–10 ms | ≤ 5 ms plus latency compensation |
| Camera consistency | Not required | Same model, viewpoint and intrinsics | Identical to deployment |
| Action space | Unified relative actions | Robot frames | Deployed control interface |
| Data volume | Tens of thousands of hours | Tens to hundreds of hours | Tens to hundreds of episodes per task |
| Main risk | Noise, wrong scale | Calibration errors | Inconsistent strategies, latency misalignment |

**WAM route**: stage 2 predicts future frames or latent states together with actions. Unlabeled video matters more because video prediction needs no action labels; video must have a stable frame rate, continuous time and no cuts. Besides actions, the model can imagine, which helps planning, evaluating action consequences, serving as a simulator for RL and pre-screening candidates in RSI. The cost is heavier training and inference; at deployment, consider keeping only the action head.

---

## 14. Model comparison: attention structure, trained and frozen parts, data recipes

> Sources: π0.5 from the arXiv paper; π1 from the official technical report (December 2026, body pages 1–19, no appendix); GR00T N1.6 and N1.7 from NVIDIA pages and the Isaac-GR00T README; GR00T 2 from the NVIDIA project page and a Japanese write-up (the whitepaper PDF could not be read); Motus2 from the arXiv v2 body, where items marked "(summary)" come from a tool-generated summary of the later part and should be checked against the PDF; the original Motus from its arXiv paper. Anything the sources do not state is marked "not disclosed".

### 14.1 The core point

How attention is wired and what is frozen at each stage directly shape each model's data recipe. They decide three things:

1. which parameters each kind of data sends gradients to;
2. whether data missing a modality (no actions, no proprioception) can still be used;
3. whether action training washes out the VLM's language and spatial skills.

It is not the only cause: the training objective (discrete or continuous), model size and the data a team has also matter.

### 14.2 Structure

| Aspect | π0.5 | π1 | GR00T N1.5 | GR00T N1.6 | GR00T N1.7 | GR00T 2 | Motus2 |
|---|---|---|---|---|---|---|---|
| Type | VLA | Action-native VLA with video prediction during training | Dual-system VLA | Dual-system VLA | Dual-system VLA | WAM | Shared-weight WAM with policy, simulator and evaluator interfaces |
| Backbone init | Web-pretrained VLM (PaliGemma family) | Qwen3 8B text-only LLM; ViT-g/16 trained from scratch | Eagle VLM | NVIDIA internal 2B VLM | Cosmos-Reason2-2B (Qwen3-VL architecture) | Pretrained video diffusion model (unnamed) | Video diffusion foundation model (summary: Wan 2.2-TI2V-5B) |
| Action module | Action expert added in post-training (random init) | Generation expert (from scratch, flow matching over action chunks and future video latents) plus value expert | 16-layer DiT, 4-layer adapter after the VLM | 32-layer DiT, adapter removed | README: DiT reduced from 32 to 16 layers (an NVIDIA overview page still says 32; README taken as authoritative) | One DiT jointly denoises future video latents and actions, plus small per-embodiment modules | One network with joint attention, plus a light tactile expert |
| Interaction | Shared attention; image, prompt and continuous action tokens bidirectional; different action representations cannot see each other | Mixture of Transformers: experts have separate weights and read the backbone's KV cache; asymmetric mask inside the generation expert, video sees actions but actions never see video | DiT cross-attends to VLM features | Same | Same; `select_layer` changed from 16 to 12 | Shared Transformer; video tokens mix across time and views; action tokens can see the future video being generated | Pre-training: video and actions see each other within a chunk; from mid-training an action-first mask (actions cannot see this chunk's future video or value; video can see the current action; the value query sees both but is hidden from other tokens); language through cross-attention |
| Action representation | FAST discrete tokens in pre-training, flow continuous actions added in post-training | Backbone learns discrete action tokens, generation expert learns continuous chunks; conditioned on a continuous advantage quantile | Absolute joints or end effector | Mostly chunks relative to the current state | Relative end-effector action space shared by robots and humans; chunk 16 → 40; state and action dims 29 → 132 | Action chunks; on G1, whole-body motion tokens for a separate whole-body controller | Pre-training: human hand pose retargeted to 20 finger joints per hand (summary); post-training: native robot joints |
| Objective | Cross-entropy plus flow matching | Flow matching (β schedule for actions as in π0, noise-skewed schedule for video), distributional TD for values, video self-flow auxiliary loss | Flow matching | Flow matching | Flow matching | Flow matching | Rectified flow; video, action and value losses gated into three modes |
| Generates video at inference | No | No | No | No | No | Yes (latents, no RGB rendering) | Not for ordinary control; yes for planning and policy optimization |

The original Motus for contrast: a mixture of experts, with a video generation expert (Wan 2.2 5B), an understanding expert (Qwen3-VL-2B) and an action expert, whose self-attention is concatenated into joint attention; it used latent actions compressed from optical flow. Motus2 drops the expert split and the latent actions in favor of one network and explicit hand-pose actions.

### 14.3 Trained and frozen parts per stage

#### π0.5

| Stage | Trained | Frozen | Data |
|---|---|---|---|
| Pre-training (280k steps) | VLM backbone; every task as discrete tokens, actions via FAST | Not stated; no action expert yet, flow loss weight 0 | Home mobile manipulation (~400 h, ~100 homes), multi-environment static, lab cross-embodiment (incl. OXE), subtask and box labels, web data |
| Post-training (80k steps) | Action expert (random init, flow matching) plus VLM backbone (continued next-token prediction to keep text skills) | Not stated | Only successful mobile and multi-environment episodes under a length threshold, plus web, subtask labels and verbal instructions; cross-embodiment data dropped |

#### π1

| Stage | Trained | Frozen or isolated | Data |
|---|---|---|---|
| Init | Backbone from Qwen3 8B weights; ViT, generation expert and value expert from scratch | — | — |
| Action-native pre-training (one joint run) | ViT (image-text contrastive and captioning, plus ℓ1 action loss and action contrastive, boxes and keypoints, depth, normals, segmentation); backbone (language, vision-language tasks, discrete action tokens, task-level and motion-level reasoning text); generation expert; value expert | **Video VAE frozen**; **per Knowledge Insulation, the generation and value experts read the backbone's KV cache and their gradients do not flow back into it** | Internet data, egocentric human video (incl. motion-level reasoning traces), robot data; quality and speed metadata; advantages computed on the fly |
| Post-training | Fine-tune per task family (holding out tasks, environments and objects) or on task-specific data | Not disclosed | Task-family or task-specific data |
| Inference | Backbone produces task-level (every ~1–2 s) and motion-level (every ~250 ms) reasoning text; generation expert outputs actions only; high advantage quantile; a reasoning-effort token switches between fast and slow modes; speculative decoding with a DFlash draft head; levels run asynchronously | — | — |

#### GR00T N1.5, N1.6, N1.7

| Stage | N1.5 | N1.6 | N1.7 |
|---|---|---|---|
| Pre-training: trained | DiT, adapter, embodiment MLPs | DiT, embodiment MLPs, top 4 VLM layers | Not disclosed (presumably DiT and embodiment MLPs) |
| Pre-training: frozen | Whole VLM (official page) | Only "top 4 layers unfrozen" is stated; the rest being frozen is an inference | Not disclosed |
| Pre-training data | Robot, simulation, human video (the N1 paper used latent actions and inverse-dynamics pseudo-labels) | N1.5 data plus several thousand hours of teleop (YAM, AgiBot Genie1, simulated Galaxea R1 Pro, Unitree G1 loco-manipulation) | 20k h of EgoScale human video (with hand actions), robot teleop and synthetic data, 13 datasets |
| Fine-tuning: trained | Open-source script defaults train projector and DiT (from memory; check the repo) | 10k–30k steps, stronger state regularization and augmentation, co-training with pre-training data | Projector, DiT, VLLN (README benchmark setup) |
| Fine-tuning: frozen | Open-source script defaults freeze the LLM and vision tower (from memory) | Not disclosed | Language and vision backbones; `tune_top_llm_layers` default changed from 4 to 0 |

#### GR00T 2

| Stage | Trained | Frozen | Data |
|---|---|---|---|
| 1 Single-view video pre-training | Video generation | Not disclosed | Human and robot observation video |
| 2 Multi-view video plus actions | Embodiment modules added; video and actions trained jointly; human video without action labels supervises only the video loss | Not disclosed | Multi-camera with valid action labels |
| 3 Robot-weighted | Same, with a larger robot share | Not disclosed | Pre-training total: ~402.7k h of egocentric human video, ~10k h of UMI (2,897 tasks), ~23.5k h of teleop |
| Task post-training | ~6 epochs on a small per-task dataset | Not disclosed | Task demos |
| Few-shot adaptation | LoRA | **Base frozen** | 1 or 5 demos per task, ~30 min on one RTX 5090 |
| Real-robot RL | GRPO-style self-imitation; contact-rich tasks from 40%–76% to 88%–96% | Not disclosed | Real-robot rollouts |

#### Motus2

| Stage | Trained | Frozen or absent | Data |
|---|---|---|---|
| 1 Monocular video pre-training (500k low-res, 340k high-res steps) | Video pathway only | No action or value tokens | Monocular egocentric video (Egocentric-100K and others, ~110k raw hours) |
| 2 Stereo video plus actions (450k steps) | Left and right views and actions jointly | Value not trained | Stereo egocentric data (~17k raw hours), human hand-pose actions |
| 3 Mid-training | Action-first mask, three modes mixed, all components | — | Over 100 h of robot trajectories plus tens of hours of glove-based human-robot alignment data; **only successful trajectories supervise actions; failed and suboptimal ones go to simulator and evaluator modes** |
| 4 Target-robot SFT | Action-first mask kept | Not disclosed | Target-robot data |
| 5 Self-evolution (model-based RL) | Only action-related parameters (DiffusionNFT with an EMA reference); the policy proposes candidates, the simulator predicts consequences, the evaluator scores them, best-of-N planning | **Shared video backbone, evaluator and simulator frozen** | Imagined rollouts inside the model |
| Tactile expert | Tactile expert and force encoder and decoder | Backbone (gradient stopped) | Tactile data |

#### Original Motus

| Stage | Trained | Frozen | Data |
|---|---|---|---|
| 1 Visual dynamics | Video generation expert only | Understanding and action experts not involved | Egocentric human video, synthetic data, multi-robot trajectories |
| 2 Action representation | All three experts with latent actions (90% unlabeled data for reconstruction, 10% labeled data as anchor) | VLM frozen | Plus task-agnostic data |
| 3 Target-robot SFT | All three experts with real actions | Not disclosed | Target-robot trajectories |

### 14.4 From structure to recipe

| Model | Structural trait | Consequence for the recipe |
|---|---|---|
| π0.5 | Shared attention, backbone always trained | Mix web data and subtask labels throughout; subtask labels are required (the same model emits subtask text and then actions); post-training keeps only successful data |
| π1 | Expert gradients never reach the backbone, which learns actions only from discrete action tokens and reasoning text; the generation expert learns video; the value expert supplies advantages | Data needs discrete action labels and two levels of reasoning text; egocentric video becomes motion-level reasoning traces; suboptimal and autonomous rollouts enter pre-training with quality and speed metadata; ViT data needs action, box, keypoint, depth, normal and segmentation labels |
| GR00T N1.5 | Whole VLM frozen | No need to mix data for language skills; focus on the embodiment data pyramid |
| GR00T N1.6 | Top 4 VLM layers unfrozen | Fine-tuning must co-train with pre-training data and regularize against forgetting |
| GR00T N1.7 | VLM fully frozen by default in fine-tuning; humans and robots share a relative end-effector space | Human video with hand actions goes straight into pre-training, no latent actions needed |
| GR00T 2 | Video and actions share one DiT; action loss only where labels exist | ~400k h of action-free human video enters pre-training directly; UMI and teleop provide actions; few-shot adaptation freezes the base and trains LoRA only |
| Motus2 | One network, three interfaces, gated losses | Failed and suboptimal data have a place (simulator and evaluator modes); RL freezes the backbone and trains action parameters only |

### 14.5 Unlabeled video: which stage, which module, which capability

| Model | Stage | Module trained | Capability | What it cannot give |
|---|---|---|---|---|
| π0.5 | Not used | — | — | No video objective |
| π1 | Action-native pre-training | Backbone (egocentric video turned into motion-level reasoning text); generation expert (future video prediction) | Motion-level reasoning (describing in language how each hand should move and why); dense representations of contact, object dynamics and task progress (removing video co-training hurts) | The report does not say exactly which loss human video goes through; no video at inference |
| GR00T N1 (paper) | Pre-training | DiT, with human video as latent actions and inverse-dynamics pseudo-labels, treated as one embodiment | Cross-embodiment action prior | Pseudo-labels are noisy |
| GR00T N1.6 | Not disclosed | — | — | — |
| GR00T N1.7 | Pre-training, but with hand-action-labeled human video rather than purely unlabeled video | DiT, human embodiment MLP | Wrist and hand action prior in the shared relative end-effector space | Use of purely unlabeled video not disclosed |
| GR00T 2 | From pre-training stage 1 | Video prediction part of the shared DiT | World dynamics prediction; action tokens can see the future video being generated, so the representation directly serves actions | Actions come from UMI, teleop and hand-tracked samples |
| Motus2 | Stage 1; from mid-training, failed and suboptimal robot video in simulator mode | Video pathway; action-conditioned simulator | Visual dynamics and physics priors; a simulator that predicts action consequences for planning and RL; with progress labels, an evaluator | No actions learned in stage 1 |
| Original Motus | Stages 1 and 2 | Video expert; latent action encoder and action expert | Visual dynamics; latent action representations | Needs 10% labeled data as anchor |

By capability:

| Capability | How unlabeled video trains it | Examples |
|---|---|---|
| World dynamics and physics priors | Future video prediction | GR00T 2, Motus2, original Motus, π1 generation expert |
| Action representations and cross-embodiment priors | Latent actions or inverse-dynamics pseudo-labels | GR00T N1, original Motus |
| Simulator | Action-conditioned video prediction; failure data usable too | Motus2 |
| Evaluator and value | Video plus progress or outcome labels | Motus2, π1 value expert |
| Motion-level and task-level reasoning | Video turned into reasoning text | π1 |
| Fine motion and contact force | Cannot be trained this way; see section 15 | — |

Takeaway: unlabeled video trains "how the world changes" and "how to understand the task", not "how exactly the hand moves". Newer models increasingly put video and actions into one network (GR00T 2, Motus2) so that video-prediction representations serve actions directly.

---

## 15. Fine motion and contact force with DexUMI- and egocentric-class devices

### 15.1 What each device provides

| Signal | Egocentric headset (with hand tracking) | DexUMI exoskeleton | Glove plus tracker | Teleop |
|---|---|---|---|---|
| Wrist pose | cm-level, noisy | ≤ 1 cm | mm to cm | Robot-native |
| Finger motion | Estimated keypoints, large retargeting error | Encoder readings are the robot hand's joint angles, ~0.5°, no retargeting | Human joints, need retargeting | Robot-native |
| Contact location and timing | Only from images | Fingertip tactile (same type as the robot hand) | Usually none | Robot hand tactile |
| Contact force magnitude | None | Pressure distribution from the tactile array, but the force comes from human muscles | None | Current, torque, tactile |
| Arm and wrist forces | None | Not in the original; needs an added 6-axis wrist force sensor | None | Wrist force sensor |
| Robot dynamics and latency | None | None | None | Yes |

### 15.2 Fine motion: trainable

DexUMI action labels are joint angles the robot hand can execute directly; fingertip workspaces match and contact happens on the same geometry, so it can be the main source for mid-training and post-training. Egocentric data with hand tracks goes into pre-training as a prior. Division of labor: egocentric data provides "seen many ways of doing it", DexUMI provides "done precisely on this hand".

### 15.3 Contact force: three layers

| Layer | Trainable? | How | Capability |
|---|---|---|---|
| 1 Contact perception | Yes | Tactile as input | Tighten on slip, slow down on contact |
| 2 Contact prediction | Yes | Tactile as a prediction target or auxiliary loss (e.g. the Motus2 tactile expert predicts the post-action force window) | Contact-aware representations |
| 3 Force execution | Not directly | Needs robot-side data and control design | Applying a target force reliably |

Why layer 3 cannot be trained directly: the action labels are positions, not torques; human and robot hands have different stiffness; the original DexUMI has no arm-level forces; and wearable tactile supervision transfers poorly across embodiments (Motus2 lists this as its main limitation).

### 15.4 How to close the gap

| Fix | What it solves |
|---|---|
| Add a 6-axis force sensor at the wrist of the capture rig (between handle and exoskeleton) | Arm-level force labels (wiping, opening doors, insertion) |
| Add force-related action dimensions: position target plus stiffness, or position target plus desired grip force (calibrated from tactile magnitude) | The model outputs "how hard" as well as "where" |
| A little robot-side calibration data mapping tactile readings to current, stiffness or position offset | Translates human-data forces into robot commands |
| Low-level impedance or force control (~1 kHz) | Keeps the force loop out of the model |
| Tens of teleop episodes per task with native current and tactile signals | Robot dynamics, latency and controller characteristics |
| RL or RSI fine-tuning | Stable, repeatable force levels |

By stage: pre-training learns wrist and grasp priors from egocentric data; mid-training learns finger-level fine motion plus contact perception and prediction from DexUMI; post-training calibrates grip force and stiffness with DexUMI task data and a little teleop; RL and RSI stabilize force. Teleop does not disappear, but it shifts from main source to supplement.

---

## 16. Two companies: Genesis AI and Liqing (厘清智能)

> Sources: for Genesis AI, only a TechCrunch report from May 2026 could be read in full; other in-depth reports could not be opened and the company site shows only the Eno waitlist page. For Liqing, four Chinese press reports were read; no official page. All figures are company-reported or press-reported.

| Aspect | Genesis AI | Liqing |
|---|---|---|
| Founding and team | Out of stealth in July 2025; CEO Zhou Xian, president Théophile Gervet (formerly Mistral AI); about 60 people in Paris, California and London | Founded April 2026; founder Li Yiming (Tsinghua College of AI, NYU PhD 2025); average team age 23 |
| Funding | USD 105M seed (co-led by Eclipse and Khosla); a November 2026 report of a USD 500M raise at a USD 3.5B valuation (article body not read) | Seed, angel and angel+ rounds within half a year, each "several hundred million RMB"; Shunwei, HongShan (Sequoia China), Hillhouse, Fengrui, AgiBot, Linkerbot and others, with Ant Group leading the angel+ round |
| Positioning | Robot foundation model plus its own hands and full robot, full stack | Physical AI infrastructure: data pipeline plus physics engine, not tied to one robot form |
| Model | GENE-26.5; architecture, size and training stages not disclosed | Product model unnamed; a cross-B2B-scenario world model planned for end of 2026; research results PrismWAM and RoboDoctor |
| Capture hardware | Sensorized data glove with a 1:1:1 mapping between glove, human hand and robot hand, capturing finger, wrist and pressure (from search summaries); egocentric and internet video | T1 data glove (11 IMUs, records contact force and hand pose); egocentric device (images, depth, hand pose, spatial motion); force-tactile capture device |
| Embodiment-gap strategy | Make the robot hand the same size and shape as a human hand (co-designed with Wuji), so human data is usable directly | Real-to-Sim-Real: align with a little real data, run large-scale RL in the in-house differentiable physics engine PWM, deploy back to real robots |
| Role of simulation | Mainly to speed up evaluation (iteration is bottlenecked by evaluation) | Training: post-training RL and building simulated environments |
| Hardware | Humanoid hand; full-body robot Eno planned for targeted deployments from end of 2026, commercial and home | Mainly wheeled arms with various arms and dexterous hands |
| Scenarios | Demos of cracking eggs, slicing tomatoes, making smoothies, playing piano, solving a Rubik's cube; labs mentioned for commercial use | B2B first (factories, hotels, property management, malls, kitchens), then consumer; target of scaled deployment in 2028 |
| Public figures | Company-reported: glove about 100× cheaper than typical hardware and about 5× more efficient than teleop (from search summaries) | Hundreds of thousands of hours of RGB-D data with mm-level depth; PrismWAM 83.67% average success on RoboTwin 2.0 C2R (first on the official leaderboard, ~2,300 h of depth pre-training); RoboDoctor 57.10 on 54 RoboDojo simulated tasks |

Three hardware strategies for the embodiment gap:

| Strategy | Example | Cost |
|---|---|---|
| Make the capture device look like the robot | DexUMI | One exoskeleton per robot hand |
| Make the robot look like a human | Genesis AI | Hard to design and build such a hand; whether its force and stiffness match a human hand is unproven |
| Bridge the gap with algorithms and simulation | Liqing, EgoScale | Sim-to-real gap; contact accuracy of the physics engine |

All three run into the same problem: how contact force is finally turned into robot commands.

Relation to the RSI loop: Liqing evaluates PrismWAM and RoboDoctor on RoboTwin 2.0 and RoboDojo respectively; RoboDoctor adds a diagnosis, planning and experience-management layer on top of a policy, close to the RSI loop in section 9; Genesis's view that evaluation is the iteration bottleneck matches the motivation for staged validation in RSI.

---

## 17. Summary

- **Five layers of training**: a VLM base with embodied understanding learns to read space and decompose tasks; tens of thousands of hours of egocentric and cross-embodiment data give an action prior and tolerate cm-level noise; viewpoint-aligned human data plus a little robot data ground it on the robot at mm-to-cm precision with sync within ten milliseconds; tens to hundreds of teleop episodes per task match the deployed interface exactly; real-robot takeovers and sim RL keep improving it, wrapped by an RSI loop that makes each round provably better. Later stages use less data and need more precision.
- **Data processing**: seven offline steps (segmentation, sync, calibration, action construction, filtering and labeling, normalization, packing); inside the model, images become visual tokens, language becomes text tokens and state becomes a token through an MLP, the backbone fuses them and the action head generates chunks; inference must match training exactly and adds a safety layer.
- **Model differences**: attention wiring and freeze boundaries decide the data recipe. π0.5 uses shared attention and must mix language data throughout; π1 keeps expert gradients out of the backbone, which learns actions from discrete action tokens and reasoning text, and uses advantage conditioning so suboptimal data counts; GR00T goes from a fully frozen VLM in N1.5 to the top 4 layers unfrozen in N1.6 and back to fully frozen by default for N1.7 fine-tuning; GR00T 2 and Motus2 share one network between video and actions, so unlabeled video enters pre-training directly.
- **Fine motion and contact**: DexUMI-class devices train finger-level fine motion and contact perception and prediction; force execution still needs a wrist force sensor, stiffness or grip-force action dimensions, a little teleop and RL.
- **Caveats**: π1 figures are company-reported and the report does not say what is frozen in post-training; NVIDIA's own pages disagree on GR00T N1.7's DiT depth, and the README is followed here; Motus2 experiment numbers were not checked word for word; Genesis AI's GENE architecture is not disclosed.
