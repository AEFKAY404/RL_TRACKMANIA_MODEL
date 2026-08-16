# Trackmania Vision RL — Mac

Mac-side Gymnasium and PPO system for the Windows Trackmania RL bridge. The
policy sees only 160x90 grayscale pixels. Its CNN and policy/value heads start
from random weights: there is no pretrained encoder, imitation data, racing
line, telemetry, Openplanet, game-memory access, or LLM control.

The original standard-library benchmark remains available in `rl_server.py`.
Actual RL uses protocol v2 and `train.py`.

## Current implementation status

Implemented on the Mac side:

- standard-library TCP latency benchmark with exact binary reads;
- byte-compatible RAW/JPEG vision framing and action replies;
- authoritative protocol-v2 episode/reset synchronization;
- protocol-v3 `ENV_PAUSED`/`ENV_RECOVERING` manual UI recovery;
- Gymnasium environment with four-frame grayscale stacking;
- visual optical-flow reward and action-aware stuck detection;
- randomly initialized CNN policy and Stable-Baselines3 PPO training;
- MPS/CPU selection, CSV/TensorBoard metrics, evaluation utilities, and a mock
  Windows bridge;
- latest, rolling-best, interrupted, and cumulative 5,000-step periodic PPO
  checkpoints;
- automated protocol, reward, reset, recovery, and PPO smoke tests.

Still to be validated or developed:

- sustained end-to-end learning quality against Trackmania 2020;
- reward tuning and protection against visual reward exploits;
- finish-line/success detection and longer-run stability;
- any later curriculum beyond the current learned-steering phase.

The Windows capture, GameSupervisor, and virtual-controller implementation is a
separate project and is not included in this repository.

## Project layout

```text
trackmania-rl-mac/
├── config/default.json
├── trackmania_rl/
│   ├── checkpoints.py
│   ├── config.py
│   ├── env.py
│   ├── factory.py
│   ├── mock_windows.py
│   ├── model.py
│   ├── network.py
│   └── reward.py
├── vision/
│   ├── protocol.py
│   ├── server.py
│   └── frame_test.py
├── tests/test_system.py
├── integration_test.py
├── mock_windows.py
├── evaluate_random.py
├── evaluate.py
├── train.py
├── protocol.py
├── rl_server.py
├── requirements.txt
├── requirements-preview.txt
└── requirements-rl.txt
```

## Installation

Python 3.10 or newer is required. On the M4 Mac:

```bash
git clone https://github.com/AEFKAY404/RL_TRACKMANIA_MODEL.git
cd RL_TRACKMANIA_MODEL
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
```

Model checkpoints, TensorBoard logs, episode CSV files, virtual environments,
and Python caches are intentionally ignored by Git. They are generated locally
during training and can be large. To preview JPEG frames, the RL requirements
already include OpenCV; the smaller preview-only installation is
`.venv/bin/python -m pip install -r requirements-preview.txt`.

RL dependencies are NumPy, Gymnasium, Stable-Baselines3, PyTorch, OpenCV,
TensorBoard, tqdm, and Rich. The older `rl_server.py` still uses only Python's
standard library.

## Authoritative protocols v2 and v3

Protocol v2 remains the default. Protocol v3 must be selected explicitly on
both machines to enable GameSupervisor interruption recovery. TCP uses exact reads and
`TCP_NODELAY`. Windows connects to the Mac at `192.168.1.12:6000`; the Mac binds
`0.0.0.0:6000`. The Windows IP is not a bind address for the Mac server.

### Observation: Windows to Mac

Exact format: `!4sBBHQQIIHHBBI`, exactly 42 bytes before the payload.

| Offset | Type | Value/meaning |
|---:|---|---|
| 0 | `4s` | `TMRL` |
| 4 | uint8 | version `2` |
| 5 | uint8 | encoding: `0` RAW, `1` JPEG |
| 6 | uint16 | header size `42` |
| 8 | uint64 | global frame ID |
| 16 | uint64 | Windows `perf_counter_ns()` capture metadata |
| 24 | uint32 | episode ID |
| 28 | uint32 | episode step |
| 32 | uint16 | width |
| 34 | uint16 | height |
| 36 | uint8 | channels: `1` or `3` |
| 37 | uint8 | reserved: `0` |
| 38 | uint32 | payload length, 1..16,777,216 |

RAW length must equal `width * height * channels`. The RL environment rejects
anything except its configured 160x90 grayscale uint8 observation. The Windows
timestamp is never subtracted from a Mac clock; it is metadata only.

### Commands: Mac to Windows

Every command begins with `!4sBBH`: magic `TMCM`, version `2`, command type,
payload length.

- ACTION type `1`: payload `!II3f`, total 28 bytes. It echoes the observation's
  episode ID and step, followed by steering, throttle, brake.
- RESET_EPISODE type `2`: no payload, total 8 bytes.

The version byte is `2` for v2 and `3` for v3; layouts and sizes are identical.
The first curriculum sends learned steering in `[-1,1]`, throttle `1.0`, and
brake `0.0`. `SteeringCurriculumAdapter` can later be replaced by adapters for
steering+throttle or all three controls without changing the environment.

### Status and reset synchronization

Status format is `!4sBBHII`, exactly 16 bytes, magic `TMST`. Types are
RESET_ACCEPTED=`1` and RACE_READY=`2`.

Reset is strictly:

```text
OBSERVATION(E,S) → RESET_EPISODE
RESET_ACCEPTED(E+1,0)
RACE_READY(E+1,0)
OBSERVATION(E+1,0) → ACTION(E+1,0)
```

The Mac sends nothing during reset/countdown and never treats RESET_ACCEPTED as
permission to act. Disconnects, malformed messages, timeouts, and episode/step
mismatches raise an error and stop training; observations are never fabricated.

### Protocol-v3 GameSupervisor recovery

V3 adds status types without changing the 16-byte `!4sBBHII` status layout:

```text
RESET_ACCEPTED  = 1
RACE_READY      = 2
ENV_PAUSED      = 3
ENV_RECOVERING  = 4
```

The exact recovery sequence is:

```text
ENV_PAUSED(N,current_step)
ENV_RECOVERING(N+1,0)
RACE_READY(N+1,0)
OBSERVATION(N+1,0)
```

After ENV_PAUSED, Windows exclusively owns recovery. Mac sends neither ACTION
nor RESET while waiting. `env.step()` blocks for the first valid replacement
race observation, returns reward `0.0` with `terminated=False`,
`truncated=True`, and `termination_reason="environment_interruption"`. The
returned observation is the fresh replacement frame repeated four times—not a
stale or menu frame. Stable-Baselines3 then calls `reset()` automatically;
`reset()` returns that already-synchronized stack without sending a redundant
RESET_EPISODE.

All old frame, optical-flow, reward, stuck-candidate, grace, frame-stack,
episode-timer, and episode-accumulator state is cleared before the replacement
frame is exposed. Recovery has a separate configurable 300-second deadline for
manual UI intervention. A
timeout raises `EnvironmentRecoveryTimeout` with previous/expected episode IDs,
last status, and elapsed recovery time.

## Gymnasium environment

Observation space:

```python
Box(low=0, high=255, shape=(4, 90, 160), dtype=np.uint8)
```

The first active frame is repeated four times after reset. Stable-Baselines3
normalizes uint8 pixels to float32 `[0,1]` before the CNN.

Action space:

```python
Box(low=-1, high=1, shape=(1,), dtype=np.float32)
```

An episode terminates when visual stuck detection fires. It truncates after 30
wall-clock seconds independently of stuck state. Countdown/menu frames are not
received because Windows sends observations only after RACE_READY.

## Visual reward

OpenCV Farnebäck flow is computed on 80x45 downsampled successive grayscale
frames. Let:

- `M` be median clipped flow magnitude;
- `B = tanh(M / motion_normalizer)`;
- `C` be the magnitude of the mean unit-flow vector (directional coherence);
- `chaos = 1-C`.

The default reward is:

```text
motion = motion_scale * B * ((1-coherence_weight) + coherence_weight*C)
chaos_penalty = -chaos_penalty_weight * B * (1-C)
total = motion + chaos_penalty + alive_bonus + stuck_penalty
```

This is deliberately a replaceable proxy, not ground-truth progress. Motion,
coherence, chaos penalty, alive bonus, stuck penalty, and total are logged
separately to expose spinning, oscillation, camera shake, and crash exploits.

Stuck detection is conditional on the applied controller command. During the
3-second startup grace period no candidate time accumulates. After grace, a
candidate timer runs only while all of these remain continuously true:

```text
applied_throttle >= 0.5
applied_brake < 0.1
motion_metric < 0.08
```

Any meaningful motion, throttle release, or braking clears the timer. After
2.5 continuous candidate seconds the episode terminates and applies `-1.0`, so
the earliest normal stuck termination is about 5.5 active-race seconds. The
duration is configured as `stuck_duration_seconds`; legacy JSON using
`stuck_window_seconds` is migrated to that field when loaded.

## CNN and PPO

The default network is:

```text
4x90x160
→ Conv(4,16,8,stride=4) + ReLU
→ Conv(16,32,4,stride=2) + ReLU
→ Conv(32,32,3,stride=1) + ReLU
→ flatten (3584)
→ Linear(3584,256) + ReLU
→ separate 64-unit policy/value MLP heads
→ continuous policy and scalar value heads
```

It has **972,371 trainable parameters** with the default configuration. All are
randomly initialized.

Initial PPO values:

| Setting | Value |
|---|---:|
| learning rate | 0.0003 |
| rollout `n_steps` | 512 (25.6 seconds at 20 Hz) |
| batch size | 512 |
| epochs per rollout | 1 |
| gamma | 0.99 |
| GAE lambda | 0.95 |
| clip range | 0.2 |
| entropy coefficient | 0.01 |
| value coefficient | 0.5 |
| maximum gradient norm | 0.5 |

One full-batch epoch is intentionally conservative about the Windows two-second
response timeout: synchronous SB3 pauses interaction while updating. Phase 2
must verify that the selected MPS/CPU device finishes each update before Windows
times out. These are starting values, not claimed optima.

PyTorch selects MPS when `torch.backends.mps.is_available()` is true and
otherwise logs a CPU fallback. CUDA is never assumed.

## Metrics and checkpoints

Episode CSV files under `metrics/` contain episode length/duration/reward,
steering mean/std, motion reward, stuck/reset counts, environment steps, and
steps/sec. Per-transition `info` also contains every reward component,
action-to-next-observation duration, and reward-compute duration. Stable-
Baselines3 PPO losses go to `metrics/tensorboard/`.

Supervisor metrics include cumulative `environment_interruptions`,
`environment_recoveries`, `environment_recovery_time_total`, and
`environment_recovery_time_max`; each interrupted boundary also reports its
individual `environment_recovery_time`.

Unique checkpoints include the SB3 model and optimizer state plus JSON metadata
with configuration, steps, episode count, and UTC timestamp. Aliases:

- `checkpoints/latest_model.zip`: newest legacy-cadence/final checkpoint;
- `checkpoints/best_model.zip`: best rolling mean episode reward.
- `checkpoints/interrupted_model.zip`: best-effort save after Ctrl+C or another
  catchable training failure; the original exception is still raised.

Additional fixed-interval archives are written under `checkpoints/periodic/`.
The default interval is 5,000 environment timesteps and can be changed with
`--checkpoint-freq`. Filenames use SB3's cumulative `num_timesteps`, for example
`ppo_5000_steps.zip` and `ppo_10000_steps.zip`, and an existing periodic archive
is never overwritten.

Resume without resetting SB3's timestep counter. `--timesteps` is additional
training on resume: loading a 10,000-step model and requesting 25,000 steps
finishes at 35,000, with periodic saves at 15,000 through 35,000:

```bash
.venv/bin/python train.py \
  --resume checkpoints/latest_model.zip \
  --host 0.0.0.0 \
  --port 6000 \
  --protocol-version 3 \
  --environment-recovery-timeout 300 \
  --device mps \
  --timesteps 25000 \
  --checkpoint-freq 5000
```

Protocol-v3 manual UI pauses remain inside `model.learn()` and are not treated
as failures, so they do not create `interrupted_model.zip`.

## Tests without Trackmania

Run protocol tests:

```bash
.venv/bin/python -m vision.frame_test
```

Run the deterministic mock bridge, Gymnasium checker, reward/stuck tests, random
episode, disconnect/corruption tests, and PPO checkpoint smoke test:

```bash
.venv/bin/python -m unittest tests.test_system -v
```

For manual two-terminal mock use, start the Mac program first, then:

```bash
.venv/bin/python mock_windows.py --host 127.0.0.1 --port 6000
```

## Staged real-game procedure

Phase 0 — protocol/reset, neutral steering, no learning:

```bash
.venv/bin/python integration_test.py --host 0.0.0.0 --port 6000 --steps 100
```

For protocol-v3 GameSupervisor testing:

```bash
.venv/bin/python integration_test.py --host 0.0.0.0 --port 6000 --protocol-version 3 --environment-recovery-timeout 300 --steps 100
```

Phase 1 — random baseline for 3–5 episodes:

```bash
.venv/bin/python evaluate_random.py --host 0.0.0.0 --port 6000 --episodes 5
```

Phase 2 — short PPO smoke test (Windows must reconnect between commands):

```bash
.venv/bin/python train.py --host 0.0.0.0 --port 6000 --device mps --timesteps 2048
```

Confirm finite rewards/losses, reset correctness, update pauses below Windows'
two-second timeout, and checkpoint creation before longer training.

Phase 3 — only after phases 0–2 pass:

```bash
.venv/bin/python train.py --host 0.0.0.0 --port 6000 --device mps
```

Real protocol-v3 training uses:

```bash
.venv/bin/python train.py --host 0.0.0.0 --port 6000 --protocol-version 3 --environment-recovery-timeout 300 --device mps
```

Deterministic evaluation performs no learning:

```bash
.venv/bin/python evaluate.py --model checkpoints/best_model.zip --host 0.0.0.0 --port 6000 --device mps --episodes 5
```

## Known limitations

- Mock PPO success validates software paths only; it does not demonstrate that
  the agent learned Trackmania.
- The visual-motion reward is vulnerable to reward hacking and requires real
  crash/spin/oscillation review before long runs.
- There is no visual finish-line/success detector yet; episodes end only by
  stuck detection or timeout.
- RACE_READY follows Windows' timer-based countdown, not visual GO detection.
- Stable-Baselines3 PPO is synchronous. The real M4 update duration must remain
  below Windows' two-second action timeout; otherwise an asynchronous learner or
  a protocol/client timeout change would be required.
- Real Windows validation is still required for firewall behavior, reconnects,
  reset timing, pixel/channel agreement, controller safety, reward quality, and
  sustained training stability.
