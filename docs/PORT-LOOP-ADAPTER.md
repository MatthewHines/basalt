# Port record: loop-adapter (Strata a264c208c → Basalt)

Base: `kv-r3` f6653fac (prod HEAD — the boot A/B has one variable). Scope for the ported
MVP: **single GPU, captured decode, drafting OFF (batch windows refuse the loop), cvec
kept, eager `--no-capture` refuses the loop, multi-GPU/cyclic itinerary out of scope**
(3c6d9b698 and the 0ae912ba8 cuBLAS perf pass were deliberately skipped).
Rule everywhere: when `loop_adapter().loaded()` is false the engine stays byte-identical;
fusions the LoRAs can't ride are bypassed per-loop-step exactly as in Strata (`!has_*_lora` gates).

## Verified (2026-12-02, boot test 3)

- `basalt-loop-test` (:8007, config `window/dq8-p1-int8-mcp-el-loop.json`, image v0.6.0-ui,
  binary `repo-loop/bin/basalt`, ckpt sha256 021b46c8…): engine logs
  `loop adapter: T=2 core=[16,32) coda=8 hooks=210 mode=gated_workspace cd_omega=0.000` and
  `verify: looped schedule 64 steps over layers [0,48) (T=2)`; all window graphs captured;
  probes answered coherently ("The capital of Japan is Tokyo."; correct Python one-liner);
  conversation checkpoint save OK; clean stop; primary restored. Placement 24.1 GiB / 12.7 s
  at ctx 32768 (vs ~29.3 GiB loaded prod at 262144 — context, not loop, drives KV).
- Off-path: T=1 is the identity schedule; no-adapter build equals kv-r3 by construction.

## What the port is (all committed on `port/loop-adapter`)

- Kernels: `loop_adapter.{hpp,cu}` (a264c208c verbatim modulo namespace) + two Basalt-only
  additions: `loop_lora_add_heads` (delta into the fused q|gate row's head slots) and the
  unfused-swiglu substitution in `shared_expert_multi` when a down-LoRA rides.
- Decode: the WindowRecorder drives `build_loop_schedule` (step-indexed pre/post, rings,
  landed pins, skip ids, pacing, commits). State slots come from the plan (`stp.gdn_slot`,
  `stp.qsa_slot`); base ordinals keep the plain mapping — byte-identical off-path.
- **State contract**: per-pass GDN/QSA slots are *persistent* (Strata semantics — each pass
  keeps its own evolving state across windows). The conversation-snapshot carve check was
  widened to `base + loop_extra_*_slots` (full-range sessions only; that is where the loop lives).
- Refusals: batch/drafting windows and eager capture fail loud when the adapter is loaded.
  LoopCD (`--loop-cd-omega`) is wired but unexercised (ckpt default 0.0).
- T range: loader accepts 2..8; QSA commit cap is 24 ⇒ T ≤ 3 today (T=4 needs ≥ 32).

## Known gaps / phase 2

- **Prefill is plain**: prompts process without the adapter (decode still loops). Coherent
  output, not eval-faithful; Strata's `prefill.cpp` is ~425 lines into a layout that differs
  from ours. This is the next porting unit. Consequence: pass-1 extras enter a conversation
  with zero state (Strata's looped prefill seeds them) — bounded by the adapter's small delta.
- Ops notes: test container MUST be created `--device nvidia.com/gpu=all --security-opt
  label=disable` (CDI injects the 620.73.04 driver libs; the prod container only has them
  because its writable layer got a copy on Dec 1 — a fresh container from manual `--device`
  flags boots with "CUDA sees 0 of the 1 GPUs"). Boot recipe: `window/loop-boot-test.sh`
  (marker → unload-poll → boot :8007 → probes → stop → marker down → reload primary).
- ckpt says `num_passes=4`; HF card advertises T=1/2/3 — boot tested T=2 only.
- Loop + `--parallel` > 1: sub-range sessions + extras are NOT mapped (extra ordinals assume
  the full-range array layout); MVP keeps parallel 1.
