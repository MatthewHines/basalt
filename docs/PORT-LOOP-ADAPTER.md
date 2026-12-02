# Port record: loop-adapter (Strata a264c208c → Basalt)

Base: `kv-r3` f6653fac (prod HEAD — the boot A/B has one variable). Scope for the ported
MVP: **single GPU, captured decode, drafting OFF (batch windows refuse the loop), cvec
kept, eager `--no-capture` refuses the loop, multi-GPU/cyclic itinerary out of scope**
(3c6d9b698 and the 0ae912ba8 cuBLAS perf pass were deliberately skipped).
Rule everywhere: when `loop_adapter().loaded()` is false the engine stays byte-identical;
fusions the LoRAs can't ride are bypassed per-loop-step exactly as in Strata (`!has_*_lora` gates).

## Verified (2026-12-02)

- Decode (boot test 3): `basalt-loop-test` (:8007, config `window/dq8-p1-int8-mcp-el-loop.json`,
  image v0.6.0-ui, binary `repo-loop/bin/basalt`, ckpt sha256 021b46c8…): engine logs
  `loop adapter: T=2 core=[16,32) coda=8 hooks=210 mode=gated_workspace cd_omega=0.000` and
  `verify: looped schedule 64 steps over layers [0,48) (T=2)`; all window graphs captured;
  probes answered coherently; conversation checkpoint save OK; clean stop. Placement
  24.1 GiB / 12.7 s at ctx 32768 (context, not loop, drives KV).
- Prefill (same container, post `700c36a6`): a 2,434-token retrieval prompt through the
  looped itinerary reads the right log line (reasoning quotes the exact sentence; answer 7.7
  correct, 4.0 under an ordinal-ambiguous reword — sampling noise, both rounds parsed the
  correct line); a second-turn retrieval after an engine bounce answers 2.6 (correct);
  checkpoint saves clean throughout. `cached=0` after an engine bounce measures the SAME on
  the production primary — cross-bounce conversation restore is serve policy, not loop behavior.

## What the port is (all committed on `port/loop-adapter`)

- Kernels: `loop_adapter.{hpp,cu}` (a264c208c verbatim modulo namespace) + Basalt-only
  additions: the unfused-swiglu substitution in `shared_expert_multi` when a down-LoRA rides,
  and a `loop_lora_add_heads` helper (currently unused — q's delta is the FULL fused q|gate
  row, Strata's contract, in both engines).
- Decode: the WindowRecorder drives `build_loop_schedule` (step-indexed pre/post, rings,
  landed pins, skip ids, pacing, commits). State slots come from the plan (`stp.gdn_slot`,
  `stp.qsa_slot`); base ordinals keep the plain mapping — byte-identical off-path.
- Prefill (`700c36a6`): the chunked driver walks the same `build_loop_schedule` itinerary
  (`Run::loop_plan`, `layer(size_t sidx)`). PLE block and copy-ahead gate to `pass == 0`;
  `loop_workspace_entry` / `loop_cross_pass_mixer` run at the plan's boundaries (re-norm
  after, since R changed outside the hyper-connection write); the materialize tail keeps
  `R_anchor`/`R_mprev`(/`R_m0` for LoopCD) per chunk — new takes in `carve`, mirrored in
  `bytes_needed`. LoRA deltas ride q (full row, ldy `2*NH*HD`), k/v/o, GDN qkv/z/a/b/out,
  the MoE router gate, and the shared expert gate/up/down. Expert streaming keys `seq_start`
  by plan step; the routing-count skip hint (one row per layer) refuses under the loop and
  copies every visit. Off-path the plan is the plain range and everything reduces to before.
- **State contract**: per-pass GDN/QSA slots are *persistent* (Strata semantics — each pass
  keeps its own evolving state across windows). The conversation-snapshot carve check was
  widened to `base + loop_extra_*_slots` (full-range sessions only; that is where the loop lives).
- Refusals: batch/drafting windows and eager capture fail loud when the adapter is loaded.
  LoopCD (`--loop-cd-omega`) is wired but unexercised (ckpt default 0.0).
- T range: loader accepts 2..8; QSA commit cap is 24 ⇒ T ≤ 3 today (T=4 needs ≥ 32).

## Known gaps

- Loop + `--parallel` > 1: sub-range sessions + extras are NOT mapped (extra ordinals assume
  the full-range array layout); MVP keeps parallel 1.
- ckpt says `num_passes=4`; HF card advertises T=1/2/3 — boot tested T=2 only.
- LoopCD path correctness unexercised (omega 0.0 in the ckpt).

## Ops notes (test-window discipline — cost real debugging time)

- Container create MUST use `--device nvidia.com/gpu=all --security-opt label=disable`
  (CDI injects the driver libs; manual `--device /dev/nvidia*` boots with 0 GPUs).
- Card law: the window script (`window/loop-boot-test.sh`) is the only safe boot path:
  marker → unload-poll → boot :8007 → **re-confirm unloaded after serve is up** → probes →
  stop → marker down → reload primary. The defer-marker is load-bearing: without it a
  queued background wake reloads the primary between unload and load and the loop engine
  OOMs mid-weights ("no device memory" at block ~24-28 = someone else holds the card).
- `POST /load` is the load COMMAND; the status probe is `POST /unload`, whose unloaded
  answer is sometimes `{"status": "unloaded"}` and sometimes `{"status": "not loaded"}` —
  match both. A "guard" that polls `POST /load` LOADS the model every poll.
- This serve deployment: chat/completions is stateless (the caller replays history;
  `session_id` only pins affinity), and the Responses store is stateless across engine
  bounces — `previous_response_id` works only within one serve lifetime. Retrieval probes
  must therefore send full history (chat) or stay in one serve lifetime (responses).
- Response probes must not test `if "error" in d` — the Responses envelope always carries
  `"error": null`; test truthiness. `window/resp-probe.py` does it right.
