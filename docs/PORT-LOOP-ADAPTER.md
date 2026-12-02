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
- Refusals: batch/drafting windows and eager capture fail loud when the adapter is loaded;
  a layer-split/multi-GPU stage range with the adapter loaded is now refused at `init`
  (decode and prefill) instead of silently scheduling pass-0-only over the slice (review 12-02).
  LoopCD (`--loop-cd-omega`) is wired and exercised live (12-02: `cd_omega=0.150`, T=3 boot,
  probes answered; quality A/B still open).
- T range: loader accepts 2..8; the looped QSA commit graph holds 24 layer slots and the plan
  needs `4*T + 8` rows at 48 layers/interval 4 (pass 0 [0,32) = 8 QSA steps, +4 per extra
  pass over [16,32), +4 coda) ⇒ **T <= 4**, T=4 exactly at the cap, T >= 5 fails loud with a
  named message. (An earlier draft said "T <= 3; T=4 needs >= 32" — wrong arithmetic; the
  cap is base-prelude+coda 12 + 4 per extra pass, not 8 per pass.)
- Prompt path: `--loop-prefill` (default on; `engine.loop-prefill` in serve config) runs the
  prefill on the plain pass-0 itinerary when off — upstream-PR-#1161-style, where the extra
  passes' GDN/QSA state starts empty at the first decoded token. Looped prefill costs
  `(4*T+8)/48` of the layer work (1.67x at T=3) plus pass-boundary re-norms and per-visit
  expert streaming; the quality delta of the shortcut is unmeasured (see below).

## Review round (12-02, four-angle subagent swarm + parent pass)

- Numerical fidelity vs `a264c208c`: PASS (kernels verbatim modulo namespace; call sites
  value-by-value; full-row fused-q add, GDN a/b epilogue, LoopCD order, schedule flags).
  Strata's own prefill applies the shared-expert DOWN delta via `loop_lora_add_f16` on the
  FP16 swiglu image (prefill.cpp:5694), so our prefill matches; the FP32 swiglu substitution
  is Strata's DECODE-side rule, which our decode also matches — no parity gap to fix.
- Fixes landed this round: full-range refusal at both `init` seams; `--no-capture` refusal
  moved before `loop_adapter_load` (no GPU spend on a refused config); `capture_commit` names
  the QSA-cap failure in `err`; `session_release` rope loop fixed to index
  `qsa_states[qsa_ord0 + j]` (matched its sibling loop); prefill routing guess/copy-ahead
  gated on the plan's next step (no wasted coda guess at pass boundaries); route histogram
  counts pass 0 only (no T-fold inflation).
- Adjudicated NON-fixes: `clamp_slot` silently reuses conditioning above the ckpt's `t_max`
  — that IS the reference math (`min(i, max_passes-2, trained-2)`), kept verbatim;
  decode gate LoRA on the non-multi router branch (`NE != 512 || K != 10`) is a latent gap
  unreachable with our pack geometry (Strata applies it on its plain path — revisit if a
  different expert count ever ships); `loop_adapter_free()` uncalled (268 MiB, process-exit
  reclaim); `R_m0` carved even at omega=0 (T*D floats); full-range `nG/nQ` in the verifier
  arena (over-allocation for a stage the refusal now prevents).

## Known gaps

- Loop + `--parallel` > 1: sub-range sessions + extras are NOT mapped (extra ordinals assume
  the full-range array layout); MVP keeps parallel 1 — now enforced by the load/init refusals.
- ckpt `num_passes` default 4 vs card advertising T=1/2/3: boot tested T=2 and T=3 (12-02).
- LoopCD quality at NVFP4 (omega 0.10 vs 0.15) unmeasured; wiring proven live.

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
