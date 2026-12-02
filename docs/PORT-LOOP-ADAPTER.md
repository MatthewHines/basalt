# Port plan: loop-adapter (Strata a264c208c → Basalt)

Base: `kv-r3` f6653fac. Scope for the boot test: **single GPU, captured decode + prefill,
drafting OFF, cvec kept, no multi-GPU, no eager (--no-capture unsupported with the loop)**.
Rule everywhere: when `loop_adapter().loaded()` is false the engine stays byte-identical;
fusions the LoRAs can't ride are bypassed exactly as in Strata (`!has_*_lora` gates).

Done:
- [x] kernels: `include/basalt/models/qwen4exp/kernels/loop_adapter.hpp` + `src/models/qwen4exp/kernels/loop_adapter.cu` (a264c208c verbatim modulo namespace/path)
- [x] cmake: loop_adapter.cu in model_qwen4exp_kernels
- [x] options.hpp fields + flags.cpp: --loop-adapter/--loop-passes/--loop-cd-omega

Decode (Verifier):
- [ ] verify.hpp: members `R_anchor_,R_mprev_,R_m0_,ab_alpha_,ab_beta_` + `std::vector<LoopStep> loop_plan_`
- [ ] lifecycle.cpp: nG/nQ += loop_extra_gdn/qsa_slots(0,n_layers,I); carve anchors when loaded
- [ ] lifecycle/expert_resources.cpp: `d->rings = max(le_-lb_, loop_plan_.size())`
- [ ] weights.cpp (load): after cvec — loop_adapter_load(o.loop_adapter, g.n_layers, g.n_embd, g.hc…); fail loud; reject with --no-capture
- [ ] session.cpp: extras in session_bytes + session_init (mirror Strata); check gdn_buffers_bytes controller span capacity
- [ ] record.hpp/.cpp: WindowRecorder runs `loop_plan_`; pre/post take sidx; gdn_idx/qsa_idx lookups → stp slots; lazy disabled when loop_on
- [ ] record_layer.cpp pre(): entry+mixer at step; PLE gate `pass==0`; pending = stp.pending_before; mid_ok gate; gs/pub ring indices → sidx; router: has_gate_l → skip fused-router, own GEMV + loop_lora_add + top10; sh_read off when has_sh_lora; shared_expert_multi(+loop pass/layer)
- [ ] record_gdn.cpp: has_gdn_lora → plain fallback + adds (qkv,z,out) + ab scratch GEMVs + lora + loop_gdn_ab_epilogue; slot = stp.gdn_slot
- [ ] record_qsa.cpp: fused paths gate on has_qsa_l; adds q/k/v/o; slot = stp.qsa_slot
- [ ] record_moe.cpp post(): ring = sidx+1; landed/pub indices → sidx; tail: `l==n_layers-1 && pass==0`; materialize_after block (gr_write + cvec + anchor/mprev saves + LoopCD); fuse_head_gr=false when loop
- [ ] execution.cpp serve_poll: steps = loop_plan_.size(), layer = loop_plan_[k].layer
- [ ] capture/batch_capture/head: window sequence follows plan; batch_rec + loop: unsupported (drafting off ⇒ T=1 windows)
- [ ] commit.cpp: gdn span n_layers = gdn_alloc when loop; QSA commit entries per plan visit (extra slots' raw/tail rows exist; check kQsaCommitMaxLayers)

Prefill:
- [ ] state.hpp Impl: R_anchor/R_mprev/R_m0 chunk buffers when loaded
- [ ] driver loop over plan per chunk; entry/mixer at core pass boundaries; adds at the same projections as decode; state commits to pass slots; anchor after prelude; LoopCD at last core end
- [ ] prefill shared expert + router + qsa/gdn adds mirror

Docs: docs/LOOPED_ADAPTER.md adapted (flags, no-capture/draft-off caveats).

Boot test (with Matt, window): config copy of dq8-p1-int8-mcp-el.json +
`loop-adapter: /models/looped/ckpt_final.safetensors`, `loop-passes: 2`, context 32768,
1 session, port :8013, image v0.6.0-ui with the new bin/basalt + serve bind from repo-loop.
Free tests: T=1 (adapter given) must equal stock tokens; no-adapter build == production tokens (T=1 identity of the wiring).
