#pragma once
// KV-R3: the pure span law lifted from Session's rewarm/ensure and DFlash2's ring growth so the
// bench rows B1/B2/B2' (KV-R3-DESIGN.md §3) ride the SAME code the engine runs. No engine state,
// no CUDA — the kv-rails law: numbers come from these formulas, never from eyeballing.
#include <algorithm>
#include <cstdint>

namespace basalt::models::inkling2 {

// The wake's rewarm span end (B1): OFF = today's +step write-ahead bet (kElasticKvStep);
// ON = the EXACT live span — incoming high-water vs this lane's live tail, whichever is higher.
// Context-clamped both ways. Grid alignment lives in the caller's byte mirror (session.cpp:621):
// that is the margin-0 law, nothing here.
inline int64_t rewarm_span_hi(int64_t context, int64_t pos_hi, int64_t live_top, bool exact, int64_t step) {
    const int64_t want = exact ? std::max(pos_hi, live_top) : pos_hi + step;
    return std::min(context, want);
}

// The grow target (B2, ensure_positions): climb to the next whole granule of cells (kv_step cells), clamped.
inline int64_t grow_target(int64_t context, int64_t positions, int64_t kv_step) {
    return std::min(context, (positions + kv_step - 1) / kv_step * kv_step);
}

// A DFlash2 ring's cells (B2', ring_cells_for): min(ring, span + one draft block).
inline int64_t df2_ring_cells(int64_t ring, int64_t positions, int64_t block) {
    return std::min(ring, positions + block);
}

}  // namespace basalt::models::inkling2
