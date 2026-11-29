// rewarm_span_test — KV-R3 bench rows B1/B2/B2' (KV-R3-DESIGN.md §3): the pure span law, CPU-only.
// Row values recomputed from the formulas (fp16: cell_bytes 2048 B; granule 2 MiB -> kv_step 1024
// cells; context 131072) — reviewA L4's recomputation, adopted as seeds. No eyeballed boundaries.
#include "basalt/models/inkling2/kv_span.hpp"

#include <cstdio>
#include <cstdint>

using namespace basalt::models::inkling2;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}

// The byte mirror rewarm applies at the run end (session.cpp:621): the span ends on the grid; a
// short tail piece stays where it is (host) — this is the margin-0 ceiling.
static int64_t grid_end(int64_t hi_cells, uint64_t cb, uint64_t gran) {
    const uint64_t bytes = (uint64_t) hi_cells * cb;
    return (int64_t) ((bytes + gran - 1) / gran * gran / cb);
}

int main() {
    const int64_t ctx = 131072, step = 8192;            // OFF's constant: today's +kElasticKvStep
    const uint64_t cb = 2048, gran = 1ull << 21;        // fp16 cell bytes; the 2 MiB granule
    const int64_t kv_step = (int64_t) (gran / cb);      // 1024 cells per granule
    check(kv_step == 1024, "kv_step = granule / cell_bytes");

    // B1 raw span law.
    check(rewarm_span_hi(ctx, 40961, 40961, false, step) == 49153, "B1 OFF straddle raw = pos+8192");
    check(rewarm_span_hi(ctx, 40961, 40961, true, step) == 40961, "B1 ON straddle raw = max(pos,live)");
    check(rewarm_span_hi(ctx, 40961, 49152, true, step) == 49152, "B1 ON live tail above pos (max load-bearing)");
    check(rewarm_span_hi(40960, 40000, 40000, true, step) == 40000, "B1 ON clamp raw");
    check(rewarm_span_hi(40960, 40000, 40000, false, step) == 40960, "B1 OFF clamp");

    // B1 through the byte mirror — the ends the engine actually moves (reviewA's rows A-D).
    check(grid_end(rewarm_span_hi(ctx, 40961, 40961, true, step), cb, gran) == 41984, "B1 A ON grid 41984 (one tail step)");
    check(grid_end(rewarm_span_hi(ctx, 40961, 40961, false, step), cb, gran) == 50176, "B1 A OFF grid 50176");
    check(grid_end(rewarm_span_hi(ctx, 40961, 49152, true, step), cb, gran) == 49152, "B1 B ON grid 49152");
    check(grid_end(rewarm_span_hi(ctx, 40960, 40960, true, step), cb, gran) == 40960, "B1 C exact grid: no tail");
    check(grid_end(rewarm_span_hi(ctx, 40960, 40960, false, step), cb, gran) == 49152, "B1 C OFF 49152");
    check(grid_end(rewarm_span_hi(40960, 40000, 40000, true, step), cb, gran) == 40960, "B1 D ON clamped exact 40960");

    // B2 grow-target law.
    check(grow_target(ctx, 40000, kv_step) == 40960, "B2 climb to grid");
    check(grow_target(ctx, 40960, kv_step) == 40960, "B2 exact grid stays");
    check(grow_target(40960, 40000, kv_step) == 40960, "B2 clamp");
    check(grow_target(ctx, 1, kv_step) == 1024, "B2 one cell climbs one granule");

    // B2' df2 rings: raw positions vs the grid target is exactly what D4 switches (block parametric).
    const int64_t block = 8;
    check(df2_ring_cells(1030, 1000, block) == 1008, "B2' raw positions");
    check(df2_ring_cells(1030, 1024, block) == 1030, "B2' grid target reaches the ring (quantizes)");
    check(df2_ring_cells(64, 1000, block) == 64, "B2' ring clamp unchanged either way");

    std::printf(fails ? "rewarm_span_test: %d FAILED\n" : "rewarm_span_test: ok (%d failures)\n", fails);
    return fails ? 1 : 0;
}
