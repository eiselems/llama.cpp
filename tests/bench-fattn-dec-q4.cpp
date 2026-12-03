// Decode attention of Inkling 2 at long contexts: one query, q4_0 K/V, position bias, sinks.
// Times the first GPU backend and compares its output with the CPU backend.
//   bench-fattn-dec-q4 [cells=240000] [reps=50]
// Run with GGML_CUDA_FATTN_DEC_Q4=1 (and the other GGML_CUDA_FATTN_* settings of the launcher) to time that kernel.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct graph_inst {
    ggml_context * ctx;
    ggml_cgraph * graph;
    ggml_tensor *q, *k, *v, *mask, *table, *pos, *sinks, *out;
    ggml_backend_buffer_t buf;
};

// cpu: the CPU backend takes precomputed bins (indexed bias) instead of positions
static graph_inst build(ggml_backend_t backend, int cells, bool cpu) {
    constexpr int width = 128, heads = 24, kv_heads = 8, bins = 129;
    graph_inst g{};
    g.ctx = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    g.q     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, width, 1, heads, 1);
    g.k     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_Q4_0, width, cells, kv_heads, 1);
    g.v     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_Q4_0, width, cells, kv_heads, 1);
    g.mask  = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, cells, 1, 1, 1);
    g.table = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, heads, bins, 1);
    g.pos   = cpu ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, cells, 1) : ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, cells, 2);
    g.sinks = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, heads);
    g.out = ggml_flash_attn_ext(g.ctx, g.q, g.k, g.v, g.mask, 1.0f/sqrtf(width), 0, 0);
    ggml_flash_attn_ext_add_sinks(g.out, g.sinks);
    if (cpu) {
        ggml_flash_attn_ext_add_indexed_bias(g.out, g.table, g.pos);
    } else {
        ggml_flash_attn_ext_add_position_bias(g.out, g.table, g.pos);
    }
    ggml_prec_set_acc(g.out, GGML_PREC_F32);
    g.graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.graph, g.out);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    GGML_ASSERT(g.buf);
    return g;
}

int main(int argc, char ** argv) {
    const int cells = argc > 1 ? atoi(argv[1]) : 240000;
    const int reps  = argc > 2 ? atoi(argv[2]) : 50;
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu && cpu);

    graph_inst a = build(gpu, cells, false), b = build(cpu, cells, true);

    // data: random K/V/Q, the last 300 cells empty (masked), positions 0..cells-1, the query at the last used cell
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(128*(size_t) cells*8);
    std::vector<uint8_t> qk(ggml_nbytes(a.k)), qv(ggml_nbytes(a.v));
    for (auto & x : f) { x = nd(rng); }
    ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), qk.data(), 0, (int64_t) cells*8, 128, nullptr);
    for (auto & x : f) { x = nd(rng); }
    ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), qv.data(), 0, (int64_t) cells*8, 128, nullptr);
    std::vector<float> q(128*24), table(24*129), sinks(24);
    for (auto & x : q) { x = 2.0f*nd(rng); }
    for (auto & x : table) { x = 0.5f*nd(rng); }
    for (auto & x : sinks) { x = nd(rng); }
    const int used = cells > 600 ? cells - 300 : cells;
    std::vector<ggml_fp16_t> mask(cells);
    std::vector<int32_t> pos(2*(size_t) cells, -1);
    for (int c = 0; c < cells; ++c) {
        mask[c] = ggml_fp32_to_fp16(c < used ? 0.0f : -INFINITY);
        pos[c] = c < used ? c : -1;
    }
    pos[cells] = used - 1;
    std::vector<int32_t> bins(cells);
    for (int c = 0; c < cells; ++c) {
        const int64_t d = (int64_t) (used - 1) - pos[c];
        bins[c] = pos[c] >= 0 && d >= 0 && d < 128 ? (int32_t) d : 128;
    }
    for (graph_inst * g : { &a, &b }) {
        ggml_backend_tensor_set(g->q, q.data(), 0, ggml_nbytes(g->q));
        ggml_backend_tensor_set(g->k, qk.data(), 0, qk.size());
        ggml_backend_tensor_set(g->v, qv.data(), 0, qv.size());
        ggml_backend_tensor_set(g->mask, mask.data(), 0, ggml_nbytes(g->mask));
        ggml_backend_tensor_set(g->table, table.data(), 0, ggml_nbytes(g->table));
        ggml_backend_tensor_set(g->pos, g == &b ? bins.data() : pos.data(), 0, ggml_nbytes(g->pos));
        ggml_backend_tensor_set(g->sinks, sinks.data(), 0, ggml_nbytes(g->sinks));
    }

    GGML_ASSERT(ggml_backend_graph_compute(gpu, a.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(gpu);
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        ggml_backend_graph_compute(gpu, a.graph);
    }
    ggml_backend_synchronize(gpu);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/reps;
    const double bytes = 2.0*ggml_row_size(GGML_TYPE_Q4_0, 128)*8*used;

    std::vector<float> og(ggml_nelements(a.out)), oc(ggml_nelements(b.out));
    ggml_backend_tensor_get(a.out, og.data(), 0, ggml_nbytes(a.out));
    GGML_ASSERT(ggml_backend_graph_compute(cpu, b.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(b.out, oc.data(), 0, ggml_nbytes(b.out));
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < og.size(); ++i) {
        GGML_ASSERT(std::isfinite(og[i]));
        max_err = std::max(max_err, (double) fabsf(og[i] - oc[i]));
        max_ref = std::max(max_ref, (double) fabsf(oc[i]));
    }
    printf("cells %d: %.1f us per call, %.1f GB/s of q4_0 K/V, max |gpu - cpu| %.3g (max |out| %.3g)\n",
            cells, us, bytes/us/1e3, max_err, max_ref);
    return 0;
}
