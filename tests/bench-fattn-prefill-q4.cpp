// Prefill attention of Inkling 2 at long contexts: one ubatch of queries at the end of a long q4_0 K/V cache, position
// bias, causal mask from the positions, sinks. Times the first GPU backend only.
//   bench-fattn-prefill-q4 [cells=240000] [queries=2048] [reps=5]
// Run with the GGML_CUDA_FATTN_* settings of the launcher.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    const int cells = argc > 1 ? atoi(argv[1]) : 240000;
    const int nq    = argc > 2 ? atoi(argv[2]) : 2048;
    const int reps  = argc > 3 ? atoi(argv[3]) : 5;
    constexpr int width = 128, heads = 24, kv_heads = 8, bins = 129;
    GGML_ASSERT(nq <= cells);

    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    GGML_ASSERT(gpu);

    ggml_context * ctx = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, nq, heads, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, width, cells, kv_heads, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, width, cells, kv_heads, 1);
    ggml_tensor * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, heads, bins, nq);
    ggml_tensor * pos   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cells, 2);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f/sqrtf(width), 0, 0);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_flash_attn_ext_add_position_bias(out, table, pos);
    ggml_flash_attn_ext_set_mask_from_positions(out);
    if (!getenv("BENCH_PREC_DEFAULT")) {
        ggml_prec_set_acc(out, GGML_PREC_F32);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_supports_op(gpu, out));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(width*(size_t) cells*kv_heads);
    std::vector<uint8_t> qb(ggml_nbytes(k));
    for (ggml_tensor * t : { k, v }) {
        for (auto & x : f) {
            x = nd(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), qb.data(), 0, (int64_t) cells*kv_heads, width, nullptr);
        ggml_backend_tensor_set(t, qb.data(), 0, qb.size());
    }
    std::vector<float> qf(ggml_nelements(q)), tf(ggml_nelements(table)), sf(heads);
    for (auto & x : qf) { x = nd(rng); }
    for (auto & x : tf) { x = 0.5f*nd(rng); }
    for (auto & x : sf) { x = nd(rng); }
    // cells 0..cells-1 hold positions 0..cells-1, the queries are the last nq of them
    std::vector<int32_t> pf(2*(size_t) cells, -1);
    for (int c = 0; c < cells; ++c) {
        pf[c] = c;
    }
    for (int j = 0; j < nq; ++j) {
        pf[cells + j] = cells - nq + j;
    }
    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(table, tf.data(), 0, ggml_nbytes(table));
    ggml_backend_tensor_set(sinks, sf.data(), 0, ggml_nbytes(sinks));
    ggml_backend_tensor_set(pos, pf.data(), 0, ggml_nbytes(pos));

    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(gpu);
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        ggml_backend_graph_compute(gpu, graph);
    }
    ggml_backend_synchronize(gpu);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/reps;
    std::vector<float> o(ggml_nelements(out));
    ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out));
    double sum = 0.0;
    for (float x : o) {
        GGML_ASSERT(std::isfinite(x));
        sum += x;
    }
    // causal: query j sees cells - nq + j + 1 cells
    const double flops = 4.0*width*heads*((double) nq*(cells - nq) + 0.5*(double) nq*nq);
    printf("cells %d, queries %d: %.2f ms per call, %.1f TFLOPS, checksum %.6g\n", cells, nq, ms, flops/ms/1e9, sum);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return 0;
}
