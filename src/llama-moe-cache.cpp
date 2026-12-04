#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
// key_layer_of[il] is the layer whose keys, slot map, CRF and clock layer il uses: il itself, or with LLAMA_MOE_CACHE_DEDUP
// the first layer of the group with the same expert tensors (the passes of a looped layer share one entry per expert)
struct moe_cache_lru {
    static constexpr int n_class_max = 16;

    // LLAMA_MOE_CACHE_HALF_LIFE (default 64 tokens; replays of Inkling 2 decode traces: 0.4-0.6 % fewer misses than 128)
    float crf_half_life = 64.0f;
    int   n_class       = 7; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) + 1: class of CRF_max, plus one

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class_max];
    int32_t tail[n_class_max];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    std::vector<uint8_t> inflight; // [n_slots] a background upload into the slot may still run: not a victim
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)
    std::vector<int32_t> key_layer_of; // [n_layer] see above, the identity unless LLAMA_MOE_CACHE_DEDUP

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<int32_t> skipped;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        if (const char * v = getenv("LLAMA_MOE_CACHE_HALF_LIFE"); v != nullptr && atof(v) > 0.0) {
            crf_half_life = (float) atof(v);
        }
        n_class = std::clamp((int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1, 1, n_class_max);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        inflight.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        key_layer_of.resize(n_layer);
        for (int32_t il = 0; il < n_layer; ++il) {
            key_layer_of[il] = il;
        }
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s]) && !inflight[s]) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    // il_app is the layer application of the lookup, its keys are those of il = key_layer_of[il_app]
    // only the application il == il_app advances the clock, so a shared layer ages once per token like the others
    // skip_w (one token, or nullptr): router weights of ids; a miss whose weight is below skip_thr of the sum of the weights
    // is skipped: it reads a zero slot and is not computed on the CPU, so it adds nothing (LLAMA_MOE_CACHE_SKIP)
    template <typename F>
    bool plan(int32_t il_app, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, const float * skip_w = nullptr, float skip_thr = 0.0f,
            size_t * n_skip = nullptr) {
        const int32_t il = key_layer_of[il_app];
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // one token: skip the misses with a small router weight, each reads its own zero slot after the CPU ones
        skipped.clear();
        if (skip_w != nullptr && n_tokens == 1 && n_zero > 0) {
            float sum = 0.0f;
            for (int32_t k = 0; k < n_used; ++k) {
                sum += skip_w[k];
            }
            size_t keep = 0;
            for (int32_t e : misses) {
                float w = 0.0f;
                for (int32_t k = 0; k < n_used; ++k) {
                    if (ids[k] == e) {
                        w = skip_w[k];
                    }
                }
                if (sum > 0.0f && w < skip_thr*sum) {
                    skipped.push_back(e);
                } else {
                    misses[keep++] = e;
                }
            }
            misses.resize(keep);
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // the skipped misses: zero slots after the ones of the CPU misses (one token: at most n_used misses in all)
        if (!skipped.empty()) {
            int32_t z = 0;
            for (int32_t e : skipped) {
                while (z < n_zero && std::any_of(cpu.begin(), cpu.end(), [&](const fill & f) { return f.slot == n_slots + z; })) {
                    z++;
                }
                if (z >= n_zero) {
                    misses.push_back(e); // no zero slot left: a normal miss
                    continue;
                }
                slots[e] = n_slots + z++;
            }
            if (n_skip != nullptr) {
                *n_skip += skipped.size();
            }
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        // assumes the key layer is the first application of the shared tensors in every graph (true for
        // inkling2_loop: pass 1 uses il = physical layer, src/models/inkling2-loop.cpp:98-101); else the clock of a shared
        // layer advances on a later pass, which changes only cache decisions, not results
        if (il == il_app) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the tensor that holds the data: a looped layer's later passes read views of its weights (inkling2_loop)
static const ggml_tensor * llama_moe_cache_base(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

// the same tensors in the same order, a view counting as the tensor it views
static bool llama_moe_cache_same_bases(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
        [](const ggml_tensor * x, const ggml_tensor * y) { return llama_moe_cache_base(x) == llama_moe_cache_base(y); });
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        // LLAMA_MOE_CACHE_ASYNC_FILL: second backend on the device (own stream) that fills cache slots in the background
        ggml_backend_t       fill_backend = nullptr;
        ggml_backend_event_t ev_compute   = nullptr; // compute stream position the fill must wait for
        ggml_backend_event_t ev_fill      = nullptr; // fills of the last copy() done
        std::vector<ggml_backend_event_t> ring;     // LLAMA_MOE_CACHE_PREDICT: one event per batch of background fills
        size_t ring_pos = 0;
        bool fill_failed = false;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        size_t n_phys = 0;                // layers with their own expert tensors (all of them unless LLAMA_MOE_CACHE_DEDUP)
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    // background fills: the expert is computed on the CPU for the token that missed it, and its slot is uploaded on the
    // fill stream; the slot map points to the slot from the next plan on, once the upload is known to be done
    struct pending_fill {
        int32_t ig;      // group
        int32_t key_il;  // key layer (the slot map that gets the entry)
        int32_t expert;
        int32_t slot;
        int32_t dev;
        ggml_backend_event_t ev = nullptr; // LLAMA_MOE_CACHE_PREDICT: done when this event is
        bool predicted = false;
    };
    std::vector<pending_fill> pending;
    bool async_fill = false;
    size_t n_async_fill = 0;

    // LLAMA_MOE_CACHE_PREDICT=N: in decode, up to N experts that the next layer application is predicted to select (its
    // router on this application's router input, see build_moe_ffn) are uploaded in the background; a background fill
    // becomes a hit only once its upload is done (event query), it never waits
    int32_t predict_max = 0;
    // LLAMA_MOE_CACHE_SKIP=f: in decode, misses with a router weight below f of the token's weight sum are not computed
    float skip_thr = 0.0f;
    // LLAMA_MOE_CACHE_PREFETCHED_IDS=0: read the selected experts from the device even if the scheduler has a host copy
    bool use_prefetched = true;
    std::vector<ggml_tensor *> w_of;   // [n_layer] router weights of the selected experts, nullptr if none
    std::vector<float> w_ids;
    size_t n_skipped = 0;
    std::vector<ggml_tensor *> pred_of;   // [n_layer] predicted experts of the next application, nullptr if none
    std::vector<int32_t> pred_ids;
    std::vector<moe_cache_lru::fill> pred_fills;
    size_t n_pred_fill = 0, n_pred_commit = 0, n_pred_dup = 0, n_pred_lost = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_DEDUP: layers that share their expert tensors (the passes of a looped layer) share one cache entry per expert
    // 1 (default): shared entries, the host experts and the budget count each tensor once; 0: one entry per layer;
    // 2: shared entries, the host experts and the budget per layer as with 0 (the same slots as 0, to isolate the keying)
    int32_t dedup = 1;
    std::vector<int32_t> key_layer_of; // [n_layer] layer whose cache entries layer il uses, -1 if not cached

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        if (const char * v = getenv("LLAMA_MOE_CACHE_ASYNC_FILL"); v != nullptr && atoi(v) != 0) {
            async_fill = true;
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREDICT"); v != nullptr && atoi(v) > 0) {
            predict_max = atoi(v);
        }
        pred_of.assign(model.layers.size(), nullptr);
        w_of.assign(model.layers.size(), nullptr);
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFETCHED_IDS"); v != nullptr) {
            use_prefetched = atoi(v) != 0;
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_SKIP"); v != nullptr && atof(v) > 0.0) {
            skip_thr = (float) atof(v);
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_DEDUP"); v != nullptr && *v != '\0') {
            dedup = std::clamp(atoi(v), 0, 2);
        }
        // dedup with a CPU share: a zero slot that a pass leaves in the shared slot map is only read again if a later pass
        // selects that expert, and then plan() sees it as a miss (>= n_slots) and plans it anew. The zero slots hold zeros
        // on the device and each application has its own CPU map, so the passes do not see each other's CPU experts.
        key_layer_of.assign(model.layers.size(), -1);
        // first layer of each group that reads an expert tensor, by group and tensor
        std::map<std::pair<size_t, const ggml_tensor *>, int32_t> first_layer;
        std::unordered_set<const ggml_tensor *> counted;

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            const bool has_scales = n_scalar > 0 || std::any_of(scale_rows.begin(), scale_rows.end(),
                    [](const std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT> & r) { return r[0] > 0 || r[1] > 0; });

            // a layer that reads the same expert tensors as an earlier layer of the group uses the entries of that layer
            // (not for layers with expert scales, whose slots also hold the scales: untested together)
            key_layer_of[il] = (int32_t) il;
            if (dedup > 0 && !has_scales) {
                const std::pair<size_t, const ggml_tensor *> fk = { (size_t) (it - groups.begin()), llama_moe_cache_base(experts[0]) };
                const auto it_first = first_layer.find(fk);
                if (it_first == first_layer.end()) {
                    first_layer[fk] = (int32_t) il;
                } else if (llama_moe_cache_same_bases(llama_moe_cache_layer_experts(model.layers[it_first->second]), experts)) {
                    // same tensors in the same order
                    key_layer_of[il] = it_first->second;
                }
            }
            if (key_layer_of[il] == (int32_t) il) {
                it->n_phys++;
            }

            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const ggml_tensor * t = experts[ip];
                if (dedup == 1 && !has_scales && !counted.insert(llama_moe_cache_base(t)).second) {
                    continue; // counted once, with the first layer that reads it
                }
                const size_t bytes = ggml_nbytes(t) + (scale_rows[ip][0] + scale_rows[ip][1])*t->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = (dedup == 1 ? g.n_phys : g.layers.size())*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            for (int32_t il : g.layers) {
                g.lru.key_layer_of[il] = key_layer_of[il];
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
                // the layers that share entries read and upload the slot map data of their key layer, their own data is unused
                // copy_experts (large batches with op offload) reads the key layer's slots through bindings[w].il, the last layer bound to w
                // each keeps its own slot map tensor, so that each lookup is an input of its own split and gets its own copy callback
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr && g.lru.key_layer_of[il] != il) {
                        g.lru.slot_map[il] = g.lru.slot_map[g.lru.key_layer_of[il]];
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id != (int32_t) id) {
                    continue;
                }
                if (dedup == 0) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                } else {
                    // a share of the distinct experts; tokens worth = slots per expert lookup of one token over all applications
                    LLAMA_LOG_INFO("%s: %2zu layers (%zu with their own experts, shared entries, mode %d), %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), g.n_phys, dedup, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.n_phys*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (n_async_fill > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu experts filled in the background\n", n_async_fill);
        }
        if (n_skipped > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu missed experts skipped (router weight < %.3f of the sum)\n", n_skipped, skip_thr);
        }
        if (n_pred_fill > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: %zu predicted experts uploaded: %zu entered the cache, %zu were cached meanwhile, %zu evicted before done\n",
                    n_pred_fill, n_pred_commit, n_pred_dup, n_pred_lost);
        }
        for (auto & d : devices) {
            if (d.fill_backend) {
                ggml_backend_synchronize(d.fill_backend);
            }
            for (ggml_backend_event_t ev : d.ring) {
                ggml_backend_event_free(ev);
            }
            if (d.ev_compute) {
                ggml_backend_event_free(d.ev_compute);
            }
            if (d.ev_fill) {
                ggml_backend_event_free(d.ev_fill);
            }
            if (d.fill_backend) {
                ggml_backend_free(d.fill_backend);
            }
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    bool has_expert(const ggml_tensor * w, int64_t e) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return false;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        const int32_t * slots = g.lru.slot_map[b.il];
        return slots != nullptr && slots[e] < g.n_slots;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        // the scheduler usually read them already, into pinned host memory for the CPU experts: a synchronous read of a few
        // bytes into pageable memory costs ~7 us per layer
        const void * sel_host = sched != nullptr && use_prefetched ? ggml_backend_sched_get_prefetched(sched, sel) : nullptr;
        if (sel_host != nullptr) {
            memcpy(ids.data(), sel_host, ggml_nbytes(sel));
        } else {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        }
        // the experts predicted for the next application, computed with the selected ones
        const ggml_tensor * pred = predict_max > 0 && sel->src[0]->ne[1] == 1 ? pred_of[il] : nullptr;
        if (pred != nullptr && pred->buffer != nullptr && !ggml_backend_buffer_is_host(pred->buffer) && pred->type == GGML_TYPE_I32) {
            pred_ids.resize(ggml_nelements(pred));
            ggml_backend_tensor_get_async(backend, pred, pred_ids.data(), 0, ggml_nbytes(pred));
        } else {
            pred_ids.clear();
        }
        const ggml_tensor * wsel = skip_thr > 0.0f && sel->src[0]->ne[1] == 1 ? w_of[il] : nullptr;
        if (wsel != nullptr && wsel->buffer != nullptr && !ggml_backend_buffer_is_host(wsel->buffer) && wsel->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(wsel) && ggml_nelements(wsel) == ggml_nelements(sel)) {
            w_ids.resize(ggml_nelements(wsel));
            ggml_backend_tensor_get_async(backend, wsel, w_ids.data(), 0, ggml_nbytes(wsel));
        } else {
            w_ids.clear();
        }
        ggml_backend_synchronize(backend);

        // with prediction: the background fills whose uploads are done enter the cache, the others stay pending, no wait
        if (predict_max > 0) {
            commit_pending(false);
        }

        // background fills of earlier plans: wait for their uploads (long done in practice), then point the slot maps at
        // them; after the synchronize above, so no slot map upload of an earlier copy is still reading the host data
        if (!pending.empty() && predict_max == 0) {
            for (auto & d : devices) {
                if (d.ev_fill != nullptr) {
                    ggml_backend_event_synchronize(d.ev_fill);
                }
            }
            for (const auto & f : pending) {
                group & gf = groups[f.ig];
                // the slot still holds the key it was filled for, unless a later plan evicted it meanwhile
                if (gf.lru.key_of[f.slot] == gf.lru.make_key(f.key_il, f.expert)) {
                    gf.lru.slot_map[f.key_il][f.expert] = f.slot;
                }
            }
            pending.clear();
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit,
                    w_ids.empty() ? nullptr : w_ids.data(), skip_thr, &n_skipped)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        // background fill (decode only: one token, so the zero slots are simply the next free ones after the CPU experts)
        bg_fills.clear();
        if (async_fill && has_cpu && share_q > 0 && sel->src[0]->ne[1] == 1 && !fills.empty() && ensure_fill_backend(g.id)) {
            const int32_t key_il = g.lru.key_layer_of[il];
            int32_t * slots = g.lru.slot_map[key_il];
            int32_t z = (int32_t) cpu.size();
            size_t keep = 0;
            for (const auto & f : fills) {
                if (z >= n_zero) {
                    fills[keep++] = f; // no zero slot left: upload as before
                    continue;
                }
                bg_fills.push_back(f);
                slots[f.expert] = g.lru.n_slots + z; // this token: computed on the CPU, the device reads a zero slot
                cpu.push_back({ f.expert, g.lru.n_slots + z });
                pending.push_back({ l.ig, key_il, f.expert, f.slot, g.id });
                if (predict_max > 0) {
                    g.lru.inflight[f.slot] = 1;
                }
                z++;
            }
            fills.resize(keep);
            n_async_fill += bg_fills.size();
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!bg_fills.empty()) {
            device & d = devices[g.id];
            // the fill overwrites slots whose previous experts earlier graphs may still read: wait for those
            ggml_backend_event_record(d.ev_compute, backend);
            ggml_backend_event_wait(d.fill_backend, d.ev_compute);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                for (const auto & f : bg_fills) {
                    ggml_backend_tensor_set_async(d.fill_backend, bank, (const uint8_t *) w->data + f.expert*expert_size, f.slot*expert_size, expert_size);
                    bytes += expert_size;
                }
            }
            ggml_backend_event_record(d.ev_fill, d.fill_backend);
            if (predict_max > 0) {
                ggml_backend_event_t ev = next_ring_event(g.id);
                ggml_backend_event_record(ev, d.fill_backend);
                for (auto & p : pending) {
                    if (p.ev == nullptr) {
                        p.ev = ev;
                    }
                }
            }
        }


        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        // (with shared entries, g.lru.slot_map[il] is the data of the key layer; the next copy of any layer of the group also
        // synchronizes before plan() changes it, so this upload has completed before the data changes)
        // relies on ggml_backend_synchronize above (ids read-back) completing the previous slot map upload
        // of the key layer before plan() changes its data; a pageable-memory H2D copy may also be staged at once
        ggml_backend_tensor_set_async(backend, dst, g.lru.slot_map[il], 0, ggml_nbytes(l.slot_map));

        // predicted experts of the next application: upload the uncached ones in the background, after the slot map,
        // so that this layer's own uploads do not wait behind them in the copy engine (the slot map data is staged at once,
        // pageable host memory; an expert this plan selected is never evicted for a prediction)
        // LLAMA_MOE_CACHE_PREDICT_DRY=1: predict and read back, but upload nothing (cost of the prediction alone)
        static const bool pred_dry = [] { const char * v = getenv("LLAMA_MOE_CACHE_PREDICT_DRY"); return v && atoi(v) != 0; }();
        if (!pred_ids.empty() && !pred_dry) {
            predict_fills(backend, il, l, g);
        }

        return true;
    }

    std::vector<moe_cache_lru::fill> bg_fills;

    // LLAMA_MOE_CACHE_PREDICT: background fills whose upload is done (or all, with force) enter the slot maps
    // called after a synchronize of the compute backend, so no slot map upload is still reading the host data
    void commit_pending(bool force) {
        size_t keep = 0;
        for (size_t i = 0; i < pending.size(); ++i) {
            const pending_fill & f = pending[i];
            if (f.ev != nullptr && !force && !ggml_backend_event_query(f.ev)) {
                pending[keep++] = f;
                continue;
            }
            if (f.ev != nullptr && force) {
                ggml_backend_event_synchronize(f.ev);
            }
            moe_cache_lru & lru = groups[f.ig].lru;
            lru.inflight[f.slot] = 0;
            if (lru.key_of[f.slot] != lru.make_key(f.key_il, f.expert)) {
                n_pred_lost += f.predicted; // evicted for another expert meanwhile
                continue;
            }
            int32_t & m = lru.slot_map[f.key_il][f.expert];
            if (m >= lru.n_slots) {
                m = f.slot; // not cached (or computed on the CPU this token): from now on in the slot
                n_pred_commit += f.predicted;
            } else if (m != f.slot) {
                // a later plan cached it in another slot meanwhile: free this one
                lru.key_of[f.slot] = -1;
                lru.n_filled--;
                n_pred_dup += f.predicted;
            }
        }
        pending.resize(keep);
    }

    // the next event of the ring; an event that pending fills still wait for is waited for first (rare: 64 batches)
    ggml_backend_event_t next_ring_event(int32_t id) {
        device & d = devices[id];
        ggml_backend_event_t ev = d.ring[d.ring_pos];
        d.ring_pos = (d.ring_pos + 1) % d.ring.size();
        if (std::any_of(pending.begin(), pending.end(), [&](const pending_fill & f) { return f.ev == ev; })) {
            ggml_backend_event_synchronize(ev);
            commit_pending(false);
        }
        return ev;
    }

    // upload up to predict_max experts that the next application il + 1 is predicted to select and that are not cached
    void predict_fills(ggml_backend_t backend, int32_t il, const layer & l, const group & g) {
        const int32_t j = il + 1;
        if (j >= (int32_t) layers.size() || layers[j].ig < 0) {
            return;
        }
        const layer & lj = layers[j];
        group & gj = groups[lj.ig];
        if (gj.lru.n_slots == 0 || !ensure_fill_backend(gj.id)) {
            return;
        }
        const int32_t kl = gj.lru.key_layer_of[j];
        if (kl < 0) {
            return;
        }
        // in the group of this application, the experts its plan selected must stay (this split reads them)
        const int32_t protect = lj.ig == l.ig ? g.lru.key_layer_of[il] : kl;
        pred_fills.clear();
        for (int32_t e : pred_ids) {
            if ((int32_t) pred_fills.size() >= predict_max) {
                break;
            }
            if (e < 0 || e >= gj.lru.n_expert || gj.lru.slot_map[kl][e] < gj.lru.n_slots) {
                continue; // cached
            }
            const int32_t key = gj.lru.make_key(kl, e);
            if (std::any_of(pending.begin(), pending.end(), [&](const pending_fill & f) {
                    return f.ig == lj.ig && gj.lru.key_of[f.slot] == key; })) {
                continue; // already on its way
            }
            const int32_t s = gj.lru.victim(protect);
            const int32_t old = gj.lru.key_of[s];
            if (old >= 0) {
                int32_t & m = gj.lru.slot_map[gj.lru.key_layer(old)][gj.lru.key_expert(old)];
                if (m == s) {
                    m = gj.lru.empty;
                }
            } else {
                gj.lru.n_filled++;
            }
            gj.lru.key_of[s] = key;
            gj.lru.move(s, gj.lru.crf[key] >= 1.0f ? gj.lru.class_of(key) : 0);
            gj.lru.inflight[s] = 1;
            pred_fills.push_back({ e, s });
        }
        if (pred_fills.empty()) {
            return;
        }
        device & d = devices[gj.id];
        // the slots may hold experts that earlier work on the compute stream still reads
        ggml_backend_event_record(d.ev_compute, d.backend);
        ggml_backend_event_wait(d.fill_backend, d.ev_compute);
        for (size_t ip = 0; ip < lj.experts.size(); ++ip) {
            const ggml_tensor * w    = lj.experts[ip];
            ggml_tensor       * bank = gj.banks[ip];
            const size_t expert_size = w->nb[2];
            // LLAMA_MOE_CACHE_PREDICT_CHUNK=bytes: smaller copies, so that the small copies of the compute stream can go between them
            static const size_t chunk = [] { const char * v = getenv("LLAMA_MOE_CACHE_PREDICT_CHUNK"); return v ? (size_t) atoll(v) : (size_t) 0; }();
            for (const auto & f : pred_fills) {
                const uint8_t * src = (const uint8_t *) w->data + f.expert*expert_size;
                for (size_t o = 0; o < expert_size; o += chunk ? chunk : expert_size) {
                    const size_t n = std::min(expert_size - o, chunk ? chunk : expert_size);
                    ggml_backend_tensor_set_async(d.fill_backend, bank, src + o, f.slot*expert_size + o, n);
                }
            }
        }
        ggml_backend_event_t ev = next_ring_event(gj.id);
        ggml_backend_event_record(ev, d.fill_backend);
        for (const auto & f : pred_fills) {
            pending.push_back({ lj.ig, kl, f.expert, f.slot, gj.id, ev, true });
        }
        n_pred_fill += pred_fills.size();
        GGML_UNUSED(backend);
    }

    bool ensure_fill_backend(int32_t id) {
        device & d = devices[id];
        if (d.fill_backend != nullptr || d.fill_failed) {
            return d.fill_backend != nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        d.fill_backend = ggml_backend_dev_init(dev, nullptr);
        bool ring_ok = true;
        if (d.fill_backend != nullptr) {
            d.ev_compute = ggml_backend_event_new(dev);
            d.ev_fill    = ggml_backend_event_new(dev);
            for (int i = 0; i < (predict_max > 0 ? 64 : 0); ++i) {
                d.ring.push_back(ggml_backend_event_new(dev));
                ring_ok = ring_ok && d.ring.back() != nullptr;
            }
        }
        if (d.fill_backend == nullptr || d.ev_compute == nullptr || d.ev_fill == nullptr || !ring_ok) {
            LLAMA_LOG_WARN("llama_moe_cache: background fill disabled on %s (no second stream or events)\n", ggml_backend_dev_name(dev));
            d.fill_failed = true;
            return false;
        }
        LLAMA_LOG_INFO("llama_moe_cache: background fill enabled on %s\n", ggml_backend_dev_name(dev));
        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    if ((size_t) il < pimpl->pred_of.size()) {
        pimpl->pred_of[il] = layer.pred_next;
        pimpl->w_of[il]    = layer.weights;
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::predict_enabled() const {
    return pimpl->predict_max > 0;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched) {
    return pimpl->copy(backend, src, dst, graph, sched);
}

bool llama_moe_cache::has_expert(const ggml_tensor * w, int64_t e) const {
    return pimpl->has_expert(w, e);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
