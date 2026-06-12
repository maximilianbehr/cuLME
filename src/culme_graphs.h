/* MIT License
 *
 * Copyright (c) 2026 Maximilian Behr
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

/*-----------------------------------------------------------------------------
 * opt-in CUDA graph capture of the triangular substitution phase
 *
 * when the graph mode is enabled (culme_setGraphMode) and a non-default
 * stream is set, the triangular drivers capture the complete substitution
 * phase (diagonal kernels and update gemms) into a CUDA graph on first use
 * and replay the cached executable on subsequent calls with the same
 * configuration, the cache key covers the equation structure, the dimensions,
 * the block partition and all device pointers
 *
 * the graph must not read host memory at replay time, therefore the wavefront
 * descriptors and the pointer arrays of the grouped batched gemms are
 * uploaded into a per-entry device arena before the capture, replays reuse
 * the arena as is
 *
 * the cache is thread local (like the handle cache), holds a small LRU set of
 * executables and owns the device arenas
 *-----------------------------------------------------------------------------*/
/* external linkage on purpose: the thread-local state must be shared between
 * all translation units of the library (a static inline function would give
 * every .cu file its own copy) */
inline int &culme_graphModeRef() {
    thread_local int mode = 0;
    return mode;
}

/*-----------------------------------------------------------------------------
 * FNV-1a hash of the cache key components
 *-----------------------------------------------------------------------------*/
struct culme_fnv {
    uint64_t h = 1469598103934665603ull;

    void add(const void *data, const size_t bytes) {
        const unsigned char *p = static_cast<const unsigned char *>(data);
        for (size_t i = 0; i < bytes; ++i) {
            h = (h ^ p[i]) * 1099511628211ull;
        }
    }

    void addU64(const uint64_t v) {
        add(&v, sizeof(v));
    }

    void addPtr(const void *p) {
        addU64(reinterpret_cast<uintptr_t>(p));
    }

    void addInt(const int v) {
        addU64(static_cast<uint64_t>(static_cast<int64_t>(v)));
    }
};

constexpr int CULME_GRAPHCACHE = 16;

struct culme_graphEntry {
    uint64_t key = 0;       /* full configuration hash, 0 = empty slot */
    uint64_t structKey = 0; /* hash without device pointers (for exec update) */
    cudaGraphExec_t exec = nullptr;
    void *dArena = nullptr; /* descriptors + grouped gemm pointer arrays */
    size_t dArenaBytes = 0;
    uint64_t tick = 0;

    void destroy() {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (dArena) {
            cudaFree(dArena);
            dArena = nullptr;
        }
        dArenaBytes = 0;
        key = 0;
        structKey = 0;
        tick = 0;
    }
};

struct culme_graphCache_t {
    culme_graphEntry entries[CULME_GRAPHCACHE];
    uint64_t tick = 0;
    unsigned char *hArena = nullptr; /* growable host scratch of the collected flush slices */
    size_t hArenaCap = 0;            /* capacity in bytes */

    ~culme_graphCache_t() {
        clear();
        free(hArena);
    }

    void clear() {
        for (int i = 0; i < CULME_GRAPHCACHE; ++i) {
            entries[i].destroy();
        }
    }

    culme_graphEntry *find(const uint64_t key) {
        for (int i = 0; i < CULME_GRAPHCACHE; ++i) {
            if (entries[i].exec != nullptr && entries[i].key == key) {
                entries[i].tick = ++tick;
                return &entries[i];
            }
        }
        return nullptr;
    }

    culme_graphEntry *findStruct(const uint64_t structKey) {
        for (int i = 0; i < CULME_GRAPHCACHE; ++i) {
            if (entries[i].exec != nullptr && entries[i].structKey == structKey) {
                entries[i].tick = ++tick;
                return &entries[i];
            }
        }
        return nullptr;
    }

    /* least recently used slot for a new entry */
    culme_graphEntry *lru() {
        culme_graphEntry *best = &entries[0];
        for (int i = 0; i < CULME_GRAPHCACHE; ++i) {
            if (entries[i].exec == nullptr) {
                return &entries[i];
            }
            if (entries[i].tick < best->tick) {
                best = &entries[i];
            }
        }
        best->destroy();
        return best;
    }

    /* host scratch for cap bytes, grows geometrically */
    unsigned char *hostArena(const size_t cap) {
        if (cap > hArenaCap) {
            size_t newCap = (hArenaCap > 0) ? hArenaCap : 16384;
            while (newCap < cap) {
                newCap *= 2;
            }
            unsigned char *p = static_cast<unsigned char *>(realloc(hArena, newCap));
            if (p == nullptr) {
                return nullptr;
            }
            hArena = p;
            hArenaCap = newCap;
        }
        return hArena;
    }
};

inline culme_graphCache_t &culme_graphCacheRef() {
    thread_local culme_graphCache_t cache;
    return cache;
}
