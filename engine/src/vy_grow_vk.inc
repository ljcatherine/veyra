/* Tensors that grow where they are. The addresses of the whole are taken at once, and memory is bound behind what is
 * there when more is needed (Vulkan's sparse binding). Nothing is copied, an old and a new buffer never exist side by
 * side, and a kernel sees one buffer that never moves. Included by q36_vulkan.c.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { VY_GROW_UNIT = 2u << 20, VY_GROW_BLOCKS = 512 }; /* memory comes in the PS5's large pages */

struct vy_block { VkDeviceMemory memory; unsigned char *data; uint64_t bytes; unsigned users; };
struct vy_piece { struct vy_block *block; uint64_t at, from, bytes; }; /* the tensor's bytes from at are the block's from from */
struct vy_growth { struct vy_piece *piece; unsigned count; uint64_t have; };

static uint64_t vy_grow_want(const q36_gpu_tensor *t, uint64_t bytes) {
    const uint64_t want = q36_round_up_u64(bytes, VY_GROW_UNIT);
    return want < t->alloc_bytes ? want : t->alloc_bytes;
}

bool q36_gpu_can_grow(void) { return q36_gpu_init() && q36_vk.sparse; }

static void vy_block_drop(struct vy_block *b) {
    if (!b || (b->users && --b->users)) return;
    if (b->data) vkUnmapMemory(q36_vk.device, b->memory);
    if (b->memory) vkFreeMemory(q36_vk.device, b->memory, NULL);
    free(b);
}

static struct vy_block *vy_block_new(uint32_t type, uint64_t bytes) {
    struct vy_block *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->bytes = bytes;
    const VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bytes, .memoryTypeIndex = type};
    if (vkAllocateMemory(q36_vk.device, &info, NULL, &b->memory) != VK_SUCCESS) b->memory = VK_NULL_HANDLE;
    else if (vkMapMemory(q36_vk.device, b->memory, 0, bytes, 0, (void **)&b->data) == VK_SUCCESS) return b;
    b->data = NULL;
    vy_block_drop(b);
    return NULL;
}

/* The same memory as other tensors have: the processor reads and writes it when a cache is saved or loaded. */
static uint32_t vy_grow_type(const q36_gpu_tensor *t) {
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(q36_vk.device, t->buffer, &req);
    if (!req.alignment || VY_GROW_UNIT % req.alignment) return UINT32_MAX;
    const VkMemoryPropertyFlags seen = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t cached = q36_vk_find_memory_type(req.memoryTypeBits, seen | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    return cached != UINT32_MAX ? cached : q36_vk_find_memory_type(req.memoryTypeBits, seen);
}

q36_gpu_tensor *q36_gpu_tensor_alloc_growing(uint64_t bytes) {
    if (!bytes || !q36_gpu_can_grow()) return NULL;
    pthread_mutex_lock(&q36_vk_mu);
    q36_gpu_tensor *t = calloc(1, sizeof *t);
    struct vy_growth *g = calloc(1, sizeof *g);
    if (t && g) {
        t->bytes = bytes;
        t->alloc_bytes = q36_round_up_u64(bytes, VY_GROW_UNIT);
        const VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
            .size = t->alloc_bytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(q36_vk.device, &info, NULL, &t->buffer) != VK_SUCCESS) t->buffer = VK_NULL_HANDLE;
        else if (vy_grow_type(t) != UINT32_MAX) {
            t->growth = g;
            pthread_mutex_unlock(&q36_vk_mu);
            return t;
        }
        if (t->buffer) vkDestroyBuffer(q36_vk.device, t->buffer, NULL);
    }
    free(t), free(g);
    pthread_mutex_unlock(&q36_vk_mu);
    return NULL;
}

/* The buffer first: its addresses must not outlive the memory behind them. */
static void vy_grow_free(q36_gpu_tensor *t) {
    vkDestroyBuffer(q36_vk.device, t->buffer, NULL);
    t->buffer = VK_NULL_HANDLE;
    q36_gpu_live_bytes -= t->growth->have;
    for (unsigned i = 0; i < t->growth->count; i++) vy_block_drop(t->growth->piece[i].block);
    free(t->growth->piece);
    free(t->growth);
    t->growth = NULL;
}

static bool vy_grow_bind(const VkSparseBufferMemoryBindInfo *infos, uint32_t count) {
    const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    if (vkCreateFence(q36_vk.device, &fci, NULL, &fence) != VK_SUCCESS) return false;
    const VkBindSparseInfo info = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .bufferBindCount = count, .pBufferBinds = infos};
    const bool ok = vkQueueBindSparse(q36_vk.queue, 1, &info, fence) == VK_SUCCESS &&
                    vkWaitForFences(q36_vk.device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    vkDestroyFence(q36_vk.device, fence, NULL);
    return ok;
}

uint64_t q36_gpu_tensor_held(const q36_gpu_tensor *t) { return !t ? 0 : t->growth ? t->growth->have : t->bytes; }

uint64_t q36_gpu_tensor_more(const q36_gpu_tensor *t, uint64_t bytes) {
    if (!t || !t->growth) return 0;
    const uint64_t want = vy_grow_want(t, bytes);
    return want > t->growth->have ? want - t->growth->have : 0;
}

/* Gives the first bytes[i] of every tensor memory, or changes nothing. One allocation if the memory is there in one
 * piece, else as many as it takes: a cache does not need it whole. */
int q36_gpu_tensors_grow(q36_gpu_tensor *const *tensors, const uint64_t *bytes, unsigned n) {
    struct vy_block *blocks[VY_GROW_BLOCKS];
    unsigned count = 0;
    uint64_t total = 0;
    if (!q36_vk.sparse) return 0;
    for (unsigned i = 0; i < n; i++) {
        if (!tensors[i] || !tensors[i]->growth || bytes[i] > tensors[i]->bytes) return 0;
        total += q36_gpu_tensor_more(tensors[i], bytes[i]);
    }
    if (!total) return 1;

    pthread_mutex_lock(&q36_vk_mu);
    const uint32_t type = vy_grow_type(tensors[0]);
    bool ok = true;
    for (uint64_t left = total, size = total; ok && left;) {
        if (size > left) size = left;
        struct vy_block *b = count < VY_GROW_BLOCKS ? vy_block_new(type, size) : NULL;
        if (b) blocks[count++] = b, left -= size;
        else if (size > VY_GROW_UNIT && count < VY_GROW_BLOCKS) size = q36_round_up_u64(size / 2, VY_GROW_UNIT);
        else ok = false;
    }
    /* Every tensor takes the next bytes of the blocks: at most one piece for it and one for each block that ends inside. */
    VkSparseMemoryBind *binds = ok ? calloc(n + count, sizeof *binds) : NULL;
    VkSparseBufferMemoryBindInfo *infos = ok ? calloc(n, sizeof *infos) : NULL;
    ok = binds && infos;
    for (unsigned i = 0; ok && i < n; i++) {
        struct vy_growth *g = tensors[i]->growth;
        struct vy_piece *more = realloc(g->piece, (g->count + count + 1) * sizeof *more);
        if (more) g->piece = more;
        else ok = false;
    }
    unsigned used = 0, bound = 0, block = 0;
    uint64_t from = 0;
    for (unsigned i = 0; ok && i < n; i++) {
        struct vy_growth *g = tensors[i]->growth;
        const uint64_t want = vy_grow_want(tensors[i], bytes[i]);
        const unsigned first = used;
        for (uint64_t at = g->have; at < want;) {
            uint64_t part = want - at;
            if (part > blocks[block]->bytes - from) part = blocks[block]->bytes - from;
            binds[used++] = (VkSparseMemoryBind){.resourceOffset = at, .size = part, .memory = blocks[block]->memory, .memoryOffset = from};
            g->piece[g->count + used - 1 - first] = (struct vy_piece){blocks[block], at, from, part};
            at += part, from += part;
            if (from == blocks[block]->bytes) block++, from = 0;
        }
        if (used > first)
            infos[bound++] = (VkSparseBufferMemoryBindInfo){.buffer = tensors[i]->buffer, .bindCount = used - first, .pBinds = binds + first};
    }
    ok = ok && vy_grow_bind(infos, bound);
    for (unsigned i = 0; ok && i < n; i++) {
        struct vy_growth *g = tensors[i]->growth;
        for (const uint64_t want = vy_grow_want(tensors[i], bytes[i]); g->have < want; g->count++) {
            g->piece[g->count].block->users++;
            g->have += g->piece[g->count].bytes;
        }
    }
    if (ok) {
        q36_gpu_live_bytes += total;
        if (q36_gpu_live_bytes > q36_gpu_peak_bytes) q36_gpu_peak_bytes = q36_gpu_live_bytes;
    } else while (count) vy_block_drop(blocks[--count]);
    free(binds), free(infos);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* Gives back the memory behind the first bytes[i] of every tensor, as far as it lies in whole pieces. */
int q36_gpu_tensors_shrink(q36_gpu_tensor *const *tensors, const uint64_t *bytes, unsigned n) {
    unsigned total = 0;
    for (unsigned i = 0; i < n; i++) {
        if (!tensors[i] || !tensors[i]->growth) return 0;
        total += tensors[i]->growth->count;
    }
    VkSparseMemoryBind *binds = calloc(total + 1, sizeof *binds);
    VkSparseBufferMemoryBindInfo *infos = calloc(n + 1, sizeof *infos);
    pthread_mutex_lock(&q36_vk_mu);
    unsigned used = 0, bound = 0;
    bool ok = binds && infos && q36_vk_flush_reason_unlocked("submit_wait_shrink") && vkQueueWaitIdle(q36_vk.queue) == VK_SUCCESS;
    for (unsigned i = 0; ok && i < n; i++) {
        const struct vy_growth *g = tensors[i]->growth;
        const uint64_t want = vy_grow_want(tensors[i], bytes[i]);
        const unsigned first = used;
        for (unsigned j = g->count; j && g->piece[j - 1].at >= want; j--)
            binds[used++] = (VkSparseMemoryBind){.resourceOffset = g->piece[j - 1].at, .size = g->piece[j - 1].bytes};
        if (used > first)
            infos[bound++] = (VkSparseBufferMemoryBindInfo){.buffer = tensors[i]->buffer, .bindCount = used - first, .pBinds = binds + first};
    }
    ok = ok && (!bound || vy_grow_bind(infos, bound));
    for (unsigned i = 0; ok && i < n; i++) {
        struct vy_growth *g = tensors[i]->growth;
        for (const uint64_t want = vy_grow_want(tensors[i], bytes[i]); g->count && g->piece[g->count - 1].at >= want;) {
            const struct vy_piece *p = &g->piece[--g->count];
            g->have -= p->bytes, q36_gpu_live_bytes -= p->bytes;
            vy_block_drop(p->block);
        }
    }
    free(binds), free(infos);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* A growing tensor has no single pointer: its pieces are mapped one by one. */
static int vy_grow_io(q36_gpu_tensor *t, uint64_t at, void *host, uint64_t bytes, bool write) {
    const struct vy_growth *g = t->growth;
    pthread_mutex_lock(&q36_vk_mu);
    const bool ok = t->last_use_seq <= q36_vk_completed_seq || q36_vk_flush_reason_unlocked("submit_wait_growing");
    pthread_mutex_unlock(&q36_vk_mu);
    if (!ok || at > g->have || bytes > g->have - at) return 0;
    for (unsigned i = 0; bytes && i < g->count; i++) {
        const struct vy_piece *p = &g->piece[i];
        if (at >= p->at + p->bytes) continue;
        const uint64_t skip = at - p->at, part = bytes < p->bytes - skip ? bytes : p->bytes - skip;
        unsigned char *data = p->block->data + p->from + skip;
        if (write) memcpy(data, host, (size_t)part);
        else memcpy(host, data, (size_t)part);
        host = (unsigned char *)host + part, at += part, bytes -= part;
    }
    if (write) t->write_gen++;
    return bytes == 0;
}

/* Gives back what q36_gpu_plan_extra_weights and the calls after it took for a second model file. The first model's
 * weights are never in the same blocks: a plan starts blocks of its own. */
int q36_gpu_forget_weights(const void *map, uint64_t size) {
    const unsigned char *first = map;
    pthread_mutex_lock(&q36_vk_mu);
    const int ok = q36_vk_flush_reason_unlocked("submit_wait_forget_weights") && vkQueueWaitIdle(q36_vk.queue) == VK_SUCCESS;
    for (q36_vk_weight **at = &q36_vk.weights; ok && *at;) {
        q36_vk_weight *w = *at;
        const unsigned char *source = w->source;
        if (source < first || source >= first + size) { at = &w->next; continue; }
        q36_vk_weight **hash = &q36_vk.weight_buckets[q36_vk_weight_bucket(w->source, w->bytes)];
        while (*hash && *hash != w) hash = &(*hash)->hash_next;
        if (*hash) *hash = w->hash_next;
        *at = w->next;
        q36_vk_tensor_free_unlocked(w->tensor);
        free(w);
    }
    for (q36_vk_arena_block **at = &q36_vk.arena; ok && *at;) {
        q36_vk_arena_block *b = *at;
        bool used = false;
        for (const q36_vk_weight *w = q36_vk.weights; w && !used; w = w->next) used = q36_gpu_tensor_root(w->tensor, NULL) == b->base;
        if (used) { at = &b->next; continue; }
        *at = b->next;
        if (q36_vk.arena_plan == b) q36_vk.arena_plan = NULL;
        q36_vk_tensor_free_unlocked(b->base);
        free(b);
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
