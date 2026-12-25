/* The GPU's half of nx_experts.h, for q36_vulkan.c, which includes it.
 *
 * All layers of a step are recorded and submitted as if every expert were in
 * memory. Behind each router the GPU asks for the experts it chose and waits,
 * inside the command buffer, for the slots a thread answers with: a round trip
 * of microseconds, where submitting again would take a hundred.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { NX_POLLS = 16000000 }; /* about two seconds, then the GPU gives up */

/* What only batches use lies behind the slots of a group, where experts may
 * have it in between: both spare buffers, and the rows of a batch, one of them
 * twice as wide. Any step uses the first rows, so those are never lent. */
enum { NX_LENT = 8, NX_KEPT_ROWS = NX_LIST_TOKENS + 1 };

static struct {
    struct nx_experts *x;
    struct nx_pager *pager;
    uint32_t layers;
    bool lent; /* now */
    struct { uint64_t bytes, at; uint32_t group; } part[NX_LENT];
    q36_gpu_tensor *pool[NX_EXPERT_LAYERS], *mail, *map; /* a pool for each group */
    q36_vk_kernel page[4], row[2][32], tile[2][32][3];
    /* One lane for each row of an expert, and what writes its input. */
    q36_vk_kernel lanes[2][32], quant[2][32];
    const q36_gpu_tensor *paired; /* the last input written for them, */
    uint64_t paired_gen;          /* the state of its memory then, */
    uint32_t paired_type;         /* and the weights it is made for */
} nx_paged;

bool q36_gpu_nx_paged(void) { return nx_paged.pager != NULL; }

/* The kernel with a lane for each row, if there is one for this format. */
static const char *nx_lanes_path(uint32_t type) {
    return type == 12 ? "vulkan/nx_expert_12s.spv" : type == 18 ? "vulkan/nx_expert_18s.spv" :
           type == 21 ? "vulkan/nx_expert_21s.spv" : type == 23 ? "vulkan/nx_expert_23s.spv" : NULL;
}

/* NX_EXPERT_LANES=1 takes these kernels for up to NX_LIST_TOKENS rows. They
 * add whole numbers inside a block of 256 weights, where the others round, so
 * their sums differ in the last bits. A row has the same bits in any batch. */
static bool nx_lanes_on(uint32_t il, uint32_t tokens) {
    const char *on = getenv("NX_EXPERT_LANES");
    if (!on || atoi(on) != 1 || !nx_paged.pager || il >= nx_paged.layers || !tokens || tokens > NX_LIST_TOKENS) return false;
    const uint32_t *type = nx_experts_header(nx_paged.x)->layer[il].type;
    return type[0] == type[1] && nx_lanes_path(type[0]) && nx_lanes_path(type[2]);
}

/* Quantizes the input of a layer's experts as they read it. Gives 0 if the
 * layer does not use the kernels that need this. */
int q36_gpu_nx_quantize(q36_gpu_tensor *out, const q36_gpu_tensor *x, uint32_t il, uint32_t tokens) {
    if (!nx_lanes_on(il, tokens)) return 0;
    const uint64_t last = (uint64_t)(tokens - 1) * 65536;
    if (!q36_gpu_tensor_range_ok(x, last, 8192) || !q36_gpu_tensor_range_ok(out, last, (1024 + 8 * 144) * 4)) return 0;
    const uint32_t type = nx_experts_header(nx_paged.x)->layer[il].type[0], push[3] = {2048, 8, tokens};
    const q36_gpu_tensor *b[3] = {x, out, x};
    pthread_mutex_lock(&q36_vk_mu);
    const int ok = q36_vk_run_unlocked("nx_quant", &nx_paged.quant[0][type], b, push, sizeof push, 8, tokens, 1);
    if (ok) nx_paged.paired = out, nx_paged.paired_gen = q36_gpu_tensor_root(out, NULL)->write_gen, nx_paged.paired_type = type;
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

static int nx_host_barrier_unlocked(void);

static void nx_paged_free_unlocked(void) {
    nx_pager_stop(nx_paged.pager);
    if (nx_paged.x) nx_experts_quiet(nx_paged.x); /* readers may still be busy for the next layer */
    for (uint32_t i = 0; i < NX_EXPERT_LAYERS; i++) if (nx_paged.pool[i]) q36_vk_tensor_free_unlocked(nx_paged.pool[i]);
    if (nx_paged.mail) q36_vk_tensor_free_unlocked(nx_paged.mail);
    if (nx_paged.map) q36_vk_tensor_free_unlocked(nx_paged.map);
    for (uint32_t i = 0; i < 4; i++) q36_vk_kernel_destroy(&nx_paged.page[i]);
    for (uint32_t d = 0; d < 2; d++) for (uint32_t t = 0; t < 32; t++) {
        q36_vk_kernel_destroy(&nx_paged.row[d][t]);
        q36_vk_kernel_destroy(&nx_paged.lanes[d][t]);
        q36_vk_kernel_destroy(&nx_paged.quant[d][t]);
        for (uint32_t p = 0; p < 3; p++) q36_vk_kernel_destroy(&nx_paged.tile[d][t][p]);
    }
    memset(&nx_paged, 0, sizeof nx_paged);
}

void q36_gpu_nx_experts_stop(void) {
    if (!nx_paged.x) return;
    if (!q36_gpu_nx_experts_ok()) nx_pager_report(nx_paged.pager, stderr);
    q36_gpu_synchronize();
    pthread_mutex_lock(&q36_vk_mu);
    nx_paged_free_unlocked();
    pthread_mutex_unlock(&q36_vk_mu);
}

/* The rows of a batch, number 0 to 5, or NULL if they need memory of their own.
 * Only one session at a time may use them, and nothing may stay in them from
 * one step to the next. */
q36_gpu_tensor *q36_gpu_nx_rows(uint32_t number, uint64_t bytes) {
    if (!nx_paged.pager || number + 2 >= NX_LENT || nx_paged.part[number + 2].bytes != bytes) return NULL;
    q36_gpu_tensor *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    const q36_gpu_tensor *pool = nx_paged.pool[nx_paged.part[number + 2].group];
    /* A root of its own: shaders write it, unlike the weights before it. */
    t->buffer = pool->buffer, t->data = pool->data, t->offset = nx_paged.part[number + 2].at;
    t->bytes = bytes, t->alloc_bytes = t->offset + bytes;
    t->device_local = t->borrowed = true;
    return t;
}

/* Before a step: lends the memory of batches to experts, or takes it back. */
int q36_gpu_nx_experts_lend(bool on) {
    if (!nx_paged.pager || nx_paged.lent == on) return 1;
    /* Nothing the GPU wrote may leave its cache once experts are there, and a
     * wait for work that was sent off earlier would not see to that. */
    pthread_mutex_lock(&q36_vk_mu);
    int ok = nx_host_barrier_unlocked();
    pthread_mutex_unlock(&q36_vk_mu);
    ok = q36_gpu_synchronize() && ok;
    /* The GPU has read every answer. The pager may still be reading ahead. */
    while (nx_pager_behind(nx_paged.pager)) nx_cpu_relax();
    nx_paged.lent = on;
    return ok && nx_experts_lend(nx_paged.x, on);
}

/* Gives the experts of the first layers layers and batches of so many rows
 * budget bytes together, and fills them. */
int q36_gpu_nx_experts_start(struct nx_experts *x, uint32_t layers, uint64_t budget, uint32_t rows) {
    const struct nx_expert_header *h = nx_experts_header(x);
    const uint64_t of_rows = 7ull * 65536 * rows;
    const uint64_t spare = layers <= h->layers && budget > of_rows ? nx_experts_fit(x, layers, budget - of_rows) : 0;
    if (!spare || nx_paged.x) {
        fprintf(stderr, "nexus: %.2f GiB is too little for the experts of %u layers\n", budget / 1073741824.0, layers);
        return 0;
    }
    if (!q36_gpu_qwen4_native() || !q36_gpu_inkling_int16() || !q36_vk.ink_tiled || !q36_vk.subgroup_arithmetic) {
        fprintf(stderr, "nexus: this GPU cannot run experts from the drive\n");
        return 0;
    }
    const uint64_t start = q36_vk_now_ns();
    pthread_mutex_lock(&q36_vk_mu);
    nx_paged.x = x;
    nx_paged.layers = layers;
    bool ok = true;
    uint64_t slots = 0;
    /* Each part goes to the group that lacks most for what it gets. */
    uint64_t lack[NX_EXPERT_LAYERS] = {0}, extra[NX_EXPERT_LAYERS] = {0};
    for (uint32_t l = 0; l < layers; l++) lack[nx_experts_group(x, l)] += (uint64_t)NX_EXPERTS * h->layer[l].record;
    for (uint32_t g = 0; g < layers; g++) lack[g] -= nx_experts_bytes(x, g);
    for (uint32_t i = 0; i < NX_LENT; i++) {
        const uint64_t bytes = nx_paged.part[i].bytes = i < 2 ? spare : 65536ull * rows * (i == 2 ? 2 : 1);
        uint32_t to = 0;
        for (uint32_t g = 1; g < layers && nx_experts_bytes(x, g); g++)
            if ((double)lack[g] / (extra[g] + bytes + 1) > (double)lack[to] / (extra[to] + bytes + 1)) to = g;
        nx_paged.part[i].group = to, nx_paged.part[i].at = nx_experts_bytes(x, to) + extra[to];
        extra[to] += bytes;
    }
    for (uint32_t g = 0; ok && g < layers && nx_experts_bytes(x, g); g++) {
        const uint64_t bytes = nx_experts_bytes(x, g) + extra[g];
        q36_gpu_tensor *t = nx_paged.pool[g] = q36_vk_tensor_alloc_kind_unlocked(bytes, true, false);
        ok = t && t->data && bytes <= q36_vk.props.limits.maxStorageBufferRange && nx_experts_place(x, g, t->data, bytes);
        if (ok) t->weight_only = true, slots += nx_experts_bytes(x, g);
        else fprintf(stderr, "nexus: no memory for %.2f GiB of experts in one piece, after %.2f GiB\n", bytes / 1073741824.0, slots / 1073741824.0);
    }
    for (uint32_t i = 2; ok && rows && i < NX_LENT; i++)
        nx_experts_keep(x, nx_paged.part[i].group, nx_paged.part[i].at, nx_paged.part[i].bytes / rows * (rows < NX_KEPT_ROWS ? rows : NX_KEPT_ROWS));
    if (ok) {
        nx_experts_spare(x, nx_paged.pool[nx_paged.part[0].group]->data + nx_paged.part[0].at,
                         nx_paged.pool[nx_paged.part[1].group]->data + nx_paged.part[1].at, spare);
        nx_paged.mail = q36_vk_tensor_alloc_kind_unlocked(NX_MAIL_WORDS * 4, false, true);
        nx_paged.map = q36_vk_tensor_alloc_kind_unlocked(NX_EXPERTS * 4, true, true);
        ok = nx_paged.mail && nx_paged.map;
    }
    for (uint32_t i = 0; i < 4; i++) {
        /* The question reads ids and writes mail. The wait writes both. */
        nx_paged.page[i] = Q36_VK_KERNEL("vulkan/nx_page.spv", 2, 16, i % 2 ? 3 : 2);
        nx_paged.page[i].tokens = i;
    }
    for (uint32_t down = 0; down < 2; down++) for (uint32_t type = 0; type < 32; type++) {
        const bool k = (type >= 12 && type <= 14) || type == 23;
        q36_vk_kernel *row = &nx_paged.row[down][type];
        *row = Q36_VK_KERNEL("vulkan/quant_matvec_nx.spv", 5, 28, 4);
        row->tokens = (k ? 3 : 2) * Q36_VK_INK_ALT_WEIGHT + 64 * (down ? 512 : 2048) + type;
        const char *path = nx_lanes_path(type);
        if (path) {
            q36_vk_kernel *lanes = &nx_paged.lanes[down][type], *quant = &nx_paged.quant[down][type];
            *lanes = Q36_VK_KERNEL(path, 5, 28, 4);
            lanes->tokens = down ? 512 : 2048;
            *quant = Q36_VK_KERNEL("vulkan/nx_quant.spv", 3, 12, 2);
            quant->tokens = (down ? 1 : 2) + 256 * type;
            lanes->wave = quant->wave = 64;
        }
        for (uint32_t i = 0; i < 3; i++) {
            nx_paged.tile[down][type][i] = *row;
            nx_paged.tile[down][type][i].path = "vulkan/qwen4_iq_tile_nx.spv";
            nx_paged.tile[down][type][i].tokens += i * Q36_VK_QWEN4_IQ_PATHS;
        }
    }
    const uint64_t begin = q36_vk_now_ns();
    fprintf(stderr, "nexus: memory for the experts %s after %.1f s\n", ok ? "found" : "not found", (begin - start) * 1e-9);
    ok = ok && nx_experts_load(x) && (nx_paged.pager = nx_pager_start(x, (volatile uint32_t *)nx_paged.mail->data, layers));
    if (ok) {
        const double seconds = (q36_vk_now_ns() - begin) * 1e-9;
        uint64_t all = 0;
        for (uint32_t l = 0; l < layers; l++) all += (uint64_t)NX_EXPERTS * h->layer[l].record;
        fprintf(stderr, "nexus: %.2f of %.2f GiB of experts in memory, 2 x %.0f MiB on the way and %.0f MiB of rows lent in between, read in %.1f s\n",
                slots / 1073741824.0, all / 1073741824.0, spare / 1048576.0, of_rows / 1048576.0, seconds);
    } else {
        fprintf(stderr, "nexus: cannot load the experts\n");
        nx_paged_free_unlocked();
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}

/* False once an expert could not be read, or came too late for the GPU. */
bool q36_gpu_nx_experts_ok(void) { return !nx_paged.pager || nx_pager_ok(nx_paged.pager); }

/* What the GPU wrote goes to the CPU, and what the CPU wrote to the GPU. */
static int nx_host_barrier_unlocked(void) {
    VkCommandBuffer cmd;
    if (!q36_vk_begin_batch_unlocked(&cmd)) return 0;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
    const VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &barrier, 0, NULL, 0, NULL);
    q36_vk_hazard_reset();
    return 1;
}

/* Part 0, 1 or 2 (gate, up, down) of the chosen experts. In tiles, those that
 * have a slot run first, then those in the spare buffer. */
static int nx_expert_run_unlocked(uint32_t il, unsigned part, const q36_gpu_tensor *in, const q36_gpu_tensor *out,
                                  const q36_gpu_tensor *ids, uint32_t tokens, uint32_t tiles, bool lanes) {
    static const char *names[3][3] = {{"nx_gate", "nx_up", "nx_down"}, {"nx_gate_tile", "nx_up_tile", "nx_down_tile"},
                                      {"nx_gate_lanes", "nx_up_lanes", "nx_down_lanes"}};
    const struct nx_expert_layer *l = &nx_experts_header(nx_paged.x)->layer[il];
    const bool down = part == 2;
    const uint32_t type = l->type[part], width = down ? 512 : 2048, rows = down ? 2048 : 512, slots = nx_experts_slots(nx_paged.x, il);
    const uint32_t paths = tiles ? q36_vk_qwen4_expert_paths(tokens) : 0;
    const uint64_t at = part == 0 ? 0 : part == 1 ? l->bytes[0] : (uint64_t)l->bytes[0] + l->bytes[1];
    q36_vk_kernel *kernel = lanes ? &nx_paged.lanes[down][type] : tiles ? &nx_paged.tile[down][type][paths < 16 ? paths / 4 : 0] : &nx_paged.row[down][type];
    q36_gpu_tensor *tables = type == 21 || type == 29 ? q36_vk_iq_tables_unlocked() : q36_vk_ink_tables_unlocked();
    int ok = tables != NULL;
    for (unsigned spare = 0; ok && spare < (tiles ? 2u : 1u); spare++) {
        q36_gpu_tensor *root = nx_paged.pool[spare ? nx_paged.part[il % 2].group : nx_experts_group(nx_paged.x, il)];
        const uint64_t from = at + (spare ? nx_paged.part[il % 2].at : 0);
        q36_gpu_tensor weights = {.owner = root, .offset = from, .bytes = root->bytes - from};
        const q36_gpu_tensor *b[5] = {&weights, in, out, tables, ids};
        const uint32_t p[7] = {paths ? paths : width, rows, width / 256 * nx_expert_block(type), down ? 2 : 1, l->record,
                               spare ? slots : 0, spare ? slots + NX_EXPERTS : slots};
        ok = q36_vk_run_unlocked(names[lanes ? 2 : tiles != 0][part], kernel, b, p, sizeof p, rows / (lanes ? 512 / (width / 256) : tiles ? 16 : 8),
                                 tiles ? tiles : 8, tiles ? 1 : tokens);
    }
    return ok;
}

/* The experts of one layer, like q36_gpu_qwen4_experts(): t holds the outputs,
 * gate, up, gate again, the quantized product, the router's choice, the input. */
static int nx_experts_run(q36_gpu_tensor *const t[7], uint32_t il, uint32_t tokens, int (*meanwhile)(void *), void *arg) {
    if (!nx_paged.pager || il >= nx_paged.layers || !tokens || tokens > Q36_GPU_QWEN4_BATCH_MAX) return 0;
    const bool list = tokens <= NX_LIST_TOKENS;
    const unsigned paths = q36_vk_qwen4_expert_paths(tokens);
    const uint32_t tiles = list ? 0 : q36_vk_moe_tile_bound(8 * tokens, NX_EXPERTS, paths);
    const uint64_t panel = (uint64_t)tiles * paths * 129 * 4, plan_at = t[0]->bytes >= 65536 ? t[0]->bytes - 65536 : 0;
    if (tiles && (panel * 8 > plan_at || panel * 2 > t[3]->bytes || (uint64_t)tiles * (paths + 1) * 4 > 65536)) {
        fprintf(stderr, "nexus: a batch of %u has no room for its experts\n", tokens);
        return 0;
    }
    pthread_mutex_lock(&q36_vk_mu);
    int ok = 1;
    if (nx_pager_behind(nx_paged.pager) > NX_LETTERS / 2) {
        /* Letters are used again once their answer has been read. */
        ok = q36_vk_submit_eager_unlocked(false);
        while (ok && nx_pager_behind(nx_paged.pager) > NX_LETTERS / 2 && q36_gpu_nx_experts_ok()) nx_cpu_relax();
    }
    uint32_t page[4] = {0, 0, tokens, NX_POLLS};
    ok = ok && nx_pager_ask(nx_paged.pager, il, tokens, &page[0], &page[1]);
    const q36_gpu_tensor *question[2] = {t[5], nx_paged.mail}, *answer[2] = {list ? t[5] : nx_paged.map, nx_paged.mail};
    ok = ok && q36_vk_run_unlocked("nx_ask", &nx_paged.page[list ? 0 : 2], question, page, 16, 1, 1, 1) && nx_host_barrier_unlocked();
    if (ok && meanwhile) {
        /* Runs beside the wait, which costs nothing then if the drive is slow. */
        pthread_mutex_unlock(&q36_vk_mu);
        ok = meanwhile(arg);
        pthread_mutex_lock(&q36_vk_mu);
    }
    ok = ok && q36_vk_run_unlocked("nx_wait", &nx_paged.page[list ? 1 : 3], answer, page, 16, 1, 1, 1) && nx_host_barrier_unlocked();

    q36_gpu_tensor plan = {.owner = t[0], .offset = plan_at, .bytes = (uint64_t)tiles * (paths + 1) * 4};
    const q36_gpu_tensor *ids = list ? t[5] : &plan;
    if (ok && tiles) {
        const q36_gpu_tensor *b[3] = {t[5], &plan, nx_paged.map};
        const uint32_t p[5] = {8 * tokens, NX_EXPERTS, 1, paths, tiles};
        ok = q36_vk_run_unlocked("moe_tiles", &q36_vk.qwen4_moe_tiles, b, p, 20, 1, 1, 1) &&
             q36_vk_qwen4_expert_panel(t[0], t[6], ids, 8, tiles, paths, false);
    }
    /* Only an input written for these kernels, and not touched since, will do. */
    const uint32_t *type = nx_experts_header(nx_paged.x)->layer[il].type;
    const bool lanes = nx_lanes_on(il, tokens) && nx_paged.paired == t[6] && nx_paged.paired_type == type[0] &&
                       nx_paged.paired_gen == q36_gpu_tensor_root(t[6], NULL)->write_gen;
    ok = ok && nx_expert_run_unlocked(il, 0, tiles ? t[0] : t[6], t[1], ids, tokens, tiles, lanes) &&
         nx_expert_run_unlocked(il, 1, tiles ? t[0] : t[6], t[2], ids, tokens, tiles, lanes);
    const q36_gpu_tensor *act[3] = {t[1], t[4], t[2]};
    const uint32_t q[3] = {8 * 512, 16, tokens};
    ok = ok && q36_vk_run_unlocked("qwen4_routed_quant", lanes ? &nx_paged.quant[1][type[2]] : &q36_vk.qwen4_routed_quant, act, q, 12, 16, tokens, 1) &&
         (!tiles || q36_vk_qwen4_expert_panel(t[3], t[4], ids, 2, tiles, paths, true)) &&
         nx_expert_run_unlocked(il, 2, tiles ? t[3] : t[4], t[0], ids, tokens, tiles, lanes);
    pthread_mutex_unlock(&q36_vk_mu);
    if (!q36_gpu_nx_experts_ok()) {
        fprintf(stderr, "nexus: an expert of layer %u could not be read in time\n", il);
        nx_pager_report(nx_paged.pager, stderr);
        return 0;
    }
    return ok;
}

int q36_gpu_nx_experts(q36_gpu_tensor *const t[7], uint32_t il, uint32_t tokens) { return nx_experts_run(t, il, tokens, NULL, NULL); }

/* The same, and meanwhile() records work that does not depend on the experts:
 * the GPU does it while it waits for them. */
int q36_gpu_nx_experts_beside(q36_gpu_tensor *const t[7], uint32_t il, uint32_t tokens, int (*meanwhile)(void *), void *arg) {
    return nx_experts_run(t, il, tokens, meanwhile, arg);
}
