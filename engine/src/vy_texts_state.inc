/* What a session keeps of its text, laid out for vy_texts.h. Included by q36.c.
 *
 * Qwen4 and Muse have rows: the caches of full attention, where a token's place never changes. Everything else is the
 * state: Qwen4's recurrent layers and the keys of the group that is open, Muse's windows, the drafter's window, and the
 * logits. The other models have no rows here, their state is the whole of q36_session_save_payload().
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { TEXT_VERSION = 1, TEXT_PARTS = 256 };

struct text_head { uint32_t version, count, logits, written; uint64_t draft; int32_t prev[3]; uint32_t pad[7]; };

/* A part of the state, or one array of rows from its first token on. Memory of the processor has no tensor. */
struct text_part { q36_gpu_tensor *tensor; uint8_t *data; uint64_t from, at, bytes; };

struct text_io {
    struct text_head head;
    struct text_part row[VY_TEXT_ARRAYS], part[TEXT_PARTS];
    uint32_t rows, parts;
    uint64_t state;
    uint8_t *payload;
};

static bool text_copy(const struct text_part *p, uint64_t at, void *data, size_t bytes, bool load) {
    if (at > p->bytes || bytes > p->bytes - at) return false;
    if (p->data) return memcpy(load ? (void *)(p->data + at) : data, load ? data : (const void *)(p->data + at), bytes), true;
#ifndef Q36_NO_GPU
    if (p->tensor) return (load ? q36_gpu_tensor_write(p->tensor, p->from + at, data, bytes) : q36_gpu_tensor_read(p->tensor, p->from + at, data, bytes)) != 0;
#endif
    return load; /* a part that nobody wants any more */
}

static bool text_rows(void *of, uint32_t array, uint64_t at, void *data, size_t bytes, bool load) {
    const struct text_io *io = of;
    return array < io->rows && text_copy(&io->row[array], at, data, bytes, load);
}

static bool text_state(void *of, uint64_t at, void *data, size_t bytes, bool load) {
    const struct text_io *io = of;
    for (uint32_t i = 0; bytes && i < io->parts; i++) {
        const struct text_part *p = &io->part[i];
        if (at >= p->at + p->bytes) continue;
        const uint64_t in = at - p->at;
        const size_t some = bytes < p->bytes - in ? bytes : (size_t)(p->bytes - in);
        if (!text_copy(p, in, data, some, load)) return false;
        at += some, data = (uint8_t *)data + some, bytes -= some;
    }
    return !bytes;
}

static void text_part_add(struct text_io *io, q36_gpu_tensor *tensor, void *data, uint64_t bytes) {
    if (!bytes || io->parts == TEXT_PARTS) return;
    io->part[io->parts++] = (struct text_part){tensor, data, 0, io->state, bytes};
    io->state += bytes;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static void text_row_add(struct text_io *io, struct vy_text_shape *shape, q36_gpu_tensor *t, uint64_t from, uint32_t bytes, uint32_t tokens) {
    if (io->rows == VY_TEXT_ARRAYS) return;
    if (shape) shape->array[io->rows].bytes = bytes, shape->array[io->rows].tokens = tokens;
    io->row[io->rows++] = (struct text_part){t, NULL, from, 0, q36_gpu_tensor_bytes(t) > from ? q36_gpu_tensor_bytes(t) - from : 0};
}

static uint64_t muse_text_draft_bytes(const muse_gpu *g, uint32_t count) {
    return 4ull * DF_K * (count < g->ring + DF_MAX ? count : g->ring + DF_MAX);
}

/* drafts: the state has the drafter's rows. kept: the windows are those of muse_prompt_rings(). */
static void text_list_muse(q36_session *s, uint32_t count, bool drafts, bool kept, struct text_io *io, struct vy_text_shape *shape) {
    muse_gpu *g = s->runtime;
    const uint64_t rows = count < g->ring ? count : g->ring, rows_kept = g->prompt < g->ring ? g->prompt : g->ring;
    uint8_t *from = kept ? g->saved : NULL;
    for (uint32_t i = 0; i < MUSE_LAYERS; i++) {
        if (muse_sliding(i)) for (int value = 0; value < 2; value++) {
            const uint64_t bytes = value ? g->vb : g->kb;
            text_part_add(io, kept ? NULL : value ? g->v[i] : g->k[i], from, rows * bytes);
            if (kept) from += rows_kept * bytes;
        } else text_row_add(io, shape, g->k[i], 0, g->kb, 1), text_row_add(io, shape, g->v[i], 0, g->vb, 1);
    }
    for (uint32_t i = 0; drafts && i < DF_L; i++) {
        text_part_add(io, kept || !g->draft ? NULL : g->draft->kv[i], from, muse_text_draft_bytes(g, count));
        if (kept) from += muse_text_draft_bytes(g, g->prompt);
    }
}

enum { Q4_INDEX = 128 * sizeof(float) }; /* a key of a group of four. Three rows of the open group come before them */

static void text_list_qwen4(q36_session *s, struct text_io *io, struct vy_text_shape *shape) {
    q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
    for (uint32_t i = 0; i < Q36_N_LAYER / 4 + g->drafts; i++) {
        q36_gpu_tensor **arrays[3];
        uint64_t row[3];
        q36_q4_gpu_cache_of(g, i, arrays, 1, row);
        text_row_add(io, shape, *arrays[0], 0, (uint32_t)row[0], 1);
        text_row_add(io, shape, *arrays[1], 0, (uint32_t)row[1], 1);
        text_row_add(io, shape, *arrays[2], 3 * Q4_INDEX, Q4_INDEX, 4);
        text_part_add(io, *arrays[2], NULL, 3 * Q4_INDEX);
    }
    for (uint32_t il = 0; il < Q36_N_LAYER; il++)
        text_part_add(io, g->state[il], NULL, q36_gpu_tensor_bytes(g->state[il])), text_part_add(io, g->hist[il], NULL, q36_gpu_tensor_bytes(g->hist[il]));
    text_part_add(io, g->ple_hist, NULL, q36_gpu_tensor_bytes(g->ple_hist));
    if (g->drafts) text_part_add(io, g->mtp->hidden, NULL, q36_gpu_tensor_bytes(g->mtp->hidden));
}

static bool text_vulkan(const q36_session *s, q36_variant variant) {
    return s->engine->variant == variant && s->engine->backend == Q36_BACKEND_VULKAN && !s->dist;
}
#endif

/* Everything but where it lies, which may change until it is copied. */
static void text_list(q36_session *s, uint32_t count, bool drafts, bool kept, struct text_io *io, struct vy_text_shape *shape) {
    memset(io, 0, sizeof *io);
    text_part_add(io, NULL, &io->head, sizeof io->head);
    text_part_add(io, NULL, s->logits, (uint64_t)Q36_N_VOCAB * sizeof(float));
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->variant == Q36_VARIANT_MUSE) text_list_muse(s, count, drafts, kept, io, shape);
    else {
        const uint32_t first = io->parts;
        text_list_qwen4(s, io, shape);
        const q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
        q36_gpu_tensor *copy = g->kept.copy;
        for (uint32_t i = first; kept && i < io->parts; i++) io->part[i].tensor = copy, io->part[i].from = io->part[i].at - io->part[first].at;
        /* The logits lie behind the rest there, see text_kept_copy(). */
        if (kept) io->part[first - 1].data = NULL, io->part[first - 1].tensor = copy, io->part[first - 1].from = io->state - io->part[first].at;
    }
#else
    (void)count, (void)drafts, (void)kept, (void)shape;
#endif
    if (shape) shape->arrays = io->rows;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
/* The pointers of all tensors that have one, once nothing writes to them any more. */
static bool text_places(struct text_io *io) {
    if (!q36_gpu_synchronize()) return false;
    for (uint32_t i = 0; i < io->rows + io->parts; i++) {
        struct text_part *p = i < io->rows ? &io->row[i] : &io->part[i - io->rows];
        uint8_t *data = p->tensor ? q36_gpu_tensor_contents(p->tensor) : NULL;
        if (data) p->data = data + p->from;
    }
    return true;
}
#endif

static bool text_has_rows(const q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (text_vulkan(s, Q36_VARIANT_MUSE)) return true;
    if (text_vulkan(s, Q36_VARIANT_QWEN4_35B)) {
        const q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
        return g && g->cache_index && !g->first && g->last + 1 == Q36_N_LAYER;
    }
#endif
    (void)s;
    return false;
}

/* Whether the state at a place is in use, or kept beside it. */
enum { TEXT_NOWHERE, TEXT_LIVE, TEXT_KEPT };
static int text_where(const q36_session *s, uint32_t count) {
    const uint32_t end = s && s->text_key && s->checkpoint_valid && !s->vision_state ? (uint32_t)s->checkpoint.len : 0;
    if (!count || count > end) return TEXT_NOWHERE;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (text_vulkan(s, Q36_VARIANT_MUSE)) {
        const muse_gpu *g = s->runtime;
        if (count >= muse_ring_start(g, g->written)) return TEXT_LIVE;
        return g->saved_written && count <= g->prompt && count >= muse_ring_start(g, g->saved_written) ? TEXT_KEPT : TEXT_NOWHERE;
    }
    if (text_has_rows(s)) {
        const q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
        if (g->rope_positions) return TEXT_NOWHERE;
        if (count == g->kept.count) return TEXT_KEPT;
        /* A prompt that goes on needs the draft layer to be where the text is. */
        if (g->drafts && g->mtp->cached + 1 != end && g->mtp->cached != end) return TEXT_NOWHERE;
    }
#endif
    return count == end ? TEXT_LIVE : TEXT_NOWHERE;
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
/* Qwen4's recurrent layers cannot go back, so their state at one place of the text is copied, and the logits after it. */
static bool text_kept_copy(q36_session *s, uint32_t count, bool back) {
    q36_q4_state *st = s->runtime;
    q36_q4_gpu *g = st->gpu;
    struct text_io *io = xcalloc(1, sizeof *io);
    text_list_qwen4(s, io, NULL);
    text_part_add(io, g->v[Q4_LOGITS], NULL, (uint64_t)Q36_N_VOCAB * sizeof(float));
    if (!g->kept.copy) g->kept.copy = q36_gpu_tensor_alloc_uninitialized(io->state);
    bool ok = g->kept.copy != NULL;
    for (uint32_t i = 0; ok && i < io->parts; i++) {
        const struct text_part *p = &io->part[i];
        ok = (back ? q36_gpu_tensor_copy(p->tensor, 0, g->kept.copy, p->at, p->bytes) : q36_gpu_tensor_copy(g->kept.copy, p->at, p->tensor, 0, p->bytes)) != 0;
    }
    free(io);
    memcpy(back ? st->ple_prev : g->kept.ple_prev, back ? g->kept.ple_prev : st->ple_prev, sizeof st->ple_prev);
    g->kept.count = ok ? count : 0;
    return ok;
}

static bool text_back(q36_session *s) {
    q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
    const uint32_t count = g->kept.count;
    if (!count || !text_has_rows(s)) return false;
    q36_q4_gpu_row(g, 0);
    if (!text_kept_copy(s, count, true)) return false;
    g->verify.mode = Q4_VERIFY_OFF, g->verify.block = false;
    if (g->mtp) g->mtp->cached = count - 1;
    s->checkpoint.len = (int)count;
    s->logits_host_valid = s->gpu_top2_valid = false;
    return q36_session_ensure_logits_host(s);
}
#endif

void q36_session_keep(q36_session *s) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s && text_vulkan(s, Q36_VARIANT_MUSE)) {
        /* Its rows stay, and muse_prompt_rings() keeps the windows. */
        muse_gpu *g = s->runtime;
        const unsigned end = (unsigned)s->checkpoint.len;
        if (!s->checkpoint_valid || s->vision_state || !end || end != g->prompt || end == g->logits_at || !(s->logits_host_valid || s->gpu_top2_valid)) return;
        if (!g->kept_logits) g->kept_logits = malloc(MUSE_VOCAB * sizeof *g->kept_logits);
        if (!g->kept_logits || !q36_session_ensure_logits_host(s)) return;
        memcpy(g->kept_logits, s->logits, MUSE_VOCAB * sizeof *g->kept_logits);
        g->logits_at = end;
        return;
    }
    if (!s || !text_vulkan(s, Q36_VARIANT_QWEN4_35B) || !s->checkpoint_valid || s->vision_state || !text_has_rows(s)) return;
    q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
    const uint32_t count = (uint32_t)s->checkpoint.len;
    if (g->kept.count == count) return;
    if (!count || g->rope_positions || !(s->logits_host_valid || s->gpu_top2_valid) || (g->drafts && g->mtp->cached + 1 != count && g->mtp->cached != count) ||
        !text_kept_copy(s, count, false)) g->kept.count = 0;
#else
    (void)s;
#endif
}

bool q36_session_text_shape(q36_session *s, struct vy_text_shape *shape) {
    memset(shape, 0, sizeof *shape);
    if (!s || s->dist) return false;
    const q36_engine *e = s->engine;
    uint64_t key[12] = {TEXT_VERSION, q36_model_fingerprint(&e->model, false), q36_session_directional_steering_key(s), e->variant,
                        e->cache_type_k, e->cache_type_v, e->backend, e->experts ? vy_experts_mark(e->experts) : 0};
    if (text_has_rows(s)) {
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
        struct text_io *io = xmalloc(sizeof *io);
        text_list(s, 1, false, false, io, shape);
        free(io);
        if (e->variant == Q36_VARIANT_MUSE) {
            const muse_gpu *g = s->runtime;
            /* Rows are aligned in all layers, in those with full attention, or in none. */
            key[8] = q36_gpu_vy_muse_attn() ? 2 : q36_gpu_muse_aligned(), key[9] = g->ring, key[10] = g->batch;
            s->muse_draft_key = e->dflash ? q36_model_fingerprint(&e->mtp_model, false) : 0;
        } else {
            const q36_q4_gpu *g = ((q36_q4_state *)s->runtime)->gpu;
            key[8] = g->cache.aligned, key[9] = g->drafts, key[10] = g->prompt_kv;
        }
#endif
    } else {
        if (q36_variant_is_qwen4(e->variant) || e->variant == Q36_VARIANT_MUSE) return false;
        if (e->ink && (q36_engine_has_mtp(s->engine) || !q36_session_enable_inkling_disk_cache(s))) return false;
        key[8] = 1000, key[9] = q36_engine_has_mtp(s->engine);
    }
    shape->key = s->text_key = hash_bytes(key, sizeof key);
    return true;
}

uint64_t q36_session_text_state(q36_session *s, uint32_t count) {
    const int where = text_where(s, count);
    if (!where) return 0;
    if (!text_has_rows(s)) return q36_session_payload_bytes(s);
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    struct text_io *io = xmalloc(sizeof *io);
    text_list(s, count, s->engine->variant == Q36_VARIANT_MUSE && ((muse_gpu *)s->runtime)->draft, where == TEXT_KEPT, io, NULL);
    const uint64_t bytes = io->state;
    free(io);
    return bytes;
#else
    return 0;
#endif
}

static void text_io_new(q36_session *s) {
    q36_session_text_done(s);
    s->text = xcalloc(1, sizeof *s->text);
}

void q36_session_text_done(q36_session *s) {
    if (!s || !s->text) return;
    free(s->text->payload);
    free(s->text);
    s->text = NULL;
}

/* The functions for payloads take a file, and write to memory without one. */
static bool text_payload(q36_session *s, uint64_t bytes, bool load) {
    static pthread_mutex_t one = PTHREAD_MUTEX_INITIALIZER;
    char err[160] = "";
    pthread_mutex_lock(&one);
    q36_payload_memory.at = s->text->payload, q36_payload_memory.left = bytes;
    bool ok = !(load ? q36_session_load_payload(s, NULL, bytes, err, sizeof err) : q36_session_save_payload(s, NULL, err, sizeof err));
    if (ok && q36_payload_memory.left) ok = false, snprintf(err, sizeof err, "it has another size");
    q36_payload_memory.at = NULL, q36_payload_memory.left = 0;
    pthread_mutex_unlock(&one);
    if (!ok) fprintf(stderr, "veyra: a text was not %s: %s\n", load ? "brought back" : "saved", err);
    return ok;
}

bool q36_session_text_save(q36_session *s, uint32_t count, struct vy_text_memory *m) {
    const uint64_t state = q36_session_text_state(s, count);
    if (!state) return false;
    text_io_new(s);
    *m = (struct vy_text_memory){text_rows, text_state, s->text};
    if (!text_has_rows(s)) {
        if (!(s->text->payload = malloc(state))) return false;
        text_part_add(s->text, NULL, s->text->payload, state);
        return text_payload(s, state, false);
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    const bool kept = text_where(s, count) == TEXT_KEPT;
    struct text_head head = {.version = TEXT_VERSION, .count = count, .logits = count == (uint32_t)s->checkpoint.len && (s->logits_host_valid || s->gpu_top2_valid)};
    if (kept) head.logits = s->engine->variant == Q36_VARIANT_QWEN4_35B;
    else if (head.logits && !q36_session_ensure_logits_host(s)) return false;
    if (s->engine->variant == Q36_VARIANT_MUSE) {
        const muse_gpu *g = s->runtime;
        head.written = kept ? g->saved_written : g->written, head.draft = g->draft ? s->muse_draft_key : 0;
        text_list(s, count, g->draft != NULL, kept, s->text, NULL);
        if (!head.logits && count == g->logits_at) head.logits = 1, s->text->part[1].data = (uint8_t *)g->kept_logits;
    } else {
        const q36_q4_state *st = s->runtime;
        for (int i = 0; i < 3; i++) head.prev[i] = kept ? ((q36_q4_gpu *)st->gpu)->kept.ple_prev[i] : st->ple_prev[i];
        head.written = count;
        text_list(s, count, false, kept, s->text, NULL);
    }
    s->text->head = head;
    return s->text->state == state && text_places(s->text);
#else
    return false;
#endif
}

bool q36_session_text_load(q36_session *s, const int *tokens, uint32_t count, uint64_t state, uint32_t need, struct vy_text_memory *m, uint32_t *have) {
    *have = 0;
    if (!s || !s->text_key || !count || count >= (uint32_t)s->ctx_size) return false;
    /* Rows that both texts have stay where they are. */
    uint32_t same = 0;
    if (text_has_rows(s) && s->checkpoint_valid && !s->vision_state)
        while (same < count && same < (uint32_t)s->checkpoint.len && s->checkpoint.v[same] == tokens[same]) same++;
    if (need < count) need = count;
    if (need > (uint32_t)s->ctx_size) need = (uint32_t)s->ctx_size;
    q36_session_invalidate(s);
    text_io_new(s);
    *m = (struct vy_text_memory){text_rows, text_state, s->text};
    if (!text_has_rows(s)) {
        if (!(s->text->payload = malloc(state))) return false;
        text_part_add(s->text, NULL, s->text->payload, state);
        return true;
    }
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (s->engine->variant == Q36_VARIANT_MUSE) {
        muse_draft_return(s, need);
        if (!muse_gpu_reserve(s, need, same) && !muse_gpu_reserve(s, count, same)) return false;
        text_list(s, count, false, false, s->text, NULL);
        if (state != s->text->state) text_list(s, count, true, false, s->text, NULL);
    } else {
        q36_q4_state *st = s->runtime;
        q36_q4_gpu_ple_discard(st->gpu); /* made for another place */
        if (!q36_session_reserve_kv(s, need, same) || !q36_q4_gpu_reserve(st->gpu, st->cap, same)) return false;
        text_list(s, count, false, false, s->text, NULL);
    }
    *have = same;
    return state == s->text->state && text_places(s->text);
#else
    return false;
#endif
}

#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
static bool text_loaded_muse(q36_session *s, uint32_t count) {
    muse_gpu *g = s->runtime;
    const struct text_head *h = &s->text->head;
    if (h->written < count || h->written > (uint32_t)s->ctx_size || (h->written > g->ring && h->written - count > g->batch)) return false;
    g->written = h->written;
    g->prompt = g->saved_written = 0;
    if (!g->draft) return true;
    g->draft->depth = g->draft->full_blocks = 0;
    if (h->draft && h->draft == s->muse_draft_key) return true;
    for (uint32_t i = 0; i < DF_L; i++) {
        /* Without its rows it guesses badly until the window has passed. The model checks every guess. */
        void *ring = q36_gpu_tensor_contents(g->draft->kv[i]);
        if (!ring) return false;
        memset(ring, 0, q36_gpu_tensor_bytes(g->draft->kv[i]));
    }
    return true;
}

static bool text_loaded_qwen4(q36_session *s, uint32_t count) {
    q36_q4_state *st = s->runtime;
    q36_q4_gpu *g = st->gpu;
    for (int i = 0; i < 3; i++) st->ple_prev[i] = s->text->head.prev[i];
    /* The draft layer's row of the last token depends on the next one, which may be another now. */
    if (g->mtp) g->mtp->cached = count - 1;
    return !s->text->head.logits || q36_gpu_tensor_write(g->base[Q4_LOGITS], 0, s->logits, (uint64_t)Q36_N_VOCAB * sizeof(float));
}
#endif

bool q36_session_text_loaded(q36_session *s, const int *tokens, uint32_t count, bool ok) {
    if (!s->text) ok = false;
    if (ok && s->text->payload) {
        ok = text_payload(s, s->text->state, true) && (uint32_t)s->checkpoint.len == count && !memcmp(s->checkpoint.v, tokens, count * sizeof *tokens);
        q36_session_text_done(s);
        if (!ok) q36_session_invalidate(s);
        return ok;
    }
    for (uint32_t i = 0; ok && i < count; i++) ok = tokens[i] >= 0 && tokens[i] < (int)Q36_N_VOCAB;
    ok = ok && s->text->head.version == TEXT_VERSION && s->text->head.count == count;
#if !defined(Q36_NO_GPU) && !defined(Q36_METAL)
    if (ok) ok = s->engine->variant == Q36_VARIANT_MUSE ? text_loaded_muse(s, count) : text_loaded_qwen4(s, count);
#endif
    if (ok) {
        s->checkpoint.len = 0;
        for (uint32_t i = 0; i < count; i++) q36_tokens_push(&s->checkpoint, tokens[i]);
        s->checkpoint_valid = true;
        s->logits_host_valid = s->text->head.logits != 0;
        s->gpu_top2_valid = false;
    }
    q36_session_text_done(s);
    if (!ok) q36_session_invalidate(s);
    return ok;
}

bool q36_session_pretend(q36_session *s, const q36_tokens *text, int n) {
    enum { PART = 1 << 20 };
    if (!s || !text || n < 1 || n > text->len || n >= s->ctx_size || !text_has_rows(s)) return false;
    const uint64_t key = s->text_key;
    struct vy_text_shape shape = {0};
    struct vy_text_memory m;
    struct text_io *io = xmalloc(sizeof *io);
    text_list(s, (uint32_t)n, false, false, io, &shape);
    const uint64_t state = io->state;
    free(io);
    s->text_key = 1;
    void *zeros = xcalloc(1, PART);
    uint32_t have;
    bool ok = q36_session_text_load(s, text->v, (uint32_t)n, state, (uint32_t)n + 1024, &m, &have);
    for (uint32_t i = 0; ok && i <= shape.arrays; i++) {
        const uint64_t bytes = i == shape.arrays ? state : (uint64_t)n / shape.array[i].tokens * shape.array[i].bytes;
        for (uint64_t at = 0; ok && at < bytes; at += PART) {
            const size_t some = bytes - at < PART ? (size_t)(bytes - at) : PART;
            ok = i == shape.arrays ? m.state(m.of, at, zeros, some, true) : m.rows(m.of, i, at, zeros, some, true);
        }
    }
    free(zeros);
    if (ok) s->text->head = (struct text_head){.version = TEXT_VERSION, .count = (uint32_t)n, .written = (uint32_t)n, .prev = {248044, 248044, 248044}};
    ok = q36_session_text_loaded(s, text->v, (uint32_t)n, ok);
    s->text_key = key;
    return ok;
}
