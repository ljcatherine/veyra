/* The Muse cache without a model: tensors that grow, the same answers from every kind of cache, the drafter that gives
 * way to a long text and comes back, and the file. Needs a Vulkan driver that can bind memory behind a buffer (RADV, or
 * lavapipe on a computer without a card): engine/tests/README.md.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../src/q36.c"
#include "../src/vy_texts.h"

#define CHECK(what) do { if (!(what)) { fprintf(stderr, "line %d: %s\n", __LINE__, #what); return false; } } while (0)

static uint64_t noise_state = 1;
static uint32_t noise(void) {
    noise_state ^= noise_state << 13, noise_state ^= noise_state >> 7, noise_state ^= noise_state << 17;
    return (uint32_t)(noise_state >> 16);
}

static void noise_floats(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = (int)(noise() % 2001 - 1000) * .001f; }

static uint64_t mix(uint64_t hash, const void *data, size_t bytes) {
    const uint32_t *x = data;
    for (size_t i = 0; i < bytes / 4; i++) hash = (hash ^ x[i]) * UINT64_C(1099511628211);
    return hash;
}

static bool grows(void) {
    enum { WHOLE = 21 << 20 };
    unsigned char *want = malloc(WHOLE), *got = malloc(WHOLE);
    for (unsigned i = 0; i < WHOLE; i++) want[i] = noise();
    q36_gpu_tensor *t[2] = {q36_gpu_tensor_alloc_growing(WHOLE - 12), q36_gpu_tensor_alloc_growing(5 << 20)};
    CHECK(t[0] && t[1] && q36_gpu_tensor_bytes(t[0]) == WHOLE - 12 && !q36_gpu_tensor_held(t[0]) && !q36_gpu_tensor_contents(t[0]));
    CHECK(!q36_gpu_tensor_write(t[0], 0, want, 4));
    CHECK(q36_gpu_tensor_more(t[0], 3 << 20) == 4 << 20);
    CHECK(q36_gpu_tensors_grow(t, (uint64_t[]){3 << 20, 1}, 2));
    CHECK(q36_gpu_tensor_held(t[0]) == 4 << 20 && q36_gpu_tensor_held(t[1]) == 2 << 20);
    CHECK(q36_gpu_tensor_write(t[0], 0, want, 4 << 20) && q36_gpu_tensor_write(t[1], 0, want + 77, 2 << 20));
    CHECK(!q36_gpu_tensor_write(t[0], 1, want, 4 << 20));
    /* The next pieces lie behind the first, and what was there stays. */
    CHECK(q36_gpu_tensors_grow(t, (uint64_t[]){9 << 20, 5 << 20}, 2) && q36_gpu_tensors_grow(t, (uint64_t[]){WHOLE - 12, 1}, 2));
    CHECK(q36_gpu_tensor_held(t[0]) == 22 << 20 && q36_gpu_tensor_held(t[1]) == 6 << 20);
    CHECK(q36_gpu_tensor_write(t[0], 4 << 20, want + (4 << 20), WHOLE - 12 - (4 << 20)));
    CHECK(q36_gpu_tensor_read(t[0], 3, got, WHOLE - 15) && !memcmp(got, want + 3, WHOLE - 15));
    CHECK(q36_gpu_tensor_read(t[1], 0, got, 2 << 20) && !memcmp(got, want + 77, 2 << 20));
    /* The graphics card sees the same bytes across the pieces, and writes them. */
    q36_gpu_tensor *plain = q36_gpu_tensor_alloc(8 << 20);
    CHECK(plain && q36_gpu_tensor_copy(plain, 0, t[0], 3 << 20, 8 << 20) && q36_gpu_tensor_read(plain, 0, got, 8 << 20));
    CHECK(!memcmp(got, want + (3 << 20), 8 << 20));
    CHECK(q36_gpu_tensor_copy(t[0], 7 << 20, plain, 0, 8 << 20) && q36_gpu_tensor_read(t[0], 7 << 20, got, 8 << 20));
    CHECK(!memcmp(got, want + (3 << 20), 8 << 20));
    /* Pieces end where growth did: 4, 10 and 22 MiB. */
    CHECK(q36_gpu_tensors_shrink(t, (uint64_t[]){5 << 20, 2 << 20}, 2));
    CHECK(q36_gpu_tensor_held(t[0]) == 10 << 20 && q36_gpu_tensor_held(t[1]) == 2 << 20);
    CHECK(q36_gpu_tensor_read(t[0], 0, got, 4 << 20) && !memcmp(got, want, 4 << 20));
    CHECK(q36_gpu_tensors_grow(t, (uint64_t[]){12 << 20, 3 << 20}, 2));
    CHECK(q36_gpu_tensor_read(t[0], 0, got, 7 << 20) && !memcmp(got, want, 7 << 20));
    CHECK(q36_gpu_tensor_write(t[0], 9 << 20, want, 3 << 20) && q36_gpu_tensor_read(t[0], 9 << 20, got, 3 << 20) && !memcmp(got, want, 3 << 20));
    CHECK(!q36_gpu_tensors_grow(t, (uint64_t[]){WHOLE, 0}, 2) && !q36_gpu_tensors_grow(&plain, (uint64_t[]){1}, 1));
    q36_gpu_tensor_free(plain), q36_gpu_tensor_free(t[0]), q36_gpu_tensor_free(t[1]);
    free(want), free(got);
    return true;
}

/* ---------------------------------------------------------------- a session without a model */
enum { CTX = 40000, BATCH = 128 };
static q36_tensor embedding = {.ndim = 2, .dim = {MUSE_D, MUSE_VOCAB}, .type = Q36_TENSOR_F16, .elements = (uint64_t)MUSE_D * MUSE_VOCAB,
                               .bytes = 2ull * MUSE_D * MUSE_VOCAB};
static q36_engine engine = {.variant = Q36_VARIANT_MUSE, .backend = Q36_BACKEND_VULKAN, .prefill_cap_override = BATCH, .live_sessions = 1,
                            .cache_type_k = Q36_KV_CACHE_Q8_0, .cache_type_v = Q36_KV_CACHE_Q4_0, .weights.token_embd = &embedding};

static bool opened(q36_session *s, const char *kind, unsigned ctx) {
    setenv("VEYRA_MUSE_CACHE", kind, 1);
    memset(s, 0, sizeof *s);
    s->engine = &engine, s->ctx_size = ctx;
    s->logits = calloc(MUSE_VOCAB, sizeof *s->logits);
    return (s->runtime = muse_gpu_create(&engine, ctx)) != NULL;
}

static void closed(q36_session *s) {
    muse_gpu_free(s->runtime);
    free(s->checkpoint.v), free(s->logits);
}

/* As muse_gpu_attention stores rows, but aligned only with VEYRA_MUSE_ATTN=1. */
static bool stored(q36_gpu_tensor *kc, q36_gpu_tensor *vc, const q36_gpu_tensor *k, const q36_gpu_tensor *v, unsigned row, unsigned n, unsigned cap) {
    return q36_gpu_vy_muse_store(kc, vc, k, v, engine.cache_type_k, row, n) ||
           q36_gpu_muse_kv_store(kc, vc, k, v, row, n, cap, MUSE_K, engine.cache_type_k, engine.cache_type_v, q36_gpu_vy_muse_attn());
}

/* What the attention of a window layer and of a global layer answers while a text grows. */
static bool answers(const char *kind, uint64_t *hash) {
    q36_session s;
    CHECK(opened(&s, kind, CTX));
    muse_gpu *g = s.runtime;
    static float q[BATCH * MUSE_Q], key[BATCH * MUSE_K], value[BATCH * MUSE_K], gate[BATCH * MUSE_F], rope[BATCH * MUSE_HD], out[4 * MUSE_Q];
    noise_state = 7;
    *hash = 0;
    unsigned grown = 0;
    for (unsigned pos = 0; pos + BATCH <= 20000; pos += BATCH) {
        const unsigned before = g->cap;
        CHECK(muse_gpu_reserve(&s, pos + BATCH, pos) && g->cap >= pos + BATCH);
        grown += g->cap != before;
        noise_floats(key, BATCH * MUSE_K), noise_floats(value, BATCH * MUSE_K);
        CHECK(q36_gpu_tensor_write(g->key, 0, key, sizeof key) && q36_gpu_tensor_write(g->value, 0, value, sizeof value));
        CHECK(stored(g->k[3], g->v[3], g->key, g->value, pos, BATCH, g->cap));
        const unsigned rows = g->cap < g->ring ? g->cap : g->ring;
        for (unsigned off = 0, row = pos % g->ring; off < BATCH; row = 0) {
            const unsigned count = BATCH - off < rows - row ? BATCH - off : rows - row;
            q36_gpu_tensor *k = q36_gpu_tensor_view(g->key, off * MUSE_K * 4, count * MUSE_K * 4);
            q36_gpu_tensor *v = q36_gpu_tensor_view(g->value, off * MUSE_K * 4, count * MUSE_K * 4);
            CHECK(stored(g->k[0], g->v[0], k, v, row, count, rows));
            q36_gpu_tensor_free(k), q36_gpu_tensor_free(v);
            off += count;
        }
        if (pos % (32 * BATCH) && (pos < 2000 || pos > 2400)) continue;
        const unsigned n = 4;
        noise_floats(q, n * MUSE_Q), noise_floats(gate, n * MUSE_F);
        for (unsigned j = 0; j < n; j++) muse_rope(rope + j * MUSE_HD, pos + j);
        for (unsigned layer = 3; layer < 4; layer -= 3) { /* 3, then 0: the window layer turns its keys */
            CHECK(q36_gpu_tensor_write(g->q, 0, q, n * MUSE_Q * 4) && q36_gpu_tensor_write(g->gate, 0, gate, n * MUSE_F * 4) &&
                  q36_gpu_tensor_write(g->rope, 0, rope, n * MUSE_HD * 4));
            CHECK(muse_gpu_attention(g, &engine, layer, pos, n) && q36_gpu_tensor_read(g->up, 0, out, n * MUSE_Q * 4));
            for (unsigned i = 0; i < n * MUSE_Q; i++) CHECK(isfinite(out[i]));
            *hash = mix(*hash, out, n * MUSE_Q * 4);
        }
    }
    fprintf(stderr, "%s: %016llx, grew %u times, room for %u tokens, %.1f MiB\n", kind, (unsigned long long)*hash, grown, g->cap,
            q36_session_kv_bytes(&s) / 1048576.);
    closed(&s);
    return true;
}

static bool same_answers(void) {
    static const q36_kv_cache_type types[][2] = {{Q36_KV_CACHE_Q8_0, Q36_KV_CACHE_Q4_0}, {Q36_KV_CACHE_Q4_0, Q36_KV_CACHE_Q4_0}};
    setenv("VEYRA_MUSE_PIECE", "4096", 1);
    for (unsigned i = 0; i < 2; i++) {
        uint64_t copy, whole, pieces;
        engine.cache_type_k = types[i][0], engine.cache_type_v = types[i][1];
        CHECK(answers("copy", &copy) && answers("whole", &whole) && answers("pieces", &pieces));
        CHECK(copy == whole && copy == pieces);
    }
    engine.cache_type_k = Q36_KV_CACHE_Q8_0;
    return true;
}

/* ---------------------------------------------------------------- the drafter */
static bool same_tensor(const q36_gpu_tensor *a, const q36_gpu_tensor *b, uint64_t bytes) {
    unsigned char *x = malloc(bytes), *y = malloc(bytes);
    const bool same = q36_gpu_tensor_read(a, 0, x, bytes) && q36_gpu_tensor_read(b, 0, y, bytes) && !memcmp(x, y, bytes);
    free(x), free(y);
    return same;
}

static bool fill(q36_gpu_tensor *t, uint64_t bytes) {
    uint32_t *x = malloc(bytes);
    for (uint64_t i = 0; i < bytes / 4; i++) x[i] = noise();
    const bool ok = q36_gpu_tensor_write(t, 0, x, bytes);
    free(x);
    return ok;
}

/* Four tensors stand for the drafter: two in memory and the two tables that stay in the file. */
static q36_tensor draft_tensor[4];
static muse_dflash draft_weights = {.prev = &draft_tensor[1], .next = &draft_tensor[3]};
static unsigned char *draft_file;

static bool draft_open(void) {
    enum { SIZE = 8 << 20 };
    FILE *f = tmpfile();
    unsigned char *x = malloc(SIZE);
    for (unsigned i = 0; i < SIZE; i++) x[i] = noise();
    CHECK(f && fwrite(x, 1, SIZE, f) == SIZE && !fflush(f));
    draft_file = x;
    for (unsigned i = 0; i < 4; i++) draft_tensor[i] = (q36_tensor){.abs_offset = i * (2ull << 20), .bytes = (2 << 20) - 4096 * i};
    engine.mtp_model = (q36_model){.fd = dup(fileno(f)), .size = SIZE, .n_tensors = 4, .tensors = draft_tensor,
                                   .map = mmap(NULL, SIZE, PROT_READ, MAP_PRIVATE, fileno(f), 0)};
    fclose(f);
    CHECK(engine.mtp_model.map != MAP_FAILED);
    engine.dflash = &draft_weights, engine.mtp_draft_tokens = 4;
    return df_stage(&engine);
}

static bool draft_there(void) {
    for (unsigned i = 0; i < 4; i += 2) {
        unsigned char *got = malloc(draft_tensor[i].bytes);
        q36_gpu_tensor *t = df_weight(&engine.mtp_model, &draft_tensor[i]);
        CHECK(t && q36_gpu_tensor_read(t, 0, got, draft_tensor[i].bytes));
        CHECK(!memcmp(got, draft_file + draft_tensor[i].abs_offset, draft_tensor[i].bytes));
        free(got);
    }
    return true;
}

static bool drafter_gives_way(void) {
    q36_session s;
    CHECK(opened(&s, "pieces", CTX));
    muse_gpu *g = s.runtime;
    const unsigned first = g->cap;
    CHECK(g->draft && draft_there() && first >= 4096 - 64);
    g->prompt = 3000;
    for (unsigned i = 0; i < MUSE_LAYERS; i++) if (muse_sliding(i)) CHECK(fill(g->k[i], 100 * g->kb) && fill(g->v[i], 100 * g->vb));
    CHECK(muse_prompt_rings(g, false));
    /* No memory at all: the drafter goes, and the text still does not fit. */
    setenv("VEYRA_MUSE_KEEP_MIB", "500000", 1);
    CHECK(!muse_gpu_reserve(&s, 20000, 0) && !g->draft && g->cap == first && muse_prompt_rings(g, true));
    muse_draft_return(&s, 100);
    CHECK(!g->draft);
    /* With another session beside this one it stays, because that one uses the same weights. */
    setenv("VEYRA_MUSE_KEEP_MIB", "1", 1);
    CHECK(muse_gpu_reserve(&s, 20000, 0) && g->cap >= 20000);
    const uint64_t held = q36_session_kv_bytes(&s);
    muse_draft_return(&s, 100);
    CHECK(g->draft && !g->saved && draft_there() && g->cap >= 100 && g->cap < 20000 && q36_session_kv_bytes(&s) < held);
    engine.live_sessions = 2;
    setenv("VEYRA_MUSE_KEEP_MIB", "500000", 1);
    CHECK(!muse_gpu_reserve(&s, 20000, 0) && g->draft);
    engine.live_sessions = 1;
    setenv("VEYRA_MUSE_KEEP_MIB", "1", 1);
    CHECK(muse_gpu_reserve(&s, 39999, 0) && g->draft);
    closed(&s);
    return true;
}

/* ---------------------------------------------------------------- the drive */
#define FOLDER "muse-cache-texts"

static unsigned rows_in(const muse_gpu *g, unsigned layer, unsigned rows) { return muse_sliding(layer) && rows > g->ring ? g->ring : rows; }

static bool same_cache(const muse_gpu *a, const muse_gpu *b, unsigned rows) {
    for (unsigned i = 0; i < MUSE_LAYERS; i++)
        CHECK(same_tensor(a->k[i], b->k[i], rows_in(a, i, rows) * (uint64_t)a->kb) &&
              same_tensor(a->v[i], b->v[i], rows_in(a, i, rows) * (uint64_t)a->vb));
    return true;
}

static bool windows(muse_gpu *g, unsigned rows) {
    for (unsigned i = 0; i < MUSE_LAYERS; i++)
        if (muse_sliding(i)) CHECK(fill(g->k[i], rows_in(g, i, rows) * (uint64_t)g->kb) && fill(g->v[i], rows_in(g, i, rows) * (uint64_t)g->vb));
    for (unsigned i = 0; g->draft && i < DF_L; i++) CHECK(fill(g->draft->kv[i], q36_gpu_tensor_bytes(g->draft->kv[i])));
    return true;
}

/* answer: so many tokens came after the text before it was saved. */
static bool saved(const char *from, const char *to, unsigned rows, unsigned answer) {
    q36_session a, b;
    struct vy_text_shape shape, other_shape;
    struct vy_text_memory memory;
    vy_texts_clear(FOLDER);
    CHECK(opened(&a, from, CTX));
    muse_gpu *g = a.runtime, *h;
    CHECK(muse_gpu_reserve(&a, rows + answer, 0) && windows(g, rows));
    for (unsigned i = 0; i < MUSE_LAYERS; i++)
        if (!muse_sliding(i)) CHECK(fill(g->k[i], rows * (uint64_t)g->kb) && fill(g->v[i], rows * (uint64_t)g->vb));
    for (unsigned i = 0; i < rows + answer; i++) q36_tokens_push(&a.checkpoint, noise() % MUSE_VOCAB);
    noise_floats(a.logits, MUSE_VOCAB);
    a.checkpoint_valid = a.logits_host_valid = true, g->written = rows;
    if (answer) {
        g->prompt = rows;
        CHECK(muse_prompt_rings(g, false));
        g->saved_written = rows, g->written = rows + answer;
        CHECK(windows(g, rows));
    }

    char written[32];
    const size_t length = (size_t)snprintf(written, sizeof written, "a text of %u tokens", rows);
    CHECK(q36_session_text_shape(&a, &shape) && shape.arrays == 2 * (MUSE_LAYERS / 4));
    struct vy_texts *texts = vy_texts_open(FOLDER, 8ull << 30, &shape);
    const struct vy_text text = {.tokens = a.checkpoint.v, .count = rows, .written = written, .bytes = length, .state = q36_session_text_state(&a, rows)};
    CHECK(texts && text.state && q36_session_text_save(&a, rows, &memory));
    CHECK(vy_texts_save(texts, &text, &memory, false, NULL, NULL) == VY_TEXT_SAVED && !vy_texts_missing(texts, &text, false));
    q36_session_text_done(&a);
    /* A short answer has not reached the windows' rows of the text yet, after a long one there is a copy of them. */
    const unsigned at = answer > BATCH ? rows : rows + answer;
    if (answer > BATCH) CHECK(muse_prompt_rings(g, true));
    /* 0: the same drafter. 1: another one. 2: none, and then its text for a session that has one. */
    for (unsigned other = 0; other < 3; other++) {
        engine.dflash = other == 2 ? NULL : &draft_weights;
        CHECK(opened(&b, to, CTX) && q36_session_text_shape(&b, &other_shape) && !memcmp(&shape, &other_shape, sizeof shape));
        h = b.runtime;
        b.muse_draft_key += other;
        if (h->draft) CHECK(fill(h->draft->kv[1], 4096));
        struct vy_mark *mark = vy_texts_find(texts, written, length, 0);
        int *tokens = mark ? vy_texts_tokens(texts, mark) : NULL;
        uint32_t have;
        CHECK(tokens && mark->count == rows && !memcmp(tokens, a.checkpoint.v, rows * sizeof *tokens));
        CHECK(q36_session_text_load(&b, tokens, rows, mark->state, rows + 500, &memory, &have) && !have && vy_texts_load(texts, mark, &memory, have));
        CHECK(q36_session_text_loaded(&b, tokens, rows, true) && b.checkpoint.len == (int)rows && h->written == at && h->cap >= rows + 500);
        CHECK(b.checkpoint_valid && b.logits_host_valid == !answer && (answer || !memcmp(a.logits, b.logits, MUSE_VOCAB * 4)) && same_cache(g, h, rows));
        const uint64_t ring = muse_text_draft_bytes(g, rows);
        if (other == 0) for (unsigned i = 0; i < DF_L; i++) CHECK(same_tensor(g->draft->kv[i], h->draft->kv[i], ring));
        if (other == 1) {
            const uint32_t *zero = q36_gpu_tensor_contents(h->draft->kv[1]);
            for (uint64_t i = 0; i < ring / 4; i++) CHECK(!zero[i]);
        }
        if (other == 0) {
            /* The rows both texts have are not read again, but the windows are. */
            q36_tokens_push(&b.checkpoint, 5), h->written++;
            CHECK(windows(h, rows) && q36_session_text_load(&b, tokens, rows, mark->state, rows, &memory, &have) && have == rows);
            CHECK(vy_texts_load(texts, mark, &memory, have) && q36_session_text_loaded(&b, tokens, rows, true) && same_cache(g, h, rows));
            /* A text that did not come back whole leaves no half of one. */
            CHECK(q36_session_text_load(&b, tokens, rows, mark->state, rows, &memory, &have) && !q36_session_text_loaded(&b, tokens, rows, false));
            CHECK(!b.checkpoint_valid && !b.text && !q36_session_text_state(&b, rows));
            CHECK(!q36_session_text_load(&b, tokens, rows, mark->state + 4, rows, &memory, &have) && !q36_session_text_loaded(&b, tokens, rows, false));
        }
        if (other == 2) {
            struct vy_text plain = text;
            b.checkpoint.v[0] ^= 1, tokens[0] ^= 1;
            plain.tokens = tokens, plain.written = "without a drafter", plain.bytes = 17, plain.state = q36_session_text_state(&b, rows);
            CHECK(plain.state == text.state - 5 * ring && q36_session_text_save(&b, rows, &memory));
            CHECK(vy_texts_save(texts, &plain, &memory, false, NULL, NULL) == VY_TEXT_SAVED);
            q36_session_text_done(&b);
            closed(&b);
            engine.dflash = &draft_weights;
            CHECK(opened(&b, to, CTX) && q36_session_text_shape(&b, &other_shape));
            h = b.runtime;
            CHECK(fill(h->draft->kv[1], 4096) && (mark = vy_texts_find(texts, plain.written, plain.bytes, 0)) && mark->state == plain.state);
            CHECK(q36_session_text_load(&b, tokens, rows, mark->state, rows, &memory, &have) && vy_texts_load(texts, mark, &memory, have));
            CHECK(q36_session_text_loaded(&b, tokens, rows, true) && same_cache(g, h, rows));
            const uint32_t *zero = q36_gpu_tensor_contents(h->draft->kv[1]);
            for (uint64_t i = 0; i < ring / 4; i++) CHECK(!zero[i]);
        }
        free(tokens);
        closed(&b);
    }
    fprintf(stderr, "%s to %s, %u tokens and %u after them: %.1f MiB\n", from, to, rows, answer, vy_texts_bytes(texts) / 1048576.);
    vy_texts_close(texts);
    closed(&a);
    return true;
}

/* ---------------------------------------------------------------- a long text nobody read */
static bool pretended(const char *kind) {
    enum { N = 30000 };
    q36_session s;
    q36_tokens text = {0};
    for (unsigned i = 0; i < CTX; i++) q36_tokens_push(&text, i % 1000);
    CHECK(opened(&s, kind, CTX));
    muse_gpu *g = s.runtime;
    CHECK(fill(g->k[0], 4096) || !g->k[0]);
    CHECK(!q36_session_pretend(&s, &text, CTX) && !q36_session_pretend(&s, &text, 0));
    CHECK(q36_session_pretend(&s, &text, N) && s.checkpoint_valid && s.checkpoint.len == N && g->written == N && g->cap >= N);
    CHECK(!memcmp(s.checkpoint.v, text.v, N * 4));
    for (unsigned i = 0; i < MUSE_LAYERS; i++) {
        const uint64_t bytes = rows_in(g, i, N) * (uint64_t)g->kb;
        unsigned char *x = malloc(bytes);
        CHECK(q36_gpu_tensor_read(g->k[i], 0, x, bytes));
        for (uint64_t at = 0; at < bytes; at++) CHECK(!x[at]);
        free(x);
    }
    /* The last tokens can be taken back and only one is read again. The windows have lost what lies farther back. */
    text.len = N - 2;
    CHECK(q36_session_reusable_prefix(&s, &text) == N - 3);
    text.len = N - 1000;
    CHECK(q36_session_reusable_prefix(&s, &text) == 0);
    free(text.v);
    closed(&s);
    return true;
}

int main(void) {
    setenv("VEYRA_MUSE_CACHE", "pieces", 1); /* asked once, when the driver starts */
    if (!q36_gpu_init()) { fprintf(stderr, "no Vulkan driver\n"); return 1; }
    if (!q36_gpu_can_grow()) { fprintf(stderr, "this driver cannot bind memory behind a buffer\n"); return 1; }
    g_q36_shape.variant = Q36_VARIANT_MUSE, g_q36_shape.n_embd = MUSE_D, g_q36_shape.n_vocab = MUSE_VOCAB;
    engine.model.size = embedding.bytes; /* zeros nobody has to keep */
    engine.model.map = mmap(NULL, embedding.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    bool ok = true;
#define RUN(name, test) do { const bool good = test; printf("%s: %s\n", name, good ? "OK" : "FAIL"), fflush(stdout), ok &= good; } while (0)
    RUN("tensors that grow", grows());
    RUN("the same answers", same_answers());
    RUN("a drafter", draft_open());
    RUN("a drafter that gives way", drafter_gives_way());
    RUN("a short text on the drive", saved("pieces", "pieces", 1500, 0));
    RUN("a long text on the drive", saved("pieces", "pieces", 30000, 0) && saved("whole", "pieces", 9000, 0));
    RUN("a prompt on the drive, after its answer", saved("pieces", "pieces", 9000, 1500) && saved("pieces", "pieces", 9000, 100));
    vy_texts_clear(FOLDER);
    RUN("a long text nobody read", pretended("copy") && pretended("pieces"));
    q36_gpu_cleanup();
    return !ok;
}
