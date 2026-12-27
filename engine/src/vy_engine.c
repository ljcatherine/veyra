/* Runs the engine by itself: as jobs of the lab title on the PS5, and as a
 * program on Linux, where its CPU backend gives the reference logits.
 *
 *   bench -m MODEL [-p PROMPT.txt] [-s 32,512,2000-2048] [-n TOKENS] [-r RUNS]
 *         [-c CTX] [-ctk TYPE] [-ctv TYPE] [-mtp DRAFT] [-b CHUNK] [-t THREADS]
 *         [-logits DIR] [-warm] [-cpu] [-draft DRAFT.gguf] [-margin M] [-nll]
 *         [-empty] [-texts FOLDER]
 *   q36-bench ...      Quarkstar's own benchmark, with its options
 *   pack [-m MODEL] [-table FILE] -o FOLDER [-counts FILE]   on a computer: a
 *         folder of the model's experts, which the engine reads when they do not
 *         all fit in memory. -table does the same for the GGUF with a Qwen4's
 *         n-grams, into FOLDER-ngram, the name by which the PS5 app finds it
 *
 * bench prints one JSON object per line. Each size is a fresh prompt of
 * exactly that many tokens, then exactly TOKENS greedy tokens without EOS.
 * -mtp uses the model's own draft head, or the one -draft names. A draft whose
 * best guess is less than M above the second is dropped; -margin 0 drops none,
 * and lets -mtp above 2 copy longer drafts from the context. VEYRA_DRAFTS=1 prints
 * this margin for each single draft, and if it was right.
 * -logits saves the prompt's last logits and the generated ids for comparison.
 * The hashes of both are in the output: equal ones mean the same bits.
 * -nll feeds the text's own next TOKENS tokens instead, and gives how well the
 * model predicts them, which compares builds and backends token by token.
 * -empty fills the cache with zeros but for the last 256 tokens, and
 * repeats a prompt that is too short: the memory and the speed of a long text
 * without reading it. Its answers mean nothing. Cache memory is taken at once,
 * so with VEYRA_MUSE_CACHE=copy it does not show what the copying needs.
 * -texts saves what was read of the prompt in a folder, and answers again after
 * going back in memory and after bringing it back, and says how much of that is
 * the same. A prompt that is already there is not read: a second start shows
 * what a restart costs.
 * -room TOKENS, with -texts: once more after the cache was made that large, after
 * it was made small again at rest, and after another prompt made it small.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vy_experts.h"
#include "vy_pack.h"
#include "vy_table.h"
#include "vy_texts.h"
#include "q36.h"
#ifndef Q36_NO_GPU
#include "q36_gpu.h"
#endif

int vy_q36_bench_main(int argc, char **argv);
#ifdef __PROSPERO__
#include <ps5platform/heap.h>
int veyra_serve_main(int argc, char **argv);
#endif

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double free_gib(void) {
    const uint64_t left = vy_free_memory(NULL);
    return left ? left / 1073741824.0 : -1;
}

/* What malloc has taken of the same memory. */
static double heap_mib(void) {
#ifdef __PROSPERO__
    struct ps5_heap_stats heap;
    ps5_heap_stats(&heap);
    return heap.mapped_bytes / 1048576.0;
#else
    return -1;
#endif
}

static double free_piece_gib(void) {
    uint64_t largest;
    vy_free_memory(&largest);
    return largest / 1073741824.0;
}

/* Two runs with the same hash gave the same bits, without fetching what they saved. */
static uint32_t hash(const void *data, size_t bytes) {
    const unsigned char *x = data;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; i++) h = (h ^ x[i]) * 16777619u;
    return h;
}

static int by_value(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static bool save(const char *dir, const char *what, int size, const void *data, size_t bytes) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s-%d.bin", dir, what, size);
    FILE *f = fopen(path, "wb");
    bool ok = f && fwrite(data, 1, bytes, f) == bytes;
    if (f && fclose(f)) ok = false;
    if (!ok) printf("FAIL writing %s\n", path);
    return ok;
}

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("FAIL opening %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (s) s[fread(s, 1, (size_t)n, f)] = 0;
    fclose(f);
    return s;
}

struct options {
    const char *model, *prompt, *logits, *draft, *texts;
    float margin;
    int sizes[2048], size_count, tokens, runs, ctx;
    bool warm, nll, empty;
    int room;
    q36_engine_options engine;
};

static bool parse(struct options *o, int argc, char **argv) {
    *o = (struct options){.tokens = 128, .runs = 1, .sizes = {32, 512, 2048}, .size_count = 3};
#ifdef __PROSPERO__
    o->prompt = "/app0/prompt.txt";
#endif
#ifdef Q36_NO_GPU
    o->engine.backend = Q36_BACKEND_CPU;
#else
    o->engine.backend = Q36_BACKEND_VULKAN;
#endif
    const char *ctk = NULL, *ctv = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-warm")) { o->warm = true; continue; }
        if (!strcmp(a, "-nll")) { o->nll = true; continue; }
        if (!strcmp(a, "-empty")) { o->empty = true; continue; } /* a long text without reading it: see q36_session_pretend */
        if (!strcmp(a, "-cpu")) { o->engine.backend = Q36_BACKEND_CPU; continue; }
        const char *v = i + 1 < argc ? argv[++i] : NULL;
        if (!v) { printf("FAIL %s needs a value\n", a); return false; }
        if (!strcmp(a, "-m")) o->model = v;
        else if (!strcmp(a, "-p")) o->prompt = v;
        else if (!strcmp(a, "-logits")) o->logits = v;
        else if (!strcmp(a, "-n")) o->tokens = atoi(v);
        else if (!strcmp(a, "-r")) o->runs = atoi(v);
        else if (!strcmp(a, "-c")) o->ctx = atoi(v);
        else if (!strcmp(a, "-room")) o->room = atoi(v);
        else if (!strcmp(a, "-t")) o->engine.n_threads = atoi(v);
        else if (!strcmp(a, "-b")) o->engine.prefill_chunk = (uint32_t)atoi(v);
        else if (!strcmp(a, "-mtp")) o->engine.mtp_draft_tokens = atoi(v);
        else if (!strcmp(a, "-draft")) o->draft = v;
        else if (!strcmp(a, "-texts")) o->texts = v;
        else if (!strcmp(a, "-margin")) o->margin = strtof(v, NULL);
        else if (!strcmp(a, "-ctk")) ctk = v;
        else if (!strcmp(a, "-ctv")) ctv = v;
        else if (!strcmp(a, "-s")) {
            o->size_count = 0;
            for (char *s = (char *)v; *s;) {
                const int first = (int)strtol(s, &s, 10), last = *s == '-' ? (int)strtol(s + 1, &s, 10) : first;
                if ((*s && *s != ',') || last < first || last - first >= (int)(sizeof o->sizes / sizeof *o->sizes) - o->size_count) {
                    printf("FAIL bad sizes %s\n", v);
                    return false;
                }
                for (int size = first; size <= last; size++) o->sizes[o->size_count++] = size;
                if (*s) s++;
            }
        } else { printf("FAIL unknown option %s\n", a); return false; }
    }
    if (!o->model || !o->prompt || o->tokens < 1 || o->runs < 1 || !o->size_count) {
        printf("FAIL bench needs -m MODEL and -p PROMPT\n");
        return false;
    }
    o->engine.cache_type_k = q36_default_kv_cache_type_k(o->engine.backend, false);
    o->engine.cache_type_v = q36_default_kv_cache_type_v(o->engine.backend, false);
    if ((ctk && !q36_parse_kv_cache_type(ctk, &o->engine.cache_type_k)) ||
        (ctv && !q36_parse_kv_cache_type(ctv, &o->engine.cache_type_v))) {
        printf("FAIL cache types are f16, q8_0 and q4_0\n");
        return false;
    }
    for (int i = 0; i < o->size_count; i++) {
        if (o->sizes[i] < 1) { printf("FAIL bad size\n"); return false; }
        if (o->ctx < o->sizes[i] + o->tokens + 17) o->ctx = o->sizes[i] + o->tokens + 17;
    }
    o->engine.model_path = o->model;
    if (o->engine.mtp_draft_tokens > 1) o->engine.mtp_path = o->draft ? o->draft : o->model;
    o->engine.context_size = o->ctx;
    o->engine.mtp_margin = o->margin;
    return true;
}

/* What the model expected at one place of a text. */
struct guess { float nll; int id[32]; float lp[32]; };

static struct guess guess(const float *logits, int vocab, int target) {
    struct guess g;
    int n = 0;
    double max = logits[0], sum = 0;
    for (int i = 1; i < vocab; i++) if (logits[i] > max) max = logits[i];
    for (int i = 0; i < vocab; i++) sum += exp(logits[i] - max);
    const double zero = max + log(sum);
    for (int i = 0; i < vocab; i++) {
        if (n == 32 && logits[i] <= logits[g.id[31]]) continue;
        int at = n < 32 ? n++ : 31;
        for (; at && logits[g.id[at - 1]] < logits[i]; at--) g.id[at] = g.id[at - 1];
        g.id[at] = i;
    }
    for (int i = 0; i < 32; i++) g.lp[i] = (float)(logits[g.id[i]] - zero);
    g.nll = (float)(zero - logits[target]);
    return g;
}

/* What the experts on the drive cost since the last call. */
static void paged(q36_engine *e, const char *what, int tokens, bool print) {
    static struct vy_expert_stats last;
    struct vy_experts *x = q36_engine_vy_experts(e);
    if (!x) return;
    const struct vy_expert_stats s = vy_experts_stats(x, false);
    if (print)
        printf("{\"paged\":\"%s\",\"missed_per_token\":%.3f,\"stalls_per_token\":%.3f,\"wait_ms_per_token\":%.3f,\"worst_ms\":%.2f,"
               "\"hit_rate\":%.5f,\"read_gib\":%.3f,\"ahead\":%llu,\"moved\":%llu}\n", what, (double)(s.missed - last.missed) / tokens,
               (double)(s.stalls - last.stalls) / tokens, (s.seconds - last.seconds) * 1e3 / tokens, s.worst * 1e3,
               s.asked > last.asked ? 1 - (double)(s.missed - last.missed) / (s.asked - last.asked) : 1.0, (s.bytes - last.bytes) / 1073741824.0,
               (unsigned long long)(s.ahead - last.ahead), (unsigned long long)(s.moved - last.moved));
    last = s;
}

static int predict(q36_session *s, const struct options *o, const q36_tokens *text, int size) {
    char err[256] = "";
    struct guess *g = malloc((size_t)o->tokens * sizeof *g);
    double sum = 0, begin = now();
    int vocab = 0;
    if (!g) return 1;
    for (int i = 0; i < o->tokens; i++) {
        const float *logits = q36_session_logits(s, &vocab);
        g[i] = guess(logits, vocab, text->v[size + i]);
        sum += g[i].nll;
        if (i + 1 < o->tokens && q36_session_eval(s, text->v[size + i], err, sizeof err)) { printf("FAIL decode at %d: %s\n", size + i, err); return 1; }
    }
    printf("{\"prompt\":%d,\"predicted\":%d,\"nll\":%.5f,\"seconds\":%.1f}\n", size, o->tokens, sum / o->tokens, now() - begin);
    const bool ok = !o->logits || save(o->logits, "nll", size, g, (size_t)o->tokens * sizeof *g);
    free(g);
    return !ok;
}

static int known[4096];

/* Writes tokens from this one on. Returns the steps it took, or 0. */
static int decode(q36_engine *e, q36_session *s, const struct options *o, int size, int token, double *itl, int *ids, int *written) {
    char err[256] = "";
    const int eos = q36_token_eos(e);
    const bool spec = q36_engine_mtp_draft_tokens(e) > 1;
    int made = 0, steps = 0;
    double last = now();
    while (made < o->tokens) {
        if (token < 0) { printf("FAIL no token to sample\n"); return 0; }
        int got[17], n = 1;
        got[0] = token;
        if (spec) n = q36_session_eval_speculative_argmax_excluding(s, token, o->tokens - made, eos, got, 17, err, sizeof err);
        else if (q36_session_eval(s, token, err, sizeof err)) n = -1;
        if (n < 1) { printf("FAIL decode at %d: %s\n", size + made, err); return 0; }
        for (int i = 0; i < n && made < o->tokens; i++) ids[made++] = got[i];
        token = q36_session_argmax_excluding(s, eos);
        double t = now();
        itl[steps++] = (t - last) * 1e3;
        last = t;
    }
    *written = made;
    return steps;
}

/* Texts on the drive. The ids are what they are found by, no text is needed here. */
static bool text_save(q36_session *s, struct vy_texts *t, int size) {
    const q36_tokens *ids = q36_session_tokens(s);
    const struct vy_text x = {.tokens = ids->v, .count = (uint32_t)size, .written = (const char *)ids->v, .bytes = (size_t)size * sizeof *ids->v,
                              .state = q36_session_text_state(s, (uint32_t)size)};
    struct vy_text_memory m;
    const uint64_t bytes = vy_texts_missing(t, &x, false);
    const double begin = now();
    const bool ok = q36_session_text_save(s, (uint32_t)size, &m) && vy_texts_save(t, &x, &m, false, NULL, NULL) == VY_TEXT_SAVED;
    q36_session_text_done(s);
    if (ok) printf("{\"text_tokens\":%d,\"saved_mib\":%.1f,\"state_mib\":%.1f,\"save_s\":%.2f}\n", size, bytes / 1048576.0, x.state / 1048576.0, now() - begin);
    else printf("FAIL saving a text of %d tokens\n", size);
    return ok;
}

static bool text_load(q36_session *s, struct vy_texts *t, const q36_tokens *prompt, int size) {
    struct vy_text_memory m;
    struct vy_mark *k = vy_texts_find(t, (const char *)prompt->v, (size_t)size * sizeof *prompt->v, (uint32_t)size - 1);
    int *ids = k ? vy_texts_tokens(t, k) : NULL;
    const double begin = now();
    double room = 0;
    uint32_t have = 0;
    bool ok = ids && q36_session_text_load(s, ids, (uint32_t)size, k->state, (uint32_t)size + 1024, &m, &have);
    if (ok) room = now() - begin, ok = vy_texts_load(t, k, &m, have);
    ok = ids && q36_session_text_loaded(s, ids, (uint32_t)size, ok);
    free(ids);
    if (ok) printf("{\"text_tokens\":%d,\"there\":%u,\"room_s\":%.2f,\"load_s\":%.2f}\n", size, have, room, now() - begin);
    return ok;
}

/* The answer has to be the same after going back to the prompt's end in memory, after a restart, and after bringing the
 * end back while the rest is in memory. Where a prompt's last token is read once more, alone, its logits are off by what
 * the order of the arithmetic changes. */
static bool again(q36_engine *e, q36_session *s, const struct options *o, struct vy_texts *t, const q36_tokens *prompt, int size, const float *logits,
                  const int *ids, int made) {
    static const char *const way[] = {"back", "restart", "end", "more room", "less at rest", "less for a prompt"};
    int *other = malloc((size_t)o->tokens * sizeof *other);
    double *itl = malloc((size_t)o->tokens * sizeof *itl);
    char err[256] = "";
    bool ok = other && itl;
    q36_tokens all = {.v = prompt->v, .len = size, .cap = size};
    for (int i = 0; ok && i < (o->room ? 6 : 3); i++) {
        int count = 0, same = 0, vocab = 0;
        double most = 0, sum = 0;
        const double begin = now();
        if (i == 1) q36_session_invalidate(s);
        if (i == 3 || i == 5) ok = q36_session_room(s, o->room);
        else if (i == 4) ok = q36_session_rest(s);
        if (i == 5) q36_session_begin(s, size + 1024);
        if (!ok) { printf("FAIL %s: no memory\n", way[i]); break; }
        if (i == 1 || i == 2 || i == 5) ok = text_load(s, t, prompt, size);
        else if (q36_session_reusable_prefix(s, &all) < size - 1) continue; /* a prompt that came from the drive was not kept */
        ok = ok && !q36_session_sync(s, &all, err, sizeof err);
        q36_session_keep(s);
        const double ready = now();
        if (!ok) { printf("FAIL %s: a text of %d tokens is not there %s\n", way[i], size, err); break; }
        const float *got = q36_session_logits(s, &vocab);
        for (int k = 0; k < vocab; k++) {
            const double off = fabs((double)got[k] - logits[k]);
            sum += off, most = off > most ? off : most;
        }
        ok = decode(e, s, o, size, q36_session_argmax_excluding(s, q36_token_eos(e)), itl, other, &count);
        while (same < count && same < made && ids[same] == other[same]) same++;
        if (ok) printf("{\"way\":\"%s\",\"ms\":%.1f,\"logits_off\":%.4f,\"logits_off_most\":%.4f,\"same_tokens\":%d,\"of\":%d}\n", way[i],
                       (ready - begin) * 1e3, sum / vocab, most, same, made);
    }
    free(other), free(itl);
    return ok;
}

static int run(q36_engine *e, q36_session *s, const struct options *o, struct vy_texts *t, const q36_tokens *prompt, int size, int number, double *itl, int *ids) {
    char err[256] = "";
    int eos = q36_token_eos(e), vocab = 0;
    q36_tokens prefix = {.v = prompt->v, .len = size, .cap = size};
    q36_session_invalidate(s);
#ifndef Q36_NO_GPU
    q36_gpu_prof_reset();
#endif
    paged(e, "", 1, false);
    const double t0 = now();
    const bool loaded = t && number >= 0 && text_load(s, t, prompt, size);
    const int made_up = o->empty && size > 256 && !loaded ? size - 256 : 0;
    if (made_up && !q36_session_pretend(s, &prefix, made_up)) { printf("FAIL no cache of %d tokens\n", made_up); return 1; }
    if (q36_session_sync(s, &prefix, err, sizeof err)) { printf("FAIL prefill of %d: %s\n", size, err); return 1; }
    int token = q36_session_argmax_excluding(s, eos);
    double first = now();
    if (t && !loaded) q36_session_keep(s);
    const float *logits = q36_session_logits(s, &vocab);
    for (int i = 0; i < vocab; i++)
        if (!isfinite(logits[i])) { printf("FAIL logit %d is not finite after %d tokens\n", i, size); return 1; }
    const uint32_t logits_hash = hash(logits, vocab * sizeof *logits);
    float *kept = t && number >= 0 ? malloc(vocab * sizeof *kept) : NULL;
    if (kept) memcpy(kept, logits, vocab * sizeof *kept);
    if (o->logits && number == 0 && !save(o->logits, "logits", size, logits, vocab * sizeof *logits)) return 1;
#ifndef Q36_NO_GPU
    if (number >= 0 && getenv("VEYRA_PROF")) q36_gpu_prof_report("prefill");
    q36_gpu_prof_reset();
#endif

    if (o->nll && number >= 0) return predict(s, o, prompt, size);
    /* The server saves later, from the state that was kept. */
    if (t && number >= 0 && !loaded && getenv("VEYRA_SAVE_AT_ONCE") && !text_save(s, t, size)) return 1;
    /* Run 0 finds the tokens. Run k then gets drafts that make k + 1 rows. */
    const char *spoil = getenv("VEYRA_ORACLE");
    if (spoil && number < 1) vy_oracle_set(NULL, 0, 0, 0, 0);
    if (spoil && number > 0) vy_oracle_set(known, o->tokens, size, number + 1, atoi(spoil));
    const uint64_t barriers = vy_barriers;
    const struct vy_table_stats rows = vy_table_last();
    paged(e, "prompt", size, number >= 0);
#ifndef Q36_NO_GPU
    vy_guess_report(false);
#endif
    int made = 0;
#ifndef Q36_NO_GPU
    const bool spec = q36_engine_mtp_draft_tokens(e) > 1;
    uint64_t was[6], is[6];
    vy_draft_stats(was);
#endif
    double begin = now();
    const int steps = decode(e, s, o, size, token, itl, ids, &made);
    double last = now();
    if (!steps) return 1;
    if (number < 0) return 0;
#ifndef Q36_NO_GPU
    if (getenv("VEYRA_PROF")) q36_gpu_prof_report("decode");
#endif
    if (o->logits && number == 0 && !save(o->logits, "tokens", size, ids, made * sizeof *ids)) return 1;
    paged(e, "generated", made, true);
#ifndef Q36_NO_GPU
    vy_guess_report(true);
    vy_draft_stats(is);
    for (int i = 0; i < 6; i++) is[i] -= was[i];
    if (spec) printf("{\"drafts\":%llu,\"right\":%llu,\"steps_with_drafts\":%llu,\"copied\":%llu,\"copied_right\":%llu,\"tokens_per_step\":%.3f}\n",
                     (unsigned long long)is[1], (unsigned long long)is[2], (unsigned long long)is[0], (unsigned long long)is[4], (unsigned long long)is[5], (double)made / steps);
#endif
    if (spoil && number == 0) memcpy(known, ids, (size_t)made * sizeof *ids);
    if (spoil && number > 0 && memcmp(known, ids, (size_t)made * sizeof *ids)) {
        int at = 0;
        while (known[at] == ids[at]) at++;
        printf("{\"differs_from_run_0_at\":%d}\n", at);
    }
    const struct vy_table_stats read = vy_table_last();
    printf("{\"rows\":%.2f,\"barriers_per_step\":%.1f,\"table_ms_per_step\":%.3f,\"table_rows_per_step\":%.1f,\"table_cached\":%.3f}\n",
           (double)made / steps, (double)(vy_barriers - barriers) / steps, (read.seconds - rows.seconds) * 1e3 / steps,
           (double)(read.rows - rows.rows) / steps, read.rows > rows.rows ? (double)(read.cached - rows.cached) / (read.rows - rows.rows) : 0.0);
    double max = 0;
    qsort(itl, (size_t)steps, sizeof *itl, by_value);
    max = itl[steps - 1];
    printf("{\"prompt\":%d,\"run\":%d,\"pp_tps\":%.2f,\"ttft_ms\":%.2f,\"tokens\":%d,\"tg_tps\":%.2f,\"steps\":%d,"
           "\"step_ms_p50\":%.3f,\"step_ms_p95\":%.3f,\"step_ms_p99\":%.3f,\"step_ms_max\":%.3f,\"kv_mib\":%.1f,\"free_gib\":%.3f,\"free_piece_gib\":%.3f,\"heap_mib\":%.1f,"
           "\"logits_hash\":\"%08x\",\"tokens_hash\":\"%08x\"}\n",
           size, number, (size - made_up) / (first - t0), (first - t0) * 1e3, made, made / (last - begin), steps,
           itl[steps / 2], itl[steps * 95 / 100], itl[steps * 99 / 100], max, q36_session_kv_bytes(s) / 1048576.0, free_gib(), free_piece_gib(), heap_mib(),
           logits_hash, hash(ids, (size_t)made * sizeof *ids));
    if (t && !loaded && !getenv("VEYRA_SAVE_AT_ONCE") && !text_save(s, t, size)) return 1;
    const bool same = !kept || again(e, s, o, t, prompt, size, kept, ids, made);
    free(kept);
    return !same;
}

static int bench(int argc, char **argv) {
    struct options o;
    if (!parse(&o, argc, argv)) return 2;
    double before = free_gib(), t0 = now();
    q36_engine *e = NULL;
    if (q36_engine_open(&e, &o.engine)) { printf("FAIL opening the model\n"); return 1; }
    double opened = now();
    q36_session *s = NULL;
    if (q36_session_create(&s, e, o.ctx)) { printf("FAIL creating a session of %d tokens\n", o.ctx); return 1; }
    uint64_t io_bytes;
    double io_seconds;
    vy_model_io_stats(&io_bytes, &io_seconds);
    printf("{\"model\":\"%s\",\"backend\":\"%s\",\"ctx\":%d,\"ctk\":\"%s\",\"ctv\":\"%s\",\"mtp\":%d,\"load_s\":%.2f,\"session_s\":%.2f,"
           "\"read_gib\":%.3f,\"read_s\":%.2f,\"free_gib_before\":%.3f,\"free_gib_after\":%.3f,\"free_piece_gib\":%.3f,\"heap_mib\":%.1f}\n",
           q36_engine_model_name(e), q36_backend_name(o.engine.backend), o.ctx, q36_kv_cache_type_name(o.engine.cache_type_k),
           q36_kv_cache_type_name(o.engine.cache_type_v), q36_engine_mtp_draft_tokens(e), opened - t0, now() - opened,
           io_bytes / 1073741824.0, io_seconds, before, free_gib(), free_piece_gib(), heap_mib());

    char *text = read_text(o.prompt);
    q36_tokens prompt = {0};
    if (!text) return 1;
    q36_tokenize_text(e, text, &prompt);
    free(text);
    for (int i = 0, n = prompt.len; o.empty && n && prompt.len < o.ctx; i++) q36_tokens_push(&prompt, prompt.v[i % n]);
    struct vy_texts *texts = NULL;
    if (o.texts) {
        struct vy_text_shape shape;
        const double begin = now();
        if (!q36_session_text_shape(s, &shape) || !(texts = vy_texts_open(o.texts, 64ull << 30, &shape))) { printf("FAIL no texts of this model in %s\n", o.texts); return 1; }
        printf("{\"texts\":\"%016llx\",\"arrays\":%u,\"mib\":%.1f,\"open_s\":%.2f}\n", (unsigned long long)shape.key, shape.arrays, vy_texts_bytes(texts) / 1048576.0, now() - begin);
    }
    double *itl = malloc((size_t)o.tokens * sizeof *itl);
    int *ids = malloc((size_t)o.tokens * sizeof *ids), rc = 0;
    if (!itl || !ids) return 1;
    for (int i = 0; i < o.size_count && !rc; i++) {
        if (prompt.len < o.sizes[i] + (o.nll ? o.tokens : 0)) { printf("FAIL the prompt has only %d tokens\n", prompt.len); rc = 1; break; }
        /* The first run compiles pipelines and touches memory for the first time. */
        if (o.warm) rc = run(e, s, &o, texts, &prompt, o.sizes[i], -1, itl, ids);
        for (int k = 0; k < o.runs && !rc; k++) rc = run(e, s, &o, texts, &prompt, o.sizes[i], k, itl, ids);
    }
#ifndef Q36_NO_GPU
    if (getenv("Q36_VK_MEMORY_REPORT")) q36_gpu_print_memory_report("bench");
#endif
    free(itl);
    free(ids);
    vy_texts_close(texts);
    q36_tokens_free(&prompt);
    q36_session_free(s);
    q36_engine_close(e);
    return rc;
}

#ifndef __PROSPERO__
static int pack(int argc, char **argv) {
    const char *model = NULL, *folder = NULL, *counts = NULL, *table = NULL;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-m")) model = argv[i + 1];
        else if (!strcmp(argv[i], "-o")) folder = argv[i + 1];
        else if (!strcmp(argv[i], "-counts")) counts = argv[i + 1];
        else if (!strcmp(argv[i], "-table")) table = argv[i + 1];
        else { printf("FAIL unknown option %s\n", argv[i]); return 2; }
    }
    char ngrams[1024];
    if (!(model || table) || !folder) { printf("FAIL pack needs -o FOLDER, and -m MODEL or -table FILE\n"); return 2; }
    if (snprintf(ngrams, sizeof ngrams, "%s-ngram", folder) >= (int)sizeof ngrams) { printf("FAIL the name is too long\n"); return 2; }
    const int rc = model ? vy_experts_pack(model, counts, folder, !table) : 0;
    return rc || !table ? rc : vy_table_pack(table, ngrams);
}
#endif

int vy_engine_job(int argc, char **argv) {
#ifdef __PROSPERO__
    setenv("VEYRA_SHADER_ROOT", "/app0", 0); /* the engine would ask getcwd(), which crashes a title */
#endif
    if (!strcmp(argv[0], "bench")) return bench(argc, argv);
#ifdef __PROSPERO__
    if (!strcmp(argv[0], "veyrad")) return veyra_serve_main(argc, argv); /* elsewhere it is a program: cli/main.c */
#endif
    if (!strcmp(argv[0], "veyra bench")) return vy_q36_bench_main(argc, argv);
#ifndef Q36_NO_GPU
    if (!strcmp(argv[0], "kernels")) return q36_gpu_vy_kernels(argc, argv);
#endif
#ifndef __PROSPERO__
    if (!strcmp(argv[0], "pack")) return pack(argc, argv);
#endif
    printf("unknown job %s\n", argv[0]);
    return 2;
}

#ifdef VY_HOST_MAIN
int main(int argc, char **argv) {
    if (argc > 1) return vy_engine_job(argc - 1, argv + 1);
    fprintf(stderr, "usage: %s bench -m MODEL -p PROMPT ... (see vy_engine.c)\n", argv[0]);
    return 2;
}
#endif
