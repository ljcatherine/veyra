/* Checks vy_texts.c with a model that is only memory: every row and every state follows from the tokens before it, so what
 * comes back from the drive can be compared with what reading the text again would give.
 *
 *   test_texts [FOLDER]   in a folder of its own there, or in the temporary one
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "vy_texts.c"

static void failed(int line, const char *what) { printf("FAIL line %d: %s\n", line, what), exit(1); }
#define CHECK(ok) ((ok) ? (void)0 : failed(__LINE__, #ok))

static uint64_t seed = 88172645463325252ull;
static uint64_t next(void) { seed ^= seed << 13; seed ^= seed >> 7; return seed ^= seed << 17; }

/* ------------------------------------------------------------- a model */

enum { MOST = 60000, ARRAYS = 5, STATE_BYTES = 9 << 20 };
static const uint32_t wide[ARRAYS] = {544, 288, 512, 100, 36}, every[ARRAYS] = {1, 1, 4, 1, 16};
struct model { uint8_t *row[ARRAYS], *state; int tokens[MOST]; uint32_t count; atomic_uint calls; };

static uint64_t mixed(uint64_t x) { x ^= x >> 33, x *= 0xff51afd7ed558ccdull, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ull; return x ^ x >> 33; }
static void fill(uint8_t *to, size_t bytes, uint64_t from) {
    for (size_t i = 0; i < bytes; i++) {
        if (i % 8 == 0) from = mixed(from + 1);
        to[i] = (uint8_t)(from >> i % 8 * 8);
    }
}
static void model_make(struct model *m) {
    for (int i = 0; i < ARRAYS; i++) CHECK((m->row[i] = malloc((size_t)MOST / every[i] * wide[i])));
    CHECK((m->state = malloc(STATE_BYTES)));
}
static void model_free(struct model *m) {
    for (int i = 0; i < ARRAYS; i++) free(m->row[i]);
    free(m->state);
}
/* Reads the rest of a text, of which the first m->count tokens are there. */
static void model_read(struct model *m, const int *tokens, uint32_t count) {
    uint64_t past = 1;
    if (m->count) memcpy(&past, m->state, 8);
    for (uint32_t i = m->count; i < count; i++) {
        m->tokens[i] = tokens[i];
        past = mixed(past * 31 + (uint32_t)tokens[i]);
        for (int a = 0; a < ARRAYS; a++) if ((i + 1) % every[a] == 0) fill(m->row[a] + (size_t)(i / every[a]) * wide[a], wide[a], past + (uint64_t)a);
    }
    m->count = count;
    fill(m->state, STATE_BYTES, past);
    memcpy(m->state, &past, 8);
}
static void model_forget(struct model *m) {
    for (int i = 0; i < ARRAYS; i++) memset(m->row[i], 0xa5, (size_t)MOST / every[i] * wide[i]);
    memset(m->state, 0x5a, STATE_BYTES);
    m->count = 0;
}
static bool model_same(const struct model *a, const struct model *b) {
    bool same = a->count == b->count && !memcmp(a->tokens, b->tokens, a->count * sizeof *a->tokens) && !memcmp(a->state, b->state, STATE_BYTES);
    for (int i = 0; i < ARRAYS; i++) same = same && !memcmp(a->row[i], b->row[i], (size_t)(a->count / every[i]) * wide[i]);
    return same;
}
static bool rows(void *of, uint32_t array, uint64_t at, void *data, size_t bytes, bool load) {
    struct model *m = of;
    CHECK(array < ARRAYS && at + bytes <= (uint64_t)MOST / every[array] * wide[array]);
    m->calls++;
    memcpy(load ? m->row[array] + at : data, load ? data : m->row[array] + at, bytes);
    return true;
}
static bool state(void *of, uint64_t at, void *data, size_t bytes, bool load) {
    struct model *m = of;
    CHECK(at + bytes <= STATE_BYTES);
    memcpy(load ? m->state + at : data, load ? data : m->state + at, bytes);
    return true;
}
static struct vy_text_memory memory(struct model *m) { return (struct vy_text_memory){rows, state, m}; }

static struct vy_text_shape shape(uint64_t key) {
    struct vy_text_shape s = {.key = key, .arrays = ARRAYS};
    for (int i = 0; i < ARRAYS; i++) s.array[i].bytes = wide[i], s.array[i].tokens = every[i];
    return s;
}

/* Every token is four letters. */
static char *written(const int *tokens, uint32_t count) {
    char *text = malloc(4ull * count + 1);
    CHECK(text);
    for (uint32_t i = 0; i < count; i++) for (uint32_t j = 0; j < 4; j++) text[4 * i + j] = (char)('a' + (tokens[i] >> 4 * j & 15));
    text[4ull * count] = 0;
    return text;
}

static int blocks_left;
static bool stopping(void *of) { return (void)of, blocks_left-- <= 0; }

static enum vy_text_result save(struct vy_texts *t, struct model *m, bool only_rows, bool shared, int blocks) {
    char more[100], *text = written(m->tokens, m->count);
    const struct vy_text_memory mem = memory(m);
    struct vy_text x = {.tokens = m->tokens, .count = m->count, .written = text, .bytes = 4ull * m->count, .more = more, .state = STATE_BYTES, .shared = shared};
    x.more_bytes = (uint32_t)snprintf(more, sizeof more, "after %u", m->count);
    blocks_left = blocks;
    const uint64_t want = vy_texts_missing(t, &x, only_rows), had = vy_texts_bytes(t);
    const uint32_t marks = t->marks;
    const enum vy_text_result r = vy_texts_save(t, &x, &mem, only_rows, blocks < 0 ? NULL : stopping, NULL);
    if (r == VY_TEXT_SAVED) {
        CHECK(vy_texts_missing(t, &x, only_rows) == 0);
        if (t->marks > marks || only_rows) CHECK(vy_texts_bytes(t) == had + want);
    }
    free(text);
    return r;
}

/* Finds the longest start of a text, and checks what it brings back. Returns its tokens. */
static uint32_t load(struct vy_texts *t, struct model *m, const int *tokens, uint32_t count, uint32_t more_than) {
    char *text = written(tokens, count), more[100];
    uint32_t found = 0;
    for (struct vy_mark *k; !found && (k = vy_texts_find(t, text, 4ull * count, more_than));) {
        const uint32_t n = k->count;
        CHECK(k->state == STATE_BYTES && n > more_than && n <= count);
        model_forget(m);
        int *ids = vy_texts_tokens(t, k);
        if (!ids) continue;
        CHECK(!memcmp(ids, tokens, n * sizeof *ids));
        char *said = vy_texts_more(t, k);
        if (said) {
            CHECK(k->more_bytes == (uint32_t)snprintf(more, sizeof more, "after %u", n) && !memcmp(said, more, k->more_bytes));
            const struct vy_text_memory mem = memory(m);
            if (vy_texts_load(t, k, &mem, 0)) {
                memcpy(m->tokens, ids, n * sizeof *ids);
                found = m->count = n;
            }
        }
        free(said), free(ids);
    }
    free(text);
    return found;
}

/* ------------------------------------------------------------- files */

static char folder[900];
static int files(const char *ending) {
    DIR *d = opendir(folder);
    int n = 0;
    CHECK(d);
    for (const struct dirent *e; (e = readdir(d));) {
        const size_t have = strlen(e->d_name), want = strlen(ending);
        n += have >= want && !strcmp(e->d_name + have - want, ending);
    }
    closedir(d);
    return n;
}
static void path_find(char *path, const char *ending, int which) {
    DIR *d = opendir(folder);
    CHECK(d);
    *path = 0;
    for (const struct dirent *e; !*path && (e = readdir(d));) {
        const size_t have = strlen(e->d_name), want = strlen(ending);
        if (have > want && !strcmp(e->d_name + have - want, ending) && !which--) snprintf(path, PATHS, "%s/%.60s", folder, e->d_name);
    }
    closedir(d);
    CHECK(*path);
}
static void spoil(const char *path, long at) {
    FILE *f = fopen(path, "r+b");
    CHECK(f && !fseek(f, at, SEEK_SET));
    const int c = fgetc(f);
    CHECK(c != EOF && !fseek(f, at, SEEK_SET) && fputc(c ^ 0x40, f) != EOF && !fclose(f));
}
static void file_make(const char *path) {
    FILE *f = fopen(path, "wb");
    CHECK(f && fputs("half", f) >= 0 && !fclose(f));
}

/* What the store thinks is there is what is there, and every mark has its pieces. */
static void agrees(const struct vy_texts *t) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < t->marks; i++) {
        sum += t->mark[i]->size;
        for (uint32_t j = 0; j < t->mark[i]->pieces; j++) CHECK(piece_find(t, t->mark[i]->key, t->mark[i]->piece[j]));
    }
    for (uint32_t i = 0; i < t->pieces; i++) sum += t->piece[i].size, CHECK(!t->piece[i].held);
    CHECK(sum == vy_texts_bytes(t) && files(".rows") == (int)t->pieces && files(".mark") == (int)t->marks && !files(".tmp"));
}

int main(int argc, char **argv) {
    const char *base = argc > 1 ? argv[1] : getenv("TMPDIR") ? getenv("TMPDIR") : getenv("TEMP") ? getenv("TEMP") : "/tmp";
    snprintf(folder, sizeof folder, "%.800s/veyra-texts-%ld/deep/er", base, (long)getpid());
    static struct model live, back;
    static int text[MOST], other[MOST];
    model_make(&live), model_make(&back);
    for (int i = 0; i < MOST; i++) text[i] = (int)(next() % 65536);
    const struct vy_text_shape s = shape(7);
    const uint64_t plenty = 4ull << 30;

    struct vy_texts *t = vy_texts_open(folder, plenty, &s);
    CHECK(t && !vy_texts_bytes(t) && !load(t, &back, text, 100, 0));

    /* Around the ends of pieces and of groups, and one token alone. */
    static const uint32_t sizes[] = {1, 3, 4, 17, 4095, 4096, 4097, 4099, 8191, 8192, 8193, 20001, 50000};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++) {
        if (live.count > sizes[i]) model_forget(&live);
        model_read(&live, text, sizes[i]);
        CHECK(save(t, &live, false, true, -1) == VY_TEXT_SAVED);
        CHECK(load(t, &back, text, sizes[i], 0) == sizes[i] && model_same(&live, &back));
        CHECK(!load(t, &back, text, sizes[i], sizes[i])); /* none is longer */
        /* It goes on as if it had read all of it. */
        CHECK(load(t, &back, text, MOST, 0) == sizes[i]);
        model_read(&back, text, sizes[i] + 300), model_read(&live, text, sizes[i] + 300);
        CHECK(model_same(&live, &back));
    }
    CHECK(files(".rows") == 12 && files(".mark") == 13);
    agrees(t);

    /* After a restart it is all there. What was cut off is not, and what is somebody else's stays. */
    vy_texts_close(t);
    char path[PATHS], half[PATHS + 4], notes[PATHS];
    path_find(path, ".rows", 3);
    snprintf(half, sizeof half, "%s.tmp", path);
    snprintf(notes, sizeof notes, "%s/notes.tmp", folder);
    file_make(half), file_make(notes);
    CHECK((t = vy_texts_open(folder, plenty, &s)) && files(".tmp") == 1 && files("notes.tmp") == 1);
    CHECK(!unlink(notes));
    snprintf(notes, sizeof notes, "%s/notes.txt", folder);
    file_make(notes);
    model_forget(&live), model_read(&live, text, 50000);
    CHECK(load(t, &back, text, MOST, 0) == 50000 && model_same(&live, &back));

    /* A text that parts from it shares the pieces up to there. */
    memcpy(other, text, sizeof text);
    for (int i = 30000; i < MOST; i++) other[i] ^= 1;
    CHECK(vy_texts_common(t, other, MOST) == 30000 && vy_texts_common(t, text, MOST) == 50000 && vy_texts_common(t, text, 9000) == 9000);
    other[2000] ^= 1;
    CHECK(vy_texts_common(t, other, MOST) == 0);
    other[2000] ^= 1;
    CHECK(load(t, &back, other, MOST, 0) == 20001);
    model_forget(&live), model_read(&live, other, 40000);
    const int before = files(".rows");
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && files(".rows") == before + 2);
    CHECK(load(t, &back, other, MOST, 0) == 40000 && model_same(&live, &back));

    /* Back to an earlier place of what is in memory: whole pieces that are there are not read again. */
    {
        char *all = written(other, MOST);
        struct vy_mark *k = vy_texts_find(t, all, 4ull * 30000, 0);
        const struct vy_text_memory mem = memory(&back);
        CHECK(k && k->count == 20001);
        model_forget(&back), model_read(&back, other, 50000);
        back.calls = 0;
        CHECK(vy_texts_load(t, k, &mem, 50000) && back.calls == ARRAYS);
        back.count = 20001, back.calls = 0;
        model_forget(&live), model_read(&live, other, 20001);
        CHECK(model_same(&live, &back));
        memset(back.row[0] + 9000 * wide[0], 0xee, 8000 * wide[0]);
        CHECK(vy_texts_load(t, k, &mem, 9000) && model_same(&live, &back));
        free(all);
    }

    /* Saving stops where it is told to, and goes on from there. */
    for (int i = 0; i < MOST; i++) other[i] ^= 2;
    model_forget(&live), model_read(&live, other, 30000);
    const int marks = files(".mark"), pieces = files(".rows");
    int stops = 0;
    enum vy_text_result r;
    while ((r = save(t, &live, false, false, 5)) == VY_TEXT_STOPPED) stops++, CHECK(files(".mark") == marks), agrees(t);
    CHECK(r == VY_TEXT_SAVED && stops >= 3 && files(".rows") == pieces + 7 && files(".mark") == marks + 1);
    CHECK(load(t, &back, other, MOST, 0) == 30000 && model_same(&live, &back));
    /* Whole pieces alone, before the mark. */
    model_read(&live, other, 45000);
    CHECK(save(t, &live, true, false, -1) == VY_TEXT_SAVED && files(".mark") == marks + 1 && files(".rows") == pieces + 10);
    CHECK(load(t, &back, other, MOST, 0) == 30000);
    live.calls = 0;
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && live.calls < 20);
    CHECK(load(t, &back, other, MOST, 0) == 45000 && model_same(&live, &back));
    agrees(t);

    /* Marks of one text get further apart the older they are, but those that texts share stay. */
    vy_texts_close(t);
    vy_texts_clear(folder);
    CHECK(!files(".rows") && !files(".mark") && files("notes.txt") == 1);
    CHECK((t = vy_texts_open(folder, plenty, &s)) && !vy_texts_bytes(t));
    model_forget(&live);
    for (uint32_t n = 1000; n <= 40000; n += 1000) model_read(&live, text, n), CHECK(save(t, &live, false, n == 3000, -1) == VY_TEXT_SAVED);
    CHECK(files(".mark") >= 5 && files(".mark") <= 9);
    CHECK(load(t, &back, text, 40000, 0) == 40000 && load(t, &back, text, 39999, 0) == 39000 && load(t, &back, text, 3500, 0) == 3000);
    agrees(t);
    vy_texts_close(t);

    /* A folder that is full loses what was not used for longest, and no piece that is needed. */
    vy_texts_clear(folder);
    const uint64_t little = 160ull << 20;
    CHECK((t = vy_texts_open(folder, little, &s)));
    for (int round = 0; round < 12; round++) {
        for (int i = 0; i < MOST; i++) other[i] = text[i] ^ (i >= 5000 ? round << 8 : 0);
        model_forget(&live), model_read(&live, other, 10000 + 3000 * (uint32_t)(next() % 8));
        for (uint32_t i = 0; i < t->marks; i++) t->mark[i]->used -= 10; /* the clock counts seconds */
        CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && vy_texts_bytes(t) <= little);
        CHECK(load(t, &back, other, MOST, 0) == live.count && model_same(&live, &back));
        agrees(t);
    }
    CHECK(vy_texts_bytes(t) > little / 2);
    /* A text that alone is larger is not saved, and takes nothing away. */
    const uint32_t there = t->marks;
    vy_texts_close(t);
    CHECK((t = vy_texts_open(folder, 60ull << 20, &s)) && vy_texts_bytes(t) <= 60ull << 20 && t->marks < there && t->marks);
    const uint64_t had = vy_texts_bytes(t);
    model_forget(&live), model_read(&live, text, 55000);
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_FAILED && vy_texts_bytes(t) == had);
    agrees(t);
    vy_texts_close(t);

    /* Damage anywhere is noticed: the text goes on from an older mark, and can be saved again. */
    static const struct { long at; bool rows, restart; } damage[] = {
        {60, true, false}, {5000, true, false}, {4 << 20, true, true}, /* a header, a first and a last block of rows */
        {60, false, true}, {60, false, false}, {PAGE + 9, false, true}, {PAGE + 9, false, false}, /* a mark's header and its pieces' names */
        {PAGE + 32 + 777, false, false}, {PAGE + 32 + 36000 + 3, false, false}, /* its tokens, and what was to come back */
        {PAGE + 40000, false, false}, {6 << 20, false, true}}; /* its rows and its state */
    for (size_t i = 0; i < sizeof damage / sizeof *damage; i++) {
        vy_texts_clear(folder);
        CHECK((t = vy_texts_open(folder, plenty, &s)));
        model_forget(&live), model_read(&live, text, 3000);
        CHECK(save(t, &live, false, true, -1) == VY_TEXT_SAVED);
        model_read(&live, text, 9000);
        CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED);
        char *all = written(text, 9000);
        const struct vy_mark *k = vy_texts_find(t, all, 36000, 3000);
        CHECK(k && k->count == 9000);
        path_of(t, path, 7, damage[i].rows ? k->piece[i % 2] : k->name, damage[i].rows ? ROWS : MARK);
        free(all);
        spoil(path, damage[i].at);
        if (damage[i].restart) vy_texts_close(t), CHECK((t = vy_texts_open(folder, plenty, &s)));
        const uint32_t got = load(t, &back, text, MOST, 0);
        if (got != 3000) printf("damage %zu: %u\n", i, got);
        CHECK(got == 3000);
        agrees(t);
        model_read(&back, text, 9000);
        CHECK(model_same(&live, &back) && save(t, &back, false, false, -1) == VY_TEXT_SAVED);
        CHECK(load(t, &back, text, MOST, 0) == 9000 && model_same(&live, &back));
        vy_texts_close(t);
    }

    /* Another model's texts are not taken, and stay as long as there is room. */
    const struct vy_text_shape s2 = shape(8);
    CHECK((t = vy_texts_open(folder, plenty, &s2)) && !load(t, &back, text, MOST, 0) && vy_texts_common(t, text, MOST) == 0);
    model_forget(&live), model_read(&live, text, 6000);
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && load(t, &back, text, MOST, 0) == 6000 && files(".mark") == 3);
    agrees(t);
    vy_texts_close(t);
    CHECK((t = vy_texts_open(folder, plenty, &s)) && load(t, &back, text, MOST, 0) == 9000);
    vy_texts_close(t);

    /* A model without rows: only its state comes back. */
    const struct vy_text_shape bare = {.key = 9};
    CHECK((t = vy_texts_open(folder, plenty, &bare)));
    memcpy(other, text, sizeof text), other[9500] ^= 1;
    model_forget(&live), model_read(&live, text, 10000);
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && vy_texts_common(t, other, MOST) == 9500);
    CHECK(load(t, &back, text, MOST, 0) == 10000 && !memcmp(back.state, live.state, STATE_BYTES));
    agrees(t);

    /* Everything deleted while the folder is open, and used on. */
    CHECK(files(".mark") == 4 && files(".rows"));
    vy_texts_forget(t), vy_texts_forget(t);
    CHECK(!files(".mark") && !files(".rows") && !vy_texts_bytes(t) && !load(t, &back, text, MOST, 0));
    CHECK(save(t, &live, false, false, -1) == VY_TEXT_SAVED && load(t, &back, text, MOST, 0) == 10000);
    agrees(t);
    vy_texts_close(t);

    vy_texts_clear(folder);
    CHECK(!unlink(notes));
    for (int i = 0; i < 3; i++) CHECK(!rmdir(folder)), *strrchr(folder, '/') = 0;
    model_free(&live), model_free(&back);
    printf("test_texts: ok\n");
    return 0;
}
