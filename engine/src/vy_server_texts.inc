/* Texts on the drive (vy_texts.h): which are saved, when, and how a request finds them. Included by q36_server.c.
 *
 * What was read is saved while there is nothing to do: the rows of whole pieces first, which are most of it, and a mark
 * after a longer pause. A request that comes meanwhile waits for one block of 4 MiB at most. A text that gives way to
 * another is saved before that, and so is the one that is there when the server ends.
 *
 * A mark is made where the last prompt ended. Every later prompt of that conversation goes through there, whether its
 * client sends back what the model thought or not. After a very long answer its end gets one too.
 *
 * Agents begin every conversation with the same many thousand tokens. So the place where the instructions and the tools of
 * a prompt end is saved at once, for all conversations that follow, and so is the place where a prompt that begins like a
 * saved text goes on differently.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum {
    TEXT_LEAST = 4096, /* fewer tokens are read again within seconds */
    TEXT_STEP = 1024,  /* so close to a mark there is no other */
    TEXT_KEPT = 512,   /* from here on it is worth going back in memory */
    TEXT_END_S = 60,   /* what saving may take when the server ends */
    TEXT_DEFAULT_MB = 16384
};
/* Seconds without a request, before the rows, before a mark, and before memory the text does not need goes back to experts. */
static const double text_pause[] = {3, 10, 10};
enum { TEXT_STEPS = sizeof(text_pause) / sizeof(*text_pause) };

static int g_status_texts;
static uint64_t g_status_texts_done, g_status_texts_size;

/* ------------------------------------------------------------- tool calls */

/* The next prompt has to repeat a tool call as the model wrote it, and clients send back only its name and arguments. So
 * the ones a text has are saved with it: their number, and for each the lengths of its id and its text, and those. */
static char *texts_tools_write(server *s, const char *text, uint32_t *bytes) {
    buf b = {0};
    uint32_t count = 0;
    *bytes = 0;
    if (s->disable_exact_tool_replay) return NULL;
    buf_append(&b, (const char *)&count, sizeof(count));
    pthread_mutex_lock(&s->tool_mu);
    const uint64_t scan = ++s->tool_mem.scan_clock;
    for (const char *end = NULL, *p = text; (p = find_next_tool_block(p, &end)) && end; p = end) {
        tool_memory_block *block = tool_memory_find_block_locked(&s->tool_mem, p, (size_t)(end - p));
        if (!block || block->seen == scan) continue;
        block->seen = scan;
        for (tool_memory_entry *e = block->entries; e; e = e->block_next) {
            const uint32_t size[2] = {(uint32_t)strlen(e->id), (uint32_t)block->len};
            buf_append(&b, (const char *)size, sizeof(size));
            buf_append(&b, e->id, size[0]);
            buf_append(&b, block->qwen_tool, size[1]);
            count++;
        }
    }
    pthread_mutex_unlock(&s->tool_mu);
    if (count && b.len <= UINT32_MAX) *bytes = (uint32_t)b.len;
    if (!*bytes) return buf_free(&b), NULL;
    memcpy(b.ptr, &count, sizeof(count));
    return buf_take(&b);
}

static int texts_tools_read(server *s, const char *data, size_t bytes) {
    uint32_t count, size[2];
    int read = 0;
    if (s->disable_exact_tool_replay || bytes < sizeof(count)) return 0;
    memcpy(&count, data, sizeof(count));
    for (size_t at = sizeof(count); count-- && bytes - at >= sizeof(size); read++) {
        memcpy(size, data + at, sizeof(size));
        at += sizeof(size);
        if (!size[0] || size[0] > 256 || !size[1] || (uint64_t)size[0] + size[1] > bytes - at) break;
        char *id = xstrndup(data + at, size[0]), *text = xstrndup(data + at + size[0], size[1]);
        tool_memory_put_source(s, id, text, TOOL_MEMORY_DISK);
        free(id);
        free(text);
        at += (size_t)size[0] + size[1];
    }
    return read;
}

static void texts_lock(server *s) {
    __atomic_add_fetch(&s->texts_wanted, 1, __ATOMIC_SEQ_CST); /* a save that nobody waits for stops */
    pthread_mutex_lock(&s->texts_mu);
    __atomic_sub_fetch(&s->texts_wanted, 1, __ATOMIC_SEQ_CST);
}

static bool texts_not_seen(void *of, struct vy_mark *m) {
    if (!m->ours || m->seen || !m->more_bytes) return true;
    *(struct vy_mark **)of = m;
    return false;
}

/* The calls a request mentions, before its prompt is written. The texts that were used last are looked through first, and
 * each once: all it has is remembered then. */
static void texts_restore_tools(server *s, const chat_msgs *msgs) {
    if (!s || !s->texts || s->disable_exact_tool_replay || !msgs) return;
    texts_lock(s);
    for (;;) {
        bool missing = false;
        for (int i = 0; i < msgs->len && !missing; i++)
            for (int k = 0; k < msgs->v[i].calls.len && !missing; k++) {
                const char *id = msgs->v[i].calls.v[k].id;
                missing = id && id[0] && !tool_memory_has_id(s, id);
            }
        struct vy_mark *m = NULL;
        if (missing) vy_texts_each(s->texts, texts_not_seen, &m);
        if (!m) break;
        m->seen = true;
        const uint32_t bytes = m->more_bytes;
        char *data = vy_texts_more(s->texts, m);
        if (data) texts_tools_read(s, data, bytes);
        free(data);
    }
    pthread_mutex_unlock(&s->texts_mu);
}

/* ------------------------------------------------------------- saving */

/* Who a save has to stop for: until: nobody, but at that time. job: its client. Otherwise anything there is to do. */
struct texts_stop { server *s; job *j; double until; };

static bool texts_work(server *s) {
    pthread_mutex_lock(&s->mu);
    bool work = s->head || s->stopping;
    for (int i = 0; i < s->slot_count; i++) work = work || s->slots[i].busy || s->slots[i].assigned;
    pthread_mutex_unlock(&s->mu);
    return work;
}

static bool texts_stop(void *of) {
    const struct texts_stop *w = of;
    __atomic_add_fetch(&g_status_texts_done, 4u << 20, __ATOMIC_RELAXED);
    if (w->until > 0) return now_sec() > w->until;
    if (w->j) return job_cancelled(w->j);
    return __atomic_load_n(&w->s->texts_wanted, __ATOMIC_SEQ_CST) || texts_work(w->s);
}

static void texts_status(int what, uint64_t bytes) {
    __atomic_store_n(&g_status_texts_done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_status_texts_size, bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_status_texts, what, __ATOMIC_RELEASE);
}

static enum vy_text_result texts_save_at(server *s, server_slot *slot, uint32_t count, bool shared, bool only_rows, struct texts_stop *w) {
    const q36_tokens *tokens = q36_session_tokens(slot->session);
    struct vy_text x = {.tokens = tokens->v, .count = count, .shared = shared, .state = q36_session_text_state(slot->session, count)};
    if (!x.state) return VY_TEXT_FAILED;
    char *written = NULL, *more = NULL;
    if (!only_rows) {
        const q36_tokens part = {.v = tokens->v, .len = (int)count, .cap = (int)count};
        x.written = written = render_tokens_text(s->engine, &part, &x.bytes);
        if (!shared && vy_texts_find(s->texts, written, x.bytes, count - TEXT_STEP)) return free(written), VY_TEXT_SAVED;
        x.more = more = texts_tools_write(s, written, &x.more_bytes);
    }
    const uint64_t bytes = vy_texts_missing(s->texts, &x, only_rows);
    enum vy_text_result result = VY_TEXT_SAVED;
    if (bytes || !only_rows) {
        struct vy_text_memory m;
        const double begin = now_sec();
        texts_status(VY_STATUS_SAVING, bytes);
        result = q36_session_text_save(slot->session, count, &m) ? vy_texts_save(s->texts, &x, &m, only_rows, texts_stop, w) : VY_TEXT_FAILED;
        q36_session_text_done(slot->session);
        texts_status(0, 0);
        static const char *const how[] = {[VY_TEXT_FAILED] = "not saved", [VY_TEXT_STOPPED] = "saved in part", [VY_TEXT_SAVED] = "saved"};
        server_log(Q36_LOG_KVCACHE, "veyrad: text of %u tokens %s%s%s: %.1f MiB, %.2fs", count, how[result], only_rows ? " but for its end" : "",
                   shared ? " as a start of others" : "", bytes / 1048576.0, now_sec() - begin);
    }
    free(written);
    free(more);
    return result;
}

/* Saves what a slot has read. False if it was stopped. */
static bool texts_keep(server *s, server_slot *slot, bool only_rows, struct texts_stop *w) {
    const q36_tokens *tokens = q36_session_tokens(slot->session);
    const uint32_t end = tokens ? (uint32_t)tokens->len : 0, prompt = (uint32_t)slot->prompt_end;
    uint32_t place[2];
    int places = 0;
    if (prompt && prompt <= end && q36_session_text_state(slot->session, prompt)) place[places++] = prompt;
    if (!places || end - prompt >= TEXT_LEAST) place[places++] = end;
    for (int i = only_rows ? places - 1 : 0; i < places; i++)
        if (place[i] >= TEXT_LEAST && texts_save_at(s, slot, place[i], false, only_rows, w) == VY_TEXT_STOPPED) return false;
    return true;
}

/* For a slot without a request. Returns when to come again, by now_sec(), or 0 if there is nothing left to do. */
static double texts_idle(server *s, server_slot *slot) {
    if (slot->texts_step < 2 && !s->texts) slot->texts_step = 2;
    if (slot->texts_step >= TEXT_STEPS) return 0;
    const double at = slot->idle_since + text_pause[slot->texts_step], now = now_sec();
    if (now < at) return at;
    if (texts_work(s)) return now + 1;
    struct texts_stop w = {.s = s};
    pthread_mutex_lock(&s->inference_mu);
    bool done = true;
    if (slot->texts_step == 2) q36_session_rest(slot->session);
    else {
        pthread_mutex_lock(&s->texts_mu);
        done = texts_keep(s, slot, !slot->texts_step, &w);
        pthread_mutex_unlock(&s->texts_mu);
    }
    pthread_mutex_unlock(&s->inference_mu);
    if (!done) return now_sec() + 0.5;
    return ++slot->texts_step >= TEXT_STEPS ? 0 : slot->idle_since + text_pause[slot->texts_step];
}

/* Waits on s->cv, with s->mu, until there is something to do or time to save. */
static void texts_wait(server *s, server_slot *slot) {
    pthread_mutex_unlock(&s->mu);
    const double at = texts_idle(s, slot);
    pthread_mutex_lock(&s->mu);
    if (s->head || s->stopping || slot->assigned) return;
    if (at <= 0) {
        pthread_cond_wait(&s->cv, &s->mu);
        return;
    }
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    double left = at - now_sec();
    if (left < 0.01) left = 0.01;
    const int64_t ns = until.tv_nsec + (int64_t)(left * 1e9);
    until.tv_sec += (time_t)(ns / 1000000000), until.tv_nsec = (long)(ns % 1000000000);
    pthread_cond_timedwait(&s->cv, &s->mu, &until);
}

static void texts_end(server *s) {
    struct texts_stop w = {.s = s, .until = now_sec() + TEXT_END_S};
    for (int i = 0; s->texts && i < s->slot_count; i++) if (s->slots[i].texts_step < 2) texts_keep(s, &s->slots[i], false, &w);
}

/* ------------------------------------------------------------- finding */

/* Before a prompt is read, of which the first have tokens are in memory. Saves the text that gives way to it, and brings
 * back the longest saved start of it. Returns that one's tokens and writes the prompt with them; 0 if memory has more; -1
 * if there is nothing in memory any more either. */
static int texts_fetch(server *s, server_slot *slot, job *j, int have, q36_tokens *prompt) {
    const char *written = j->req.prompt_text;
    const int old = q36_session_pos(slot->session);
    if (!s->texts || !written) return 0;
    const size_t bytes = strlen(written);
    int got = 0;
    pthread_mutex_lock(&s->inference_mu);
    texts_lock(s);
    /* An answer that the prompt leaves out is not wanted again. */
    if (have < old && old - have >= TEXT_LEAST && !(slot->prompt_end && have >= slot->prompt_end)) {
        struct texts_stop w = {.s = s, .j = j};
        texts_keep(s, slot, false, &w);
    }
    for (int tries = 0; tries < 3 && got <= 0; tries++) {
        struct vy_mark *k = vy_texts_find(s->texts, written, bytes, (uint32_t)(got < 0 ? 0 : have) + TEXT_STEP);
        if (!k) break;
        const uint32_t count = k->count;
        const size_t from = k->bytes;
        const double begin = now_sec();
        struct vy_text_memory m;
        uint32_t there = 0;
        int *tokens = vy_texts_tokens(s->texts, k);
        if (!tokens) continue; /* the mark is gone */
        texts_status(VY_STATUS_LOADING, 0);
        const uint32_t more_bytes = k->more_bytes;
        const bool calls = more_bytes && !k->seen;
        char *more = calls ? vy_texts_more(s->texts, k) : NULL;
        bool ok = !calls || more; /* if not, the mark is gone */
        const uint32_t need = (uint32_t)j->req.prompt.len + TEXT_KEPT;
        if (ok) {
            got = -1;
            ok = q36_session_text_load(slot->session, tokens, count, k->state, need, &m, &there) && vy_texts_load(s->texts, k, &m, there);
            ok = q36_session_text_loaded(slot->session, tokens, count, ok);
        }
        texts_status(0, 0);
        if (ok) {
            got = (int)count;
            if (more) k->seen = texts_tools_read(s, more, more_bytes) > 0;
            const q36_tokens start = {.v = tokens, .len = got, .cap = got};
            prompt->len = 0;
            build_prompt_from_exact_prefix_and_text_suffix(s->engine, &start, written + from, prompt);
        }
        server_log(Q36_LOG_KVCACHE, "veyrad: text of %u tokens %s, %u of them were there: %.2fs", count, ok ? "brought back" : "not brought back", there,
                   now_sec() - begin);
        free(more);
        free(tokens);
    }
    pthread_mutex_unlock(&s->texts_mu);
    pthread_mutex_unlock(&s->inference_mu);
    return got;
}

/* The places of a prompt that others will go through and that are worth a mark, in order: where its conversation begins,
 * after the instructions and the tools, and where it parts from what other texts begin with. */
static int texts_shared(server *s, const q36_tokens *prompt, int begins, int have, int place[2]) {
    if (!s->texts) return 0;
    texts_lock(s);
    int at = (int)vy_texts_common(s->texts, prompt->v, (uint32_t)prompt->len) - 8; /* the next text may be cut into other tokens there */
    pthread_mutex_unlock(&s->texts_mu);
    /* Not within a letter: the text after it is cut into tokens by itself. */
    for (int i = 0; i < 4 && at > 0; i++, at--) {
        size_t len = 0;
        char *text = q36_token_text(s->engine, prompt->v[at], &len);
        const bool within = len && ((unsigned char)text[0] & 0xC0) == 0x80;
        free(text);
        if (!within) break;
    }
    const int first = at < begins ? at : begins, second = at < begins ? begins : at;
    int places = 0;
    if (first >= have + TEXT_LEAST && first < prompt->len) have = place[places++] = first;
    if (second >= have + TEXT_LEAST && second < prompt->len) place[places++] = second;
    return places;
}

static void texts_save_shared(server *s, server_slot *slot, job *j) {
    struct texts_stop w = {.s = s, .j = j};
    pthread_mutex_lock(&s->inference_mu);
    texts_lock(s);
    texts_save_at(s, slot, (uint32_t)q36_session_pos(slot->session), true, false, &w);
    pthread_mutex_unlock(&s->texts_mu);
    pthread_mutex_unlock(&s->inference_mu);
}

static void texts_open(server *s, const char *folder, uint64_t mb) {
    struct vy_text_shape shape;
    bool ok = true;
    for (int i = 0; ok && i < s->slot_count; i++) ok = q36_session_text_shape(s->slots[i].session, &shape);
    s->texts = ok ? vy_texts_open(folder, (mb ? mb : TEXT_DEFAULT_MB) << 20, &shape) : NULL;
    if (s->texts) server_log(Q36_LOG_KVCACHE, "veyrad: texts are kept in %s: %.1f of %llu MiB", folder, vy_texts_bytes(s->texts) / 1048576.0,
                             (unsigned long long)(mb ? mb : TEXT_DEFAULT_MB));
    else server_log(Q36_LOG_DEFAULT, "veyrad: texts are not kept: %s", ok ? strerror(errno) : "this model cannot save them");
}
