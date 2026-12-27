/* veyra status, veyra connect, veyra claude and veyra ps5: the side that talks to a server, on this computer, on another one or on a PS5.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cli.h"
#include "veyra_version.h"
#include "vy_newer.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#ifdef _WIN32
#define realpath(path, out) _fullpath(out, path, 0)
#endif

#define DEFAULT_URL "http://127.0.0.1:8081"

struct server { char url[256], host[200], port[8], key[256]; };

static bool parse_url(const char *url, struct server *s) {
    if (strncmp(url, "http://", 7)) {
        fprintf(stderr, "veyra: %s is not an http:// address. For https, let a tunnel or a proxy on this computer do the encryption\n", url);
        return false;
    }
    const char *host = url + 7, *end = host + strcspn(host, "/");
    const char *colon = memchr(host, ':', (size_t)(end - host));
    const char *stop = colon ? colon : end;
    snprintf(s->port, sizeof s->port, "%.*s", colon ? (int)(end - colon - 1) : 4, colon ? colon + 1 : "8081");
    snprintf(s->host, sizeof s->host, "%.*s", (int)(stop - host), host);
    if (!s->host[0] || atoi(s->port) < 1 || atoi(s->port) > 65535 || (*end == '/' && end[1] && strcmp(end, "/v1") && strcmp(end, "/v1/"))) {
        fprintf(stderr, "veyra: %s should look like http://192.168.1.20:8081\n", url);
        return false;
    }
    snprintf(s->url, sizeof s->url, "http://%s:%s", s->host, s->port);
    return true;
}

/* One request without a body. Returns the status and the answer, to be freed, or 0 with the reason in words. */
static int request(const struct server *s, const char *method, const char *path, int seconds, char **body, const char **why) {
    *body = NULL;
    struct addrinfo hints = {.ai_socktype = SOCK_STREAM}, *list = NULL;
    if (getaddrinfo(s->host, s->port, &hints, &list) || !list) { *why = "the name is not known"; return 0; }
    int fd = -1;
    for (struct addrinfo *a = list; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        struct timeval limit = {.tv_sec = seconds};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const void *)&limit, sizeof limit);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const void *)&limit, sizeof limit);
        if (!connect(fd, a->ai_addr, a->ai_addrlen)) break;
        close(fd), fd = -1;
    }
    freeaddrinfo(list);
    if (fd < 0) { *why = "nothing answers there"; return 0; }

    char ask[2048];
    int n = snprintf(ask, sizeof ask, "%s %s HTTP/1.1\r\nHost: %s:%s\r\n%s%s%sConnection: close\r\n\r\n", method, path, s->host, s->port,
                     s->key[0] ? "Authorization: Bearer " : "", s->key, s->key[0] ? "\r\n" : "");
    size_t used = 0, room = 1 << 16;
    char *all = malloc(room + 1);
    if (n < (int)sizeof ask && all && send(fd, ask, n, 0) == n)
        for (;;) {
            if (used == room) {
                if (room >= 8u << 20) break;
                char *more = realloc(all, (room *= 2) + 1);
                if (!more) break;
                all = more;
            }
            int got = (int)recv(fd, all + used, (int)(room - used), 0);
            if (got <= 0) break;
            used += (size_t)got;
        }
    close(fd);
    if (!all) { *why = "out of memory"; return 0; }
    all[used] = '\0';
    int code = 0;
    char *text = strstr(all, "\r\n\r\n");
    if (sscanf(all, "HTTP/1.%*c %d", &code) != 1 || !text) { free(all); *why = "the answer is not HTTP, or it did not come in time"; return 0; }
    text += 4;
    /* A chunked body: put the pieces together. */
    bool chunked = false;
    for (char *line = all; line < text; line = strstr(line, "\r\n") + 2)
        if (!strncmp(line, "Transfer-Encoding: chunked", 26) || !strncmp(line, "transfer-encoding: chunked", 26)) { chunked = true; break; }
    if (chunked) {
        char *from = text, *to = text, *end = all + used;
        for (;;) {
            unsigned long size = strtoul(from, &from, 16);
            char *data = strstr(from, "\r\n");
            if (!size || !data || data + 2 + size > end) break;
            memmove(to, data + 2, size);
            to += size, from = data + 2 + size + 2;
            if (from >= end) break;
        }
        *to = '\0';
    }
    *body = malloc(strlen(text) + 1);
    if (*body) strcpy(*body, text);
    free(all);
    return code;
}

static int get(const struct server *s, const char *path, char **body, const char **why) { return request(s, "GET", path, 5, body, why); }

/* The first value of a name in JSON text. Enough for the few flat answers read here, not a parser. */
static bool json_value(const char *json, const char *name, char *out, size_t room) {
    char key[64];
    snprintf(key, sizeof key, "\"%s\"", name);
    const char *p = json ? strstr(json, key) : NULL;
    if (!p) return false;
    p += strlen(key);
    p += strspn(p, " \t\r\n");
    if (*p++ != ':') return false;
    p += strspn(p, " \t\r\n");
    size_t n = 0;
    if (*p == '"') { for (p++; *p && *p != '"' && n + 1 < room; p++) { if (*p == '\\' && p[1]) p++; out[n++] = *p; } }
    else while (*p && !strchr(",}] \t\r\n", *p) && n + 1 < room) out[n++] = *p++;
    out[n] = '\0';
    return n > 0;
}

static void settings_path(char out[PATH_ROOM]);
static bool read_key(const char *path, struct server *s) {
    FILE *f = fopen(path, "r");
    const bool ok = f && fgets(s->key, sizeof s->key, f);
    if (f) fclose(f);
    if (!ok) { fprintf(stderr, "veyra: cannot read a key from %s\n", path); return false; }
    s->key[strcspn(s->key, "\r\n")] = '\0';
    return true;
}

/* A value below [client] in veyra.conf, or an empty text. */
static void client_setting(const char *name, char *out, size_t room) {
    char path[PATH_ROOM], line[2048], key[64], value[1900];
    bool here = false;
    out[0] = '\0';
    if (getenv("VEYRA_CONFIG")) snprintf(path, sizeof path, "%s", getenv("VEYRA_CONFIG"));
    else home_path(path, "veyra.conf");
    FILE *f = fopen(path, "r");
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        const char *s = line + strspn(line, " \t");
        if (*s == '[') here = !strncmp(s, "[client]", 8);
        else if (here && sscanf(s, "%63[a-z-] = %1899[^\r\n]", key, value) == 2 && !strcmp(key, name)) {
            for (size_t n = strlen(value); n && isspace((unsigned char)value[n - 1]); n--) value[n - 1] = '\0';
            snprintf(out, room, "%s", value);
        }
    }
    fclose(f);
}

/* Reads --url and --key-file, else the environment, else veyra.conf. Returns how many of the arguments it took, -1 for a mistake. */
static int server_options(int argc, char **argv, struct server *s) {
    memset(s, 0, sizeof *s);
    const char *url = getenv("VEYRA_URL"), *key = getenv("VEYRA_API_KEY");
    char known[512], file[PATH_ROOM];
    const char *given = NULL;
    client_setting("url", known, sizeof known), client_setting("key-file", file, sizeof file);
    if (!url || !*url) url = known[0] ? known : DEFAULT_URL;
    int i = 1;
    for (; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--url")) url = argv[i + 1];
        else if (!strcmp(argv[i], "--key-file")) given = argv[i + 1];
        else break;
    }
    if (given) { if (!read_key(given, s)) return -1; }
    else if (key) snprintf(s->key, sizeof s->key, "%s", key);
    /* The key of veyra.conf is for the server of veyra.conf and goes to no other. */
    else if (file[0] && !strcmp(url, known) && !read_key(file, s)) return -1;
    return parse_url(url, s) ? i - 1 : -1;
}

struct served { char model[256], engine[32], version[32]; long context; };

/* What a server runs: veyrad says it in /health, the app on a PS5 (llama.cpp) in /v1/models and /props. */
static bool ask_server(const struct server *s, struct served *m, bool *busy) {
    char *body, number[32];
    const char *why = "";
    memset(m, 0, sizeof *m), *busy = false;
    int code = get(s, "/health", &body, &why);
    if (!code) {
        fprintf(stderr, "veyra: no server at %s: %s.\n", s->url, why);
        if (!strcmp(s->host, "127.0.0.1")) fprintf(stderr, "Start one with: veyra serve MODEL. Or name another one: --url http://192.168.1.20:8081\n");
        return false;
    }
    if (code == 503) { fprintf(stderr, "veyra: the server at %s is still loading its model\n", s->url); free(body); return false; }
    if (json_value(body, "engine", m->engine, sizeof m->engine)) {
        json_value(body, "version", m->version, sizeof m->version);
        json_value(body, "model", m->model, sizeof m->model);
        if (json_value(body, "context", number, sizeof number)) m->context = atol(number);
        if (json_value(body, "busy", number, sizeof number)) *busy = atoi(number) > 0;
    }
    free(body);
    code = get(s, "/v1/models", &body, &why);
    if (code == 401) {
        fprintf(stderr, "veyra: %s needs its API key. Save it once with: veyra connect %s\nOr set VEYRA_API_KEY, or give --key-file FILE\n", s->url, s->url);
        free(body);
        return false;
    }
    if (!m->model[0] && !json_value(body, "id", m->model, sizeof m->model)) {
        fprintf(stderr, "veyra: %s does not say which model it runs. Is it a Veyra server?\n", s->url);
        free(body);
        return false;
    }
    free(body);
    if (!m->engine[0]) {
        snprintf(m->engine, sizeof m->engine, "llama.cpp");
        if (get(s, "/props", &body, &why) == 200 && json_value(body, "n_ctx", number, sizeof number)) m->context = atol(number);
        free(body);
    }
    return true;
}

int cmd_status(int argc, char **argv) {
    struct server s;
    struct served m;
    bool busy;
    if (argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        puts("Usage: veyra status [--url http://HOST:PORT] [--key-file FILE]\n\n"
             "Without --url: VEYRA_URL, else " DEFAULT_URL ". The exit status is 0 if the server can answer.");
        return 0;
    }
    const int taken = server_options(argc, argv, &s);
    if (taken < 0) return 2;
    if (taken != argc - 1) { fprintf(stderr, "veyra status: unknown option %s\n", argv[taken + 1]); return 2; }
    if (!ask_server(&s, &m, &busy)) return 1;
    printf("server   %s\nengine   %s %s\nmodel    %s\ncontext  %ld tokens\nstate    %s\n", s.url, m.engine, m.version, m.model, m.context,
           busy ? "working on a request" : "ready");
    return 0;
}

/* The control API of the PS5 that a server is on, which has the next port: 8082 for 8081. */
static struct server control_of(const struct server *s) {
    struct server c = *s;
    snprintf(c.port, sizeof c.port, "%d", (atoi(s->port) + 1) % 65536);
    snprintf(c.url, sizeof c.url, "http://%s:%s", c.host, c.port);
    return c;
}

/* ----------------------------------------------------- remember a server */

static void settings_path(char out[PATH_ROOM]) {
    if (getenv("VEYRA_CONFIG")) snprintf(out, PATH_ROOM, "%s", getenv("VEYRA_CONFIG"));
    else home_path(out, "veyra.conf");
}

/* Opens a file for writing that only this user can read, and makes the folders above it. */
static FILE *create_private(const char *path) {
    char folder[PATH_ROOM + 8];
    snprintf(folder, sizeof folder, "%s", path);
    for (char *p = folder + 1; *p; p++)
        if (*p == '/' || *p == '\\') { const char was = *p; *p = '\0', mkdir(folder, 0755), *p = was; }
    const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "w");
    if (!f) fprintf(stderr, "veyra: cannot write %s: %s\n", path, strerror(errno));
    return f;
}

/* Puts values into [client] of veyra.conf, instead of those with the same names, and leaves every other line as it is. NULL: no value. */
struct setting { const char *name, *value; };
static bool save_client(const struct setting *set, int count) {
    char path[PATH_ROOM], line[2048], made[PATH_ROOM + 8], name[64], lines[2 * PATH_ROOM] = "";
    settings_path(path);
    snprintf(made, sizeof made, "%s.new", path);
    for (int i = 0; i < count; i++)
        if (set[i].value) snprintf(lines + strlen(lines), sizeof lines - strlen(lines), "%s = %s\n", set[i].name, set[i].value);
    FILE *out = create_private(made), *in = fopen(path, "r");
    if (!out) { if (in) fclose(in); return false; }
    bool here = false, done = false, ended = true;
    while (in && fgets(line, sizeof line, in)) {
        const char *s = line + strspn(line, " \t");
        if (*s == '[') here = !strncmp(s, "[client]", 8);
        else if (here && sscanf(s, "%63[a-z-]", name) == 1) {
            int i = 0;
            while (i < count && strcmp(name, set[i].name)) i++;
            if (i < count) continue;
        }
        fputs(line, out);
        ended = strchr(line, '\n') != NULL;
        if (here && *s == '[' && !done) fprintf(out, "%s%s", ended ? "" : "\n", lines), done = ended = true;
    }
    if (!done) fprintf(out, "%s%s[client]\n%s", ended ? "" : "\n", in ? "\n" : "", lines);
    if (in) fclose(in);
    const bool wrote = !ferror(out);
    if (!fclose(out) && wrote && !rename(made, path)) return true;
    fprintf(stderr, "veyra: cannot write %s: %s\n", path, strerror(errno));
    return false;
}

int cmd_connect(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
        puts("Usage: veyra connect ADDRESS [--key-file FILE]\n\n"
             "Remembers a server for veyra claude and veyra status. ADDRESS is 192.168.1.20, 192.168.1.20:8081 or an http:// address;\n"
             "the port is 8081 unless you give one. If the server wants a key, this asks for it. Veyra on a PS5 shows it on its\n"
             "System page, under Connect. The key goes to a file that only you can read, the address below [client] in veyra.conf.\n\n"
             "  --key-file  Take the key from this file instead, and remember the file");
        return argc < 2 ? 2 : 0;
    }
    char url[300], file[PATH_ROOM] = "", where[PATH_ROOM], *full;
    struct server s = {0};
    snprintf(url, sizeof url, "%s%s", strstr(argv[1], "://") ? "" : "http://", argv[1]);
    if (argc == 4 && !strcmp(argv[2], "--key-file")) snprintf(file, sizeof file, "%s", argv[3]);
    else if (argc != 2) { fprintf(stderr, "veyra connect: unknown option %s\n", argv[2]); return 2; }
    if (!parse_url(url, &s) || (file[0] && !read_key(file, &s))) return 2;

    const char *why = "", *path = "/v1/models";
    char *body, line[256];
    int code = get(&s, path, &body, &why);
    free(body), body = NULL;
    /* A PS5 without a model has only its control API, which takes the same key. */
    const struct server control = control_of(&s);
    struct server at = s;
    if (!code && (code = get(&control, "/v1/control/status", &body, &why))) at = control, path = "/v1/control/status";
    free(body);
    for (int tries = 0; code == 401 && !file[0]; tries++) {
        if (s.key[0]) fprintf(stderr, "The server does not accept that key.\n");
        if (tries == 3) return 1;
        printf("Key of %s: ", s.url), fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { fprintf(stderr, "\nveyra: no key was given\n"); return 1; }
        size_t n = 0;
        for (const char *p = line; *p; p++) if (!isspace((unsigned char)*p) && n + 1 < sizeof s.key) s.key[n++] = *p;
        s.key[n] = '\0';
        memcpy(at.key, s.key, sizeof at.key);
        code = get(&at, path, &body, &why);
        free(body);
    }
    struct served m = {0};
    bool busy;
    const bool model = !strcmp(path, "/v1/models");
    if (model ? !ask_server(&s, &m, &busy) : code != 200) { /* the first one says what is wrong */
        if (!model) fprintf(stderr, "veyra: %s does not accept the key\n", s.url);
        return 1;
    }
    if (file[0] && (full = realpath(file, NULL))) snprintf(file, sizeof file, "%s", full), free(full); /* it has to be found from any folder */
    if (s.key[0] && !file[0]) {
        home_path(file, "api-key");
        FILE *f = create_private(file);
        if (!f) return 1;
        fprintf(f, "%s\n", s.key);
        if (fclose(f)) { fprintf(stderr, "veyra: cannot write %s: %s\n", file, strerror(errno)); return 1; }
    }
    if (!save_client((struct setting[]){{"url", s.url}, {"key-file", file[0] ? file : NULL}}, 2)) return 1;
    settings_path(where);
    if (!model) { printf("Connected to %s, which has no model loaded.\nSaved in %s. Choose one with: veyra ps5 models\n", s.url, where); return 0; }
    printf("Connected to %s, which runs %s with %ld tokens of context.\nSaved in %s. Start Claude Code with: veyra claude\n", s.url, m.model, m.context, where);
    return 0;
}

/* ------------------------------------------------------- Veyra on a PS5 */

/* One request to the control API. NULL, with a message, unless it did what was asked. */
static char *control(const struct server *c, const char *method, const char *path) {
    char *body, said[300];
    const char *why = "";
    const int code = request(c, method, path, 60, &body, &why);
    if (code == 200 || code == 202) return body;
    if (!code) fprintf(stderr, "veyra: no control API at %s: %s.\nIs Veyra running there? Veyra Engine always answers, Veyra only if /data/veyra/control.lan exists\n", c->url, why);
    else if (code == 401) fprintf(stderr, "veyra: %s does not accept the key. Save the right one with: veyra connect %s\n", c->url, c->host);
    else fprintf(stderr, "veyra: %s\n", json_value(body, "error", said, sizeof said) ? said : "the console refused");
    free(body);
    return NULL;
}

/* The next object of the array behind name, or behind the last one. False at the end. */
static bool next_object(const char **p, char *out, size_t room) {
    const char *s = *p;
    while (*s && *s != '{' && *s != ']') s++;
    if (*s != '{') return false;
    const char *from = s;
    bool text = false;
    int deep = 0;
    for (; *s; s++) {
        if (text) { if (*s == '\\' && s[1]) s++; else if (*s == '"') text = false; continue; }
        if (*s == '"') text = true;
        else if (*s == '{') deep++;
        else if (*s == '}' && !--deep) { s++; break; }
    }
    snprintf(out, room, "%.*s", (int)(s - from), from);
    *p = s;
    return true;
}
static const char *array(const char *json, const char *name) {
    char key[64];
    snprintf(key, sizeof key, "\"%s\":[", name);
    const char *p = strstr(json, key);
    return p ? p + strlen(key) : "";
}

/* Adds text to an address the way a query wants it. */
static void add_query(char *path, size_t room, const char *text) {
    size_t n = strlen(path);
    for (; *text && n + 4 < room; text++) {
        const unsigned char c = (unsigned char)*text;
        if (isalnum(c) || strchr("-_.~/", c)) path[n++] = (char)c;
        else n += (size_t)snprintf(path + n, room - n, "%%%02X", c);
    }
    path[n] = '\0';
}

static bool holds(const char *text, const char *part) {
    for (; *text; text++) {
        size_t i = 0;
        while (part[i] && tolower((unsigned char)text[i]) == tolower((unsigned char)part[i])) i++;
        if (!part[i]) return true;
    }
    return !*part;
}

/* Lists the models, or finds the only one with this name or part of a name: its id and its whole name. kind is what to
 * choose from: "fits" for those that can be loaded, "whole" for a Qwen4 in one file, "own" for those Veyra may delete. */
static int ps5_models(const struct server *c, const char *wanted, const char *kind, char id[32], char name[256]) {
    char *body = control(c, "GET", "/v1/control/models"), one[4096], label[256], found[400] = "", value[64];
    if (!body) return -1;
    int count = 0;
    for (int exact = wanted ? 1 : 0; exact >= 0 && !count; exact--)
        for (const char *p = array(body, "models"); next_object(&p, one, sizeof one);) {
            json_value(one, "label", label, sizeof label);
            if (wanted && !(exact ? !strcmp(label, wanted) : holds(label, wanted))) continue;
            if (wanted && !(json_value(one, kind, value, sizeof value) && !strcmp(value, "true"))) continue;
            const bool fits = json_value(one, "fits", value, sizeof value) && !strcmp(value, "true");
            const bool whole = json_value(one, "whole", value, sizeof value) && !strcmp(value, "true");
            json_value(one, "current", value, sizeof value);
            const bool current = !strcmp(value, "true");
            const double gib = json_value(one, "file_size_bytes", value, sizeof value) ? atof(value) / 1073741824.0 : 0;
            char line[400];
            int n = snprintf(line, sizeof line, "%c %-60s %6.1f GiB", current ? '*' : ' ', label, gib);
            if (!fits) snprintf(line + n, sizeof line - (size_t)n, "%s", whole ? "  in one file: veyra ps5 pack takes it apart" : "  too big");
            else if (json_value(one, "tokens_per_second", value, sizeof value) && atof(value) > 0) snprintf(line + n, sizeof line - (size_t)n, "  about %s tokens/s", value);
            if (wanted && !count) json_value(one, "id", id, 32), snprintf(name, 256, "%s", label), snprintf(found, sizeof found, "%s", line);
            else printf("%s\n", line);
            count++;
        }
    if (wanted && count > 1) printf("%s\n", found), fprintf(stderr, "veyra: more than one model has \"%s\" in its name\n", wanted);
    if (wanted && !count) fprintf(stderr, "veyra: no model %s has \"%s\" in its name. veyra ps5 models lists them\n",
                                    *kind == 'f' ? "that fits" : *kind == 'w' ? "in one file" : "that Veyra may delete", wanted);
    free(body);
    return count;
}

/* A size and its unit, for %.1f %s. */
#define SIZE(bytes) atof(bytes) / (atof(bytes) < 1073741824.0 ? 1048576.0 : 1073741824.0), atof(bytes) < 1073741824.0 ? "MiB" : "GiB"

/* The console restarts Veyra for another model: wait until it is there. */
static int ps5_wait(const struct server *c) {
    char state[32], model[256];
    fprintf(stderr, "Loading");
    for (int i = 0; i < 150; i++) {
        sleep(2);
        fputc('.', stderr);
        char *body;
        const char *why;
        const int code = request(c, "GET", "/v1/control/status", 5, &body, &why);
        bool known = code == 200 && json_value(body, "state", state, sizeof state);
        if (known && !json_value(body, "model", model, sizeof model)) model[0] = '\0';
        free(body);
        if (!known || i < 3) continue; /* the old one may still answer */
        if (!strcmp(state, "ready") || !strcmp(state, "generating")) { fprintf(stderr, "\n"); printf("%s is ready\n", model); return 0; }
        if (!strcmp(state, "failed") || !strcmp(state, "restart_failed") || !strcmp(state, "no_model")) break;
    }
    fprintf(stderr, "\nveyra: the model did not load. veyra ps5 log engine says more\n");
    return 1;
}

int cmd_ps5(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
        puts("Usage: veyra ps5 [--url http://HOST:8081] [--key-file FILE] COMMAND\n\n"
             "Works Veyra on the PS5 that veyra connect remembers. Veyra Engine, the one without a screen, always answers; Veyra with\n"
             "a screen only if the file /data/veyra/control.lan exists.\n\n"
             "  status                     What it runs, how fast, and how much memory is left\n"
             "  models                     The models there, * for the loaded one, and the speed to expect\n"
             "  load NAME                  Load another model; a part of its name is enough\n"
             "  unload                     Free the memory\n"
             "  rescan                     Look for models again, after copying one there\n"
             "  search [WORDS]             Find GGUF models on Hugging Face\n"
             "  files OWNER/NAME           What a repository has, and the speed to expect\n"
             "  download OWNER/NAME FILE   Download one to the console. A Qwen4 is taken apart as it arrives, and brings its\n"
             "                             table of n-grams if there is none yet\n"
             "  downloads [pause|resume|remove NUMBER]\n"
             "  pack NAME                  Take a Qwen4 apart that was copied there in one file\n"
             "  delete NAME                Delete a model there. Asks first, unless --yes follows\n"
             "  settings [NAME=VALUE ...]  Show or change them. They count from the next load\n"
             "  log [app|engine]           The last lines\n"
             "  close                      End Veyra on the console");
        return argc < 2 ? 2 : 0;
    }
    struct server s;
    int at = server_options(argc, argv, &s);
    if (at < 0) return 2;
    if (++at >= argc) { fprintf(stderr, "veyra ps5: what should it do? veyra ps5 --help lists the commands\n"); return 2; }
    const struct server c = control_of(&s);
    const char *what = argv[at++], *first = at < argc ? argv[at] : NULL, *second = at + 1 < argc ? argv[at + 1] : NULL;
    char path[1600], *body, one[4096], id[32], name[256], text[512], more[64], size[32];

    if (!strcmp(what, "status")) {
        if (!(body = control(&c, "GET", "/v1/control/status"))) return 1;
        static const struct { const char *name, *shown, *unit; } lines[] = {
            {"state", "state", ""}, {"model", "model", ""}, {"engine", "engine", ""}, {"context_size", "context", " tokens"}, {"context_used", "in use", " tokens"},
            {"generation_tps", "writing", " tokens/s"}, {"prompt_tps", "reading", " tokens/s"}, {"memory_free_gib", "memory free", " GiB"},
            {"requests", "requests", ""}, {"soc_temperature", "chip", " C"}, {"soc_power_w", "power", " W"}};
        for (size_t i = 0; i < sizeof lines / sizeof *lines; i++)
            if (json_value(body, lines[i].name, text, sizeof text) && strcmp(text, "null")) printf("%-12s %s%s\n", lines[i].shown, text, lines[i].unit);
        if (json_value(body, "newer_version", text, sizeof text) && strcmp(text, "null")) printf("%-12s version %s is out: https://" VY_RELEASES "\n", "news", text);
        if (json_value(body, "kernels_total", size, sizeof size) && atof(size) > 0 && json_value(body, "kernels_made", more, sizeof more))
            printf("%-12s %s of %s programs for the GPU are ready, which happens once\n", "first start", more, size);
        if (json_value(body, "reading_total", size, sizeof size) && atof(size) > 0 && json_value(body, "reading_tokens", more, sizeof more)) {
            printf("%-12s %.0f %% of %s tokens read", "question", 100 * atof(more) / atof(size), size);
            if (json_value(body, "reading_seconds_left", text, sizeof text) && strcmp(text, "null"))
                printf(atof(text) < 90 ? ", about %.0f s left" : ", about %.0f min left", ceil(atof(text) < 90 ? atof(text) : atof(text) / 60));
            printf("\n");
        }
    } else if (!strcmp(what, "models")) {
        return ps5_models(&c, NULL, NULL, id, name) < 0;
    } else if (!strcmp(what, "load") && first) {
        if (ps5_models(&c, first, "fits", id, name) != 1) return 1;
        snprintf(path, sizeof path, "/v1/control/models/%s/load", id);
        if (!(body = control(&c, "POST", path))) return 1;
        free(body);
        return ps5_wait(&c);
    } else if ((!strcmp(what, "pack") || !strcmp(what, "delete")) && first) {
        const bool pack = *what == 'p';
        if (ps5_models(&c, first, pack ? "whole" : "own", id, name) != 1) return 1;
        if (!pack && !(second && !strcmp(second, "--yes"))) {
            fprintf(stderr, "Delete %s from the console? It cannot be brought back. [y/N] ", name);
            if (!fgets(more, sizeof more, stdin) || (more[0] != 'y' && more[0] != 'Y')) { fprintf(stderr, "Nothing was deleted\n"); return 1; }
        }
        snprintf(path, sizeof path, "/v1/control/models/%s/%s", id, what);
        if (!(body = control(&c, "POST", path))) return 1;
        if (pack) printf("Queued %s. veyra ps5 downloads shows how far it is\n", name);
        else printf("Deleting %s\n", name);
    } else if (!strcmp(what, "unload") || !strcmp(what, "rescan") || !strcmp(what, "close")) {
        if (!(body = control(&c, "POST", *what == 'u' ? "/v1/control/models/unload" : *what == 'r' ? "/v1/control/models/rescan" : "/v1/control/quit"))) return 1;
        puts(*what == 'u' ? "Unloading" : *what == 'r' ? "Reading the models" : "Closing");
    } else if (!strcmp(what, "search")) {
        snprintf(path, sizeof path, "/v1/control/market?search=");
        for (int i = at; i < argc; i++) { if (i > at) add_query(path, sizeof path, " "); add_query(path, sizeof path, argv[i]); }
        if (!(body = control(&c, "GET", path))) return 1;
        for (const char *p = array(body, "repos"); next_object(&p, one, sizeof one);)
            if (json_value(one, "repo", text, sizeof text)) printf("%s\n", text);
    } else if (!strcmp(what, "files") && first) {
        snprintf(path, sizeof path, "/v1/control/market?repo="), add_query(path, sizeof path, first);
        if (!(body = control(&c, "GET", path))) return 1;
        for (const char *p = array(body, "files"); next_object(&p, one, sizeof one);)
            if (json_value(one, "name", text, sizeof text) && json_value(one, "bytes", size, sizeof size) && json_value(one, "too_big", more, sizeof more)) {
                const bool too_big = !strcmp(more, "true");
                printf("%-70s %6.1f %s%s", text, SIZE(size), too_big ? "  too big" : "");
                if (json_value(one, "tokens_per_second", more, sizeof more) && atof(more) > 0) printf("  about %s tokens/s", more);
                else if (!too_big && json_value(one, "note", text, sizeof text)) printf("  %s", text);
                printf("%s\n", json_value(one, "best", more, sizeof more) && !strcmp(more, "true") ? "  recommended" : "");
            }
    } else if (!strcmp(what, "download") && first && second) {
        snprintf(path, sizeof path, "/v1/control/downloads?repo="), add_query(path, sizeof path, first);
        snprintf(path + strlen(path), sizeof path - strlen(path), "&file="), add_query(path, sizeof path, second);
        if (!(body = control(&c, "POST", path))) return 1;
        puts("Queued. veyra ps5 downloads shows how far it is");
    } else if (!strcmp(what, "downloads")) {
        if (first && second) {
            snprintf(path, sizeof path, "/v1/control/downloads/"), add_query(path, sizeof path, second);
            snprintf(path + strlen(path), sizeof path - strlen(path), "/"), add_query(path, sizeof path, first);
            if (!(body = control(&c, "POST", path))) return 1;
            free(body);
        }
        if (!(body = control(&c, "GET", "/v1/control/downloads"))) return 1;
        for (const char *p = array(body, "downloads"); next_object(&p, one, sizeof one);) {
            char number[16] = "", state[16] = "", speed[32] = "0", done[32] = "0", note[256] = "";
            json_value(one, "number", number, sizeof number), json_value(one, "state", state, sizeof state);
            if (!json_value(one, "name", text, sizeof text)) json_value(one, "file", text, sizeof text); /* before 1.2 */
            json_value(one, "bytes", size, sizeof size), json_value(one, "done", done, sizeof done), json_value(one, "bytes_per_second", speed, sizeof speed);
            json_value(one, "note", note, sizeof note);
            printf("%3s  %-60s %-9s %3.0f %% of %.1f %s", number, text, state, atof(size) > 0 ? 100 * atof(done) / atof(size) : 0, SIZE(size));
            if (atof(speed) > 0) printf(", %.1f MB/s", atof(speed) / 1e6);
            printf("%s%s\n", note[0] ? "  " : "", note);
        }
    } else if (!strcmp(what, "settings")) {
        snprintf(path, sizeof path, "/v1/control/settings");
        for (int i = at; i < argc; i++) {
            const char *eq = strchr(argv[i], '=');
            if (!eq) { fprintf(stderr, "veyra ps5: %s should be NAME=VALUE\n", argv[i]); return 2; }
            snprintf(text, sizeof text, "%.*s", (int)(eq - argv[i]), argv[i]);
            snprintf(path + strlen(path), sizeof path - strlen(path), "%c", i == at ? '?' : '&'), add_query(path, sizeof path, text);
            const char *value = eq + 1;
            if (!strcmp(text, "default_model") && *value) { if (ps5_models(&c, value, "fits", id, name) != 1) return 1; value = id; }
            snprintf(path + strlen(path), sizeof path - strlen(path), "="), add_query(path, sizeof path, value);
        }
        if (!(body = control(&c, first ? "POST" : "GET", path))) return 1;
        static const char *const names[] = {"longest_context", "kv_type", "drafts", "tools", "scratch_limit_gib", "auto_load", "default_model", "updates"};
        for (size_t i = 0; i < sizeof names / sizeof *names; i++) printf("%-18s %s\n", names[i], json_value(body, names[i], text, sizeof text) ? text : "-");
    } else if (!strcmp(what, "log")) {
        if (first && strcmp(first, "app") && strcmp(first, "engine")) { fprintf(stderr, "veyra ps5 log: app or engine\n"); return 2; }
        if (!(body = control(&c, "GET", first && !strcmp(first, "engine") ? "/v1/control/logs/llama" : "/v1/control/logs/app"))) return 1;
        const char *p = array(body, "lines");
        for (; *p && *p != ']'; p++) {
            if (*p != '"') continue;
            for (p++; *p && *p != '"'; p++) {
                if (*p == '\\' && p[1]) { p++; if (*p == 'u' && strlen(p) > 4) { p += 4; continue; } putchar(*p == 't' ? '\t' : *p); }
                else putchar(*p);
            }
            putchar('\n');
            if (!*p) break;
        }
    } else {
        fprintf(stderr, "veyra ps5: \"%s\" is no command, or something is missing behind it. veyra ps5 --help lists them\n", what);
        return 2;
    }
    free(body);
    return 0;
}

/* ----------------------------------------------------------- the version */

/* The newest version there is, asked with curl: this program speaks no HTTPS itself. */
static bool newest_version(char out[32]) {
    const char *url = getenv("VEYRA_RELEASES"); /* for the tests */
    if (!url || strspn(url, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:/._-") != strlen(url)) url = VY_NEWEST_VERSION;
    char command[512];
    snprintf(command, sizeof command, "curl -fsSL --max-time 10 -A veyra/" VEYRA_VERSION " %s", url);
    FILE *f = popen(command, "r");
    if (!f) return false;
    static char answer[1 << 18];
    const size_t n = fread(answer, 1, sizeof answer - 1, f);
    answer[n] = '\0';
    return !pclose(f) && json_value(answer, "tag_name", out, 32) && strspn(out, "v0123456789.") == strlen(out);
}

/* Whether there is a newer one it looks up only if it may. It asks for that once, and only a person at a terminal. */
int cmd_version(int argc, char **argv) {
    char may[16], line[16], newest[32], path[PATH_ROOM];
    if (argc > 1) {
        const bool help = !strcmp(argv[1], "--help") || !strcmp(argv[1], "-h");
        fputs("Usage: veyra version\n\n"
              "The first time it asks whether it may look for a newer version at github.com, each time you type it. The answer is\n"
              "kept as updates = yes or no below [client] in veyra.conf. Nothing is looked up without a yes, or in a script.\n", help ? stdout : stderr);
        return help ? 0 : 2;
    }
    puts("veyra " VEYRA_VERSION);
    fflush(stdout);
    if (!isatty(0) || !isatty(1)) return 0;
    client_setting("updates", may, sizeof may);
    if (!may[0]) {
        printf("\nMay it look for a newer version at github.com each time you type this? GitHub sees your network address\n"
               "and this version, as with every visit there. Nothing is installed. The question comes once. [y/N] ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { puts(""); return 0; }
        snprintf(may, sizeof may, "%s", *line == 'y' || *line == 'Y' ? "yes" : "no");
        if (!save_client((struct setting[]){{"updates", may}}, 1)) return 1;
        settings_path(path);
        printf("Kept in %s\n", path);
    }
    if (strcmp(may, "yes")) return 0;
    if (!newest_version(newest)) fprintf(stderr, "veyra: no answer about newer versions. This needs the program curl, and github.com\n");
    else if (vy_newer(newest, VEYRA_VERSION)) printf("Version %s is out: https://" VY_RELEASES "\n", newest + (*newest == 'v'));
    else puts("This is the newest version");
    return 0;
}

/* ----------------------------------------------------------- Claude Code */

static void put_env(const char *name, const char *value) {
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

#ifdef _WIN32
/* One argument the way CommandLineToArgvW reads it back. */
static char *quoted(const char *s) {
    char *out = malloc(strlen(s) * 2 + 3), *p = out;
    if (!out) return NULL;
    *p++ = '"';
    for (;; s++) {
        int slashes = 0;
        while (*s == '\\') slashes++, s++;
        if (!*s) { while (slashes--) *p++ = '\\', *p++ = '\\'; break; }
        if (*s == '"') slashes = slashes * 2 + 1;
        while (slashes--) *p++ = '\\';
        *p++ = *s;
    }
    *p++ = '"', *p = '\0';
    return out;
}
#endif

int cmd_claude(int argc, char **argv) {
    struct server s;
    struct served m;
    bool busy, own = false, show = false, full = false, ask = false;
    if (argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        puts("Usage: veyra claude [--url http://HOST:PORT] [--key-file FILE] [--ask] [--full] [--own-settings] [--show] [--] [Claude Code's options]\n\n"
             "Starts Claude Code with the model of a Veyra server. Only the started program sees the change: your Claude login,\n"
             "settings and other sessions stay as they are. When the model's context is 80 % full, Claude Code sums the\n"
             "conversation up and goes on with the summary.\n\n"
             "  --url           The server. Default: VEYRA_URL, else url below [client] in veyra.conf,\n"
             "                  else " DEFAULT_URL ". A PS5 with Veyra: http://ITS-ADDRESS:8081\n"
             "  --key-file      File with the server's API key. Default: VEYRA_API_KEY, else key-file below [client]\n"
             "  --ask           Claude Code asks before it changes files or runs commands. Default: it does not ask\n"
             "                  (--dangerously-skip-permissions), so start it in a folder you can restore\n"
             "  --full          All of Claude Code's tools and its long instructions, about 25,000 tokens before your first word.\n"
             "                  Default: the tools to read, search, edit and run, and short instructions\n"
             "  --own-settings  Use your ~/.claude with its plugins, servers and memories, instead of a folder of its own\n"
             "  --show          Print the environment and the command, do not start anything\n\n"
             "Examples:\n"
             "  veyra claude\n"
             "  veyra claude --url http://192.168.1.20:8081 -- -p \"What does this project do?\"");
        return 0;
    }
    int at = server_options(argc, argv, &s);
    if (at < 0) return 2;
    for (at++; at < argc; at++) {
        if (!strcmp(argv[at], "--ask")) ask = true;
        else if (!strcmp(argv[at], "--full")) full = true;
        else if (!strcmp(argv[at], "--own-settings")) own = true;
        else if (!strcmp(argv[at], "--show")) show = true;
        else if (!strcmp(argv[at], "--")) { at++; break; }
        else { fprintf(stderr, "veyra claude: unknown option %s. Claude Code's own options go behind --\n", argv[at]); return 2; }
    }
    if (!ask_server(&s, &m, &busy)) return 1;
    const long needed = full ? 48000 : 16000;
    if (m.context && m.context < needed) {
        fprintf(stderr, "veyra: %s has a context of %ld tokens, Claude Code needs %ld or more%s. Start the server with --ctx %ld\n", m.model,
                m.context, needed, full ? " with --full" : "", full ? 65536L : 32768L);
        return 1;
    }

    char context[32], output[32], compact[32], folder[PATH_ROOM];
    const long room = m.context ? m.context : 32768, answer = room / 4 < 8192 ? room / 4 : 8192;
    snprintf(context, sizeof context, "%ld", room);
    snprintf(output, sizeof output, "%ld", answer);
    /* Claude Code sums the conversation up when the context is 80 % full. It counts from what the answer leaves free. Below
     * about 100,000 tokens it does so earlier, because it always keeps 13,000 more free. */
    const double percent = 80.0 * (double)room / (double)(room - answer);
    snprintf(compact, sizeof compact, "%.1f", percent < 100 ? percent : 100.0);
    home_path(folder, "claude");
    const struct { const char *name, *value; } environment[] = {
        {"ANTHROPIC_BASE_URL", s.url},
        /* A key even where the server wants none: with only the address set, Claude Code would send your claude.ai login there. */
        {"ANTHROPIC_AUTH_TOKEN", s.key[0] ? s.key : "veyra"},
        {"ANTHROPIC_API_KEY", NULL},
        {"ANTHROPIC_MODEL", m.model},
        {"ANTHROPIC_DEFAULT_FABLE_MODEL", m.model},
        {"ANTHROPIC_DEFAULT_OPUS_MODEL", m.model},
        {"ANTHROPIC_DEFAULT_SONNET_MODEL", m.model},
        {"ANTHROPIC_DEFAULT_HAIKU_MODEL", m.model},
        {"CLAUDE_CODE_SUBAGENT_MODEL", m.model},
        {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", context},
        {"CLAUDE_CODE_MAX_OUTPUT_TOKENS", output},
        {"CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", compact},
        /* The line it puts before its instructions differs from request to request, and would spoil the server's prompt cache. */
        {"CLAUDE_CODE_ATTRIBUTION_HEADER", "0"},
        {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"},
        {"API_TIMEOUT_MS", "3600000"}, /* a long prompt takes minutes to read, not seconds */
        {"CLAUDE_CONFIG_DIR", own ? getenv("CLAUDE_CONFIG_DIR") : folder},
    };
    char *command[64] = {"claude"};
    int n = 1;
    if (!ask) command[n++] = "--dangerously-skip-permissions";
    if (!full) {
        /* Claude Code has PowerShell in place of Bash on some Windows computers, and passes over a tool it does not have. */
        command[n++] = "--tools", command[n++] = "Bash,PowerShell,Read,Edit,Write,Glob,Grep";
        command[n++] = "--strict-mcp-config";
        command[n++] = "--disable-slash-commands";
        command[n++] = "--system-prompt";
        command[n++] = "You are a coding agent in the user's terminal. Work in the current folder with the tools you have. Look at files "
                       "before you change them, make the smallest change that does the job, and check it. Answer briefly and say what you did.";
    }
    for (; at < argc && n < 63; at++) command[n++] = argv[at];
    if (at < argc) { fprintf(stderr, "veyra claude: too many options for Claude Code\n"); return 2; }

    if (show) {
        for (size_t i = 0; i < sizeof environment / sizeof *environment; i++)
            if (!strcmp(environment[i].name, "ANTHROPIC_AUTH_TOKEN") && s.key[0]) printf("%s=(the server's key)\n", environment[i].name);
            else if (environment[i].value) printf("%s=%s\n", environment[i].name, environment[i].value);
            else printf("%s is unset\n", environment[i].name);
        for (int i = 0; i < n; i++) printf(strchr(command[i], ' ') ? "\"%s\" " : "%s ", command[i]);
        putchar('\n');
        return 0;
    }
    for (size_t i = 0; i < sizeof environment / sizeof *environment; i++) put_env(environment[i].name, environment[i].value);
    fprintf(stderr, "Veyra: Claude Code with %s, %s tokens of context, at %s%s\n", m.model, context, s.url,
            ask ? "" : ". It changes files and runs commands without asking; --ask turns that off");
#ifdef _WIN32
    for (int i = 0; i < n; i++) command[i] = quoted(command[i]);
    const intptr_t rc = _spawnvp(_P_WAIT, "claude", (const char *const *)command);
    if (rc != -1) return (int)rc;
#else
    execvp("claude", command);
#endif
    fprintf(stderr, "veyra: cannot start claude: %s. Install Claude Code first: https://code.claude.com/docs\n", strerror(errno));
    return 1;
}
