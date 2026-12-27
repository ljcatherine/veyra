/* veyra: one program for everything the engine does on a computer. Started as veyrad it is the server.
 *
 * Settings come from veyra.conf, then the environment, then the command line; the later ones win. A line of veyra.conf is
 * the long name of an option and its value, "ctx = 32768", or "on" for an option without one, "warm-weights = on". Lines
 * before the first section hold for run and serve, those below [run] or [serve] for one of them, and [client] holds url and
 * key-file of the server that status and claude talk to, and in updates whether veyra version may look for a newer one.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cli.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "veyra_version.h"

static int cmd_job(int argc, char **argv) {
    if (argc > 1 && argv[1][0] != '-') return vy_engine_job(argc - 1, argv + 1);
    puts("Usage: veyra job bench -m MODEL -p TEXT.txt [-s 32,512,2048] [-n TOKENS] [-r RUNS] [-c CTX] [-mtp DRAFT] [-logits DIR] [-cpu]\n"
         "       veyra job pack [-m MODEL] [-table FILE] -o FOLDER [-counts FILE]\n\n"
         "pack prepares a Qwen4 mixture-of-experts GGUF for the PS5, once: its experts in pieces, which the console reads from\n"
         "the drive when they do not all fit in memory. -table does the same for the file with its n-grams, into FOLDER-ngram.\n"
         "The PS5 needs both folders. engine/src/vy_engine.c describes the other options.");
    return argc > 1 ? 0 : 2;
}

static const struct command {
    const char *name, *what;
    int (*main)(int argc, char **argv);
    enum { PLAIN, ENGINE } kind; /* ENGINE: takes a model, and options from veyra.conf */
} commands[] = {
    {"run", "Chat with a model, or answer one prompt with -p TEXT", veyra_run_main, ENGINE},
    {"serve", "Serve a model over HTTP: OpenAI, Responses and Anthropic APIs. The program veyrad does the same", veyra_serve_main, ENGINE},
    {"claude", "Start Claude Code with a Veyra server as its model", cmd_claude, PLAIN},
    {"connect", "Remember a server on another machine, a PS5 for example, and its key", cmd_connect, PLAIN},
    {"ps5", "Load models, download them and change settings on a PS5 with Veyra", cmd_ps5, PLAIN},
    {"status", "Ask a running server how it is doing", cmd_status, PLAIN},
    {"models", "List the models on this computer", cmd_models, PLAIN},
    {"doctor", "Check what this computer can run, and what is missing", cmd_doctor, PLAIN},
    {"bench", "Measure prompt and generation speed over context sizes", veyra_bench_main, ENGINE},
    {"version", "Print the version, and if you want it, whether there is a newer one", cmd_version, PLAIN},
    {"job", "Developer jobs: bench for exact token counts, pack to prepare paged experts", cmd_job, PLAIN},
};
enum { COMMANDS = sizeof commands / sizeof *commands };

static void help(FILE *f) {
    fprintf(f, "Veyra " VEYRA_VERSION " - Intelligence without overhead.\n\nUsage: veyra COMMAND [options]\n\n");
    for (int i = 0; i < COMMANDS; i++) fprintf(f, "  %-8s %s\n", commands[i].name, commands[i].what);
    char conf[PATH_ROOM], models[PATH_ROOM];
    home_path(conf, "veyra.conf");
    models_folder(0, models);
    fprintf(f, "\nveyra COMMAND --help lists the options of a command.\n\n"
        "Examples:\n"
        "  veyra doctor\n"
        "  veyra run Qwen4-35B-A3B\n"
        "  veyra serve Qwen4-35B-A3B --ctx 32768\n"
        "  veyra connect 192.168.1.20:8081\n"
        "  veyra claude\n\n"
        "Settings: %s\nModels:   %s (VEYRA_MODELS names other folders)\n", conf, models);
}

/* ------------------------------------------------------------- arguments */

struct args { char **v; int n, room; };

static void add(struct args *a, const char *s) {
    if (a->n + 2 > a->room) {
        a->room = a->room ? a->room * 2 : 32;
        a->v = realloc(a->v, (size_t)a->room * sizeof *a->v);
    }
    char *copy = malloc(strlen(s) + 1);
    if (!a->v || !copy) { fprintf(stderr, "veyra: out of memory\n"); exit(1); }
    a->v[a->n++] = strcpy(copy, s);
    a->v[a->n] = NULL;
}

static char *trim(char *s) {
    while (isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) *--end = '\0';
    return s;
}

/* Adds what veyra.conf says for this command. */
static bool read_settings(struct args *a, const char *command) {
    char path[PATH_ROOM], line[2048], section[32] = "";
    const char *named = getenv("VEYRA_CONFIG");
    if (named) snprintf(path, sizeof path, "%s", named);
    else home_path(path, "veyra.conf");
    FILE *f = fopen(path, "r");
    if (!f) {
        if (!named) return true;
        fprintf(stderr, "veyra: cannot read %s: %s\n", path, strerror(errno));
        return false;
    }
    bool ok = true;
    for (int at = 1; ok && fgets(line, sizeof line, f); at++) {
        char *s = trim(line);
        if (!*s || *s == '#') continue;
        if (*s == '[') {
            char *end = strchr(s, ']');
            ok = end && end - s < (long)sizeof section;
            if (ok) *end = '\0', snprintf(section, sizeof section, "%s", trim(s + 1)), ok = !strcmp(section, "run") || !strcmp(section, "serve") || !strcmp(section, "client");
            if (!ok) fprintf(stderr, "veyra: %s, line %d: the sections are [run], [serve] and [client]\n", path, at);
            continue;
        }
        char *value = strchr(s, '=');
        if (!value) { fprintf(stderr, "veyra: %s, line %d: expected NAME = VALUE\n", path, at); ok = false; continue; }
        *value++ = '\0';
        s = trim(s), value = trim(value);
        if (section[0] ? strcmp(section, command) : !strcmp(command, "bench") && strcmp(s, "model")) continue;
        if (!strcmp(value, "off")) continue;
        char option[128];
        snprintf(option, sizeof option, "--%s", s);
        add(a, option);
        if (strcmp(value, "on")) add(a, value);
    }
    fclose(f);
    return ok;
}

/* The engine's programs want -m FILE. Here a model can also be the first word, and a part of its name is enough. */
static int start_engine(const struct command *c, int argc, char **argv) {
    struct args a = {0};
    add(&a, argv[0]);
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { add(&a, "--help"); return c->main(a.n, a.v); }
    if (!read_settings(&a, c->name)) return 2;
    static const struct { const char *variable, *option; bool serve; } environment[] = {
        {"VEYRA_MODEL", "--model", false}, {"VEYRA_CTX", "--ctx", false}, {"VEYRA_HOST", "--host", true}, {"VEYRA_PORT", "--port", true}};
    for (size_t i = 0; i < sizeof environment / sizeof *environment; i++) {
        const char *value = getenv(environment[i].variable);
        const bool fits = environment[i].serve ? !strcmp(c->name, "serve") : strcmp(c->name, "bench") || i == 0;
        if (value && *value && fits) add(&a, environment[i].option), add(&a, value);
    }
    int i = 1;
    if (argc > 1 && argv[1][0] != '-') add(&a, "--model"), add(&a, argv[i++]);
    for (; i < argc; i++) add(&a, argv[i]);

    int model = 0;
    for (i = 1; i + 1 < a.n; i++) if (!strcmp(a.v[i], "-m") || !strcmp(a.v[i], "--model")) model = i + 1;
    char path[PATH_ROOM];
    if (!find_model(model ? a.v[model] : NULL, path)) return 2;
    if (!model) add(&a, "--model"), add(&a, path);
    else a.v[model] = path;
    use_companions(path);

    char kernels[PATH_ROOM];
    if (find_kernels(kernels)) setenv("VEYRA_SHADER_ROOT", kernels, 1);
    return c->main(a.n, a.v);
}

int main(int argc, char **argv) {
    const char *name = argv[0];
    for (const char *p = argv[0]; *p; p++) if (*p == '/' || *p == '\\') name = p + 1;
    if (!strncmp(name, "veyrad", 6)) return start_engine(&commands[1], argc, argv);
    if (argc == 3 && !strcmp(argv[1], "help")) { /* the same as COMMAND --help */
        char option[] = "--help", *swapped[] = {argv[0], argv[2], option, NULL};
        return main(3, swapped);
    }
    if (argc < 2 || !strcmp(argv[1], "help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        help(argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    if (!strcmp(argv[1], "--version")) { puts("veyra " VEYRA_VERSION); return 0; }
    for (int i = 0; i < COMMANDS; i++) {
        if (strcmp(argv[1], commands[i].name)) continue;
        return commands[i].kind == ENGINE ? start_engine(&commands[i], argc - 1, argv + 1) : commands[i].main(argc - 1, argv + 1);
    }
    fprintf(stderr, "veyra: there is no command %s. veyra help lists them.\n", argv[1]);
    return 2;
}
