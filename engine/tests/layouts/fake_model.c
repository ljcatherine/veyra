/* A model folder without weights, for the driver that computes nothing (fake_vk.c).
 *
 *   fake_model HEAD.gguf BYTES FOLDER   from the header of a GGUF of so many bytes, the folder the packer would make: the
 *                                       heads of its files are real, everything else is a hole
 *   fake_model -table FILE              a GGUF with nothing but the n-grams, also a hole
 *
 * Prints "refused: REASON" and ends with 3 if the packer does not take such a file.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vy_pack.h"

/* More rows than any model asks for. */
static int table(const char *name) {
    static const char key[] = "general.architecture", arch[] = "qwen4exp", tensor[] = "per_layer_token_embd.weight";
    const uint64_t rows = 200000000, width = 128;
    uint8_t head[256] = {0}, *p = head;
#define PUT(type, value) do { const type v_ = (type)(value); memcpy(p, &v_, sizeof v_); p += sizeof v_; } while (0)
#define TEXT(s) do { PUT(uint64_t, sizeof s - 1); memcpy(p, s, sizeof s - 1); p += sizeof s - 1; } while (0)
    PUT(uint32_t, 0x46554747u); PUT(uint32_t, 3); PUT(uint64_t, 1); PUT(uint64_t, 1);
    TEXT(key); PUT(uint32_t, 8); TEXT(arch);
    TEXT(tensor); PUT(uint32_t, 2); PUT(uint64_t, width); PUT(uint64_t, rows); PUT(uint32_t, 8); PUT(uint64_t, 0);
#undef PUT
#undef TEXT
    const size_t used = ((size_t)(p - head) + 31) / 32 * 32;
    const int fd = open(name, O_CREAT | O_TRUNC | O_WRONLY, 0666);
    const bool ok = fd >= 0 && write(fd, head, used) == (ssize_t)used && !ftruncate(fd, (off_t)(used + rows * (width / 32 * 34)));
    if (fd >= 0) close(fd);
    return ok ? 0 : 1;
}

static bool finished(const char *folder, const char *name) {
    char from[1200], to[1200];
    snprintf(from, sizeof from, "%s/%s.part", folder, name);
    snprintf(to, sizeof to, "%s/%s", folder, name);
    return !rename(from, to);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "-table")) return table(argv[2]);
    if (argc != 4) { fprintf(stderr, "fake_model HEAD.gguf BYTES FOLDER | -table FILE\n"); return 2; }
    struct stat st;
    char why[VY_PACK_WHY] = "";
    const int fd = open(argv[1], O_RDONLY);
    uint8_t *head = fd >= 0 && !fstat(fd, &st) ? malloc((size_t)st.st_size) : NULL;
    if (!head || read(fd, head, (size_t)st.st_size) != (ssize_t)st.st_size) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    close(fd);
    const struct vy_pack_how how = {.kind = VY_PACK_EXPERTS, .file_bytes = strtoull(argv[2], NULL, 10)};
    struct vy_pack_about about;
    if (vy_pack_look(head, (size_t)st.st_size, how.file_bytes, &about, why) != 1) { printf("refused: %s\n", why); return 3; }
    struct vy_pack *pack = vy_pack_open(argv[3], &how, why);
    if (!pack || !vy_pack_bytes(pack, head, (size_t)st.st_size)) { printf("failed: %s\n", pack ? vy_pack_why(pack) : why); return 1; }
    if (!vy_pack_close(pack, VY_PACK_LATER) || !finished(argv[3], "part-000") || !finished(argv[3], "model.gguf")) { printf("failed: the files\n"); return 1; }
    printf("%.2f GiB, %.2f of it experts\n", (double)(about.rest + about.experts) / (1 << 30), (double)about.experts / (1 << 30));
    free(head);
    return 0;
}
