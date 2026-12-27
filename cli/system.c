/* veyra models and veyra doctor: what is on this computer, and where Veyra looks for things.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cli.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef _WIN32
#include <windows.h>
#define SEPARATOR ';'
#else
#define SEPARATOR ':'
#endif
#ifndef Q36_NO_GPU
#include "vy_vk.h"
#endif
#include "veyra_version.h"

/* ----------------------------------------------------------------- places */

static const char *env(const char *name) {
    const char *value = getenv(name);
    return value && *value ? value : NULL;
}

void home_path(char out[PATH_ROOM], const char *name) {
    const char *own = env("VEYRA_HOME"), *base;
    if (own) snprintf(out, PATH_ROOM, "%s/%s", own, name);
#ifdef _WIN32
    else if ((base = env("APPDATA"))) snprintf(out, PATH_ROOM, "%s\\Veyra\\%s", base, name);
#else
    else if ((base = env("XDG_CONFIG_HOME"))) snprintf(out, PATH_ROOM, "%s/veyra/%s", base, name);
    else if ((base = env("HOME"))) snprintf(out, PATH_ROOM, "%s/.config/veyra/%s", base, name);
#endif
    else snprintf(out, PATH_ROOM, "%s", name);
}

bool models_folder(int i, char out[PATH_ROOM]) {
    const char *list = env("VEYRA_MODELS"), *base;
    if (list) {
        while (i-- > 0) { list = strchr(list, SEPARATOR); if (!list) return false; list++; }
        const char *end = strchr(list, SEPARATOR);
        snprintf(out, PATH_ROOM, "%.*s", end ? (int)(end - list) : (int)strlen(list), list);
        return out[0] != '\0';
    }
    if (i > 0) return false;
#ifdef _WIN32
    if ((base = env("LOCALAPPDATA"))) snprintf(out, PATH_ROOM, "%s\\Veyra\\models", base);
#else
    if ((base = env("XDG_DATA_HOME"))) snprintf(out, PATH_ROOM, "%s/veyra/models", base);
    else if ((base = env("HOME"))) snprintf(out, PATH_ROOM, "%s/.local/share/veyra/models", base);
#endif
    else snprintf(out, PATH_ROOM, "models");
    return true;
}

static bool exists(const char *path) {
    struct stat st;
    return !stat(path, &st);
}

static void program_folder(char out[PATH_ROOM]) {
    out[0] = '\0';
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, out, PATH_ROOM);
#else
    ssize_t n = readlink("/proc/self/exe", out, PATH_ROOM - 1);
#endif
    if (n <= 0 || (size_t)n >= PATH_ROOM) { snprintf(out, PATH_ROOM, "."); return; }
    out[n] = '\0';
    char *end = out;
    for (char *p = out; *p; p++) if (*p == '/' || *p == '\\') end = p;
    *end = '\0';
}

bool find_kernels(char out[PATH_ROOM]) {
    static const char *const places[] = {"", "/../share/veyra", "/../engine", "/../../engine"};
    char folder[PATH_ROOM - 64], file[PATH_ROOM + 64];
    const char *named = env("VEYRA_SHADER_ROOT");
    if (named) {
        snprintf(out, PATH_ROOM, "%s", named);
        snprintf(file, sizeof file, "%s/vulkan/top2.spv", out);
        return exists(file);
    }
    program_folder(out);
    snprintf(folder, sizeof folder, "%.*s", (int)sizeof folder - 1, out);
    for (size_t i = 0; i < sizeof places / sizeof *places; i++) {
        snprintf(out, PATH_ROOM, "%s%s", folder, places[i]);
        snprintf(file, sizeof file, "%s/vulkan/top2.spv", out);
        if (exists(file)) return true;
    }
    snprintf(out, PATH_ROOM, "%s/vulkan", folder);
    return false;
}

/* ----------------------------------------------------------------- models */

/* table: only the n-gram rows of a Qwen4, a file beside the model. paged: a folder that veyra job pack made. */
struct model { char path[PATH_ROOM], name[256], arch[64]; uint64_t bytes; int parts, type; bool table, paged; };
struct models { struct model *v; int n, room; };

static bool ends_with(const char *s, const char *end) {
    const size_t n = strlen(s), m = strlen(end);
    return n >= m && !strcmp(s + n - m, end);
}

static bool get(FILE *f, void *out, size_t bytes) { return fread(out, 1, bytes, f) == bytes; }

/* Reads or skips one value of a GGUF header. text: where to put a string, number: a small integer. */
static bool gguf_value(FILE *f, uint32_t type, char *text, size_t room, int *number, int depth) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) {
        uint64_t n;
        if (!get(f, &n, 8) || n > 1u << 28) return false;
        if (!text) return !fseek(f, (long)n, SEEK_CUR);
        const size_t keep = n < room ? (size_t)n : room - 1;
        if (!get(f, text, keep)) return false;
        text[keep] = '\0';
        return !fseek(f, (long)(n - keep), SEEK_CUR);
    }
    if (type == 9 && depth < 3) {
        uint32_t of;
        uint64_t n;
        if (!get(f, &of, 4) || !get(f, &n, 8) || n > 1u << 28) return false;
        if (of < 13 && size[of]) return !fseek(f, (long)(n * size[of]), SEEK_CUR);
        while (n--) if (!gguf_value(f, of, NULL, 0, NULL, depth + 1)) return false;
        return true;
    }
    if (type >= 13 || !size[type]) return false;
    uint8_t raw[8] = {0};
    if (!get(f, raw, size[type])) return false;
    if (number && size[type] == 4) *number = (int)(raw[0] | raw[1] << 8 | raw[2] << 16 | (uint32_t)raw[3] << 24);
    return true;
}

/* The architecture and the kind of file, from the first entries of the header. */
static bool read_header(struct model *m) {
    FILE *f = fopen(m->path, "rb");
    uint32_t magic = 0, version = 0;
    uint64_t tensors = 0, pairs = 0;
    m->type = -1;
    bool ok = f && get(f, &magic, 4) && magic == 0x46554747u && get(f, &version, 4) && get(f, &tensors, 8) && get(f, &pairs, 8);
    const bool gguf = ok;
    for (uint64_t i = 0; ok && i < pairs && (!m->arch[0] || m->type < 0); i++) {
        char key[128];
        uint32_t type;
        ok = gguf_value(f, 8, key, sizeof key, NULL, 0) && get(f, &type, 4) &&
            gguf_value(f, type, strcmp(key, "general.architecture") ? NULL : m->arch, sizeof m->arch,
                       strcmp(key, "general.file_type") ? NULL : &m->type, 0);
    }
    if (f) fclose(f);
    return gguf;
}

static const char *type_name(int type) {
    static const struct { int type; const char *name; } names[] = {
        {0, "F32"}, {1, "F16"}, {7, "Q8_0"}, {10, "Q2_K"}, {11, "Q3_K_S"}, {12, "Q3_K_M"}, {13, "Q3_K_L"}, {14, "Q4_K_S"}, {15, "Q4_K_M"},
        {16, "Q5_K_S"}, {17, "Q5_K_M"}, {18, "Q6_K"}, {19, "IQ2_XXS"}, {20, "IQ2_XS"}, {21, "Q2_K_S"}, {22, "IQ3_XS"}, {23, "IQ3_XXS"},
        {24, "IQ1_S"}, {25, "IQ4_NL"}, {26, "IQ3_S"}, {27, "IQ3_M"}, {28, "IQ2_S"}, {29, "IQ2_M"}, {30, "IQ4_XS"}, {31, "IQ1_M"}, {32, "BF16"}};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) if (names[i].type == type) return names[i].name;
    return "";
}

/* The families engine/src has a plan for: see model_validate_config() in q36.c. */
static const char *family(const char *arch) {
    static const struct { const char *arch, *name; } known[] = {{"qwen4exp", "Qwen4 35B A3B"}, {"qwen35moe", "Qwen 3.6 35B A3B"},
        {"qwen35", "Qwen 3.8 27B"}, {"muse-glimmer", "Muse Glimmer 1.5 30B"}, {"inkling2_loop", "Inkling 2 Mini"}};
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) if (!strcmp(known[i].arch, arch)) return known[i].name;
    return NULL;
}

static bool contains(const char *s, const char *part) {
    const size_t n = strlen(part);
    for (; strlen(s) >= n; s++) {
        size_t i = 0;
        while (i < n && tolower((unsigned char)s[i]) == tolower((unsigned char)part[i])) i++;
        if (i == n) return true;
    }
    return false;
}

static void append(struct models *all, const struct model *m) {
    if (all->n == all->room) {
        all->room = all->room ? all->room * 2 : 16;
        struct model *more = realloc(all->v, (size_t)all->room * sizeof *more);
        if (!more) { fprintf(stderr, "veyra: out of memory\n"); exit(1); }
        all->v = more;
    }
    all->v[all->n++] = *m;
}

/* The bytes in part-000, part-001 ... of a folder, 0 if there are none. */
static uint64_t bytes_in_parts(const char *folder, int length) {
    uint64_t bytes = 0;
    char piece[PATH_ROOM + 32];
    struct stat st;
    for (int part = 0; part < 1000; part++) {
        snprintf(piece, sizeof piece, "%.*s/part-%03d", length, folder, part);
        if (stat(piece, &st)) break;
        bytes += (uint64_t)st.st_size;
    }
    return bytes;
}

/* The folder a file lies in, and its length. */
static size_t folder_of(const char *path, char out[PATH_ROOM]) {
    const char *end = path;
    for (const char *p = path; *p; p++) if (*p == '/' || *p == '\\') end = p;
    snprintf(out, PATH_ROOM, "%.*s", end > path ? (int)(end - path) : 1, end > path ? path : ".");
    return strlen(out);
}

/* A table of n-grams that veyra job pack or the PS5 cut in pieces. */
static void add_table(struct models *all, const char *folder, const char *name) {
    struct model m = {.parts = 1, .table = true, .bytes = bytes_in_parts(folder, (int)strlen(folder))};
    if (snprintf(m.path, sizeof m.path, "%s/part-000", folder) >= (int)sizeof m.path || !read_header(&m)) return;
    snprintf(m.path, sizeof m.path, "%s", folder), snprintf(m.name, sizeof m.name, "%s", name);
    append(all, &m);
}

static void add_model(struct models *all, const char *path) {
    const char *name = path;
    for (const char *p = path; *p; p++) if (*p == '/' || *p == '\\') name = p + 1;
    struct model m = {.parts = 1};
    snprintf(m.path, sizeof m.path, "%s", path);
    snprintf(m.name, sizeof m.name, "%.*s", (int)strlen(name) - 5, name);
    int part = 0, parts = 0;
    const size_t n = strlen(m.name);
    if (n > 15 && sscanf(m.name + n - 15, "-%5d-of-%5d", &part, &parts) == 2) {
        if (part != 1) return; /* the first piece stands for all */
        m.parts = parts, m.name[n - 15] = '\0';
    }
    const char *slash = path + (name - path);
    for (part = 1; part <= m.parts; part++) {
        char piece[PATH_ROOM + 32];
        struct stat st;
        if (m.parts == 1) snprintf(piece, sizeof piece, "%s", path);
        else snprintf(piece, sizeof piece, "%.*s%s-%05d-of-%05d.gguf", (int)(slash - path), path, m.name, part, m.parts);
        if (!stat(piece, &st)) m.bytes += (uint64_t)st.st_size;
    }
    if (!read_header(&m)) return;
    m.table = contains(m.name, "ngram");
    if (!strcmp(name, "model.gguf") && slash - path > 1) { /* a pack has the name of its folder, and the experts beside it */
        const uint64_t experts = bytes_in_parts(path, (int)(slash - path) - 1);
        m.bytes += experts, m.paged = experts > 0;
        const char *start = slash - 1;
        while (start > path && start[-1] != '/' && start[-1] != '\\') start--;
        if (m.paged) snprintf(m.name, sizeof m.name, "%.*s", (int)(slash - 1 - start), start);
    }
    append(all, &m);
}

static void scan(struct models *all, const char *folder, int depth) {
    DIR *d = opendir(folder);
    if (!d) return;
    for (struct dirent *e; (e = readdir(d));) {
        char path[PATH_ROOM];
        struct stat st;
        if (e->d_name[0] == '.' || snprintf(path, sizeof path, "%s/%s", folder, e->d_name) >= (int)sizeof path || stat(path, &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (contains(e->d_name, "ngram")) add_table(all, path, e->d_name);
            if (depth < 2) scan(all, path, depth + 1);
        }
        else if (ends_with(path, ".gguf")) add_model(all, path);
    }
    closedir(d);
}

static int by_name(const void *a, const void *b) { return strcmp(((const struct model *)a)->name, ((const struct model *)b)->name); }

static struct models all_models(void) {
    struct models all = {0};
    char folder[PATH_ROOM];
    for (int i = 0; models_folder(i, folder); i++) scan(&all, folder, 0);
    if (all.n) qsort(all.v, (size_t)all.n, sizeof *all.v, by_name);
    return all;
}

static bool usable(const struct model *m) { return !m->table && family(m->arch); }

bool find_model(const char *name, char out[PATH_ROOM]) {
    if (name && exists(name)) {
        char inside[PATH_ROOM + 16];
        snprintf(inside, sizeof inside, "%s/model.gguf", name); /* a pack may be named by its folder */
        if (strlen(inside) < PATH_ROOM && exists(inside)) name = inside;
        snprintf(out, PATH_ROOM, "%s", name);
        return true;
    }
    struct models all = all_models();
    char folder[PATH_ROOM];
    models_folder(0, folder);
    int found = -1, count = 0;
    for (int i = 0; i < all.n; i++) {
        const struct model *m = &all.v[i];
        if (name && !strcmp(m->name, name)) { found = i, count = 1; break; }
        if (name ? !m->table && contains(m->name, name) : usable(m)) found = i, count++;
    }
    if (count == 1) snprintf(out, PATH_ROOM, "%s", all.v[found].path);
    else if (!all.n) fprintf(stderr, "veyra: no models in %s. Copy a .gguf file there, give its path, or name another folder in VEYRA_MODELS\n", folder);
    else if (!count) fprintf(stderr, "veyra: no model %s. veyra models lists what there is\n", name ? name : "that this engine can run");
    else {
        fprintf(stderr, "veyra: %s. Say which one:\n", name ? "more than one model has this in its name" : "there is more than one model");
        for (int i = 0; i < all.n; i++) if (name ? !all.v[i].table && contains(all.v[i].name, name) : usable(&all.v[i])) fprintf(stderr, "  %s\n", all.v[i].name);
    }
    free(all.v);
    return count == 1;
}

/* The n-gram table of a Qwen4: NAME-ngram beside the folder NAME or NAME-experts, else the first that lies beside it or in
 * a models folder. The app on the PS5 chooses in the same way. */
static bool find_table(const char *path, char out[PATH_ROOM]) {
    char folder[PATH_ROOM], file[PATH_ROOM + 32];
    size_t name = folder_of(path, folder);
    if (name > 8 && !strcmp(folder + name - 8, "-experts")) name -= 8;
    snprintf(file, sizeof file, "%.*s-ngram/part-000", (int)name, folder);
    if (exists(file)) { snprintf(out, PATH_ROOM, "%.*s-ngram", (int)name, folder); return true; }
    struct models all = {0};
    scan(&all, folder, 2);
    snprintf(file, sizeof file, "%s/..", folder);
    scan(&all, file, 2);
    for (int i = 0; models_folder(i, file); i++) scan(&all, file, 0);
    int i = 0;
    while (i < all.n && !all.v[i].table) i++;
    const bool found = i < all.n;
    if (found) snprintf(out, PATH_ROOM, "%s", all.v[i].path);
    free(all.v);
    return found;
}

/* A pack runs with its experts from the drive, and a Qwen4 with its n-gram table. */
void use_companions(const char *path) {
    char folder[PATH_ROOM], file[PATH_ROOM + 32];
    const char *end = path + strlen(path);
    folder_of(path, folder);
    snprintf(file, sizeof file, "%s/part-000", folder);
    if (!env("VEYRA_EXPERTS") && ends_with(path, "model.gguf") && (end - path == 10 || end[-11] == '/' || end[-11] == '\\') && exists(file))
        setenv("VEYRA_EXPERTS", folder, 1);
    struct model m = {0};
    snprintf(m.path, sizeof m.path, "%s", path);
    if (!env("Q36_QWEN4_ENGRAM") && read_header(&m) && !strcmp(m.arch, "qwen4exp") && find_table(path, file)) setenv("Q36_QWEN4_ENGRAM", file, 1);
}

int cmd_models(int argc, char **argv) {
    if (argc > 1) {
        puts("Usage: veyra models\n\nLists the .gguf files in the models folders, two folders deep. VEYRA_MODELS names other folders.");
        return strcmp(argv[1], "--help") && strcmp(argv[1], "-h") ? 2 : 0;
    }
    struct models all = all_models();
    char folder[PATH_ROOM];
    for (int i = 0; models_folder(i, folder); i++) printf("%s%s\n", folder, exists(folder) ? "" : " (does not exist yet)");
    if (!all.n) { puts("\nNo models. Copy a .gguf file there, or name other folders in VEYRA_MODELS."); return 1; }
    printf("\n%-48s %9s  %-8s %s\n", "NAME", "SIZE", "TYPE", "ENGINE");
    for (int i = 0; i < all.n; i++) {
        const struct model *m = &all.v[i];
        const char *known = m->table ? "n-gram table for Qwen4" : family(m->arch);
        char table[PATH_ROOM];
        const bool lacks = !m->table && !strcmp(m->arch, "qwen4exp") && !env("Q36_QWEN4_ENGRAM") && !find_table(m->path, table);
        printf("%-48s %5.1f GiB  %-8s %s%s%s\n", m->name, m->bytes / 1073741824.0, type_name(m->type), known ? known : "not supported: ",
               known ? m->paged ? ", experts from the drive" : "" : m->arch[0] ? m->arch : "no architecture", lacks ? ", lacks its n-gram table" : "");
    }
    free(all.v);
    return 0;
}

/* ----------------------------------------------------------------- doctor */

static int problems;
static void line(char mark, const char *what, const char *text) {
    printf(" %c  %-10s %s\n", mark, what, text);
    if (mark == '!') problems++;
}

static void check_processor(void) {
    char name[256] = "x86-64 processor", text[512];
#if defined(__x86_64__)
    unsigned r[12];
    for (unsigned i = 0; i < 3; i++)
        __asm__("cpuid" : "=a"(r[i * 4]), "=b"(r[i * 4 + 1]), "=c"(r[i * 4 + 2]), "=d"(r[i * 4 + 3]) : "a"(0x80000002u + i), "c"(0));
    memcpy(name, r, sizeof r);
    name[sizeof r] = '\0';
    __builtin_cpu_init();
    const bool fits = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    const bool fits = false;
#endif
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    const long threads = (long)info.dwNumberOfProcessors;
    MEMORYSTATUSEX memory = {.dwLength = sizeof memory};
    GlobalMemoryStatusEx(&memory);
    const double total = memory.ullTotalPhys / 1073741824.0, left = memory.ullAvailPhys / 1073741824.0;
#else
    const long threads = sysconf(_SC_NPROCESSORS_ONLN), page = sysconf(_SC_PAGESIZE);
    const double total = (double)sysconf(_SC_PHYS_PAGES) * page / 1073741824.0;
    double left = (double)sysconf(_SC_AVPHYS_PAGES) * page / 1073741824.0;
    FILE *f = fopen("/proc/meminfo", "r"); /* what programs can get, with the file cache given up */
    unsigned long kib;
    for (char s[128]; f && fgets(s, sizeof s, f);) if (sscanf(s, "MemAvailable: %lu", &kib) == 1) left = kib / 1048576.0;
    if (f) fclose(f);
#endif
    char *trimmed = name;
    while (*trimmed == ' ') trimmed++;
    for (size_t n = strlen(trimmed); n && trimmed[n - 1] == ' ';) trimmed[--n] = '\0';
    snprintf(text, sizeof text, "%s, %ld threads%s", trimmed, threads, fits ? "" : ". It lacks AVX2, FMA or F16C, which the engine needs");
    line(fits ? '+' : '!', "processor", text);
    snprintf(text, sizeof text, "%.1f GiB, %.1f GiB free", total, left);
    line('+', "memory", text);
}

#ifndef Q36_NO_GPU
static const char *vendor(uint32_t id) { return id == 0x10de ? "NVIDIA" : id == 0x1002 ? "AMD" : id == 0x8086 ? "Intel" : "other"; }

static bool check_gpu(void) {
    char text[768];
    if (!vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance")) {
        line('!', "graphics", "there is no Vulkan loader. It comes with the driver of the graphics card; on Debian also: apt install libvulkan1 mesa-vulkan-drivers");
        return false;
    }
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "veyra doctor", .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance instance;
    VkPhysicalDevice device[8];
    uint32_t n = 8;
    if (vkCreateInstance(&info, NULL, &instance) || vkEnumeratePhysicalDevices(instance, &n, device) < 0 || !n) {
        line('!', "graphics", "Vulkan finds no graphics card. Is its driver installed?");
        return false;
    }
    bool chosen = false;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        VkPhysicalDeviceFeatures f;
        VkPhysicalDeviceMemoryProperties m;
        vkGetPhysicalDeviceProperties(device[i], &p);
        vkGetPhysicalDeviceFeatures(device[i], &f);
        vkGetPhysicalDeviceMemoryProperties(device[i], &m);
        uint64_t own = 0, shared = 0;
        for (uint32_t k = 0; k < m.memoryTypeCount; k++) {
            const VkMemoryPropertyFlags flags = m.memoryTypes[k].propertyFlags;
            const uint64_t bytes = m.memoryHeaps[m.memoryTypes[k].heapIndex].size;
            if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && bytes > own) own = bytes;
            if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && bytes > shared) shared = bytes;
        }
        /* The same choice as q36_vulkan.c: the first device that has all of this. */
        const bool software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        const bool fits = p.apiVersion >= VK_API_VERSION_1_1 && f.shaderFloat64 && f.shaderInt64;
        snprintf(text, sizeof text, "%s (%s), %.1f GiB%s, Vulkan %u.%u%s%s", p.deviceName, vendor(p.vendorID), own / 1073741824.0,
                 shared * 10 >= own * 9 ? ", all of it open to the processor" : "", VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
                 fits ? chosen ? ", not used" : "" : ". It lacks Vulkan 1.1, 64-bit floats or 64-bit integers, which the engine needs",
                 software ? ". This is a processor that imitates a graphics card: correct, but very slow" : "");
        line(fits && !chosen ? software ? '-' : '+' : '-', "graphics", text);
        chosen |= fits;
    }
    vkDestroyInstance(instance, NULL);
    if (!chosen) line('!', "graphics", "no graphics card can run the engine. veyra run MODEL --cpu works, but slowly");
    return chosen;
}
#endif

int cmd_doctor(int argc, char **argv) {
    if (argc > 1) {
        puts("Usage: veyra doctor\n\nChecks the processor, the memory, the graphics card, the GPU kernels, the settings and the models.\n"
             "The exit status is 0 if the engine can run here.");
        return strcmp(argv[1], "--help") && strcmp(argv[1], "-h") ? 2 : 0;
    }
    char text[PATH_ROOM + 128], path[PATH_ROOM];
    printf("Veyra " VEYRA_VERSION "\n\n");
    check_processor();
#ifdef Q36_NO_GPU
    line('-', "graphics", "this build has no Vulkan: it only runs on the processor, as a reference");
#else
    check_gpu();
    if (find_kernels(path)) line('+', "kernels", path);
    else {
        snprintf(text, sizeof text, "not in %s. They belong beside the program, or in ../share/veyra. VEYRA_SHADER_ROOT names another folder", path);
        line('!', "kernels", text);
    }
#endif
    home_path(path, "veyra.conf");
    const char *named = env("VEYRA_CONFIG");
    snprintf(text, sizeof text, "%s%s", named ? named : path, exists(named ? named : path) ? "" : " (not there: defaults)");
    line(named && !exists(named) ? '!' : '+', "settings", text);
    struct models all = all_models();
    int count = 0;
    for (int i = 0; i < all.n; i++) count += usable(&all.v[i]);
    models_folder(0, path);
    snprintf(text, sizeof text, "%d that the engine can run in %s", count, path);
    line(count ? '+' : '-', "models", text);
    free(all.v);
    printf(problems ? "\n%d problem%s. The lines with ! say what is missing.\n" : "\nReady.\n", problems, problems == 1 ? "" : "s");
    return problems != 0;
}
