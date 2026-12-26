/* Every pipeline a model can ask for, made before the experts take the memory,
 * for q36_vulkan.c, which includes this file.
 *
 * Compiling needs a lot of memory for a moment, and the heap does not give all
 * of it back. Which kernels run depends on the rows of a prompt's last piece,
 * its place and the drafts, so any message could be the first to need some.
 * vulkan/vy_kernels-MODEL.txt has them all: path, bindings, push constants,
 * the constant 0 ("-" for none) and the wave size, a line for each. They are
 * made and destroyed at once: afterwards the driver's cache on the drive has
 * them, and a first use only reads. The list comes from this engine itself,
 * run on a PC with a driver that computes nothing.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { VY_WARM_MOST = 1024, VY_WARM_THREADS = 6, VY_WARM_STACK = 8 << 20 };

static struct {
    q36_vk_kernel *kernel;
    char (*path)[80];
    uint32_t count, next, failed, model;
    bool ready;
} vy_warm;

/* Says so when the list lacks a kernel: then it has to be made again. */
static void vy_warm_check(const q36_vk_kernel *k) {
    if (!vy_warm.ready) return;
    for (uint32_t i = 0; i < vy_warm.count; i++)
        if (vy_warm.kernel[i].tokens == k->tokens && !strcmp(vy_warm.kernel[i].path, k->path)) return;
    fprintf(stderr, "veyra: vulkan/vy_kernels-%08x.txt lacks %s %u\n", vy_warm.model, k->path, k->tokens);
}

static void *vy_warm_main(void *arg) {
    for (uint32_t i; (i = __atomic_fetch_add(&vy_warm.next, 1, __ATOMIC_RELAXED)) < vy_warm.count;) {
        q36_vk_kernel k = vy_warm.kernel[i];
        if (!q36_vk_kernel_init(&k)) __atomic_fetch_add(&vy_warm.failed, 1, __ATOMIC_RELAXED);
        q36_vk_kernel_destroy(&k);
    }
    return arg;
}

static void vy_warm_free(void) {
    free(vy_warm.kernel), free(vy_warm.path);
    memset(&vy_warm, 0, sizeof vy_warm);
}

static bool vy_warm_read(FILE *f) {
    vy_warm.kernel = calloc(VY_WARM_MOST, sizeof *vy_warm.kernel);
    vy_warm.path = calloc(VY_WARM_MOST, sizeof *vy_warm.path);
    if (!vy_warm.kernel || !vy_warm.path) return false;
    char line[160], constant[24], more;
    while (fgets(line, sizeof line, f)) {
        unsigned bindings, push, wave;
        char *path = vy_warm.path[vy_warm.count];
        if (line[0] == '#') continue;
        if (vy_warm.count == VY_WARM_MOST || sscanf(line, "%79s %u %u %23s %u %c", path, &bindings, &push, constant, &wave, &more) != 5 ||
            strchr(constant, ',') || bindings > 16 || push > 256 || (wave && wave != 32 && wave != 64)) return false;
        vy_warm.kernel[vy_warm.count] = Q36_VK_KERNEL(path, bindings, push, 0);
        vy_warm.kernel[vy_warm.count].tokens = constant[0] == '-' ? 0 : (uint32_t)strtoul(constant, NULL, 10);
        vy_warm.kernel[vy_warm.count++].wave = wave;
    }
    return vy_warm.count > 0;
}

/* model names the list. False if there is none, or the driver keeps no cache:
 * then nobody knows what later steps will compile. */
bool q36_gpu_vy_warm(uint32_t model) {
    char name[PATH_MAX + 64];
    const char *setting = getenv("VEYRA_WARM");
    int threads = setting ? atoi(setting) : VY_WARM_THREADS;
    if (vy_warm.ready && vy_warm.model == model) return true;
    vy_warm_free();
    if (threads < 1) return false;
    snprintf(name, sizeof name, "%s/vulkan/vy_kernels-%08x.txt", q36_vk.shader_root, model);
    FILE *f = vy_kernels_kept() ? fopen(name, "r") : NULL;
    if (!f) {
        fprintf(stderr, "veyra: no %s, or no shader cache\n", name);
        return false;
    }
    const uint64_t begin = q36_vk_now_ns();
    pthread_mutex_lock(&q36_vk_mu);
    vy_warm.model = model;
    bool ok = vy_warm_read(f);
    fclose(f);
    if (threads > VY_WARM_THREADS) threads = VY_WARM_THREADS;
    /* Stacks of our own: the system never gives back those it makes. */
    void *stacks = NULL;
    pthread_t id[VY_WARM_THREADS];
    int started = 0;
    if (ok && threads > 1 && !posix_memalign(&stacks, 1 << 14, (size_t)threads * VY_WARM_STACK))
        for (; started < threads; started++) {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            const int error = pthread_attr_setstack(&attr, (uint8_t *)stacks + (size_t)started * VY_WARM_STACK, VY_WARM_STACK) ||
                              pthread_create(&id[started], &attr, vy_warm_main, NULL);
            pthread_attr_destroy(&attr);
            if (error) break;
        }
    if (ok && !started) vy_warm_main(NULL);
    for (int i = 0; i < started; i++) pthread_join(id[i], NULL);
    free(stacks);
    vy_warm.ready = ok = ok && !vy_warm.failed;
    if (ok) fprintf(stderr, "veyra: %u kernels made with %d threads in %.2f s\n", vy_warm.count, started ? started : 1, (q36_vk_now_ns() - begin) * 1e-9);
    else {
        fprintf(stderr, "veyra: %s is damaged, or %u of its kernels cannot be made\n", name, vy_warm.failed);
        vy_warm_free();
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
