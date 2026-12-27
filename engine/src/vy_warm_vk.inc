/* Every pipeline a model can ask for, made before the experts take the memory,
 * for q36_vulkan.c, which includes this file.
 *
 * Compiling needs a lot of memory for a moment, and not all of it comes back.
 * Which kernels run depends on the rows of a prompt's last piece,
 * its place and the drafts, so any message could be the first to need some.
 * vulkan/vy_kernels.txt has them all, for every type of weights: path,
 * bindings, push constants, the constant 0 ("-" for none) and the wave size, a
 * line for each. They are made and destroyed at once: afterwards the driver's
 * cache on the drive has them, and a first use only reads. The list comes from
 * this engine itself, run with a driver that computes nothing
 * (engine/tests/layouts). A kernel it lacks is noted in the driver's folder, and
 * made with the others from the next start on.
 * SPDX-License-Identifier: GPL-3.0-or-later */

enum { VY_WARM_MOST = 1024, VY_WARM_THREADS = 6, VY_WARM_STACK = 8 << 20 };
#define VY_WARM_NOTES "veyra-more-kernels"

static struct {
    q36_vk_kernel *kernel;
    char (*path)[80];
    uint32_t count, listed; /* the first come from the list, the rest from the notes */
    uint32_t next, failed;
    uint64_t since; /* while they are being made */
    bool ready;
} vy_warm;
static pthread_mutex_t vy_warm_mu = PTHREAD_MUTEX_INITIALIZER;

static bool vy_warm_has(const char *path, uint32_t constant, uint32_t wave) {
    for (uint32_t i = 0; i < vy_warm.count; i++)
        if (vy_warm.kernel[i].tokens == constant && vy_warm.kernel[i].wave == wave && !strcmp(vy_warm.kernel[i].path, path)) return true;
    return false;
}

static bool vy_warm_add(const char *path, uint32_t bindings, uint32_t push, uint32_t constant, uint32_t wave) {
    if (vy_warm.count == VY_WARM_MOST || strlen(path) >= sizeof *vy_warm.path || bindings > 16 || push > 256 ||
        (wave && wave != 32 && wave != 64)) return false;
    if (vy_warm_has(path, constant, wave)) return true;
    q36_vk_kernel k = Q36_VK_KERNEL(strcpy(vy_warm.path[vy_warm.count], path), bindings, push, 0);
    k.tokens = constant, k.wave = wave;
    vy_warm.kernel[vy_warm.count++] = k;
    return true;
}

/* Notes a kernel that the list lacks. wave is what the driver got, by the rules of q36_vk_kernel_init. */
static void vy_warm_check(const q36_vk_kernel *k, uint32_t wave) {
    char name[512];
    if (!vy_warm.ready) return;
    pthread_mutex_lock(&vy_warm_mu);
    if (!vy_warm_has(k->path, k->tokens, wave) && vy_warm_add(k->path, k->bindings, k->push_bytes, k->tokens, wave)) {
        fprintf(stderr, "veyra: vulkan/vy_kernels.txt lacks %s %u %u\n", k->path, k->tokens, wave);
        FILE *f = vy_cache_file(name, sizeof name, VY_WARM_NOTES) ? fopen(name, "a") : NULL;
        if (f) {
            fprintf(f, "%s %u %u %u %u\n", k->path, k->bindings, k->push_bytes, k->tokens, wave);
            fclose(f);
        }
    }
    pthread_mutex_unlock(&vy_warm_mu);
}

/* A kernel of the notes that cannot be made is one of an earlier build. */
static void *vy_warm_main(void *arg) {
    for (uint32_t i; (i = __atomic_fetch_add(&vy_warm.next, 1, __ATOMIC_RELAXED)) < vy_warm.count;) {
        q36_vk_kernel k = vy_warm.kernel[i];
        if (!q36_vk_kernel_init(&k) && i < vy_warm.listed) __atomic_fetch_add(&vy_warm.failed, 1, __ATOMIC_RELAXED);
        q36_vk_kernel_destroy(&k);
    }
    return arg;
}

static void vy_warm_free(void) {
    free(vy_warm.kernel), free(vy_warm.path);
    memset(&vy_warm, 0, sizeof vy_warm);
}

static bool vy_warm_read(const char *name) {
    char line[160], path[80], constant[24], more;
    FILE *f = fopen(name, "r");
    bool ok = f != NULL;
    while (ok && fgets(line, sizeof line, f)) {
        unsigned bindings, push, wave;
        if (line[0] == '#') continue;
        ok = sscanf(line, "%79s %u %u %23s %u %c", path, &bindings, &push, constant, &wave, &more) == 5 &&
             vy_warm_add(path, bindings, push, constant[0] == '-' ? 0 : (uint32_t)strtoul(constant, NULL, 10), wave);
    }
    if (f) fclose(f);
    return ok;
}

uint32_t q36_gpu_vy_warming(uint32_t *made) {
    const uint64_t since = __atomic_load_n(&vy_warm.since, __ATOMIC_ACQUIRE);
    const uint32_t next = __atomic_load_n(&vy_warm.next, __ATOMIC_RELAXED), count = vy_warm.count;
    *made = next < count ? next : count;
    return since && q36_vk_now_ns() - since > 1500000000ull ? count : 0;
}

/* False if there is no list, or the driver keeps no cache: then nobody knows
 * what later steps will compile. */
bool q36_gpu_vy_warm(void) {
    char name[PATH_MAX + 64], notes[512];
    const char *setting = getenv("VEYRA_WARM");
    int threads = setting ? atoi(setting) : VY_WARM_THREADS;
    if (vy_warm.ready) return true;
    if (threads < 1) return false;
    if (!vy_cache_file(notes, sizeof notes, VY_WARM_NOTES)) {
        fprintf(stderr, "veyra: no shader cache, kernels are made when they are needed\n");
        return false;
    }
    snprintf(name, sizeof name, "%s/vulkan/vy_kernels.txt", q36_vk.shader_root);
    const uint64_t begin = q36_vk_now_ns();
    pthread_mutex_lock(&q36_vk_mu);
    vy_warm.kernel = calloc(VY_WARM_MOST, sizeof *vy_warm.kernel);
    vy_warm.path = calloc(VY_WARM_MOST, sizeof *vy_warm.path);
    bool ok = vy_warm.kernel && vy_warm.path && vy_warm_read(name) && vy_warm.count;
    vy_warm.listed = vy_warm.count;
    if (ok && !access(notes, F_OK) && !vy_warm_read(notes)) remove(notes); /* what could be read of it stays */
    if (threads > VY_WARM_THREADS) threads = VY_WARM_THREADS;
    __atomic_store_n(&vy_warm.since, begin, __ATOMIC_RELEASE);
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
    __atomic_store_n(&vy_warm.since, 0, __ATOMIC_RELEASE);
    free(stacks);
    vy_warm.ready = ok = ok && !vy_warm.failed;
    const double took = (q36_vk_now_ns() - begin) * 1e-9;
    q36_vk_arena_small = took > 2;
    if (took > 2) { /* compiled, not read: the compiler's memory is for the model now, and the last results are still on their way to the drive */
        nanosleep(&(struct timespec){.tv_nsec = 500000000}, NULL);
        vy_give_back();
    }
    if (ok) fprintf(stderr, "veyra: %u kernels made with %d threads in %.2f s\n", vy_warm.count, started ? started : 1, took);
    else {
        fprintf(stderr, "veyra: %s is missing or damaged, or %u of its kernels cannot be made\n", name, vy_warm.failed);
        vy_warm_free();
    }
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
