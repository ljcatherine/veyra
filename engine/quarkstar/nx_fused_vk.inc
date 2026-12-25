/* Kernels that do the work of several of Quarkstar's small ones, for
 * q36_vulkan.c, which includes this file. A token has more than a thousand
 * dispatches that each wait for the one before, so fewer of them is the gain.
 * SPDX-License-Identifier: GPL-3.0-or-later */

static q36_vk_kernel nx_hc_in = Q36_VK_KERNEL("vulkan/nx_hc_in.spv", 4, 8, 12), nx_hc_out = Q36_VK_KERNEL("vulkan/nx_hc_out.spv", 5, 4, 20), nx_q8_down[8];

static void nx_fused_free(void) {
    q36_vk_kernel_destroy(&nx_hc_in);
    q36_vk_kernel_destroy(&nx_hc_out);
    for (unsigned i = 0; i < 8; i++) q36_vk_kernel_destroy(&nx_q8_down[i]);
}

/* A hyper-connection: norm, down to 260, and up again, for rows of 65536 bytes.
 * NX_HC=1 replaces only the four small steps of single rows and gives the same bits.
 * NX_HC=2, the default, also has a faster product for the matrix down. It adds in another
 * order, so generated and checked rows use it together. Gives 0 if the
 * hyper-connection is not of the kind these kernels know. */
int q36_gpu_nx_hc(const struct nx_hc *h, const void *map, uint64_t size, uint32_t tokens) {
    const char *setting = getenv("NX_HC");
    const int level = setting ? atoi(setting) : 2;
    if (level < 1 || !tokens || tokens > (level == 1 ? 1u : 16u) || !q36_vk.ink_tiled || q36_vk.subgroup_size != 64) return 0;
    const uint64_t last = (uint64_t)(tokens - 1) * 65536;
    if (!q36_gpu_tensor_range_ok(h->residual, last, 32768) || !q36_gpu_tensor_range_ok(h->normalized, last, 32768) ||
        !q36_gpu_tensor_range_ok(h->packed, last, 9216) || !q36_gpu_tensor_range_ok(h->low, last, 260 * 4) ||
        !q36_gpu_tensor_range_ok(h->out, last, 8192) || !q36_gpu_tensor_range_ok(h->inject, last, 16)) return 0;
    const q36_gpu_tensor *norm = q36_vk_cached_range(map, size, h->norm, 32768), *down = q36_vk_cached_range(map, size, h->down, 260 * 8704);
    const q36_gpu_tensor *up = q36_vk_cached_range(map, size, h->up, 8192 * 272);
    if (!norm || !down || !up || down->qwen4_q8_packed || !up->qwen4_q8_packed) return 0;
    const q36_gpu_tensor *in[4] = {h->residual, norm, h->normalized, h->packed}, *mix[5] = {up, h->low, h->out, h->normalized, h->inject};
    const uint32_t strides[2] = {16384, 16384}, inject = 1;
    pthread_mutex_lock(&q36_vk_mu);
    nx_hc_in.wave = nx_hc_out.wave = 64;
    int ok = q36_vk_run_unlocked("nx_hc_in", &nx_hc_in, in, strides, sizeof strides, 4, tokens, 1);
    if (level == 1) {
        const q36_gpu_tensor *b[3] = {down, h->packed, h->low};
        const uint32_t p[4] = {8192, 260, 8704, 260};
        ok = ok && q36_vk_run_unlocked("nx_hc_down", &q36_vk.qwen4_q8_decode[4], b, p, sizeof p, 260, 1, 1);
    } else for (uint32_t first = 0; ok && first < tokens; first += 8) {
        const uint32_t n = tokens - first < 8 ? tokens - first : 8, p[5] = {8192, 260, 8704, 16384, 16384};
        q36_vk_kernel *k = &nx_q8_down[n - 1];
        if (!k->path) *k = Q36_VK_KERNEL("vulkan/nx_q8_down.spv", 3, 20, 4), k->tokens = n, k->wave = 64;
        const q36_gpu_tensor x = {.owner = h->packed, .offset = (uint64_t)first * 65536, .bytes = h->packed->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor y = {.owner = h->low, .offset = (uint64_t)first * 65536, .bytes = h->low->bytes - (uint64_t)first * 65536};
        const q36_gpu_tensor *b[3] = {down, &x, &y};
        ok = q36_vk_run_unlocked("nx_hc_down", k, b, p, sizeof p, 260, 1, 1);
    }
    ok = ok && q36_vk_run_unlocked("nx_hc_out", &nx_hc_out, mix, &inject, 4, 128, tokens, 1);
    pthread_mutex_unlock(&q36_vk_mu);
    return ok;
}
