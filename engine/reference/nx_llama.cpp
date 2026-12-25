/* llama.cpp as a job of the lab title: the reference the engine is measured
 * against, with the same prompt, steps and output as nx_engine.c's bench.
 *
 *   llama-bench -m MODEL [-p PROMPT.txt] [-s 32,512,2048] [-n TOKENS] [-r RUNS]
 *               [-c CTX] [-ctk TYPE] [-ctv TYPE] [-b UBATCH] [-t THREADS]
 *               [-logits DIR] [-warm]
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "ggml.h"
#include "llama.h"

/* ggml-vulkan calls these by name. Mesa's common ones dispatch through the
 * object, as PS5LM's ps5/app/main.cpp does it (GPL-3.0). */
extern "C" {
PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *name);
PFN_vkVoidFunction vk_common_GetDeviceProcAddr(VkDevice device, const char *name);
void vk_common_GetPhysicalDeviceFeatures2(VkPhysicalDevice device, VkPhysicalDeviceFeatures2 *features);
void vk_common_CmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy *regions);

PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char *name) { return vk_icdGetInstanceProcAddr(instance, name); }
PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice device, const char *name) { return vk_common_GetDeviceProcAddr(device, name); }
void vkGetPhysicalDeviceFeatures2(VkPhysicalDevice device, VkPhysicalDeviceFeatures2 *features) {
    vk_common_GetPhysicalDeviceFeatures2(device, features);
}
void vkCmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy *regions) {
    vk_common_CmdCopyBuffer(cmd, src, dst, n, regions);
}

size_t sceKernelGetDirectMemorySize(void);
int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment, int64_t *address, size_t *size);
int nx_engine_job(int argc, char **argv);
}

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double free_gib() {
    int64_t at = 0;
    size_t size = 0;
    if (sceKernelAvailableDirectMemorySize(0, (int64_t)sceKernelGetDirectMemorySize(), 1u << 16, &at, &size)) return -1;
    return size / 1073741824.0;
}

static bool save(const std::string &dir, const char *what, int size, const void *data, size_t bytes) {
    std::string path = dir + "/" + what + "-" + std::to_string(size) + ".bin";
    FILE *f = fopen(path.c_str(), "wb");
    bool ok = f && fwrite(data, 1, bytes, f) == bytes;
    if (f && fclose(f)) ok = false;
    if (!ok) printf("FAIL writing %s\n", path.c_str());
    return ok;
}

static ggml_type type_of(const char *name) {
    for (ggml_type t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0})
        if (!strcmp(name, ggml_type_name(t))) return t;
    printf("FAIL cache types are f16, q8_0 and q4_0\n");
    return GGML_TYPE_COUNT;
}

struct bench_state {
    llama_context *ctx;
    const llama_vocab *vocab;
    std::vector<llama_token> prompt;
    std::string logits_dir;
    int tokens, batch;
};

/* The engine's bench leaves EOS out too, so every run has the same length. */
static int best(const float *logits, int n, int eos) {
    int top = -1;
    for (int i = 0; i < n; i++) if (i != eos && (top < 0 || logits[i] > logits[top])) top = i;
    return top;
}

static int run(bench_state &b, int size, int number) {
    const int vocab = llama_vocab_n_tokens(b.vocab), eos = llama_vocab_eos(b.vocab);
    llama_memory_clear(llama_get_memory(b.ctx), true);
    llama_synchronize(b.ctx);
    double t0 = now();
    for (int at = 0; at < size; at += b.batch) {
        int n = std::min(b.batch, size - at);
        if (llama_decode(b.ctx, llama_batch_get_one(b.prompt.data() + at, n))) { printf("FAIL prefill of %d\n", size); return 1; }
    }
    const float *logits = llama_get_logits_ith(b.ctx, -1);
    if (!logits) { printf("FAIL no logits\n"); return 1; }
    llama_token token = best(logits, vocab, eos);
    double first = now();
    for (int i = 0; i < vocab; i++)
        if (!std::isfinite(logits[i])) { printf("FAIL logit %d is not finite after %d tokens\n", i, size); return 1; }
    if (!b.logits_dir.empty() && number == 0 && !save(b.logits_dir, "logits", size, logits, vocab * sizeof *logits)) return 1;

    std::vector<double> itl;
    std::vector<int32_t> ids;
    double begin = now(), last = begin;
    for (int i = 0; i < b.tokens; i++) {
        ids.push_back(token);
        if (llama_decode(b.ctx, llama_batch_get_one(&token, 1))) { printf("FAIL decode at %d\n", size + i); return 1; }
        token = best(llama_get_logits_ith(b.ctx, -1), vocab, eos);
        double t = now();
        itl.push_back((t - last) * 1e3);
        last = t;
    }
    if (number < 0) return 0;
    if (!b.logits_dir.empty() && number == 0 && !save(b.logits_dir, "tokens", size, ids.data(), ids.size() * sizeof ids[0])) return 1;
    std::sort(itl.begin(), itl.end());
    const size_t n = itl.size();
    printf("{\"prompt\":%d,\"run\":%d,\"pp_tps\":%.2f,\"ttft_ms\":%.2f,\"tokens\":%d,\"tg_tps\":%.2f,\"steps\":%zu,"
           "\"step_ms_p50\":%.3f,\"step_ms_p95\":%.3f,\"step_ms_p99\":%.3f,\"step_ms_max\":%.3f,\"free_gib\":%.3f}\n",
           size, number, size / (first - t0), (first - t0) * 1e3, b.tokens, b.tokens / (last - begin), n,
           itl[n / 2], itl[n * 95 / 100], itl[n * 99 / 100], itl[n - 1], free_gib());
    return 0;
}

static int bench(int argc, char **argv) {
    std::string model_path, prompt_path = "/app0/prompt.txt";
    std::vector<int> sizes = {32, 512, 2048};
    int runs = 1, ctx_size = 0, ubatch = 512, threads = 8;
    bool warm = false;
    ggml_type ctk = GGML_TYPE_Q8_0, ctv = GGML_TYPE_Q8_0;
    bench_state b{};
    b.tokens = 128;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-warm") { warm = true; continue; }
        const char *v = i + 1 < argc ? argv[++i] : nullptr;
        if (!v) { printf("FAIL %s needs a value\n", a.c_str()); return 2; }
        if (a == "-m") model_path = v;
        else if (a == "-p") prompt_path = v;
        else if (a == "-logits") b.logits_dir = v;
        else if (a == "-n") b.tokens = atoi(v);
        else if (a == "-r") runs = atoi(v);
        else if (a == "-c") ctx_size = atoi(v);
        else if (a == "-b") ubatch = atoi(v);
        else if (a == "-t") threads = atoi(v);
        else if (a == "-ctk") ctk = type_of(v);
        else if (a == "-ctv") ctv = type_of(v);
        else if (a == "-s") {
            sizes.clear();
            for (char *s = (char *)v; *s;) { sizes.push_back((int)strtol(s, &s, 10)); if (*s) s++; }
        } else { printf("FAIL unknown option %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || sizes.empty() || b.tokens < 1 || runs < 1 || ubatch < 1 || ctk == GGML_TYPE_COUNT || ctv == GGML_TYPE_COUNT) {
        printf("FAIL llama-bench needs -m MODEL and valid options\n");
        return 2;
    }
    for (int s : sizes) if (s < 1) { printf("FAIL bad size\n"); return 2; }
    ctx_size = std::max(ctx_size, *std::max_element(sizes.begin(), sizes.end()) + b.tokens + 17);

    llama_log_set([](ggml_log_level level, const char *text, void *) { if (level >= GGML_LOG_LEVEL_INFO) fputs(text, stderr); }, nullptr);
    llama_backend_init();
    double before = free_gib(), t0 = now();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_NONE; /* the app's -lm none; a mapped model freezes the console */
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { printf("FAIL opening the model\n"); return 1; }
    double opened = now();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ctx_size;
    cp.n_batch = cp.n_ubatch = (uint32_t)ubatch;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = ctk;
    cp.type_v = ctv;
    b.ctx = llama_init_from_model(model, cp);
    if (!b.ctx) { printf("FAIL creating a context of %d tokens\n", ctx_size); return 1; }
    b.vocab = llama_model_get_vocab(model);
    b.batch = ubatch;
    char desc[128] = "";
    llama_model_desc(model, desc, sizeof desc);
    printf("{\"model\":\"%s\",\"backend\":\"llama.cpp\",\"ctx\":%d,\"ctk\":\"%s\",\"ctv\":\"%s\",\"ubatch\":%d,\"load_s\":%.2f,"
           "\"session_s\":%.2f,\"free_gib_before\":%.3f,\"free_gib_after\":%.3f}\n",
           desc, ctx_size, ggml_type_name(ctk), ggml_type_name(ctv), ubatch, opened - t0, now() - opened, before, free_gib());

    std::string text;
    FILE *f = fopen(prompt_path.c_str(), "rb");
    if (!f) { printf("FAIL opening %s\n", prompt_path.c_str()); return 1; }
    std::vector<char> buf(65536);
    for (size_t n; (n = fread(buf.data(), 1, buf.size(), f)) > 0;) text.append(buf.data(), n);
    fclose(f);
    b.prompt.resize(text.size() + 8);
    int n = llama_tokenize(b.vocab, text.data(), (int32_t)text.size(), b.prompt.data(), (int32_t)b.prompt.size(), false, false);
    if (n < 1) { printf("FAIL tokenizing the prompt\n"); return 1; }
    b.prompt.resize(n);
    if (!b.logits_dir.empty() && !save(b.logits_dir, "prompt", n, b.prompt.data(), n * sizeof b.prompt[0])) return 1;
    for (int size : sizes) {
        if (size > n) { printf("FAIL the prompt has only %d tokens\n", n); return 1; }
        /* The first run compiles pipelines and touches memory for the first time. */
        if (warm && run(b, size, -1)) return 1;
        for (int k = 0; k < runs; k++) if (run(b, size, k)) return 1;
    }
    llama_free(b.ctx);
    llama_model_free(model);
    return 0;
}

int nx_engine_job(int argc, char **argv) {
    if (strcmp(argv[0], "llama-bench")) { printf("unknown job %s\n", argv[0]); return 2; }
    try {
        return bench(argc, argv);
    } catch (const std::exception &e) {
        printf("FAIL %s\n", e.what());
        return 1;
    }
}
