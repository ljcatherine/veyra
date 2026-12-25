/* The engine lab: a PS5 title without a screen that runs jobs sent over FTP.
 *
 * It reads /data/nexus-engine/job.txt (NAME=VALUE lines for the environment,
 * then one line of arguments), runs it, and writes job.log and status beside
 * it. A file named quit ends the title. It never exits by itself: a title that
 * returns from main is a crash to the console, so it leaves through LoadExec.
 *
 * Jobs here measure the console: caps, gpu, sync, cpu, io <file>, apr <file>. The engine
 * adds its own through nx_engine_job(); the title starts afresh after each of
 * those, so none inherits memory or a lost device from the one before.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

#include "../ps5/nx_apr.h"
#include "nx_vk.h"
#include "probe_shaders.h"

int sceSystemServiceHideSplashScreen(void);
int sceSystemServiceLoadExec(const char *path, const char *const *args);
int sceKernelUsleep(unsigned microseconds);
size_t sceKernelGetDirectMemorySize(void);
int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment, int64_t *address, size_t *size);
int sceKernelDebugOutText(int channel, const char *text);

/* The engine replaces this one. */
__attribute__((weak)) int nx_engine_job(int argc, char **argv) {
    (void)argc;
    printf("unknown job %s\n", argv[0]);
    return -1;
}
/* The end of an engine job, also for its fatal errors on any thread. */
_Noreturn void nx_exit(int code);

#define DIR_LAB "/data/nexus-engine"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ Vulkan */

static struct {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    VkCommandPool pool;
    VkDescriptorPool sets;
    VkQueryPool queries;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem;
    double tick_ns;
} g;

struct buf { VkBuffer b; VkDeviceMemory m; void *p; uint64_t bytes; };
struct pipe { VkShaderModule s; VkDescriptorSetLayout l; VkPipelineLayout pl; VkPipeline p; VkDescriptorSet set; };

#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) { \
    printf("FAIL %s: %d (line %d)\n", #call, r_, __LINE__); return -1; } } while (0)

static int vk_open(void) {
    if (g.device) return 0;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK(vkCreateInstance(&ici, NULL, &g.instance));
    uint32_t n = 1;
    VkResult rc = vkEnumeratePhysicalDevices(g.instance, &n, &g.physical);
    if ((rc != VK_SUCCESS && rc != VK_INCOMPLETE) || n == 0) { printf("FAIL no device (%d)\n", rc); return -1; }
    vkGetPhysicalDeviceProperties(g.physical, &g.props);
    vkGetPhysicalDeviceMemoryProperties(g.physical, &g.mem);
    g.tick_ns = g.props.limits.timestampPeriod;
    float prio = 1;
    VkDeviceQueueCreateInfo q = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .shaderFloat16 = VK_TRUE};
    VkDeviceCreateInfo d = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f12, .queueCreateInfoCount = 1, .pQueueCreateInfos = &q};
    VK(vkCreateDevice(g.physical, &d, NULL, &g.device));
    vkGetDeviceQueue(g.device, 0, 0, &g.queue);
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VK(vkCreateCommandPool(g.device, &cp, NULL, &g.pool));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 32, .poolSizeCount = 1, .pPoolSizes = &ps};
    VK(vkCreateDescriptorPool(g.device, &dp, NULL, &g.sets));
    VkQueryPoolCreateInfo qp = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    VK(vkCreateQueryPool(g.device, &qp, NULL, &g.queries));
    return 0;
}

static int buf_make(struct buf *b, uint64_t bytes, uint32_t type) {
    memset(b, 0, sizeof *b);
    b->bytes = bytes;
    VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VK(vkCreateBuffer(g.device, &ci, NULL, &b->b));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.device, b->b, &req);
    if (type == UINT32_MAX)
        for (type = 0; !(req.memoryTypeBits >> type & 1) ||
                       !(g.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); type++) ;
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type};
    VK(vkAllocateMemory(g.device, &ai, NULL, &b->m));
    VK(vkBindBufferMemory(g.device, b->b, b->m, 0));
    if (g.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        VK(vkMapMemory(g.device, b->m, 0, VK_WHOLE_SIZE, 0, &b->p));
    return 0;
}

static void buf_free(struct buf *b) {
    vkDestroyBuffer(g.device, b->b, NULL);
    vkFreeMemory(g.device, b->m, NULL);
}

static int pipe_make(struct pipe *p, const uint32_t *code, size_t bytes, uint32_t wave, struct buf *src, struct buf *dst) {
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
    VK(vkCreateShaderModule(g.device, &sm, NULL, &p->s));
    VkDescriptorSetLayoutBinding lb[2];
    for (uint32_t i = 0; i < 2; i++)
        lb[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = lb};
    VK(vkCreateDescriptorSetLayout(g.device, &dl, NULL, &p->l));
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &p->l,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    VK(vkCreatePipelineLayout(g.device, &pl, NULL, &p->pl));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = wave};
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = p->pl,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = wave ? &rs : NULL,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p->s, .pName = "main"}};
    VK(vkCreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &ci, NULL, &p->p));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g.sets, .descriptorSetCount = 1, .pSetLayouts = &p->l};
    VK(vkAllocateDescriptorSets(g.device, &sa, &p->set));
    VkDescriptorBufferInfo bi[2] = {{src->b, 0, VK_WHOLE_SIZE}, {dst->b, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2];
    for (uint32_t i = 0; i < 2; i++)
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->set, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(g.device, 2, w, 0, NULL);
    return 0;
}

/* Records `count` dispatches (with a barrier after each if asked), submits and
 * waits. Returns GPU nanoseconds, and the CPU's view of the parts. */
struct took { double gpu, record, submit, wait; };
static int run(struct pipe *p, uint32_t groups, uint32_t loops, uint32_t count, bool barrier, bool spin, struct took *t) {
    static VkCommandBuffer cb;
    static VkFence fence;
    if (!cb) {
        VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g.pool, .commandBufferCount = 1};
        VK(vkAllocateCommandBuffers(g.device, &ca, &cb));
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(g.device, &fi, NULL, &fence));
    }
    double t0 = now();
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, g.queries, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &p->set, 0, NULL);
    uint32_t push[2] = {loops, 997};
    vkCmdPushConstants(cb, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, push);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.queries, 0);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    for (uint32_t i = 0; i < count; i++) {
        vkCmdDispatch(cb, groups, 1, 1);
        if (barrier)
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.queries, 1);
    VK(vkEndCommandBuffer(cb));
    double t1 = now();
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
    VK(vkQueueSubmit(g.queue, 1, &si, fence));
    double t2 = now();
    if (spin) while (vkGetFenceStatus(g.device, fence) == VK_NOT_READY) _mm_pause();
    VK(vkWaitForFences(g.device, 1, &fence, VK_TRUE, UINT64_MAX));
    double t3 = now();
    VK(vkResetFences(g.device, 1, &fence));
    uint64_t q[2] = {0};
    VK(vkGetQueryPoolResults(g.device, g.queries, 0, 2, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    *t = (struct took){(q[1] - q[0]) * g.tick_ns, (t1 - t0) * 1e9, (t2 - t1) * 1e9, (t3 - t2) * 1e9};
    return 0;
}

/* -------------------------------------------------------------------- jobs */

static int job_caps(void) {
    size_t pool = sceKernelGetDirectMemorySize(), avail = 0;
    int64_t at = 0;
    sceKernelAvailableDirectMemorySize(0, (int64_t)pool, 2 << 20, &at, &avail);
    printf("direct memory: %.3f GiB, largest free block %.3f GiB\n", pool / 1073741824.0, avail / 1073741824.0);
    printf("cpus online: %ld, page size %ld\n", sysconf(_SC_NPROCESSORS_ONLN), sysconf(_SC_PAGESIZE));
    if (vk_open()) return -1;
    VkPhysicalDeviceSubgroupSizeControlProperties ssc = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceShaderIntegerDotProductProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, .pNext = &ssc};
    VkPhysicalDeviceMaintenance3Properties m3 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, .pNext = &idp};
    VkPhysicalDeviceSubgroupProperties sg = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, .pNext = &m3};
    VkPhysicalDeviceDriverProperties dr = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, .pNext = &sg};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &dr};
    vkGetPhysicalDeviceProperties2(g.physical, &p2);
    const VkPhysicalDeviceLimits *l = &p2.properties.limits;
    printf("device: %s, vendor 0x%04x device 0x%04x type %d, api %u.%u.%u\n", p2.properties.deviceName, p2.properties.vendorID,
           p2.properties.deviceID, p2.properties.deviceType, VK_API_VERSION_MAJOR(p2.properties.apiVersion),
           VK_API_VERSION_MINOR(p2.properties.apiVersion), VK_API_VERSION_PATCH(p2.properties.apiVersion));
    printf("driver: %s %s\n", dr.driverName, dr.driverInfo);
    printf("subgroup: default %u, range %u-%u, ops 0x%x\n", sg.subgroupSize, ssc.minSubgroupSize, ssc.maxSubgroupSize, sg.supportedOperations);
    printf("limits: ssbo range %u, allocation %llu, shared memory %u, push %u, ssbo align %llu, workgroup %u, bindings %u\n",
           l->maxStorageBufferRange, (unsigned long long)m3.maxMemoryAllocationSize, l->maxComputeSharedMemorySize, l->maxPushConstantsSize,
           (unsigned long long)l->minStorageBufferOffsetAlignment, l->maxComputeWorkGroupInvocations, l->maxPerStageDescriptorStorageBuffers);
    printf("int dot accelerated: 8bit signed %u, 4x8 packed signed %u, mixed %u, accumulate %u\n", idp.integerDotProduct8BitSignedAccelerated,
           idp.integerDotProduct4x8BitPackedSignedAccelerated, idp.integerDotProduct4x8BitPackedMixedSignednessAccelerated,
           idp.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated);
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceFeatures2(g.physical, &f2);
    printf("features: f64 %u i64 %u i16 %u f16 %u i8 %u ssbo16 %u ssbo8 %u bda %u intdot %u sgsize %u fullsg %u timeline %u maint4 %u\n",
           f2.features.shaderFloat64, f2.features.shaderInt64, f2.features.shaderInt16, f12.shaderFloat16, f12.shaderInt8,
           f11.storageBuffer16BitAccess, f12.storageBuffer8BitAccess, f12.bufferDeviceAddress, f13.shaderIntegerDotProduct,
           f13.subgroupSizeControl, f13.computeFullSubgroups, f12.timelineSemaphore, f13.maintenance4);
    uint32_t n = 8;
    VkQueueFamilyProperties qf[8];
    vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &n, qf);
    for (uint32_t i = 0; i < n; i++)
        printf("queue family %u: flags 0x%x count %u timestamp bits %u\n", i, qf[i].queueFlags, qf[i].queueCount, qf[i].timestampValidBits);
    for (uint32_t i = 0; i < g.mem.memoryHeapCount; i++)
        printf("heap %u: %.3f GiB flags 0x%x\n", i, g.mem.memoryHeaps[i].size / 1073741824.0, g.mem.memoryHeaps[i].flags);
    for (uint32_t i = 0; i < g.mem.memoryTypeCount; i++)
        printf("memory type %u: heap %u flags 0x%x\n", i, g.mem.memoryTypes[i].heapIndex, g.mem.memoryTypes[i].propertyFlags);
    n = 0;
    vkEnumerateDeviceExtensionProperties(g.physical, NULL, &n, NULL);
    VkExtensionProperties *e = calloc(n, sizeof *e);
    vkEnumerateDeviceExtensionProperties(g.physical, NULL, &n, e);
    printf("extensions (%u):", n);
    for (uint32_t i = 0; i < n; i++) printf(" %s", e[i].extensionName + 3);
    printf("\n");
    free(e);
    return 0;
}

static int job_gpu(void) {
    if (vk_open()) return -1;
    struct buf src, dst;
    if (buf_make(&src, 2ull << 30, UINT32_MAX) || buf_make(&dst, 1 << 20, UINT32_MAX)) return -1;
    if (src.p) memset(src.p, 1, src.bytes);
    static const struct { const char *name; const uint32_t *code; size_t bytes; uint32_t groups, loops; double work; const char *unit; } T[] = {
        {"read 2 GiB", nx_probe_read, sizeof nx_probe_read, 32768, 0, 2147483648.0, "GB/s"},
        {"fma fp32", nx_probe_fma32, sizeof nx_probe_fma32, 4096, 4096, 4096.0 * 64 * 4096 * 32 * 2, "GFLOPS"},
        {"fma fp16", nx_probe_fma16, sizeof nx_probe_fma16, 4096, 4096, 4096.0 * 64 * 4096 * 32 * 2, "GFLOPS"},
    };
    for (unsigned i = 0; i < 3; i++) for (uint32_t wave = 32; wave <= 64; wave *= 2) {
        struct pipe p;
        if (pipe_make(&p, T[i].code, T[i].bytes, wave, &src, &dst)) return -1;
        double best = 1e30, sum = 0;
        for (int k = 0; k < 9; k++) {
            struct took t;
            if (run(&p, T[i].groups, T[i].loops, 1, false, true, &t)) return -1;
            if (k == 0) continue;
            sum += t.gpu;
            if (t.gpu < best) best = t.gpu;
        }
        printf("%-12s wave%u: best %.1f %s, mean %.1f (%.2f ms)\n", T[i].name, wave, T[i].work / best, T[i].unit, T[i].work / (sum / 8), best / 1e6);
    }
    buf_free(&src);
    buf_free(&dst);
    return 0;
}

static int by_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int job_sync(void) {
    if (vk_open()) return -1;
    struct buf dst;
    struct pipe tiny, fma;
    if (buf_make(&dst, 1 << 20, UINT32_MAX) || pipe_make(&tiny, nx_probe_tiny, sizeof nx_probe_tiny, 32, &dst, &dst) ||
        pipe_make(&fma, nx_probe_fma32, sizeof nx_probe_fma32, 32, &dst, &dst)) return -1;
    static const uint32_t counts[] = {1, 16, 256, 2048};
    for (unsigned c = 0; c < 4; c++) for (int barrier = 0; barrier < 2; barrier++) {
        struct took t, s = {0};
        int reps = counts[c] > 256 ? 20 : 100;
        for (int k = 0; k < reps + 5; k++) {
            if (run(&tiny, 1, 0, counts[c], barrier, true, &t)) return -1;
            if (k >= 5) s.gpu += t.gpu, s.record += t.record, s.submit += t.submit, s.wait += t.wait;
        }
        double n = (double)reps * counts[c];
        printf("%4u dispatches %s: gpu %.3f us each, record %.3f us each, submit %.1f us, wait %.1f us\n", counts[c],
               barrier ? "+ barrier " : "no barrier", s.gpu / n / 1e3, s.record / n / 1e3, s.submit / reps / 1e3, s.wait / reps / 1e3);
    }
    /* A GPU job of a few milliseconds, as a decode step is: how late does each
     * way of waiting notice the end? */
    for (uint32_t loops = 2048; loops <= 16384; loops *= 2) for (int spin = 0; spin < 2; spin++) {
        double late[60], gpu = 0;
        for (int k = 0; k < 60; k++) {
            struct took t;
            if (run(&fma, 4096, loops, 1, false, spin, &t)) return -1;
            late[k] = (t.submit + t.wait - t.gpu) / 1e3;
            gpu += t.gpu / 60;
        }
        qsort(late, 60, sizeof *late, by_double);
        printf("%.2f ms job, %s: overhead p50 %.0f us, p95 %.0f us\n", gpu / 1e6, spin ? "spin on status " : "vkWaitForFences", late[30], late[57]);
    }
    buf_free(&dst);
    return 0;
}

struct work { void *dst; const void *src; size_t bytes; int op; uint64_t out; int fd; off_t off; size_t chunk; };
static void *work_main(void *arg) {
    struct work *w = arg;
    if (w->op == 0) {
        __m256i s = _mm256_setzero_si256();
        const __m256i *p = w->src;
        for (size_t i = 0; i < w->bytes / 32; i += 4)
            s = _mm256_xor_si256(s, _mm256_xor_si256(_mm256_xor_si256(p[i], p[i + 1]), _mm256_xor_si256(p[i + 2], p[i + 3])));
        w->out = (uint64_t)_mm256_extract_epi64(s, 0);
    } else if (w->op == 1) {
        __m256i v = _mm256_set1_epi32(7);
        for (size_t i = 0; i < w->bytes; i += 32) _mm256_stream_si256((__m256i *)((char *)w->dst + i), v);
        _mm_sfence();
    } else if (w->op == 2) {
        memcpy(w->dst, w->src, w->bytes);
    } else {
        size_t done = 0;
        while (done < w->bytes) {
            size_t n = w->bytes - done < w->chunk ? w->bytes - done : w->chunk;
            ssize_t r = pread(w->fd, (char *)w->dst + done, n, w->off + (off_t)done);
            if (r <= 0) { w->out = (uint64_t)errno + 1; break; }
            done += (size_t)r;
        }
    }
    return NULL;
}

static double fan_out(struct work *proto, int threads) {
    struct work w[16];
    pthread_t id[16];
    size_t part = proto->bytes / (size_t)threads & ~(size_t)0x1fffff;
    double t0 = now();
    for (int i = 0; i < threads; i++) {
        w[i] = *proto;
        w[i].bytes = part;
        w[i].dst = (char *)proto->dst + (size_t)i * part;
        w[i].src = (const char *)proto->src + (size_t)i * part;
        w[i].off = proto->off + (off_t)((size_t)i * part);
        w[i].out = 0;
        pthread_create(&id[i], NULL, work_main, &w[i]);
    }
    for (int i = 0; i < threads; i++) pthread_join(id[i], NULL);
    double t = now() - t0;
    proto->out = 0;
    for (int i = 0; i < threads; i++) proto->out |= w[i].out;
    return (double)part * threads / t / 1e9;
}

static int job_cpu(void) {
    if (vk_open()) return -1;
    const size_t bytes = 512u << 20;
    void *heap = malloc(bytes + 4096);
    if (!heap) return -1;
    heap = (void *)(((uintptr_t)heap + 4095) & ~(uintptr_t)4095);
    memset(heap, 1, bytes);
    static const char *const ops[] = {"read", "stream write", "memcpy to it"};
    static const int threads[] = {1, 2, 4, 8, 12};
    for (uint32_t type = 0; type <= g.mem.memoryTypeCount; type++) {
        struct buf b = {0};
        void *p = heap;
        if (type < g.mem.memoryTypeCount) {
            if (!(g.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            if (buf_make(&b, bytes, type)) continue;
            p = b.p;
        }
        for (int op = 0; op < 3; op++) {
            if (type == g.mem.memoryTypeCount) printf("heap  %-13s:", ops[op]);
            else printf("type%u %-13s:", type, ops[op]);
            for (int k = 0; k < 5; k++) {
                /* Copying the heap onto itself would measure nothing. */
                struct work w = {.dst = p, .src = op == 2 ? heap : p, .bytes = bytes, .op = op};
                printf(" %dT %.1f", threads[k], fan_out(&w, threads[k]));
            }
            printf(" GB/s\n");
        }
        if (b.b) buf_free(&b);
    }
    return 0;
}

static int job_io(const char *path) {
    if (vk_open()) return -1;
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) { printf("FAIL open %s: %s\n", path, strerror(errno)); return -1; }
    int direct = open(path, O_RDONLY | O_DIRECT);
    printf("file %.2f GB, O_DIRECT open: %s\n", st.st_size / 1e9, direct < 0 ? strerror(errno) : "yes");
    const size_t bytes = 384u << 20;
    struct buf b;
    if (buf_make(&b, bytes, UINT32_MAX)) return -1;
    void *heap = NULL;
    if (posix_memalign(&heap, 2 << 20, bytes)) return -1;
    /* Every run reads a part of the file no earlier run touched. */
    off_t off = 64 << 20;
    static const struct { size_t chunk; int threads; } runs[] = {
        {128 << 10, 1}, {1 << 20, 1}, {4 << 20, 1}, {16 << 20, 1}, {1 << 20, 4}, {4 << 20, 4}, {4 << 20, 8}, {16 << 20, 8}};
    for (int mode = 0; mode < 3; mode++) for (unsigned i = 0; i < 8; i++) {
        if (mode == 1 && direct < 0) continue;
        if (off + (off_t)bytes > st.st_size) off = 1 << 20;
        struct work w = {.dst = mode == 2 ? heap : b.p, .bytes = bytes, .op = 3, .fd = mode == 1 ? direct : fd, .off = off, .chunk = runs[i].chunk};
        double r = fan_out(&w, runs[i].threads);
        printf("%-22s %5zu KiB x %d threads: %.3f GB/s%s\n", mode == 0 ? "pread to GPU memory" : mode == 1 ? "O_DIRECT to GPU memory" : "pread to heap",
               runs[i].chunk >> 10, runs[i].threads, r, w.out ? " (ERROR)" : "");
        if (w.out) printf("  errno %llu\n", (unsigned long long)w.out - 1);
        off += (off_t)bytes;
    }
    /* Never mmap the file here: a mapped 12 GB model used up the system's memory
     * on 14.40, left this title asleep in a page fault that cannot be killed, and
     * froze the shell until the console was restarted (2026-12-25). */
    buf_free(&b);
    free(heap);
    close(fd);
    if (direct >= 0) close(direct);
    return 0;
}

/* The storage DMA into the driver's GPU memory: that it works, which addresses
 * it takes, and how fast it is. */
static int job_apr(const char *path) {
    if (vk_open()) return -1;
    struct stat st;
    uint32_t file;
    int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st)) { printf("FAIL open %s: %s\n", path, strerror(errno)); return -1; }
    if (!nx_apr_open(path, (uint64_t)st.st_size, &file)) { printf("FAIL nx_apr_open: %s\n", nx_apr_error()); return -1; }
    const size_t bytes = 512u << 20, check = 8u << 20;
    struct buf b;
    if (buf_make(&b, bytes, UINT32_MAX)) return -1;
    uint8_t *w = nx_apr_window(b.p, bytes), *want = malloc(check);
    printf("GPU buffer at %p, DMA window at %p (%s)\n", b.p, (void *)w, w ? "ok" : nx_apr_error());
    if (!w || !want) return -1;

    static const uint32_t shift[] = {0, 16384, 4096, 512, 256, 64, 32, 4};
    for (unsigned i = 0; i < sizeof shift / sizeof *shift; i++) {
        const off_t at = (off_t)(100 + i * 16) << 20;
        memset(b.p, 0xa5, check + 65536);
        bool ok = nx_apr_read(file, w + shift[i], check, (uint64_t)at);
        bool same = ok && pread(fd, want, check, at) == (ssize_t)check && !memcmp((uint8_t *)b.p + shift[i], want, check);
        bool tight = ok && ((uint8_t *)b.p)[shift[i] + check] == 0xa5 && (!shift[i] || ((uint8_t *)b.p)[shift[i] - 1] == 0xa5);
        printf("8 MiB to an address %% 64 KiB = %5u: %s, data %s, neighbours %s%s%s\n", shift[i], ok ? "read" : "refused",
               same ? "right" : "WRONG", tight ? "untouched" : "CHANGED", ok ? "" : ": ", ok ? "" : nx_apr_error());
    }

    static const struct { uint32_t chunk_kb, batch, depth; } runs[] = {
        {64, 16, 4}, {256, 8, 4}, {1024, 4, 4}, {4096, 1, 1}, {4096, 1, 4}, {4096, 4, 1}, {4096, 4, 2}, {4096, 4, 4}, {4096, 8, 8}, {4096, 4, 4}};
    /* Every run reads a part of the file no earlier run touched. */
    off_t off = (off_t)1 << 30;
    for (unsigned i = 0; i < sizeof runs / sizeof *runs; i++) {
        if (off + (off_t)bytes > st.st_size) off = (off_t)512 << 20;
        nx_apr_tune(runs[i].chunk_kb << 10, runs[i].batch, runs[i].depth);
        double t = now();
        bool ok = nx_apr_read(file, w, bytes, (uint64_t)off);
        t = now() - t;
        printf("DMA %4u KiB x %2u reads x %u submissions: %.3f GB/s%s%s\n", runs[i].chunk_kb, runs[i].batch, runs[i].depth,
               bytes / t / 1e9, ok ? "" : " FAILED ", ok ? "" : nx_apr_error());
        if (!ok) break;
        off += (off_t)bytes;
    }
    /* The same memory through read() at the window's address. */
    errno = 0;
    ssize_t n = pread(fd, w, 1 << 20, 0);
    printf("pread to the window: %zd%s%s\n", n, n < 0 ? " " : "", n < 0 ? strerror(errno) : "");
    nx_apr_close();
    buf_free(&b);
    free(want);
    close(fd);
    return 0;
}

/* ------------------------------------------------------------------ driver */

_Noreturn static void leave(const char *path) {
    fflush(NULL);
    sceKernelUsleep(200000);
    sceSystemServiceLoadExec(path, NULL);
    for (;;) sceKernelUsleep(1000000);
}

static void status(const char *format, ...) {
    char text[256];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof text, format, a);
    va_end(a);
    FILE *f = fopen(DIR_LAB "/status", "w");
    if (f) { fprintf(f, "%s\n", text); fclose(f); }
    char line[300];
    snprintf(line, sizeof line, "[nexus-lab] %s\n", text);
    sceKernelDebugOutText(0, line);
}

/* Leaves when asked, even in the middle of a job. */
static void *quit_main(void *arg) {
    (void)arg;
    for (;;) {
        sceKernelUsleep(500000);
        if (access(DIR_LAB "/quit", F_OK)) continue;
        unlink(DIR_LAB "/quit");
        status("quit");
        leave("exit");
    }
    return NULL;
}

static char job_name[64];
static double job_start;

static void job_done(int rc) {
    printf("== %s: rc %d in %.2f s\n", job_name, rc, now() - job_start);
    fflush(NULL);
    status("done rc %d", rc);
}

_Noreturn void nx_exit(int code) {
    static int ended;
    if (__atomic_exchange_n(&ended, 1, __ATOMIC_ACQ_REL)) for (;;) sceKernelUsleep(1000000);
    job_done(code);
    leave("/app0/eboot.bin");
}

struct engine_args { int argc; char **argv; };

static void *engine_main(void *arg) {
    struct engine_args *a = arg;
    nx_exit(nx_engine_job(a->argc, a->argv));
}

/* The engine keeps large tables on the stack, more than a title's first thread has. */
static int engine_job(int argc, char **argv) {
    struct engine_args a = {argc, argv};
    pthread_attr_t attr;
    pthread_t id;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 32u << 20);
    int rc = pthread_create(&id, &attr, engine_main, &a);
    if (rc) { printf("FAIL engine thread: %s\n", strerror(rc)); return -1; }
    pthread_join(id, NULL);
    return -1; /* not reached: engine_main leaves the title */
}

static int job(int argc, char **argv) {
    if (!strcmp(argv[0], "caps")) return job_caps();
    if (!strcmp(argv[0], "gpu")) return job_gpu();
    if (!strcmp(argv[0], "sync")) return job_sync();
    if (!strcmp(argv[0], "cpu")) return job_cpu();
    if (!strcmp(argv[0], "io") && argc > 1) return job_io(argv[1]);
    if (!strcmp(argv[0], "apr") && argc > 1) return job_apr(argv[1]);
    return engine_job(argc, argv);
}

/* A finished job's status stays until the next job: the title may have just
 * restarted, and whoever sent the job may not have read it yet. */
static bool finished(void) {
    char text[8] = "";
    FILE *f = fopen(DIR_LAB "/status", "r");
    if (!f) return false;
    bool got = fgets(text, sizeof text, f) != NULL;
    fclose(f);
    return got && !strncmp(text, "done", 4);
}

int main(void) {
    mkdir(DIR_LAB, 0777);
    sceSystemServiceHideSplashScreen();
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("HOME", DIR_LAB, 0);
    setenv("MESA_SHADER_CACHE_DIR", DIR_LAB "/shader-cache", 0);
    pthread_t quit;
    pthread_create(&quit, NULL, quit_main, NULL);
    if (!finished()) status("idle");
    for (;;) {
        sceKernelUsleep(250000);
        FILE *f = fopen(DIR_LAB "/job.txt", "r");
        if (!f) continue;
        static char line[4096];
        char *argv[64];
        int argc = 0;
        while (fgets(line, sizeof line, f)) {
            line[strcspn(line, "\r\n")] = 0;
            char *eq = strchr(line, '='), *sp = strchr(line, ' ');
            if (eq && (!sp || eq < sp)) { *eq = 0; setenv(line, eq + 1, 1); continue; }
            for (char *s = strtok(line, " "); s && argc < 63; s = strtok(NULL, " ")) argv[argc++] = s;
            break;
        }
        fclose(f);
        unlink(DIR_LAB "/job.txt");
        argv[argc] = NULL;
        if (argc == 0) continue;
        snprintf(job_name, sizeof job_name, "%s", argv[0]);
        job_start = now();
        status("running %s", job_name); /* before the log: a new log with an old "done" would look finished */
        if (freopen(DIR_LAB "/job.log", "w", stdout)) setvbuf(stdout, NULL, _IOLBF, 0);
        if (freopen(DIR_LAB "/job.log", "a", stderr)) setvbuf(stderr, NULL, _IONBF, 0);
        job_done(job(argc, argv));
    }
}
