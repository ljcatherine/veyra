/* The engine lab: a PS5 title without a screen that runs jobs sent over FTP.
 *
 * It reads /data/veyra/job.txt (NAME=VALUE lines for the environment,
 * then one line of arguments), runs it, and writes job.log and status beside
 * it. A file named quit ends the title. It never exits by itself: a title that
 * returns from main is a crash to the console, so it leaves through LoadExec.
 *
 * Jobs here measure the console: caps, gpu, sync, cpu, event, spin,
 * io <file>, reads <file> <run>..., index <folder> <KiB>,
 * batch <folder> <threads>, stream <folder> <KiB:threads[:b]|mib=|skew=|beside=|times=>..., copy <from> <to> <MiB> <KiB> <how>, df <path>,
 * net <address> <port> <host> <path> <seconds> <KiB:connections>... (plain HTTP).
 * The engine adds its own through vy_engine_job(); the title starts afresh after
 * each of those, so none inherits memory or a lost device from the one before.
 * Jobs named llama-* belong to /app0/llama.bin, the same lab with llama.cpp in
 * place of the engine (engine/reference), which this one starts for them.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

#include "vy_vk.h"
#include "probe_shaders.h"

int sceSystemServiceHideSplashScreen(void);
int sceSystemServiceLoadExec(const char *path, const char *const *args);
int sceKernelUsleep(unsigned microseconds);
size_t sceKernelGetDirectMemorySize(void);
int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment, int64_t *address, size_t *size);
int sceKernelDebugOutText(int channel, const char *text);

/* The engine replaces this one. */
__attribute__((weak)) int vy_engine_job(int argc, char **argv) {
    (void)argc;
    printf("unknown job %s\n", argv[0]);
    return -1;
}
/* The end of an engine job, also for its fatal errors on any thread. */
_Noreturn void vy_exit(int code);

#define DIR_LAB "/data/veyra"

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

#define FAST UINT32_MAX         /* the first device-local type */
#define SHARED (UINT32_MAX - 1) /* the first one the CPU can also map */
static int buf_make(struct buf *b, uint64_t bytes, uint32_t type) {
    memset(b, 0, sizeof *b);
    b->bytes = bytes;
    VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VK(vkCreateBuffer(g.device, &ci, NULL, &b->b));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.device, b->b, &req);
    if (type == FAST || type == SHARED) {
        VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | (type == SHARED ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : 0);
        for (type = 0; type < g.mem.memoryTypeCount; type++)
            if (req.memoryTypeBits >> type & 1 && (g.mem.memoryTypes[type].propertyFlags & need) == need) break;
        if (type == g.mem.memoryTypeCount) { printf("FAIL no memory type for the buffer\n"); return -1; }
    }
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

/* The system functions the title was linked against and did not get: a call of one jumps to address 0. */
struct vy_import { const char *name; const void *volatile at; };
extern const struct vy_import vy_imports[] __attribute__((weak));

static int job_imports(void) {
    int all = 0, missing = 0;
    if (!vy_imports) { printf("FAIL this title has no list of its imports\n"); return -1; }
    for (const struct vy_import *i = vy_imports; i->name; i++, all++)
        if (!i->at) { printf("missing: %s\n", i->name); missing++; }
    printf("%d imports, %d missing\n", all, missing);
    return missing ? -1 : 0;
}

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
    if (buf_make(&src, 2ull << 30, FAST) || buf_make(&dst, 1 << 20, FAST)) return -1;
    if (src.p) memset(src.p, 1, src.bytes);
    static const struct { const char *name; const uint32_t *code; size_t bytes; uint32_t groups, loops; double work; const char *unit; } T[] = {
        {"read 2 GiB", vy_probe_read, sizeof vy_probe_read, 32768, 0, 2147483648.0, "GB/s"},
        {"fma fp32", vy_probe_fma32, sizeof vy_probe_fma32, 4096, 4096, 4096.0 * 64 * 4096 * 32 * 2, "GFLOPS"},
        {"fma fp16", vy_probe_fma16, sizeof vy_probe_fma16, 4096, 4096, 4096.0 * 64 * 4096 * 32 * 2, "GFLOPS"},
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
    if (buf_make(&dst, 1 << 20, FAST) || pipe_make(&tiny, vy_probe_tiny, sizeof vy_probe_tiny, 32, &dst, &dst) ||
        pipe_make(&fma, vy_probe_fma32, sizeof vy_probe_fma32, 32, &dst, &dst)) return -1;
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
    if (buf_make(&b, bytes, FAST)) return -1;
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

/* Can the GPU stop in the middle of a submission until the CPU has answered?
 * It writes a number and sets one event; the CPU checks it, writes the next
 * number and sets the other. That is how experts missing from memory can be
 * loaded without splitting a forward pass into submissions. */
static int job_event(void) {
    enum { N = 200 };
    if (vk_open()) return -1;
    struct buf src, dst;
    struct pipe echo;
    if (buf_make(&src, 1 << 16, SHARED) || buf_make(&dst, 1 << 16, SHARED) ||
        pipe_make(&echo, vy_probe_echo, sizeof vy_probe_echo, 32, &src, &dst)) return -1;
    if (!src.p || !dst.p) { printf("FAIL the buffers are not visible to the CPU\n"); return -1; }
    static VkEvent asked[N], answered[N];
    VkEventCreateInfo ec = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    for (int i = 0; i < N; i++) {
        VK(vkCreateEvent(g.device, &ec, NULL, &asked[i]));
        VK(vkCreateEvent(g.device, &ec, NULL, &answered[i]));
    }
    volatile uint32_t *in = src.p, *out = dst.p;
    static const int delays[] = {-1, 0, 0, 0, 1000, 20000, 100000}; /* -1: barriers only; microseconds of CPU work */
    double plain = 0;
    for (unsigned d = 0; d < sizeof delays / sizeof *delays; d++) {
        const int delay = delays[d], n = delay > 0 ? 20 : N;
        for (int i = 0; i < N; i++) {
            VK(vkResetEvent(g.device, asked[i]));
            VK(vkResetEvent(g.device, answered[i]));
            in[4 * i] = delay < 0 || i == 0 ? 1000u * d + (uint32_t)i : 0;
            out[i] = 0;
        }
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g.pool, .commandBufferCount = 1};
        VkCommandBuffer cb;
        VK(vkAllocateCommandBuffers(g.device, &ai, &cb));
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, g.queries, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, echo.p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, echo.pl, 0, 1, &echo.set, 0, NULL);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g.queries, 0);
        for (int i = 0; i < n; i++) {
            uint32_t push[2] = {(uint32_t)i, 0};
            vkCmdPushConstants(cb, echo.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, push);
            vkCmdDispatch(cb, 1, 1, 1);
            VkMemoryBarrier done = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
            VkMemoryBarrier next = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &done, 0, NULL, 0, NULL);
            if (delay < 0) continue;
            vkCmdSetEvent(cb, asked[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdWaitEvents(cb, 1, &answered[i], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &next, 0, NULL, 0, NULL);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g.queries, 1);
        VK(vkEndCommandBuffer(cb));
        VkFence fence;
        VkFenceCreateInfo fc = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(g.device, &fc, NULL, &fence));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK(vkQueueSubmit(g.queue, 1, &si, fence));
        double gap[N], last = now();
        int stale = 0;
        for (int i = 0; delay >= 0 && i < n; i++) {
            while (vkGetEventStatus(g.device, asked[i]) != VK_EVENT_SET) {
                if (now() - last > 5) { printf("FAIL step %d: the GPU never asked\n", i); return -1; }
                _mm_pause();
            }
            double t = now();
            gap[i] = (t - last) * 1e6;
            if (out[i] != in[4 * i] + 1) stale++;
            if (delay > 0) sceKernelUsleep((unsigned)delay);
            if (i + 1 < n) in[4 * (i + 1)] = 1000u * d + (uint32_t)i + 7;
            last = now();
            VK(vkSetEvent(g.device, answered[i]));
        }
        VK(vkWaitForFences(g.device, 1, &fence, VK_TRUE, 5000000000ull));
        int wrong = 0;
        for (int i = 0; i < n; i++) wrong += out[i] != in[4 * i] + 1;
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(g.device, g.queries, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double each = (double)(ts[1] - ts[0]) * g.tick_ns / n / 1e3;
        if (delay < 0) { plain = each; printf("%d dispatches with barriers: %.2f us each, %d wrong\n", n, each, wrong); }
        else {
            qsort(gap, (size_t)n, sizeof *gap, by_double);
            printf("answered after %6d us: %.2f us each (%.2f us for the question), answer to next question p50 %.1f p95 %.1f max %.1f us, %d stale, %d wrong\n",
                   delay, each, each - plain - delay, gap[n / 2], gap[n * 95 / 100], gap[n - 1], stale, wrong);
        }
        vkDestroyFence(g.device, fence, NULL);
        vkFreeCommandBuffers(g.device, g.pool, 1, &cb);
    }
    for (int i = 0; i < N; i++) { vkDestroyEvent(g.device, asked[i], NULL); vkDestroyEvent(g.device, answered[i], NULL); }
    buf_free(&src);
    buf_free(&dst);
    return 0;
}

/* The same conversation, but the GPU waits inside a shader that reads memory,
 * so its queue is never put to sleep, and the CPU watches the number itself. */
static int job_spin(void) {
    enum { N = 40, ANSWER = 4096, LINES = 16384, FRESH = 4096 };
    if (vk_open()) return -1;
    struct buf src, dst;
    struct pipe echo, spin;
    if (buf_make(&src, 1 << 16, SHARED) || buf_make(&dst, (uint64_t)(LINES + N * FRESH * 32) * 4, SHARED) ||
        pipe_make(&echo, vy_probe_echo, sizeof vy_probe_echo, 32, &src, &dst) ||
        pipe_make(&spin, vy_probe_spin, sizeof vy_probe_spin, 32, &src, &dst)) return -1;
    volatile uint32_t *in = src.p, *out = dst.p;
    static const char *names[] = {"one word", "atomics", "fresh lines"};
    static const int delays[] = {0, 0, 100, 1000};
    for (uint32_t how = 0; how < 3; how++) for (unsigned d = 0; d < sizeof delays / sizeof *delays; d++) {
        memset(dst.p, 0, dst.bytes);
        memset(src.p, 0, src.bytes);
        in[0] = 1000;
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g.pool, .commandBufferCount = 1};
        VkCommandBuffer cb;
        VK(vkAllocateCommandBuffers(g.device, &ai, &cb));
        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, g.queries, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g.queries, 0);
        VkMemoryBarrier both = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        for (uint32_t i = 0; i < N; i++) for (int part = 0; part < 2; part++) {
            struct pipe *p = part ? &spin : &echo;
            uint32_t push[2] = {i, how};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->p);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &p->set, 0, NULL);
            vkCmdPushConstants(cb, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, push);
            vkCmdDispatch(cb, 1, 1, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &both, 0, NULL, 0, NULL);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g.queries, 1);
        VK(vkEndCommandBuffer(cb));
        VkFence fence;
        VkFenceCreateInfo fc = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(g.device, &fc, NULL, &fence));
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        VK(vkQueueSubmit(g.queue, 1, &si, fence));
        double gap[N], last = now();
        for (uint32_t i = 0; i < N; i++) {
            while (!out[i] && now() - last < 3) _mm_pause();
            double t = now();
            gap[i] = (t - last) * 1e6;
            while (delays[d] && (now() - t) * 1e6 < delays[d]) _mm_pause();
            if (i + 1 < N) in[4 * (i + 1)] = 1001 + i;
            _mm_sfence();
            last = now();
            if (how < 2) out[ANSWER + i * 32] = 7 + i;
            else for (uint32_t k = 0; k < FRESH; k++) out[LINES + (i * FRESH + k) * 32] = 7 + i;
            _mm_sfence();
        }
        VK(vkWaitForFences(g.device, 1, &fence, VK_TRUE, 5000000000ull));
        int wrong = 0, gave_up = 0;
        double polls = 0;
        for (uint32_t i = 0; i < N; i++) {
            wrong += out[i] != 1001 + i;
            gave_up += out[2048 + i] != 7 + i;
            polls += out[1024 + i];
        }
        uint64_t ts[2];
        VK(vkGetQueryPoolResults(g.device, g.queries, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double each = (double)(ts[1] - ts[0]) * g.tick_ns / N / 1e3;
        qsort(gap, N, sizeof *gap, by_double);
        printf("%-11s answered after %4d us: %.2f us each, answer to next question p50 %.1f p95 %.1f max %.1f us, %.0f polls, %d gave up, %d wrong\n",
               names[how], delays[d], each, gap[N / 2], gap[N * 95 / 100], gap[N - 1], polls / N, gave_up, wrong);
        vkDestroyFence(g.device, fence, NULL);
        vkFreeCommandBuffers(g.device, g.pool, 1, &cb);
    }
    buf_free(&src);
    buf_free(&dst);
    return 0;
}

/* Does the GPU see what the CPU writes over memory the GPU has read, while
 * the GPU waits inside one command buffer? By memory type and barrier. */
static int job_stale(void) {
    enum { N = 30, ANSWER = 4096, BYTES = 1 << 20 };
    if (vk_open()) return -1;
    struct buf mail, src;
    struct pipe echo, spin, check;
    if (buf_make(&mail, 1 << 16, SHARED) || buf_make(&src, 1 << 16, SHARED)) return -1;
    volatile uint32_t *out = mail.p;
    static const struct { const char *name; VkAccessFlags from, to; VkPipelineStageFlags stage; } how[] = {
        {"shader barrier", VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT},
        {"host barrier", VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT},
        {"full barrier", VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT},
    };
    if (pipe_make(&echo, vy_probe_echo, sizeof vy_probe_echo, 32, &src, &mail) || pipe_make(&spin, vy_probe_spin, sizeof vy_probe_spin, 32, &src, &mail)) return -1;
    for (uint32_t type = 0; type < g.mem.memoryTypeCount; type++) {
        const VkMemoryPropertyFlags flags = g.mem.memoryTypes[type].propertyFlags;
        struct buf data;
        if (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || buf_make(&data, BYTES, type)) continue;
        if (pipe_make(&check, vy_probe_check, sizeof vy_probe_check, 32, &data, &mail)) return -1;
        for (unsigned h = 0; h < sizeof how / sizeof *how; h++) {
            memset(mail.p, 0, mail.bytes);
            memset(data.p, 0, data.bytes);
            VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g.pool, .commandBufferCount = 1};
            VkCommandBuffer cb;
            VK(vkAllocateCommandBuffers(g.device, &ai, &cb));
            VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK(vkBeginCommandBuffer(cb, &bi));
            VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = how[h].from, .dstAccessMask = how[h].to};
            for (uint32_t i = 0; i < N; i++) for (int part = 0; part < 3; part++) {
                struct pipe *p = part == 2 ? &check : part ? &spin : &echo;
                uint32_t push[2] = {i, 0};
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->p);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &p->set, 0, NULL);
                vkCmdPushConstants(cb, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, push);
                vkCmdDispatch(cb, part == 2 ? BYTES / 1024 : 1, 1, 1);
                vkCmdPipelineBarrier(cb, how[h].stage, how[h].stage, 0, 1, &mb, 0, NULL, 0, NULL);
            }
            VK(vkEndCommandBuffer(cb));
            VkFence fence;
            VkFenceCreateInfo fc = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VK(vkCreateFence(g.device, &fc, NULL, &fence));
            VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            VK(vkQueueSubmit(g.queue, 1, &si, fence));
            for (uint32_t i = 0; i < N; i++) {
                const double t = now();
                while (!out[i] && now() - t < 1) _mm_pause();
                uint32_t *d = data.p;
                for (uint32_t k = 0; k < BYTES / 4; k++) d[k] = 1000 + i - (i == 7); /* step 7 is wrong on purpose */
                _mm_sfence();
                out[ANSWER + i * 32] = 7 + i;
                _mm_sfence();
            }
            VK(vkWaitForFences(g.device, 1, &fence, VK_TRUE, 5000000000ull));
            uint32_t gave_up = 0, steps = 0;
            uint64_t words = 0;
            for (uint32_t i = 0; i < N; i++) gave_up += out[2048 + i] != 7 + i, steps += out[3072 + i] != 0, words += out[3072 + i];
            printf("type %u (flags %#x), %s: %u of %d steps read other words (1 expected), %.2f%% of all, %u gave up\n", type, flags, how[h].name, steps, N,
                   100.0 * (double)words / ((double)N * BYTES / 4), gave_up);
            vkDestroyFence(g.device, fence, NULL);
            vkFreeCommandBuffers(g.device, g.pool, 1, &cb);
        }
        buf_free(&data);
    }
    buf_free(&mail);
    buf_free(&src);
    return 0;
}

/* Reads from random places in a file, as experts missing from memory would be.
 * Each run is SIZE:ALIGN:DEPTH:HOW in KiB, for example 1408:64:4:own. HOW is
 * "one" (threads sharing a descriptor), "own" (a descriptor each), "aio" (the
 * system's asynchronous reads, DEPTH at a time), "gpu" (the same, straight to
 * GPU memory) or "poll" (as gpu, asking until they are done instead of sleeping).
 * "awake=N" keeps N threads busy from there on, so that cores do not sleep;
 * "sweep=N" moves each batch to the next N MiB of the file, as the layers of a
 * forward pass do; "files=N" to the next of N files, named FILE00, FILE01, ...,
 * and each of the threads' reads to any of them;
 * "window=N" keeps each later run inside N MiB somewhere in the file;
 * "pump=N:KIB:MIB" keeps N threads reading KIB at random within the file's first
 * MIB from there on, to see whether other reads finish sooner in company;
 * "direct=1" reads past the file cache;
 * "prio=N" sets this thread's priority (256 is the highest, 700 the default). */
typedef struct { int64_t value; uint32_t state; } SceKernelAioResult;
typedef struct { off_t offset; int64_t nbyte; void *buf; SceKernelAioResult *result; int32_t fd; } SceKernelAioRWRequest;
int sceKernelAioSubmitReadCommandsMultiple(SceKernelAioRWRequest *, int, int, int32_t *);
int sceKernelAioWaitRequests(int32_t *, int, int32_t *, uint32_t, uint32_t *);
int sceKernelAioDeleteRequests(int32_t *, int, int32_t *);
int scePthreadSetprio(pthread_t, int);

static volatile bool stay_awake;
static void *awake_main(void *arg) { while (stay_awake) _mm_pause(); return arg; }

static struct { const char *path; size_t chunk; off_t bytes; volatile bool on; uint64_t reads; } pump;
static void *pump_main(void *arg) {
    int fd = open(pump.path, O_RDONLY);
    void *to = NULL;
    uint64_t x = (uint64_t)(uintptr_t)arg * 0x9e3779b97f4a7c15ull + 1;
    if (fd < 0 || posix_memalign(&to, 1 << 16, pump.chunk)) return NULL;
    while (pump.on) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        if (pread(fd, to, pump.chunk, (off_t)(x % (uint64_t)(pump.bytes / (off_t)pump.chunk)) * (off_t)pump.chunk) > 0)
            __atomic_fetch_add(&pump.reads, 1, __ATOMIC_RELAXED);
    }
    free(to);
    close(fd);
    return NULL;
}

enum { READS = 4096, DEEPEST = 64 };
static int open_flags = O_RDONLY;
struct random_reads { const char *path; int fd, own, files, *file; off_t base, bytes, size, sweep; size_t chunk, align; int *next; double *ms, stop; uint64_t seed; int failed; };

static off_t random_place(const struct random_reads *r, int i) {
    uint64_t x = r->seed + (uint64_t)i * 0x9e3779b97f4a7c15ull;
    x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
    return r->base + (off_t)(x % (uint64_t)(r->bytes - (off_t)r->chunk) / r->align * r->align);
}

static void *random_main(void *arg) {
    struct random_reads *r = arg;
    void *mine = NULL;
    int fd = r->own ? open(r->path, open_flags) : r->fd;
    if (fd < 0 || posix_memalign(&mine, 1 << 16, r->chunk)) { r->failed = errno; return NULL; }
    while (now() < r->stop) {
        int i = __atomic_fetch_add(r->next, 1, __ATOMIC_RELAXED);
        if (i >= READS) break;
        double t = now();
        int from = r->files ? r->file[((r->seed + (uint64_t)i * 0x9e3779b97f4a7c15ull) >> 33) % (unsigned)r->files] : fd;
        if (pread(from, mine, r->chunk, random_place(r, i)) != (ssize_t)r->chunk) r->failed = errno ? errno : -1;
        r->ms[i] = (now() - t) * 1e3;
    }
    if (r->own) close(fd);
    free(mine);
    return NULL;
}

/* One batch after the other: a layer needs all its experts before it can run. */
static void random_aio(struct random_reads *r, int depth, char *to, bool poll) {
    SceKernelAioRWRequest req[DEEPEST];
    SceKernelAioResult res[DEEPEST];
    int32_t id[DEEPEST], state[DEEPEST], gone[DEEPEST];
    for (int batch = 0; now() < r->stop && *r->next + depth <= READS; batch++) {
        double t = now();
        if (r->files) r->fd = r->file[batch % r->files];
        if (r->sweep) r->base = r->sweep * (batch % (int)(r->size / r->sweep)), r->bytes = r->sweep;
        for (int k = 0; k < depth; k++) {
            res[k] = (SceKernelAioResult){0};
            req[k] = (SceKernelAioRWRequest){random_place(r, *r->next + k), (int64_t)r->chunk, to + (size_t)k * r->chunk, &res[k], r->fd};
        }
        int e = sceKernelAioSubmitReadCommandsMultiple(req, depth, 3, id);
        for (int k = 0; !e && poll && k < depth; k++)
            while (*(volatile uint32_t *)&res[k].state != 3 && now() - t < 1) _mm_pause(); /* 3: completed */
        if (!e) e = sceKernelAioWaitRequests(id, depth, state, 1, NULL); /* 1: all of them */
        if (!e) e = sceKernelAioDeleteRequests(id, depth, gone);
        if (e) { r->failed = e; return; }
        double took = (now() - t) * 1e3;
        for (int k = 0; k < depth; k++) {
            if (res[k].value != (int64_t)r->chunk) r->failed = (int)res[k].value;
            r->ms[(*r->next)++] = took;
        }
    }
}

static int job_reads(int argc, char **argv) {
    const char *path = argv[1];
    if (vk_open()) return -1;
    struct stat st;
    static char first[512];
    const char *opened = path;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { /* the name of a set of files: the first one gives the size */
        snprintf(first, sizeof first, "%s00", path);
        fd = open(opened = first, O_RDONLY);
    }
    if (fd < 0 || fstat(fd, &st)) { printf("FAIL open %s: %s\n", path, strerror(errno)); return -1; }
    struct buf b;
    void *heap = NULL;
    if (buf_make(&b, 128 << 20, SHARED) || posix_memalign(&heap, 2 << 20, 128 << 20)) return -1;
    static double ms[READS];
    uint64_t seed = (uint64_t)time(NULL);
    pthread_t busy[16];
    int awake = 0, pumps = 0;
    pthread_t pumping[32];
    off_t window = 0, sweep = 0;
    int files = 0, *file = NULL;
    for (int a = 2; a < argc; a++) {
        unsigned kib, align, depth;
        if (!strncmp(argv[a], "sweep=", 6)) { sweep = (off_t)atoi(argv[a] + 6) << 20; printf("%s\n", argv[a]); continue; }
        if (!strncmp(argv[a], "files=", 6)) {
            static int many[64];
            for (files = 0; files < atoi(argv[a] + 6) && files < 64; files++) {
                char name[512];
                snprintf(name, sizeof name, "%s%02d", path, files);
                if ((many[files] = open(name, open_flags)) < 0) { printf("FAIL open %s: %s\n", name, strerror(errno)); return -1; }
            }
            file = many;
            printf("%s\n", argv[a]);
            continue;
        }
        if (!strncmp(argv[a], "pump=", 5)) {
            unsigned n = 0, kib = 64, mib = 64;
            sscanf(argv[a] + 5, "%u:%u:%u", &n, &kib, &mib);
            pump.on = false;
            while (pumps) pthread_join(pumping[--pumps], NULL);
            pump.path = path, pump.chunk = (size_t)kib << 10, pump.bytes = (off_t)mib << 20, pump.on = true;
            while (pumps < (int)n && pumps < 32) { pthread_create(&pumping[pumps], NULL, pump_main, (void *)(uintptr_t)(pumps + 1)); pumps++; }
            printf("%s\n", argv[a]);
            continue;
        }
        if (!strncmp(argv[a], "window=", 7)) { window = (off_t)atoi(argv[a] + 7) << 20; printf("%s\n", argv[a]); continue; }
        if (!strncmp(argv[a], "direct=", 7)) {
            open_flags = atoi(argv[a] + 7) ? O_RDONLY | O_DIRECT : O_RDONLY;
            close(fd);
            fd = open(opened, open_flags);
            printf("%s: %s\n", argv[a], fd < 0 ? strerror(errno) : "ok");
            if (fd < 0) return -1;
            continue;
        }
        if (!strncmp(argv[a], "awake=", 6) || !strncmp(argv[a], "prio=", 5)) {
            int n = atoi(strchr(argv[a], '=') + 1);
            if (argv[a][0] == 'p') { printf("%s: 0x%x\n", argv[a], (unsigned)scePthreadSetprio(pthread_self(), n)); continue; }
            stay_awake = false;
            while (awake) pthread_join(busy[--awake], NULL);
            stay_awake = true;
            while (awake < n && awake < 16) pthread_create(&busy[awake++], NULL, awake_main, NULL);
            printf("%s\n", argv[a]);
            continue;
        }
        char how[8];
        if (sscanf(argv[a], "%u:%u:%u:%7s", &kib, &align, &depth, how) != 4 || !depth || depth > DEEPEST || !kib || !align || (uint64_t)kib * depth > 128 << 10) {
            printf("FAIL what is %s?\n", argv[a]);
            return -1;
        }
        int next = 0;
        double t0 = now();
        struct random_reads r = {.path = path, .fd = fd, .own = !strcmp(how, "own"), .bytes = st.st_size, .chunk = (size_t)kib << 10, .align = (size_t)align << 10,
                                 .next = &next, .ms = ms, .stop = t0 + 0.7, .seed = seed += 7919};
        r.files = files, r.file = file, r.sweep = sweep, r.size = st.st_size;
        if (window && window < st.st_size) {
            r.base = (off_t)(random_place(&r, 1 << 20) % (st.st_size - window)) & ~(off_t)((1 << 20) - 1);
            r.bytes = window;
        }
        const uint64_t pumped = pump.reads;
        const bool poll = !strcmp(how, "poll"), gpu = poll || !strcmp(how, "gpu");
        if (gpu || !strcmp(how, "aio")) random_aio(&r, (int)depth, gpu ? b.p : heap, poll);
        else {
            pthread_t id[DEEPEST];
            for (unsigned i = 0; i < depth; i++) pthread_create(&id[i], NULL, random_main, &r);
            for (unsigned i = 0; i < depth; i++) pthread_join(id[i], NULL);
        }
        double s = now() - t0;
        int n = next < READS ? next : READS;
        if (pumps) printf("[pump %.2f GB/s, %.0f/s] ", (double)(pump.reads - pumped) * pump.chunk / s / 1e9, (double)(pump.reads - pumped) / s);
        qsort(ms, (size_t)n, sizeof *ms, by_double);
        if (r.failed || !n) printf("%-18s FAIL 0x%x after %d reads\n", argv[a], (unsigned)r.failed, n);
        else printf("%-18s %.2f GB/s, %s p50 %.2f p95 %.2f max %.2f ms\n", argv[a], (double)r.chunk * n / s / 1e9,
                    gpu || !strcmp(how, "aio") ? "a batch" : "a read", ms[n / 2], ms[n * 95 / 100], ms[n - 1]);
    }
    stay_awake = pump.on = false;
    while (awake) pthread_join(busy[--awake], NULL);
    while (pumps) pthread_join(pumping[--pumps], NULL);
    buf_free(&b);
    free(heap);
    close(fd);
    return 0;
}

/* The same through the console's own streaming hardware (AMPR), which games read
 * with: a buffer of read commands goes to the drive as one. FILE must be one the
 * system resolves to an ID. Runs are SIZE:ALIGN:DEPTH in KiB; "window=" as above.
 * How the calls go together was learned from PS5LM (GPL-3.0, Baris Cem Cobanov). */
struct ampr_cb { uint16_t type, flags; uint32_t offset, num, size; void *buffer; uint64_t map, sg; };
int sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t *);
int sceKernelMapDirectMemory(void **, size_t, int, int, int64_t, size_t);
int sceKernelAprResolveFilepathsToIds(const char **, uint32_t, uint32_t *, uint32_t *);
int sceKernelAprGetFileSize(uint32_t, uint64_t *);
int sceKernelAprSubmitCommandBufferAndGetId(struct ampr_cb *, uint32_t, uint32_t *);
int sceKernelAprWaitCommandBuffer(uint32_t);
int sceAmprCommandBufferConstructor(struct ampr_cb *);
int sceAmprCommandBufferReset(struct ampr_cb *);
int sceAmprCommandBufferSetBuffer(struct ampr_cb *, void *, uint32_t);
uint32_t sceAmprCommandBufferGetCurrentOffset(struct ampr_cb *);
int sceAmprAprCommandBufferConstructor(struct ampr_cb *, uint64_t *, uint64_t *);
int sceAmprAprCommandBufferReadFile(struct ampr_cb *, uint64_t *, uint64_t *, uint32_t, void *, uint64_t, uint64_t);

static void *direct(size_t bytes, int type) {
    int64_t at = -1;
    void *p = NULL;
    int e = sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), bytes, 2 << 20, type, &at);
    if (!e) e = sceKernelMapDirectMemory(&p, bytes, 0xf3, 0, at, 2 << 20); /* CPU, GPU and AMPR may read and write */
    if (e) printf("FAIL %zu bytes of direct memory of type %d: 0x%08x\n", bytes, type, (unsigned)e);
    return e ? NULL : p;
}

static int job_apr(int argc, char **argv) {
    const char *path = argv[1];
    uint32_t file = ~0u, bad = 0;
    uint64_t size = 0;
    int e = sceKernelAprResolveFilepathsToIds(&path, 1, &file, &bad);
    printf("resolve %s: 0x%08x, id 0x%x\n", path, (unsigned)e, (unsigned)file);
    if (e || file == ~0u) return -1;
    e = sceKernelAprGetFileSize(file, &size);
    printf("size: 0x%08x, %llu bytes\n", (unsigned)e, (unsigned long long)size);
    if (e) return -1;
    static uint8_t *cmd, *data;
    if (!cmd) cmd = direct(2 << 20, 3);
    if (!data) data = direct(128 << 20, 0);
    if (!cmd || !data) return -1;
    static double ms[READS];
    uint64_t window = 0, seed = (uint64_t)time(NULL);
    int plain = open(path, O_RDONLY);
    for (int a = 2; a < argc; a++) {
        unsigned kib, align, depth;
        if (!strncmp(argv[a], "window=", 7)) { window = (uint64_t)atoi(argv[a] + 7) << 20; printf("%s\n", argv[a]); continue; }
        if (sscanf(argv[a], "%u:%u:%u", &kib, &align, &depth) != 3 || !depth || depth > 2048 || !kib || !align || (uint64_t)kib * depth > 128 << 10) {
            printf("FAIL what is %s?\n", argv[a]);
            return -1;
        }
        struct random_reads r = {.bytes = (off_t)(window && window < size ? window : size), .chunk = (size_t)kib << 10, .align = (size_t)align << 10, .seed = seed += 7919};
        struct ampr_cb cb = {0};
        sceAmprCommandBufferConstructor(&cb);
        sceAmprAprCommandBufferConstructor(&cb, &cb.map, &cb.sg);
        sceAmprCommandBufferSetBuffer(&cb, cmd, 2 << 20);
        double t0 = now(), record = 0;
        int batches = 0, k = 0, wrong = 0;
        uint32_t used = 0;
        for (; now() - t0 < 0.7 && batches < READS; batches++) {
            double t = now();
            sceAmprCommandBufferReset(&cb);
            for (unsigned i = 0; !e && i < depth; i++)
                e = sceAmprAprCommandBufferReadFile(&cb, &cb.map, &cb.sg, file, data + (size_t)i * r.chunk, r.chunk, (uint64_t)random_place(&r, k + (int)i));
            used = sceAmprCommandBufferGetCurrentOffset(&cb);
            uint32_t id = 0;
            double t1 = now();
            record += t1 - t;
            if (!e) e = sceKernelAprSubmitCommandBufferAndGetId(&cb, 1, &id);
            if (!e) e = sceKernelAprWaitCommandBuffer(id);
            ms[batches] = (now() - t) * 1e3;
            if (e) { printf("FAIL %s: 0x%08x in batch %d\n", argv[a], (unsigned)e, batches); return -1; }
            if (batches == 0 && plain >= 0) { /* the same bytes as an ordinary read gives */
                char *same = malloc(r.chunk);
                for (unsigned i = 0; same && i < depth && i < 8; i++)
                    wrong += pread(plain, same, r.chunk, random_place(&r, k + (int)i)) != (ssize_t)r.chunk || memcmp(same, data + (size_t)i * r.chunk, r.chunk);
                free(same);
                t0 += now() - t;
            }
            k += (int)depth;
        }
        double s = now() - t0;
        qsort(ms, (size_t)batches, sizeof *ms, by_double);
        printf("%-14s %.2f GB/s, %.0f reads/s, a batch p50 %.3f p95 %.3f max %.3f ms (commands %.3f ms, %u bytes), %d wrong\n", argv[a], (double)r.chunk * k / s / 1e9, k / s,
               ms[batches / 2], ms[batches * 95 / 100], ms[batches - 1], record / batches * 1e3, used, wrong);
    }
    if (plain >= 0) close(plain);
    return 0;
}

/* Copies the start of a file in pieces of a chosen size, reserving its space
 * first or not: how a file is written decides how its blocks lie. */
/* What a read costs beyond the data itself: does the time go into finding the
 * blocks, how much of a file does one look-up cover, and how many look-ups
 * does the system remember? Reads KIB at a time, one after the other, from the
 * pieces part-000, part-001... of a folder, never the same place twice. */
static double one_read(int fd, void *to, size_t bytes, off_t at) {
    const double t = now();
    return pread(fd, to, bytes, at) == (ssize_t)bytes ? (now() - t) * 1e3 : -1e9;
}

static void print_times(const char *what, double *ms, int n) {
    int fast = 0, once = 0, twice = 0;
    qsort(ms, (size_t)n, sizeof *ms, by_double);
    for (int i = 0; i < n; i++) fast += ms[i] < 0.5, once += ms[i] >= 0.5 && ms[i] < 1.1, twice += ms[i] >= 1.1;
    printf("%-34s p10 %.2f p50 %.2f p90 %.2f max %.2f ms   under 0.5: %d, about 0.7: %d, more: %d%s\n",
           what, ms[n / 10], ms[n / 2], ms[n * 9 / 10], ms[n - 1], fast, once, twice, ms[0] < 0 ? " (ERROR)" : "");
}

/* Long stretches of a pack, read by several threads side by side as fast as
 * they can: each run takes the next GiB in reads of KIB, or MIB megabytes of
 * it. "b" goes through the file cache instead of past it. From there on,
 * "skew=KIB" starts every read so much later, "beside=N" lets N threads read
 * 4 KiB from random places at the same time, and "times=N" repeats each run. */
struct stream { int *fd; off_t at, end; size_t chunk; double worst; uint64_t slow; bool failed; off_t skew; int files; atomic_int busy; };

static void *beside_main(void *arg) {
    struct stream *r = arg;
    void *to = NULL;
    uint64_t seed = (uint64_t)(uintptr_t)&to | 1;
    if (posix_memalign(&to, 1 << 14, 4096)) { r->failed = true; return NULL; }
    while (atomic_load(&r->busy)) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        if (pread(r->fd[seed / 131072 % (uint64_t)r->files], to, 4096, (off_t)(seed % 131072) << 12) != 4096) r->failed = true;
    }
    free(to);
    return NULL;
}

static void *stream_main(void *arg) {
    struct stream *r = arg;
    void *to = NULL;
    if (posix_memalign(&to, 1 << 16, r->chunk)) { r->failed = true; return NULL; }
    for (off_t at; (at = __atomic_fetch_add(&r->at, (off_t)r->chunk, __ATOMIC_RELAXED)) < r->end;) {
        const double t = now();
        const off_t in = (at & ((1 << 29) - 1)) + r->skew; /* the last read of a piece keeps inside it */
        if (pread(r->fd[at >> 29], to, r->chunk, in + (off_t)r->chunk > (off_t)1 << 29 ? in - r->skew : in) != (ssize_t)r->chunk) r->failed = true;
        double took = now() - t;
        double worst = r->worst;
        while (took > worst && !__atomic_compare_exchange(&r->worst, &worst, &took, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        if (took > 0.02) __atomic_fetch_add(&r->slow, 1, __ATOMIC_RELAXED);
    }
    free(to);
    return NULL;
}

static int job_stream(int argc, char **argv) {
    int past[64], through[64], files = 0;
    char name[1024];
    struct stat st;
    for (; files < 64; files++) {
        snprintf(name, sizeof name, "%s/part-%03d", argv[1], files);
        if ((past[files] = open(name, O_RDONLY | O_DIRECT)) < 0) break;
        if ((through[files] = open(name, O_RDONLY)) < 0 || fstat(past[files], &st) || st.st_size < (off_t)1 << 29) { close(past[files]); break; }
    }
    if (files < 4) { printf("FAIL %s has no pieces\n", argv[1]); return -1; }
    off_t at = (off_t)(time(NULL) % files) << 29, step = (off_t)1 << 30, skew = 0;
    int beside = 0, times = 1, left = 0;
    for (int a = 2; a < argc; a++) {
        unsigned kib = 0, threads = 0;
        char cached = 0;
        if (!strncmp(argv[a], "mib=", 4)) { step = (off_t)atoi(argv[a] + 4) << 20; continue; }
        if (!strncmp(argv[a], "skew=", 5)) { skew = (off_t)(atoi(argv[a] + 5) & ~3) << 10; continue; }
        if (!strncmp(argv[a], "beside=", 7)) { beside = atoi(argv[a] + 7); beside = beside < 0 ? 0 : beside > 32 ? 32 : beside; continue; }
        if (!strncmp(argv[a], "times=", 6)) { times = atoi(argv[a] + 6); continue; }
        if (sscanf(argv[a], "%u:%u:%c", &kib, &threads, &cached) < 2 || !kib || !threads || threads > 64) { printf("FAIL what is %s?\n", argv[a]); return -1; }
        if (at + step > (off_t)files << 29) at = 0;
        struct stream r = {.fd = cached ? through : past, .at = at, .end = at + step, .chunk = (size_t)kib << 10, .skew = skew, .files = files, .busy = 1};
        pthread_t id[64], other[32];
        int others = 0;
        while (others < beside && !pthread_create(&other[others], NULL, beside_main, &r)) others++;
        const double t = now();
        for (unsigned i = 0; i < threads; i++) pthread_create(&id[i], NULL, stream_main, &r);
        for (unsigned i = 0; i < threads; i++) pthread_join(id[i], NULL);
        const double s = now() - t;
        atomic_store(&r.busy, 0);
        for (int i = 0; i < others; i++) pthread_join(other[i], NULL);
        printf("%5u KiB x %2u threads%s, skew %d KiB, %d beside: %.2f GB/s, worst read %.1f ms, %llu of %llu over 20 ms%s\n", kib, threads, cached ? ", cached" : "", (int)(skew >> 10), others, (double)step / s / 1e9,
               r.worst * 1e3, (unsigned long long)r.slow, (unsigned long long)(step / (off_t)r.chunk), r.failed ? " (ERROR)" : "");
        at += step;
        if (++left < times) a--;
        else left = 0;
    }
    for (int i = 0; i < files; i++) close(past[i]), close(through[i]);
    return 0;
}

static int job_index(int argc, char **argv) {
    enum { TRIALS = 24, FILES = 64 };
    int fd[FILES], files = 0;
    const size_t bytes = (size_t)(argc > 2 ? atoi(argv[2]) : 16) << 10;
    char name[1024], what[64];
    void *to = NULL;
    double ms[512];
    if (posix_memalign(&to, 1 << 16, bytes)) return -1;
    for (; files < FILES; files++) {
        snprintf(name, sizeof name, "%s/part-%03d", argv[1], files);
        struct stat st;
        if ((fd[files] = open(name, O_RDONLY | O_DIRECT)) < 0) break;
        if (fstat(fd[files], &st) || st.st_size < (off_t)512 << 20) { close(fd[files]); break; }
    }
    printf("%d pieces of 512 MiB, %zu KiB a read\n", files, bytes >> 10);
    if (!files) return -1;
    uint64_t seed = 88172645463325252ull ^ (uint64_t)(now() * 1e6);
#define RANDOM (seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17)
    /* After a read, how fast is a second one some way further? */
    static const int kib[] = {64, 256, 1024, 4096, 16384, 32768, 65536, 131072};
    for (unsigned d = 0; d < sizeof kib / sizeof *kib; d++) {
        double first[TRIALS];
        for (int i = 0; i < TRIALS; i++) {
            const int f = fd[RANDOM % (unsigned)files];
            const off_t at = (off_t)(RANDOM % (380u << 4)) << 16; /* 64 KiB steps in the first 380 MiB */
            first[i] = one_read(f, to, bytes, at);
            ms[i] = one_read(f, to, bytes, at + ((off_t)kib[d] << 10));
        }
        if (!d) print_times("a first read", first, TRIALS);
        snprintf(what, sizeof what, "then one %d KiB further", kib[d]);
        print_times(what, ms, TRIALS);
    }
    /* The first bytes of a file need no look-up in most file systems. */
    for (int i = 0; i < files; i++) ms[i] = one_read(fd[i], to, bytes, (off_t)(RANDOM % 4) << 16);
    print_times("in the first 256 KiB of a piece", ms, files);
    /* One read in every STRIDE MiB of N pieces, then again elsewhere in the same stretches. */
    static const int stride[] = {128, 64, 32, 16, 8};
    for (unsigned s = 0; s < sizeof stride / sizeof *stride; s++)
        for (int n = 1; n <= files; n = n < 4 ? 4 : n < 12 ? 12 : n < files ? files : files + 1) {
            const int each = 512 / stride[s];
            if (n * each > 512) continue;
            for (int pass = 0; pass < 3; pass++) {
                int k = 0;
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < each; j++)
                        ms[k++] = one_read(fd[i], to, bytes, ((off_t)j * stride[s] << 20) + ((off_t)(RANDOM % ((unsigned)stride[s] << 4)) << 16));
                snprintf(what, sizeof what, "%d stretches of %d MiB, pass %d", k, stride[s], pass);
                if (pass != 1) print_times(what, ms, k);
            }
        }
#undef RANDOM
    for (int i = 0; i < files; i++) close(fd[i]);
    free(to);
    return 0;
}

/* How long a batch of reads takes that all start together, as the experts of a
 * layer or the rows of a token do: COUNT reads of KIB each from anywhere in the
 * pieces of a folder, by a pool of threads that sleep in between. */
static struct {
    pthread_mutex_t mu;
    pthread_cond_t wake;
    int fd[64], files, next, count, left, error;
    size_t bytes;
    off_t at[256];
    int file[256];
    bool stop;
} batch = {.mu = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER};

static void *batch_main(void *arg) {
    void *to = NULL;
    (void)arg;
    if (posix_memalign(&to, 1 << 16, 1 << 20)) return NULL;
    pthread_mutex_lock(&batch.mu);
    while (!batch.stop) {
        if (batch.next >= batch.count) { pthread_cond_wait(&batch.wake, &batch.mu); continue; }
        const int i = batch.next++;
        pthread_mutex_unlock(&batch.mu);
        if (pread(batch.fd[batch.file[i]], to, batch.bytes, batch.at[i]) != (ssize_t)batch.bytes) batch.error = errno ? errno : -1;
        __atomic_fetch_sub(&batch.left, 1, __ATOMIC_RELEASE);
        pthread_mutex_lock(&batch.mu);
    }
    pthread_mutex_unlock(&batch.mu);
    free(to);
    return NULL;
}

static int job_batch(int argc, char **argv) {
    enum { TRIALS = 40 };
    const int threads = argc > 2 ? atoi(argv[2]) : 32;
    pthread_t id[96];
    char name[1024];
    int started = 0;
    for (batch.files = 0; batch.files < 64; batch.files++) {
        struct stat st;
        snprintf(name, sizeof name, "%s/part-%03d", argv[1], batch.files);
        if ((batch.fd[batch.files] = open(name, O_RDONLY | O_DIRECT)) < 0) break;
        if (fstat(batch.fd[batch.files], &st) || st.st_size < (off_t)512 << 20) { close(batch.fd[batch.files]); break; }
    }
    if (!batch.files) return -1;
    while (started < threads && started < 96 && !pthread_create(&id[started], NULL, batch_main, NULL)) started++;
    printf("%d pieces, %d threads; ms for a whole batch: p50 / p90\n%8s", batch.files, started, "KiB");
    static const int counts[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64};
    static const int kib[] = {4, 16, 64, 128, 256, 512, 1024};
    enum { COUNTS = sizeof counts / sizeof *counts };
    uint64_t seed = 88172645463325252ull ^ (uint64_t)(now() * 1e6);
    for (int c = 0; c < COUNTS; c++) printf("  %11d", counts[c]);
    for (unsigned k = 0; k < sizeof kib / sizeof *kib; k++) {
        printf("\n%8d", kib[k]);
        for (int c = 0; c < COUNTS; c++) {
            double ms[TRIALS];
            for (int t = 0; t < TRIALS; t++) {
                pthread_mutex_lock(&batch.mu);
                for (int i = 0; i < counts[c]; i++) {
                    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
                    batch.file[i] = (int)(seed % (unsigned)batch.files);
                    batch.at[i] = (off_t)((seed >> 20) % (508u << 4)) << 16;
                }
                batch.bytes = (size_t)kib[k] << 10;
                const double begin = now();
                batch.left = batch.count = counts[c], batch.next = 0;
                pthread_cond_broadcast(&batch.wake);
                pthread_mutex_unlock(&batch.mu);
                while (__atomic_load_n(&batch.left, __ATOMIC_ACQUIRE) > 0) _mm_pause();
                ms[t] = (now() - begin) * 1e3;
            }
            qsort(ms, TRIALS, sizeof *ms, by_double);
            printf("  %5.2f/%5.2f", ms[TRIALS / 2], ms[TRIALS * 9 / 10]);
        }
    }
    printf("\n%s\n", batch.error ? "ERROR in some reads" : "all reads complete");
    pthread_mutex_lock(&batch.mu);
    batch.stop = true;
    pthread_cond_broadcast(&batch.wake);
    pthread_mutex_unlock(&batch.mu);
    for (int i = 0; i < started; i++) pthread_join(id[i], NULL);
    for (int i = 0; i < batch.files; i++) close(batch.fd[i]);
    batch.stop = false;
    return batch.error ? -1 : 0;
}

static int job_copy(int argc, char **argv) {
    if (argc < 6) { printf("FAIL copy FROM TO MIB CHUNK_KIB plain|size|reserve|sync\n"); return -1; }
    const off_t bytes = (off_t)atoi(argv[3]) << 20;
    const size_t chunk = (size_t)atoi(argv[4]) << 10;
    int in = open(argv[1], O_RDONLY), out = open(argv[2], O_WRONLY | O_CREAT | O_EXCL, 0666), e = 0;
    void *b = NULL;
    if (in < 0 || out < 0 || posix_memalign(&b, 2 << 20, chunk)) { printf("FAIL open: %s\n", strerror(errno)); return -1; }
    if (!strcmp(argv[5], "size")) e = ftruncate(out, bytes) ? errno : 0;
    if (!strcmp(argv[5], "reserve")) e = posix_fallocate(out, 0, bytes);
    printf("%s: %s\n", argv[5], e ? strerror(e) : "ok");
    double t = now();
    for (off_t at = 0; at < bytes; at += (off_t)chunk) {
        ssize_t n = pread(in, b, chunk, at);
        if (n <= 0) break;
        if (pwrite(out, b, (size_t)n, at) != n) { printf("FAIL write: %s\n", strerror(errno)); return -1; }
        if (!strcmp(argv[5], "sync")) fsync(out);
    }
    fsync(out);
    printf("%.2f GB/s\n", bytes / (now() - t) / 1e9);
    close(in);
    close(out);
    free(b);
    return 0;
}

static int job_df(const char *path) {
    struct statvfs v;
    if (statvfs(path, &v)) { printf("FAIL %s: %s\n", path, strerror(errno)); return -1; }
    printf("%s: %.1f GiB free for use of %.1f GiB\n", path, (double)v.f_bavail * v.f_frsize / 1073741824.0, (double)v.f_blocks * v.f_frsize / 1073741824.0);
    return 0;
}

/* How fast sockets take in a file, by the size of their buffer and their number. */
static struct { struct sockaddr_in to; const char *host, *path; int kib, got; double end; atomic_ullong bytes; atomic_int failed; } net;

static void *net_main(void *arg) {
    (void)arg;
    const int fd = socket(AF_INET, SOCK_STREAM, 0), wish = net.kib << 10;
    char *b = malloc(1 << 20);
    int one = 1, n = 0;
    socklen_t size = sizeof net.got;
    struct timeval limit = {.tv_sec = 10};
    if (fd >= 0 && wish && setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &wish, sizeof wish)) printf("SO_RCVBUF %d KiB: %s\n", net.kib, strerror(errno));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    if (b) n = snprintf(b, 4096, "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: Veyra\r\nConnection: close\r\n\r\n", net.path, net.host);
    if (fd < 0 || !b || connect(fd, (struct sockaddr *)&net.to, sizeof net.to) || send(fd, b, (size_t)n, 0) != n) {
        printf("FAIL connecting: %s\n", strerror(errno));
        net.failed++;
    } else {
        getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &net.got, &size);
        for (ssize_t r; now() < net.end && (r = recv(fd, b, 1 << 20, 0)) > 0;) net.bytes += (unsigned long long)r;
    }
    if (fd >= 0) close(fd);
    free(b);
    return NULL;
}

static int job_net(int argc, char **argv) {
    static const char *const names[] = {"kern.ipc.maxsockbuf", "net.inet.tcp.recvspace", "net.inet.tcp.recvbuf_max", "net.inet.tcp.recvbuf_auto", "net.inet.tcp.rfc1323"};
    if (argc < 7) { printf("FAIL net ADDRESS PORT HOST PATH SECONDS KIB:CONNECTIONS...\n"); return -1; }
    for (unsigned i = 0; i < sizeof names / sizeof *names; i++) {
        unsigned long v = 0;
        size_t n = sizeof v;
        if (sysctlbyname(names[i], &v, &n, NULL, 0)) printf("%s: %s\n", names[i], strerror(errno));
        else printf("%s: %lu\n", names[i], v);
    }
    net.to = (struct sockaddr_in){.sin_len = sizeof net.to, .sin_family = AF_INET, .sin_port = htons((uint16_t)atoi(argv[2]))};
    net.to.sin_addr.s_addr = inet_addr(argv[1]);
    net.host = argv[3], net.path = argv[4];
    for (int i = 6; i < argc; i++) {
        pthread_t t[32];
        int count = 1, made = 0;
        if (sscanf(argv[i], "%d:%d", &net.kib, &count) < 1 || count > 32) { printf("FAIL %s\n", argv[i]); return -1; }
        net.bytes = 0;
        const double start = now();
        net.end = start + atof(argv[5]);
        while (made < count && !pthread_create(&t[made], NULL, net_main, NULL)) made++;
        while (made) pthread_join(t[--made], NULL);
        const double s = now() - start;
        printf("%5d KiB asked, %5d got, %2d connections: %7.2f MB/s over %.1f s\n", net.kib, net.got >> 10, count, (double)net.bytes / s / 1e6, s);
        fflush(stdout);
    }
    return net.failed ? -1 : 0;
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
    snprintf(line, sizeof line, "[veyra] %s\n", text);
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

_Noreturn void vy_exit(int code) {
    static int ended;
    if (__atomic_exchange_n(&ended, 1, __ATOMIC_ACQ_REL)) for (;;) sceKernelUsleep(1000000);
    if (!strcmp(job_name, "veyrad")) {
        FILE *f = fopen(DIR_LAB "/serve.failed", "w");
        if (f) fclose(f);
    }
    job_done(code);
    leave("/app0/eboot.bin");
}

struct engine_args { int argc; char **argv; };

static void *engine_main(void *arg) {
    struct engine_args *a = arg;
    vy_exit(vy_engine_job(a->argc, a->argv));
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
    if (!strcmp(argv[0], "imports")) return job_imports();
    if (!strcmp(argv[0], "caps")) return job_caps();
    if (!strcmp(argv[0], "gpu")) return job_gpu();
    if (!strcmp(argv[0], "sync")) return job_sync();
    if (!strcmp(argv[0], "cpu")) return job_cpu();
    if (!strcmp(argv[0], "io") && argc > 1) return job_io(argv[1]);
    if (!strcmp(argv[0], "reads") && argc > 2) return job_reads(argc, argv);
    if (!strcmp(argv[0], "apr") && argc > 1) return job_apr(argc, argv);
    if (!strcmp(argv[0], "copy")) return job_copy(argc, argv);
    if (!strcmp(argv[0], "df") && argc > 1) return job_df(argv[1]);
    if (!strcmp(argv[0], "net")) return job_net(argc, argv);
    if (!strcmp(argv[0], "event")) return job_event();
    if (!strcmp(argv[0], "spin")) return job_spin();
    if (!strcmp(argv[0], "stale")) return job_stale();
    if (!strcmp(argv[0], "index") && argc > 1) return job_index(argc, argv);
    if (!strcmp(argv[0], "batch") && argc > 1) return job_batch(argc, argv);
    if (!strcmp(argv[0], "stream") && argc > 1) return job_stream(argc, argv);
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

/* The console slows a title down that writes files often: a report of a few
 * hundred lines took minutes when each line was a write. */
static void *flush_main(void *arg) {
    for (;; sleep(1)) fflush(stdout), fflush(stderr);
    return arg;
}

int main(void) {
    mkdir(DIR_LAB, 0777);
    sceSystemServiceHideSplashScreen();
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("HOME", DIR_LAB, 0);
    setenv("TMPDIR", DIR_LAB, 0);
    unlink(DIR_LAB "/quit"); /* meant for a run before this one */
    setenv("MESA_SHADER_CACHE_DIR", DIR_LAB "/shader-cache", 0);
    pthread_t quit;
    pthread_create(&quit, NULL, quit_main, NULL);
    if (!finished()) status("idle");
    for (;;) {
        sceKernelUsleep(250000);
        FILE *f = fopen(DIR_LAB "/job.txt", "r");
        /* Without a job the title does what serve.txt says, written the same way: it is a server from its start. */
        static bool asked;
        /* Not again at once after it failed, or the title would start for ever. */
        const bool serve = !f && !asked && unlink(DIR_LAB "/serve.failed") && !access(DIR_LAB "/serve.txt", F_OK);
        asked = true;
        if (serve) f = fopen(DIR_LAB "/serve.txt", "r");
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
#ifndef VY_LAB_LLAMA
        if (argc && !strncmp(argv[0], "llama-", 6) && !access("/app0/llama.bin", F_OK)) {
            status("running %s", argv[0]);
            leave("/app0/llama.bin"); /* which finds the same job.txt */
        }
#endif
        if (!serve) unlink(DIR_LAB "/job.txt");
        argv[argc] = NULL;
        if (argc == 0) continue;
        snprintf(job_name, sizeof job_name, "%s", argv[0]);
        job_start = now();
        status("running %s", job_name); /* before the log: a new log with an old "done" would look finished */
        /* Emptied, then both append, or one would write over the other. */
        if (freopen(DIR_LAB "/job.log", "w", stdout) && freopen(DIR_LAB "/job.log", "a", stdout)) setvbuf(stdout, NULL, _IOFBF, 1 << 16);
        if (freopen(DIR_LAB "/job.log", "a", stderr)) setvbuf(stderr, NULL, _IOFBF, 1 << 16);
        static bool flushing;
        pthread_t flusher;
        if (!flushing) flushing = !pthread_create(&flusher, NULL, flush_main, NULL);
        job_done(job(argc, argv));
    }
}
