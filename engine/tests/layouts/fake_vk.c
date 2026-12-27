/* A Vulkan driver that computes nothing. The engine's own GPU code runs against it on any PC and
 * shows which pipelines it asks for on a GPU with the PS5's capabilities. No results are right:
 * every buffer stays zero.
 *
 * Linked with --wrap for fopen, pread, pread64, preadv2, vy_free_memory, vy_pager_ask and
 * vy_pager_behind: large reads from the sparse files are skipped, and the pager gets no questions,
 * because no GPU would ever write them.
 *
 * FAKE_LOG names the log, a line for each kind of pipeline as in vy_kernels.txt:
 * path, bindings, push constants, constants ("-" for none), wave size.
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include "vy_vk.h"

enum { ALIAS = 2 << 20, LARGE = 48 << 20 };
#define POOL (12480ull << 20) /* 12.188 GiB */

struct memory { uint8_t *at; uint64_t bytes; };
struct shader { char path[96]; };
struct layout { uint32_t bindings, push; };

static FILE *log_file;
static __thread char last_spv[96];
static uint64_t used;
static int alias_fd = -1;

static void note(const char *format, ...) {
    if (!log_file) {
        const char *path = getenv("FAKE_LOG");
        log_file = path ? fopen(path, "w") : stderr;
    }
    va_list a;
    va_start(a, format);
    vfprintf(log_file, format, a);
    va_end(a);
    fflush(log_file);
}

/* There is no debugger in WSL: addr2line -e BINARY names the lines. */
static void crashed(int number) {
    void *at[32];
    backtrace_symbols_fd(at, backtrace(at, 32), 2);
    _exit(128 + number);
}
__attribute__((constructor)) static void watch(void) {
    static char stack[1 << 16];
    void *first[2];
    backtrace(first, 2); /* loads what it needs now */
    sigaltstack(&(stack_t){.ss_sp = stack, .ss_size = sizeof stack}, NULL);
    struct sigaction a = {.sa_handler = crashed, .sa_flags = SA_ONSTACK};
    sigaction(SIGSEGV, &a, NULL), sigaction(SIGBUS, &a, NULL);
}

/* Wrapped functions of the engine and of libc. */

FILE *__real_fopen(const char *, const char *);
FILE *__wrap_fopen(const char *path, const char *mode) {
    const char *in = strstr(path, "vulkan/");
    if (in && strstr(path, ".spv")) snprintf(last_spv, sizeof last_spv, "%s", in);
    return __real_fopen(path, mode);
}

ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *to, size_t bytes, off_t at) {
    if (at < 16 << 20 && bytes < 16 << 20) return __real_pread(fd, to, bytes, at);
    if (bytes < 1 << 20) memset(to, 0, bytes);
    return (ssize_t)bytes;
}
ssize_t __wrap_pread64(int fd, void *to, size_t bytes, off_t at) { return __wrap_pread(fd, to, bytes, at); }
ssize_t __wrap_preadv2(int fd, const struct iovec *v, int n, off_t at, int flags) { (void)fd, (void)v, (void)n, (void)at, (void)flags; return -1; }

uint64_t __wrap_vy_free_memory(uint64_t *largest) {
    if (largest) *largest = POOL - used;
    return POOL - used;
}
bool __wrap_vy_pager_ask(void *p, uint32_t layer, uint32_t tokens, uint32_t *at, uint32_t *number) {
    (void)p, (void)layer, (void)tokens;
    *at = 0, *number = 1;
    return true;
}
uint32_t __wrap_vy_pager_behind(const void *p) { (void)p; return 0; }

/* Memory: small buffers are real, large ones are the same 2 MiB again and again. */

static uint8_t *map(uint64_t bytes) {
    if (bytes < LARGE) {
        void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        return p == MAP_FAILED ? NULL : p;
    }
    if (alias_fd < 0 && ((alias_fd = memfd_create("alias", 0)) < 0 || ftruncate(alias_fd, ALIAS))) return NULL;
    uint8_t *p = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return NULL;
    for (uint64_t at = 0; at < bytes; at += ALIAS)
        if (mmap(p + at, bytes - at < ALIAS ? bytes - at : ALIAS, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, alias_fd, 0) == MAP_FAILED) return NULL;
    return p;
}

#define V VKAPI_ATTR VkResult VKAPI_CALL
#define N VKAPI_ATTR void VKAPI_CALL
#define A const VkAllocationCallbacks *a

static V f_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo *i, A, VkDeviceMemory *out) {
    (void)d, (void)a;
    const uint64_t bytes = (i->allocationSize + 65535) & ~65535ull;
    if (used + bytes > POOL) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    struct memory *m = calloc(1, sizeof *m);
    if (!m || !(m->at = map(bytes))) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    m->bytes = bytes, used += bytes;
    *out = (VkDeviceMemory)m;
    return VK_SUCCESS;
}
static N f_FreeMemory(VkDevice d, VkDeviceMemory memory, A) {
    (void)d, (void)a;
    struct memory *m = (struct memory *)memory;
    if (!m) return;
    munmap(m->at, m->bytes), used -= m->bytes;
    free(m);
}
static V f_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize at, VkDeviceSize n, VkMemoryMapFlags f, void **out) {
    (void)d, (void)n, (void)f;
    *out = ((struct memory *)m)->at + at;
    return VK_SUCCESS;
}
static N f_UnmapMemory(VkDevice d, VkDeviceMemory m) { (void)d, (void)m; }
static V f_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize at) { (void)d, (void)b, (void)m, (void)at; return VK_SUCCESS; }
static V f_CreateBuffer(VkDevice d, const VkBufferCreateInfo *i, A, VkBuffer *out) {
    (void)d, (void)a;
    uint64_t *b = malloc(8);
    *b = i->size, *out = (VkBuffer)b;
    return VK_SUCCESS;
}
static N f_DestroyBuffer(VkDevice d, VkBuffer b, A) { (void)d, (void)a; free((void *)b); }
static N f_GetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements *r) {
    (void)d;
    *r = (VkMemoryRequirements){.size = (*(uint64_t *)b + 15) & ~15ull, .alignment = 16, .memoryTypeBits = 0x3f};
}

/* Pipelines: the only thing that matters here. The engine reads a shader just before it makes the module. */

static V f_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *i, A, VkShaderModule *out) {
    (void)d, (void)a, (void)i;
    struct shader *s = calloc(1, sizeof *s);
    memcpy(s->path, last_spv, sizeof s->path);
    *out = (VkShaderModule)s;
    return VK_SUCCESS;
}
static N f_DestroyShaderModule(VkDevice d, VkShaderModule s, A) { (void)d, (void)a; free((void *)s); }
static V f_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo *i, A, VkDescriptorSetLayout *out) {
    (void)d, (void)a;
    struct layout *l = calloc(1, sizeof *l);
    l->bindings = i->bindingCount, *out = (VkDescriptorSetLayout)l;
    return VK_SUCCESS;
}
static N f_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, A) { (void)d, (void)a; free((void *)l); }
static V f_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo *i, A, VkPipelineLayout *out) {
    (void)d, (void)a;
    struct layout *l = calloc(1, sizeof *l);
    l->bindings = ((struct layout *)i->pSetLayouts[0])->bindings;
    l->push = i->pushConstantRangeCount ? i->pPushConstantRanges[0].size : 0;
    *out = (VkPipelineLayout)l;
    return VK_SUCCESS;
}
static N f_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, A) { (void)d, (void)a; free((void *)l); }
static V f_CreateComputePipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo *i, A, VkPipeline *out) {
    (void)d, (void)a, (void)c, (void)n;
    const struct shader *s = (const struct shader *)i->stage.module;
    const struct layout *l = (const struct layout *)i->layout;
    const VkSpecializationInfo *spec = i->stage.pSpecializationInfo;
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *wave = i->stage.pNext;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static char seen[2048][192];
    static unsigned count;
    char text[64] = "-", what[192];
    for (uint32_t k = 0, at = 0; spec && k < spec->mapEntryCount && at < sizeof text - 12; k++)
        at += (uint32_t)snprintf(text + at, sizeof text - at, k ? ",%u" : "%u", *(const uint32_t *)((const char *)spec->pData + spec->pMapEntries[k].offset));
    snprintf(what, sizeof what, "%s %u %u %s %u", s->path, l->bindings, l->push, text, wave ? wave->requiredSubgroupSize : 0);
    pthread_mutex_lock(&mu);
    unsigned at = 0;
    while (at < count && strcmp(seen[at], what)) at++;
    if (at == count && count < 2048) note("%s\n", strcpy(seen[count++], what));
    pthread_mutex_unlock(&mu);
    *out = (VkPipeline)calloc(1, 8);
    return VK_SUCCESS;
}
static N f_DestroyPipeline(VkDevice d, VkPipeline p, A) { (void)d, (void)a; free((void *)p); }

/* Commands are forgotten. */

static N f_CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { (void)c, (void)x, (void)y, (void)z; }
static N f_CmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint p, VkPipeline q) { (void)c, (void)p, (void)q; }
static N f_CmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint p, VkPipelineLayout l, uint32_t f, uint32_t n, const VkDescriptorSet *s, uint32_t k, const uint32_t *o) {
    (void)c, (void)p, (void)l, (void)f, (void)n, (void)s, (void)k, (void)o;
}
static N f_CmdPushDescriptorSetKHR(VkCommandBuffer c, VkPipelineBindPoint p, VkPipelineLayout l, uint32_t s, uint32_t n, const VkWriteDescriptorSet *w) {
    (void)c, (void)p, (void)l, (void)s, (void)n, (void)w;
}
static N f_CmdPushConstants(VkCommandBuffer c, VkPipelineLayout l, VkShaderStageFlags s, uint32_t o, uint32_t n, const void *p) { (void)c, (void)l, (void)s, (void)o, (void)n, (void)p; }
static N f_CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags t, VkDependencyFlags f, uint32_t n, const VkMemoryBarrier *m, uint32_t k,
                              const VkBufferMemoryBarrier *b, uint32_t j, const VkImageMemoryBarrier *i) {
    (void)c, (void)s, (void)t, (void)f, (void)n, (void)m, (void)k, (void)b, (void)j, (void)i;
}
static N f_CmdCopyBuffer(VkCommandBuffer c, VkBuffer x, VkBuffer y, uint32_t n, const VkBufferCopy *r) { (void)c, (void)x, (void)y, (void)n, (void)r; }
static N f_CmdResetQueryPool(VkCommandBuffer c, VkQueryPool p, uint32_t f, uint32_t n) { (void)c, (void)p, (void)f, (void)n; }
static N f_CmdWriteTimestamp(VkCommandBuffer c, VkPipelineStageFlagBits s, VkQueryPool p, uint32_t q) { (void)c, (void)s, (void)p, (void)q; }
static V f_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *i, VkFence f) { (void)q, (void)n, (void)i, (void)f; return VK_SUCCESS; }
static V f_ok(void) { return VK_SUCCESS; }
static V f_made(void *d, const void *i, A, uint64_t *out) { (void)d, (void)i, (void)a; *out = (uint64_t)calloc(1, 8); return VK_SUCCESS; }
static N f_freed(void *d, void *x, A) { (void)d, (void)a; free(x); }
static V f_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo *i, VkCommandBuffer *out) {
    (void)d;
    for (uint32_t k = 0; k < i->commandBufferCount; k++) out[k] = calloc(1, 8);
    return VK_SUCCESS;
}
static V f_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo *i, VkDescriptorSet *out) {
    static uint64_t set;
    (void)d;
    for (uint32_t k = 0; k < i->descriptorSetCount; k++) out[k] = (VkDescriptorSet)&set;
    return VK_SUCCESS;
}
static V f_GetQueryPoolResults(VkDevice d, VkQueryPool p, uint32_t f, uint32_t n, size_t bytes, void *to, VkDeviceSize s, VkQueryResultFlags g) {
    (void)d, (void)p, (void)f, (void)n, (void)s, (void)g;
    memset(to, 0, bytes);
    return VK_SUCCESS;
}

/* The device. */

static N f_GetPhysicalDeviceProperties(VkPhysicalDevice d, VkPhysicalDeviceProperties *p) {
    (void)d;
    memset(p, 0, sizeof *p);
    p->apiVersion = VK_MAKE_API_VERSION(0, 1, 4, 354), p->vendorID = 0x1002, p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    strcpy(p->deviceName, "PlayStation 5 GPU (RADV NAVI21)");
    p->limits.maxStorageBufferRange = UINT32_MAX;
    p->limits.maxPerStageDescriptorStorageBuffers = p->limits.maxDescriptorSetStorageBuffers = 8388606;
    p->limits.maxPushConstantsSize = 256;
    p->limits.minStorageBufferOffsetAlignment = 4;
    p->limits.maxComputeSharedMemorySize = 65536;
    p->limits.maxComputeWorkGroupInvocations = 1024;
    p->limits.maxMemoryAllocationCount = UINT32_MAX;
    p->limits.nonCoherentAtomSize = 64;
    p->limits.timestampPeriod = 10;
    for (int i = 0; i < 3; i++) p->limits.maxComputeWorkGroupCount[i] = 65535, p->limits.maxComputeWorkGroupSize[i] = 1024;
}
static N f_GetPhysicalDeviceProperties2(VkPhysicalDevice d, VkPhysicalDeviceProperties2 *p) {
    f_GetPhysicalDeviceProperties(d, &p->properties);
    for (VkBaseOutStructure *s = p->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            VkPhysicalDeviceSubgroupProperties *g = (void *)s;
            g->subgroupSize = 64, g->supportedStages = VK_SHADER_STAGE_ALL, g->supportedOperations = 0x6ff;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES) {
            VkPhysicalDeviceSubgroupSizeControlProperties *g = (void *)s;
            g->minSubgroupSize = 32, g->maxSubgroupSize = 64, g->requiredSubgroupSizeStages = VK_SHADER_STAGE_ALL;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR)
            ((VkPhysicalDevicePushDescriptorPropertiesKHR *)s)->maxPushDescriptors = 32;
        else note("? properties %d\n", s->sType);
    }
}
static N f_GetPhysicalDeviceFeatures(VkPhysicalDevice d, VkPhysicalDeviceFeatures *f) {
    (void)d;
    for (size_t i = 0; i < sizeof *f / sizeof(VkBool32); i++) ((VkBool32 *)f)[i] = VK_TRUE;
}
static N f_GetPhysicalDeviceFeatures2(VkPhysicalDevice d, VkPhysicalDeviceFeatures2 *f) {
    f_GetPhysicalDeviceFeatures(d, &f->features);
    for (VkBaseOutStructure *s = f->pNext; s; s = s->pNext) {
        size_t bytes = 0;
        switch ((int)s->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: bytes = sizeof(VkPhysicalDevice16BitStorageFeatures); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: bytes = sizeof(VkPhysicalDevice8BitStorageFeatures); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: bytes = sizeof(VkPhysicalDeviceShaderFloat16Int8Features); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: bytes = sizeof(VkPhysicalDeviceShaderIntegerDotProductFeatures); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: bytes = sizeof(VkPhysicalDeviceSubgroupSizeControlFeatures); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR: bytes = sizeof(VkPhysicalDeviceShaderFmaFeaturesKHR); break;
        default: note("? features %d\n", s->sType);
        }
        for (size_t at = sizeof(VkBaseOutStructure); at + 4 <= bytes; at += 4) *(VkBool32 *)((char *)s + at) = VK_TRUE;
    }
}
static N f_GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice d, uint32_t *n, VkQueueFamilyProperties *q) {
    (void)d;
    if (q && *n >= 1) q[0] = (VkQueueFamilyProperties){.queueFlags = 0xf, .queueCount = 1, .timestampValidBits = 64};
    if (q && *n >= 2) q[1] = (VkQueueFamilyProperties){.queueFlags = 0xe, .queueCount = 4, .timestampValidBits = 64};
    *n = 2;
}
static N f_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties *p) {
    static const VkMemoryPropertyFlags flags[6] = {1, 1, 7, 7, 0xc1, 0xc7};
    (void)d;
    memset(p, 0, sizeof *p);
    p->memoryHeapCount = 1, p->memoryHeaps[0] = (VkMemoryHeap){POOL, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    p->memoryTypeCount = 6;
    for (int i = 0; i < 6; i++) p->memoryTypes[i].propertyFlags = flags[i];
}
static V f_EnumerateDeviceExtensionProperties(VkPhysicalDevice d, const char *layer, uint32_t *n, VkExtensionProperties *e) {
    static const char *names[2] = {"VK_KHR_push_descriptor", "VK_KHR_shader_fma"};
    (void)d, (void)layer;
    for (uint32_t i = 0; e && i < *n && i < 2; i++) strcpy(e[i].extensionName, names[i]), e[i].specVersion = 1;
    *n = 2;
    return VK_SUCCESS;
}
static V f_EnumeratePhysicalDevices(VkInstance i, uint32_t *n, VkPhysicalDevice *d) {
    static uint64_t device;
    (void)i;
    if (d) *d = (VkPhysicalDevice)&device;
    *n = 1;
    return VK_SUCCESS;
}
static V f_EnumerateInstanceVersion(uint32_t *v) { *v = VK_API_VERSION_1_4; return VK_SUCCESS; }
static V f_CreateInstance(const VkInstanceCreateInfo *i, A, VkInstance *out) { (void)i, (void)a; *out = calloc(1, 8); return VK_SUCCESS; }
static V f_CreateDevice(VkPhysicalDevice p, const VkDeviceCreateInfo *i, A, VkDevice *out) { (void)p, (void)i, (void)a; *out = calloc(1, 8); return VK_SUCCESS; }
static N f_GetDeviceQueue(VkDevice d, uint32_t f, uint32_t i, VkQueue *q) { (void)f, (void)i; *q = (VkQueue)d; }
static N f_nothing(void) {}

static PFN_vkVoidFunction find(const char *name) {
#define F(x) if (!strcmp(name, "vk" #x)) return (PFN_vkVoidFunction)f_##x;
    F(AllocateMemory) F(FreeMemory) F(MapMemory) F(UnmapMemory) F(BindBufferMemory) F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements)
    F(CreateShaderModule) F(DestroyShaderModule) F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout)
    F(DestroyPipelineLayout) F(CreateComputePipelines) F(DestroyPipeline) F(CmdDispatch) F(CmdBindPipeline) F(CmdBindDescriptorSets)
    F(CmdPushDescriptorSetKHR) F(CmdPushConstants) F(CmdPipelineBarrier) F(CmdCopyBuffer) F(CmdResetQueryPool) F(CmdWriteTimestamp) F(QueueSubmit)
    F(AllocateCommandBuffers) F(AllocateDescriptorSets) F(GetQueryPoolResults) F(GetPhysicalDeviceProperties) F(GetPhysicalDeviceProperties2)
    F(GetPhysicalDeviceFeatures) F(GetPhysicalDeviceFeatures2) F(GetPhysicalDeviceQueueFamilyProperties) F(GetPhysicalDeviceMemoryProperties)
    F(EnumerateDeviceExtensionProperties) F(EnumeratePhysicalDevices) F(EnumerateInstanceVersion) F(CreateInstance) F(CreateDevice) F(GetDeviceQueue)
    static const char *ok[] = {"vkDeviceWaitIdle", "vkQueueWaitIdle", "vkBeginCommandBuffer", "vkEndCommandBuffer", "vkResetCommandBuffer", "vkResetFences",
                               "vkGetFenceStatus", "vkWaitForFences", "vkResetDescriptorPool", "vkResetCommandPool"};
    static const char *create[] = {"vkCreateCommandPool", "vkCreateDescriptorPool", "vkCreateFence", "vkCreateQueryPool"};
    static const char *destroy[] = {"vkDestroyCommandPool", "vkDestroyDescriptorPool", "vkDestroyFence", "vkDestroyQueryPool"};
    static const char *nothing[] = {"vkDestroyInstance", "vkDestroyDevice", "vkUpdateDescriptorSets"};
#define IN(list, f) for (size_t i = 0; i < sizeof list / sizeof *list; i++) if (!strcmp(name, list[i])) return (PFN_vkVoidFunction)f;
    IN(ok, f_ok) IN(create, f_made) IN(destroy, f_freed) IN(nothing, f_nothing)
    return NULL;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL f_GetDeviceProcAddr(VkDevice d, const char *name) { (void)d; return find(name); }
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance i, const char *name) {
    (void)i;
    return !strcmp(name, "vkGetDeviceProcAddr") ? (PFN_vkVoidFunction)f_GetDeviceProcAddr : find(name);
}
