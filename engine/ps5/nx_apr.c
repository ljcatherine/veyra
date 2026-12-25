/* The PS5's storage DMA: see nx_apr.h.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "nx_apr.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint16_t type, flags;
    uint32_t offset, num, size;
    void *buffer;
    uint64_t map_state, sg_state;
} ampr_cb;

typedef struct {
    void *start, *end;
    int64_t offset;
    int32_t protection, memory_type;
    uint8_t flexible : 1, direct : 1, stack : 1, pooled : 1, committed : 1;
    char name[32];
} virtual_info;

int sceKernelAprResolveFilepathsToIds(const char **paths, uint32_t count, uint32_t *ids, uint32_t *error_index);
int sceKernelAprGetFileSize(uint32_t id, uint64_t *size);
int sceKernelAprSubmitCommandBufferAndGetId(ampr_cb *cb, uint32_t priority, uint32_t *id);
int sceKernelAprWaitCommandBuffer(uint32_t id);
int sceAmprCommandBufferConstructor(ampr_cb *cb);
int sceAmprCommandBufferReset(ampr_cb *cb);
int sceAmprCommandBufferSetBuffer(ampr_cb *cb, void *memory, uint32_t bytes);
int sceAmprAprCommandBufferConstructor(ampr_cb *cb, uint64_t *map, uint64_t *sg);
int sceAmprAprCommandBufferReadFile(ampr_cb *cb, uint64_t *map, uint64_t *sg, uint32_t id, void *dst, uint64_t bytes, uint64_t offset);

size_t sceKernelGetDirectMemorySize(void);
int sceKernelAllocateDirectMemory(int64_t start, int64_t end, size_t bytes, size_t alignment, int type, int64_t *physical);
int sceKernelReleaseDirectMemory(int64_t start, size_t bytes);
int sceKernelMapDirectMemory(void **address, size_t bytes, int protection, int flags, int64_t physical, size_t alignment);
int sceKernelMunmap(void *address, size_t bytes);
int sceKernelVirtualQuery(const void *address, int flags, virtual_info *info, size_t bytes);

/* Reads and writes for the CPU, the GPU and the DMA; memory type 3 for commands. */
enum { RIGHTS_ALL = 0xf3, TYPE_COMMANDS = 3, PRIORITY = 1 };
enum { SLOTS = 8, SLOT_BYTES = 256 << 10, WINDOWS = 64, PAGE = 0x4000 };
static const uint64_t LARGE = 2u << 20;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct { ampr_cb cb; uint32_t id; bool busy; } slots[SLOTS];
static uint8_t *commands;
static int64_t commands_at = -1;
static struct { uint8_t *start, *end, *window; } windows[WINDOWS];
static unsigned window_count;
static uint32_t chunk_bytes = 4u << 20, batch_reads = 4, depth_slots = 4;
static char error[96] = "none";

static bool failed(const char *call, int rc) {
    snprintf(error, sizeof error, "%s: 0x%08x", call, (unsigned)rc);
    return false;
}

const char *nx_apr_error(void) { return error; }

void nx_apr_tune(uint32_t chunk, uint32_t batch, uint32_t depth) {
    pthread_mutex_lock(&mu);
    if (chunk) chunk_bytes = chunk > 4u << 20 ? 4u << 20 : chunk < NX_APR_FILE_ALIGN ? NX_APR_FILE_ALIGN : chunk & ~(NX_APR_FILE_ALIGN - 1u);
    if (batch) batch_reads = batch > 64 ? 64 : batch;
    if (depth) depth_slots = depth > SLOTS ? SLOTS : depth;
    pthread_mutex_unlock(&mu);
}

static bool start(void) {
    if (commands) return true;
    const size_t bytes = LARGE;
    int rc = sceKernelAllocateDirectMemory(0, (int64_t)sceKernelGetDirectMemorySize(), bytes, LARGE, TYPE_COMMANDS, &commands_at);
    if (rc) return failed("sceKernelAllocateDirectMemory", rc);
    void *at = NULL;
    rc = sceKernelMapDirectMemory(&at, bytes, RIGHTS_ALL, 0, commands_at, LARGE);
    if (rc) {
        sceKernelReleaseDirectMemory(commands_at, bytes);
        return failed("sceKernelMapDirectMemory for commands", rc);
    }
    commands = at;
    memset(commands, 0, bytes);
    for (int i = 0; i < SLOTS; i++) {
        memset(&slots[i], 0, sizeof slots[i]);
        ampr_cb *cb = &slots[i].cb;
        sceAmprCommandBufferConstructor(cb);
        sceAmprAprCommandBufferConstructor(cb, &cb->map_state, &cb->sg_state);
        sceAmprCommandBufferSetBuffer(cb, commands + (size_t)i * SLOT_BYTES, SLOT_BYTES);
    }
    return true;
}

bool nx_apr_open(const char *path, uint64_t size, uint32_t *file) {
    uint32_t id = UINT32_MAX, bad = 0;
    uint64_t found = 0;
    int rc = sceKernelAprResolveFilepathsToIds(&path, 1, &id, &bad);
    if (rc || id == UINT32_MAX) return failed("sceKernelAprResolveFilepathsToIds", rc);
    rc = sceKernelAprGetFileSize(id, &found);
    if (rc || found != size) return failed("sceKernelAprGetFileSize", rc);
    pthread_mutex_lock(&mu);
    bool ok = start();
    pthread_mutex_unlock(&mu);
    *file = id;
    return ok;
}

static void *window_of(uint8_t *p, uint64_t bytes) {
    for (unsigned i = 0; i < window_count; i++)
        if (p >= windows[i].start && p < windows[i].end)
            return bytes <= (uint64_t)(windows[i].end - p) ? windows[i].window + (p - windows[i].start) : NULL;
    virtual_info info;
    memset(&info, 0, sizeof info);
    int rc = sceKernelVirtualQuery(p, 0, &info, sizeof info);
    if (rc) { failed("sceKernelVirtualQuery", rc); return NULL; }
    if (!info.direct || bytes > (uint64_t)((uint8_t *)info.end - p)) { failed("memory is not one direct mapping", info.direct); return NULL; }
    if (window_count == WINDOWS) { failed("too many windows", WINDOWS); return NULL; }
    uint64_t span = (uint64_t)((uint8_t *)info.end - (uint8_t *)info.start);
    /* Large pages need the address and the memory to agree within 2 MiB. */
    uint64_t alignment = span >= LARGE && info.offset % (int64_t)LARGE == 0 ? LARGE : PAGE;
    void *at = NULL;
    rc = sceKernelMapDirectMemory(&at, span, RIGHTS_ALL, 0, info.offset, alignment);
    if (rc) { failed("sceKernelMapDirectMemory for a window", rc); return NULL; }
    windows[window_count].start = info.start;
    windows[window_count].end = info.end;
    windows[window_count++].window = at;
    return (uint8_t *)at + (p - (uint8_t *)info.start);
}

void *nx_apr_window(void *p, uint64_t bytes) {
    pthread_mutex_lock(&mu);
    void *w = window_of(p, bytes);
    pthread_mutex_unlock(&mu);
    return w;
}

static bool finish(int i) {
    if (!slots[i].busy) return true;
    slots[i].busy = false;
    int rc = sceKernelAprWaitCommandBuffer(slots[i].id);
    return rc == 0 || failed("sceKernelAprWaitCommandBuffer", rc);
}

bool nx_apr_read(uint32_t file, void *window, uint64_t bytes, uint64_t offset) {
    pthread_mutex_lock(&mu);
    bool ok = start();
    uint8_t *dst = window;
    for (unsigned turn = 0; ok && bytes; turn++) {
        int i = (int)(turn % depth_slots);
        ampr_cb *cb = &slots[i].cb;
        ok = finish(i);
        if (!ok) break;
        sceAmprCommandBufferReset(cb);
        for (uint32_t k = 0; ok && k < batch_reads && bytes; k++) {
            uint64_t n = bytes < chunk_bytes ? bytes : chunk_bytes;
            int rc = sceAmprAprCommandBufferReadFile(cb, &cb->map_state, &cb->sg_state, file, dst, n, offset);
            if (rc) ok = failed("sceAmprAprCommandBufferReadFile", rc);
            dst += n, offset += n, bytes -= n;
        }
        if (!ok) break;
        int rc = sceKernelAprSubmitCommandBufferAndGetId(cb, PRIORITY, &slots[i].id);
        if (rc) ok = failed("sceKernelAprSubmitCommandBufferAndGetId", rc);
        else slots[i].busy = true;
    }
    for (int i = 0; i < SLOTS; i++) ok = finish(i) && ok; /* also after a failure: the DMA must not write later */
    pthread_mutex_unlock(&mu);
    return ok;
}

void nx_apr_close(void) {
    pthread_mutex_lock(&mu);
    while (window_count) {
        window_count--;
        sceKernelMunmap(windows[window_count].window, (size_t)(windows[window_count].end - windows[window_count].start));
    }
    if (commands) {
        sceKernelMunmap(commands, LARGE);
        sceKernelReleaseDirectMemory(commands_at, LARGE);
        commands = NULL;
    }
    pthread_mutex_unlock(&mu);
}
