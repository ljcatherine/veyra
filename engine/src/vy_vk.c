/* See vy_vk.h. SPDX-License-Identifier: GPL-3.0-or-later */
#include "vy_vk.h"

#include <stddef.h>
#if defined(_WIN32)
#include <windows.h>
#elif !defined(__PROSPERO__)
#include <dlfcn.h>
#endif

#define X(name) PFN_vk##name vk##name;
VY_VK_INSTANCE(X)
VY_VK_DEVICE(X)
#undef X

#ifdef __PROSPERO__
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance, const char *);
PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    return vk_icdGetInstanceProcAddr(instance, name);
}
#else
/* The system's loader, opened when the first command is asked for: a computer without Vulkan can still start the program. */
PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    static PFN_vkGetInstanceProcAddr get;
    if (!get) {
#ifdef _WIN32
        HMODULE loader = LoadLibraryA("vulkan-1.dll");
        if (loader) get = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(loader, "vkGetInstanceProcAddr");
#else
        void *loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (loader) get = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
#endif
        if (!get) return NULL;
    }
    return get(instance, name);
}
#endif

static PFN_vkCreateDevice create_device;

VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc, VkInstance *out) {
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create) return VK_ERROR_INCOMPATIBLE_DRIVER;
    VkResult rc = create(info, alloc, out);
    if (rc != VK_SUCCESS) return rc;
#define X(name) vk##name = (PFN_vk##name)vkGetInstanceProcAddr(*out, "vk" #name);
    VY_VK_INSTANCE(X)
#undef X
    create_device = (PFN_vkCreateDevice)vkGetInstanceProcAddr(*out, "vkCreateDevice");
    return rc;
}

VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *alloc,
                        VkDevice *out) {
    if (!create_device) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc = create_device(physical, info, alloc, out);
    if (rc != VK_SUCCESS) return rc;
#define X(name) vk##name = (PFN_vk##name)vkGetDeviceProcAddr(*out, "vk" #name);
    VY_VK_DEVICE(X)
#undef X
    return rc;
}
