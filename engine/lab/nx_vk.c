/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "nx_vk.h"

#define X(name) PFN_vk##name vk##name;
NX_VK_INSTANCE(X)
NX_VK_DEVICE(X)
#undef X

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance, const char *);

PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    return vk_icdGetInstanceProcAddr(instance, name);
}

static PFN_vkCreateDevice create_device;

VkResult vkCreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc, VkInstance *out) {
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create) return VK_ERROR_INCOMPATIBLE_DRIVER;
    VkResult rc = create(info, alloc, out);
    if (rc != VK_SUCCESS) return rc;
#define X(name) vk##name = (PFN_vk##name)vk_icdGetInstanceProcAddr(*out, "vk" #name);
    NX_VK_INSTANCE(X)
#undef X
    create_device = (PFN_vkCreateDevice)vk_icdGetInstanceProcAddr(*out, "vkCreateDevice");
    return rc;
}

VkResult vkCreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *alloc,
                        VkDevice *out) {
    if (!create_device) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult rc = create_device(physical, info, alloc, out);
    if (rc != VK_SUCCESS) return rc;
#define X(name) vk##name = (PFN_vk##name)vkGetDeviceProcAddr(*out, "vk" #name);
    NX_VK_DEVICE(X)
#undef X
    return rc;
}
