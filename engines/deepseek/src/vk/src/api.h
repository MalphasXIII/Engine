// Internal: Vulkan entry points, resolved at run time from vulkan-1.dll.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#define ENG_VK_GLOBAL(X) X(vkCreateInstance) X(vkEnumerateInstanceVersion) X(vkEnumerateInstanceLayerProperties)

#define ENG_VK_INSTANCE(X)                                                                          \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2)            \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties2)                         \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties)             \
    X(vkCreateDevice) X(vkGetDeviceProcAddr)                                                        \
    X(vkCreateDebugUtilsMessengerEXT) X(vkDestroyDebugUtilsMessengerEXT)

#define ENG_VK_DEVICE(X)                                                                            \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkQueueSubmit2) X(vkDeviceWaitIdle)                    \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory)     \
    X(vkGetBufferDeviceAddress) X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory)                  \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkResetCommandPool)                            \
    X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)                       \
    X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdPipelineBarrier2) X(vkCmdBindPipeline)             \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdWriteTimestamp2)                                  \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkResetQueryPool) X(vkGetQueryPoolResults)         \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue)    \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout)                      \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline)                     \
    X(vkGetMemoryHostPointerPropertiesEXT) X(vkGetPipelineExecutablePropertiesKHR)                  \
    X(vkGetPipelineExecutableStatisticsKHR) X(vkGetPipelineExecutableInternalRepresentationsKHR)    \
    X(vkGetDeviceFaultInfoEXT)

namespace eng::vk {

struct Api {
#define ENG_VK_MEMBER(f) PFN_##f f = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    ENG_VK_GLOBAL(ENG_VK_MEMBER)
    ENG_VK_INSTANCE(ENG_VK_MEMBER)
    ENG_VK_DEVICE(ENG_VK_MEMBER)
#undef ENG_VK_MEMBER
};

}  // namespace eng::vk
