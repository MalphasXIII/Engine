#include <cstdio>
#include "vk/device.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>

#include "api.h"

namespace eng::vk {

const char* err_name(Err e) {
    switch (e) {
        case Err::Ok: return "Ok";
        case Err::NoLoader: return "NoLoader";
        case Err::NoDevice: return "NoDevice";
        case Err::Unsupported: return "Unsupported";
        case Err::BudgetExceeded: return "BudgetExceeded";
        case Err::OutOfDeviceMemory: return "OutOfDeviceMemory";
        case Err::OutOfHostMemory: return "OutOfHostMemory";
        case Err::DeviceLost: return "DeviceLost";
        case Err::Timeout: return "Timeout";
        case Err::InvalidArgument: return "InvalidArgument";
        case Err::Other: return "Other";
    }
    return "?";
}

namespace {

// Non-dispatchable handles are pointers on 64-bit targets; the public header stores them as integers.
template <class H> uint64_t to_int(H h) { return reinterpret_cast<uint64_t>(h); }
template <class H> H as(uint64_t v) { return reinterpret_cast<H>(v); }

constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

std::string mib(uint64_t b) { return std::to_string(b >> 20) + " MiB"; }

struct QueueState {
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t next = 1;
    std::mutex mutex;
};

}  // namespace

struct DeviceImpl {
    HMODULE dll = nullptr;
    Api f;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    DeviceOptions opt;
    DeviceInfo info;
    VkPhysicalDeviceMemoryProperties mem{};
    uint32_t vram_heap = 0;
    std::vector<uint32_t> families;                     // the ones we use, for concurrent sharing
    std::vector<std::unique_ptr<QueueState>> queues;    // compute..., transfer
    std::atomic<bool> lost{false};
    std::atomic<int> injected{0};
    std::mutex alloc_mutex;
    uint64_t vram_ours = 0;
    bool fault_ext = false;
    mutable std::mutex msg_mutex;
    std::vector<std::string> messages;
    bool profiling = false;
    std::vector<Device::Step> steps;
    bool tracing = false;
    struct Raw { std::string name; const char* tag; bool transfer; uint64_t t0, t1, moved[3]; };
    std::vector<Raw> raw;
    bool calibrated = false;
    PFN_vkGetCalibratedTimestampsKHR clocks = nullptr;
    struct Pair { uint64_t card = 0; double host = 0; } origin;
    bool read_clocks(Pair& p) {
        if (!clocks) return false;
        const VkCalibratedTimestampInfoKHR ask[2] = {{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, VK_TIME_DOMAIN_DEVICE_KHR},
                                                     {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, nullptr, VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR}};
        uint64_t t[2] = {}, deviation = 0;
        if (clocks(dev, 2, ask, t, &deviation) != VK_SUCCESS) return false;
        LARGE_INTEGER q;
        QueryPerformanceFrequency(&q);
        p = {t[0], static_cast<double>(t[1]) * 1e6 / static_cast<double>(q.QuadPart)};
        return true;
    }

    ~DeviceImpl();
    Status fail(VkResult r, const char* what);
    Status make_instance();
    Status pick_device();
    Status make_device();
    MemoryBudget budget() const;
    int memory_type(uint32_t bits, Memory where) const;
    Status finish_buffer(Buffer& b, const VkMemoryAllocateInfo& ai);
    std::string fault_text() const;
};

namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                          const VkDebugUtilsMessengerCallbackDataEXT* d, void* user) {
    auto* impl = static_cast<DeviceImpl*>(user);
    // The loader's own notices (e.g. no layer in the registry, when the SDK is only unpacked) say
    // nothing about this program: shown, not recorded.
    if (d->pMessageIdName && !std::strcmp(d->pMessageIdName, "Loader Message")) {
        std::fprintf(stderr, "vulkan loader: %s\n", d->pMessage ? d->pMessage : "");
        return VK_FALSE;
    }
    std::lock_guard lock(impl->msg_mutex);
    impl->messages.emplace_back(std::string(d->pMessageIdName ? d->pMessageIdName : "") + ": " + (d->pMessage ? d->pMessage : ""));
    return VK_FALSE;
}

Status bad(const char* msg) { return {Err::InvalidArgument, msg}; }
Status gone() { return {Err::DeviceLost, "the device was lost earlier"}; }

}  // namespace

std::string DeviceImpl::fault_text() const {
    if (!fault_ext || !f.vkGetDeviceFaultInfoEXT) return {};
    VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    if (f.vkGetDeviceFaultInfoEXT(dev, &counts, nullptr) < 0) return {};
    std::vector<VkDeviceFaultAddressInfoEXT> addr(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
    counts.vendorBinarySize = 0;
    VkDeviceFaultInfoEXT fi{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    fi.pAddressInfos = addr.data();
    fi.pVendorInfos = vendor.data();
    if (f.vkGetDeviceFaultInfoEXT(dev, &counts, &fi) < 0) return {};
    return std::string(" (driver report: ") + fi.description + ")";
}

Status DeviceImpl::fail(VkResult r, const char* what) {
    std::string m = std::string(what) + " failed: VkResult " + std::to_string(static_cast<int>(r));
    switch (r) {
        case VK_ERROR_DEVICE_LOST: {
            const bool first = !lost.exchange(true);
            return {Err::DeviceLost, std::string(what) + ": device lost" + (first && dev ? fault_text() : "")};
        }
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return {Err::OutOfDeviceMemory, m};
        case VK_ERROR_OUT_OF_HOST_MEMORY: return {Err::OutOfHostMemory, m};
        case VK_TIMEOUT: return {Err::Timeout, std::string(what) + ": timeout"};
        case VK_ERROR_FEATURE_NOT_PRESENT:
        case VK_ERROR_EXTENSION_NOT_PRESENT: return {Err::Unsupported, m};
        default: return {Err::Other, m};
    }
}

DeviceImpl::~DeviceImpl() {
    if (dev) {
        f.vkDeviceWaitIdle(dev);
        for (auto& q : queues)
            if (q->timeline) f.vkDestroySemaphore(dev, q->timeline, nullptr);
        f.vkDestroyDevice(dev, nullptr);
    }
    if (messenger) f.vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance) f.vkDestroyInstance(instance, nullptr);
    if (dll) FreeLibrary(dll);
}

Status DeviceImpl::make_instance() {
    dll = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) return {Err::NoLoader, "vulkan-1.dll not found: install a GPU driver with Vulkan support"};
    f.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(dll, "vkGetInstanceProcAddr")));
    if (!f.vkGetInstanceProcAddr) return {Err::NoLoader, "vulkan-1.dll has no vkGetInstanceProcAddr"};
#define ENG_VK_LOAD(fn) f.fn = reinterpret_cast<PFN_##fn>(f.vkGetInstanceProcAddr(nullptr, #fn));
    ENG_VK_GLOBAL(ENG_VK_LOAD)
#undef ENG_VK_LOAD
    uint32_t version = 0;
    if (!f.vkEnumerateInstanceVersion || f.vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_3)
        return {Err::NoLoader, "Vulkan 1.3 loader required"};

    std::vector<const char*> layers, exts;
    if (opt.validation) {
        uint32_t n = 0;
        f.vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> props(n);
        f.vkEnumerateInstanceLayerProperties(&n, props.data());
        const bool found = std::any_of(props.begin(), props.end(), [](const VkLayerProperties& p) { return !std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation"); });
        if (!found)
            return {Err::Unsupported, "validation requested, but the loader does not find VK_LAYER_KHRONOS_validation (set VK_ADD_LAYER_PATH to the SDK's Bin)"};
        layers.push_back("VK_LAYER_KHRONOS_validation");
        exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "eng_vk";
    app.apiVersion = VK_API_VERSION_1_3;
    VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
    mi.pfnUserCallback = on_message;
    mi.pUserData = this;
    const VkValidationFeatureEnableEXT sync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT vf{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    vf.enabledValidationFeatureCount = 1;
    vf.pEnabledValidationFeatures = &sync;
    if (opt.validation && opt.validation_sync) mi.pNext = &vf;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    if (opt.validation) ci.pNext = &mi;
    ci.pApplicationInfo = &app;
    ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.data();
    ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    ci.ppEnabledExtensionNames = exts.data();
    if (VkResult r = f.vkCreateInstance(&ci, nullptr, &instance); r != VK_SUCCESS) return fail(r, "vkCreateInstance");
#define ENG_VK_LOAD(fn) f.fn = reinterpret_cast<PFN_##fn>(f.vkGetInstanceProcAddr(instance, #fn));
    ENG_VK_INSTANCE(ENG_VK_LOAD)
#undef ENG_VK_LOAD
    if (opt.validation && f.vkCreateDebugUtilsMessengerEXT) {
        mi.pNext = nullptr;
        if (VkResult r = f.vkCreateDebugUtilsMessengerEXT(instance, &mi, nullptr, &messenger); r != VK_SUCCESS)
            return fail(r, "vkCreateDebugUtilsMessengerEXT");
    }
    return {};
}

Status DeviceImpl::pick_device() {
    uint32_t n = 0;
    f.vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> all(n);
    if (n) f.vkEnumeratePhysicalDevices(instance, &n, all.data());
    std::string seen;
    uint64_t best = 0;
    for (VkPhysicalDevice p : all) {
        VkPhysicalDeviceProperties2 pr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        f.vkGetPhysicalDeviceProperties2(p, &pr);
        VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        f.vkGetPhysicalDeviceMemoryProperties2(p, &mp);
        seen += std::string(seen.empty() ? "" : ", ") + pr.properties.deviceName;
        if (pr.properties.vendorID != 0x1002 || pr.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            pr.properties.apiVersion < VK_API_VERSION_1_3)
            continue;
        uint64_t vram = 0;
        uint32_t heap = 0;
        for (uint32_t h = 0; h < mp.memoryProperties.memoryHeapCount; ++h) {
            const VkMemoryHeap& mh = mp.memoryProperties.memoryHeaps[h];
            if ((mh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mh.size > vram) { vram = mh.size; heap = h; }
        }
        if (vram > best) { best = vram; phys = p; vram_heap = heap; mem = mp.memoryProperties; }
    }
    if (!phys) return {Err::NoDevice, "no discrete AMD GPU with Vulkan 1.3; devices found: " + (seen.empty() ? std::string("none") : seen)};
    return {};
}

Status DeviceImpl::make_device() {
    uint32_t n = 0;
    f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    f.vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, ext.data());
    auto has = [&](const char* name) { return std::any_of(ext.begin(), ext.end(), [&](const VkExtensionProperties& e) { return !std::strcmp(e.extensionName, name); }); };

    // Properties.
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT ph{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceProperties2 pr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    pr.pNext = &p11; p11.pNext = &p12; p12.pNext = &p13;
    const bool ext_host = has(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (ext_host) p13.pNext = &ph;
    f.vkGetPhysicalDeviceProperties2(phys, &pr);
    info.name = pr.properties.deviceName;
    info.driver = std::string(p12.driverName) + " " + p12.driverInfo;
    info.api_version = pr.properties.apiVersion;
    info.timestamp_ns = pr.properties.limits.timestampPeriod;
    info.max_buffer = p13.maxBufferSize;
    info.max_allocation = p11.maxMemoryAllocationSize;
    info.min_subgroup = p13.minSubgroupSize;
    info.max_subgroup = p13.maxSubgroupSize;
    info.dot8_accelerated = p13.integerDotProduct4x8BitPackedSignedAccelerated;
    info.vram_bytes = mem.memoryHeaps[vram_heap].size;
    for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
        const VkMemoryType& mt = mem.memoryTypes[t];
        constexpr VkMemoryPropertyFlags both = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        if ((mt.propertyFlags & both) == both) info.vram_mapped_bytes = std::max<uint64_t>(info.vram_mapped_bytes, mem.memoryHeaps[mt.heapIndex].size);
    }

    // Features.
    VkPhysicalDeviceFaultFeaturesEXT ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT fp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR fe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 have{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13;
    void** tail = &f13.pNext;
    auto chain = [&](auto& s, bool on) { if (on) { *tail = &s; tail = &s.pNext; } };
    fault_ext = has(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    chain(ff, fault_ext);
    chain(fp, has(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME));
    chain(fc, has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME));
    chain(fe, opt.pipeline_stats && has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME));
    f.vkGetPhysicalDeviceFeatures2(phys, &have);

    std::string missing;
    auto need = [&](bool ok, const char* what) { if (!ok) missing += std::string(missing.empty() ? "" : ", ") + what; };
    need(have.features.shaderInt64, "shaderInt64");
    need(have.features.shaderInt16, "shaderInt16");
    need(f12.shaderFloat16, "shaderFloat16");
    need(f12.shaderInt8, "shaderInt8");
    need(f12.scalarBlockLayout, "scalarBlockLayout");
    need(f12.bufferDeviceAddress, "bufferDeviceAddress");
    need(f12.timelineSemaphore, "timelineSemaphore");
    need(f12.hostQueryReset, "hostQueryReset");
    need(f13.synchronization2, "synchronization2");
    need(f13.maintenance4, "maintenance4");
    need(f13.subgroupSizeControl, "subgroupSizeControl");
    need(f13.computeFullSubgroups, "computeFullSubgroups");
    need(f13.shaderIntegerDotProduct, "shaderIntegerDotProduct");
    need(p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 64, "subgroup sizes 32 and 64");
    need((p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0, "required subgroup size in compute");
    need((p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0, "clustered subgroup operations");
    need(has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME), VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (!missing.empty()) return {Err::Unsupported, info.name + " lacks: " + missing};

    std::vector<const char*> enable{VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    auto optional = [&](bool ok, const char* name) {
        if (ok) enable.push_back(name); else info.notes.push_back(std::string(name) + " not available");
        return ok;
    };
    info.host_import = optional(ext_host, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    info.host_import_alignment = ext_host ? ph.minImportedHostPointerAlignment : 0;
    const char* clock_ext = has("VK_KHR_calibrated_timestamps") ? "VK_KHR_calibrated_timestamps" : "VK_EXT_calibrated_timestamps";
    calibrated = optional(has(clock_ext), clock_ext);
    info.memory_priority = optional(fp.memoryPriority, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    fault_ext = optional(ff.deviceFault, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    if (optional(fc.cooperativeMatrix && f12.vulkanMemoryModel && f11.storageBuffer16BitAccess, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        const auto list = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(f.vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        uint32_t count = 0;
        if (list) list(phys, &count, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> v(count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (list) list(phys, &count, v.data());
        for (const auto& m : v)
            if (m.scope == VK_SCOPE_SUBGROUP_KHR)
                info.matrices.push_back({m.MSize, m.NSize, m.KSize, static_cast<uint32_t>(m.AType), static_cast<uint32_t>(m.BType), static_cast<uint32_t>(m.CType), static_cast<uint32_t>(m.ResultType), m.saturatingAccumulation != 0});
    }
    if (opt.pipeline_stats) info.pipeline_stats = optional(fe.pipelineExecutableInfo, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

    // Enable only what we use.
    VkPhysicalDeviceFaultFeaturesEXT ef{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    ef.deviceFault = VK_TRUE;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT ep{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    ep.memoryPriority = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ee{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    ee.pipelineExecutableInfo = VK_TRUE;
    VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e13.synchronization2 = e13.maintenance4 = e13.subgroupSizeControl = e13.computeFullSubgroups = e13.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    e12.shaderFloat16 = e12.shaderInt8 = e12.scalarBlockLayout = e12.bufferDeviceAddress = e12.timelineSemaphore = e12.hostQueryReset = VK_TRUE;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    ec.cooperativeMatrix = VK_TRUE;
    if (!info.matrices.empty()) e12.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    e11.storageBuffer16BitAccess = VK_TRUE;
    want.features.shaderInt64 = want.features.shaderInt16 = VK_TRUE;
    want.pNext = &e12; e12.pNext = &e13;
    tail = &e13.pNext;
    chain(ef, fault_ext);
    chain(ep, info.memory_priority);
    chain(ec, !info.matrices.empty());
    chain(e11, !info.matrices.empty());
    chain(ee, info.pipeline_stats);

    // Queues: compute without graphics if possible (keeps clear of the desktop's queue), and a
    // transfer-only family for DMA.
    uint32_t nf = 0;
    f.vkGetPhysicalDeviceQueueFamilyProperties(phys, &nf, nullptr);
    std::vector<VkQueueFamilyProperties> fam(nf);
    f.vkGetPhysicalDeviceQueueFamilyProperties(phys, &nf, fam.data());
    int compute = -1, transfer = -1;
    for (uint32_t i = 0; i < nf; ++i) {
        const VkQueueFlags q = fam[i].queueFlags;
        const bool gfx = q & VK_QUEUE_GRAPHICS_BIT, cmp = q & VK_QUEUE_COMPUTE_BIT;
        if (cmp && (compute < 0 || (!gfx && (fam[compute].queueFlags & VK_QUEUE_GRAPHICS_BIT)))) compute = static_cast<int>(i);
        if ((q & VK_QUEUE_TRANSFER_BIT) && !gfx && !cmp && transfer < 0) transfer = static_cast<int>(i);
    }
    if (compute < 0) return {Err::Unsupported, "no compute queue"};
    info.dedicated_transfer = transfer >= 0;
    if (transfer < 0) { transfer = compute; info.notes.push_back("no dedicated transfer queue"); }
    const uint32_t spare = transfer == compute ? 1u : 0u;
    if (fam[compute].queueCount < 1 + spare) return {Err::Unsupported, "not enough queues"};
    const uint32_t nc = std::clamp(opt.compute_queues, 1u, fam[compute].queueCount - spare);
    info.compute_queues = nc;
    const std::vector<float> prio(nc + 1, 1.0f);
    std::vector<VkDeviceQueueCreateInfo> qi;
    auto family = [&](int idx, uint32_t count) {
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = static_cast<uint32_t>(idx);
        q.queueCount = count;
        q.pQueuePriorities = prio.data();
        qi.push_back(q);
        families.push_back(static_cast<uint32_t>(idx));
    };
    family(compute, nc + spare);
    if (!spare) family(transfer, 1);

    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.pNext = &want;
    ci.queueCreateInfoCount = static_cast<uint32_t>(qi.size());
    ci.pQueueCreateInfos = qi.data();
    ci.enabledExtensionCount = static_cast<uint32_t>(enable.size());
    ci.ppEnabledExtensionNames = enable.data();
    if (VkResult r = f.vkCreateDevice(phys, &ci, nullptr, &dev); r != VK_SUCCESS) return fail(r, "vkCreateDevice");
#define ENG_VK_LOAD(fn) f.fn = reinterpret_cast<PFN_##fn>(f.vkGetDeviceProcAddr(dev, #fn));
    ENG_VK_DEVICE(ENG_VK_LOAD)
#undef ENG_VK_LOAD

    for (uint32_t i = 0; i <= nc; ++i) {
        auto q = std::make_unique<QueueState>();
        const bool dma = i == nc;
        q->family = static_cast<uint32_t>(dma ? transfer : compute);
        f.vkGetDeviceQueue(dev, q->family, dma ? (spare ? nc : 0) : i, &q->queue);
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        si.pNext = &ti;
        const VkResult r = f.vkCreateSemaphore(dev, &si, nullptr, &q->timeline);
        queues.push_back(std::move(q));
        if (r != VK_SUCCESS) return fail(r, "vkCreateSemaphore");
    }
    return {};
}

MemoryBudget DeviceImpl::budget() const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    mp.pNext = &b;
    f.vkGetPhysicalDeviceMemoryProperties2(phys, &mp);
    return {b.heapBudget[vram_heap], b.heapUsage[vram_heap], vram_ours, opt.vram_cap};
}

int DeviceImpl::memory_type(uint32_t bits, Memory where) const {
    constexpr VkMemoryPropertyFlags L = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, V = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                    C = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, K = VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                    X = VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    VkMemoryPropertyFlags need = 0, avoid = X;
    switch (where) {
        case Memory::Device: need = L; avoid |= V; break;
        case Memory::DeviceMapped: need = L | V | C; break;
        case Memory::Upload: need = V | C; avoid |= L | K; break;
        case Memory::Readback: need = V | C | K; avoid |= L; break;
    }
    for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
        const VkMemoryPropertyFlags p = mem.memoryTypes[t].propertyFlags;
        if ((bits >> t & 1) && (p & need) == need && !(p & avoid)) return static_cast<int>(t);
    }
    if (where == Memory::Device) {   // with Resizable BAR every VRAM type may be host-visible
        for (uint32_t t = 0; t < mem.memoryTypeCount; ++t)
            if ((bits >> t & 1) && (mem.memoryTypes[t].propertyFlags & (L | X)) == L && mem.memoryTypes[t].heapIndex == vram_heap) return static_cast<int>(t);
    }
    return -1;
}

Status DeviceImpl::finish_buffer(Buffer& b, const VkMemoryAllocateInfo& ai) {
    VkDeviceMemory m = VK_NULL_HANDLE;
    if (VkResult r = f.vkAllocateMemory(dev, &ai, nullptr, &m); r != VK_SUCCESS) return fail(r, "vkAllocateMemory");
    b.memory_ = to_int(m);
    if (VkResult r = f.vkBindBufferMemory(dev, as<VkBuffer>(b.buffer_), m, 0); r != VK_SUCCESS) return fail(r, "vkBindBufferMemory");
    VkBufferDeviceAddressInfo di{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    di.buffer = as<VkBuffer>(b.buffer_);
    b.address_ = f.vkGetBufferDeviceAddress(dev, &di);
    return {};
}

// ---- Buffer, Pipeline, Cmd -------------------------------------------------------------------

Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if (this != &o) {
        reset();
        dev_ = o.dev_; buffer_ = o.buffer_; memory_ = o.memory_; size_ = o.size_;
        address_ = o.address_; charged_ = o.charged_; mapped_ = o.mapped_;
        o.dev_ = nullptr; o.buffer_ = o.memory_ = o.size_ = o.address_ = o.charged_ = 0; o.mapped_ = nullptr;
    }
    return *this;
}

void Buffer::reset() {
    if (dev_) {
        if (buffer_) dev_->f.vkDestroyBuffer(dev_->dev, as<VkBuffer>(buffer_), nullptr);
        if (memory_) dev_->f.vkFreeMemory(dev_->dev, as<VkDeviceMemory>(memory_), nullptr);   // also unmaps
        if (charged_) {
            std::lock_guard lock(dev_->alloc_mutex);
            dev_->vram_ours -= charged_;
        }
    }
    dev_ = nullptr;
    buffer_ = memory_ = size_ = address_ = charged_ = 0;
    mapped_ = nullptr;
}

Pipeline& Pipeline::operator=(Pipeline&& o) noexcept {
    if (this != &o) {
        reset();
        dev_ = o.dev_; pipeline_ = o.pipeline_; layout_ = o.layout_, name_ = std::move(o.name_);
        o.dev_ = nullptr; o.pipeline_ = o.layout_ = 0;
    }
    return *this;
}

void Pipeline::reset() {
    if (dev_) {
        if (pipeline_) dev_->f.vkDestroyPipeline(dev_->dev, as<VkPipeline>(pipeline_), nullptr);
        if (layout_) dev_->f.vkDestroyPipelineLayout(dev_->dev, as<VkPipelineLayout>(layout_), nullptr);
    }
    dev_ = nullptr;
    pipeline_ = layout_ = 0;
}

Cmd& Cmd::operator=(Cmd&& o) noexcept {
    if (this != &o) {
        reset();
        dev_ = o.dev_; cmd_ = o.cmd_; pool_ = o.pool_; queries_ = o.queries_; family_ = o.family_;
        steps_ = std::move(o.steps_), since_ = std::move(o.since_);
        o.dev_ = nullptr; o.cmd_ = nullptr; o.pool_ = o.queries_ = 0;
    }
    return *this;
}

void Cmd::reset() {
    if (dev_) {
        if (queries_) dev_->f.vkDestroyQueryPool(dev_->dev, as<VkQueryPool>(queries_), nullptr);
        if (pool_) dev_->f.vkDestroyCommandPool(dev_->dev, as<VkCommandPool>(pool_), nullptr);
    }
    dev_ = nullptr;
    cmd_ = nullptr;
    pool_ = queries_ = 0;
}

void Cmd::harvest() {
    if (steps_.size() > 1 && dev_->profiling) {
        uint64_t t[kTimestamps];
        const uint32_t n = static_cast<uint32_t>(steps_.size());
        if (dev_->f.vkGetQueryPoolResults(dev_->dev, as<VkQueryPool>(queries_), kTimestamps, n, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            for (uint32_t i = 1; i < n; ++i) {
                auto& all = dev_->steps;
                auto it = std::find_if(all.begin(), all.end(), [&](const auto& s) { return s.name == steps_[i]; });
                if (it == all.end()) it = all.insert(all.end(), {steps_[i]});
                it->ms += static_cast<double>(t[i] - t[i - 1]) * dev_->info.timestamp_ns * 1e-6, ++it->count;
                if (dev_->tracing && i <= kept_.size())
                    dev_->raw.push_back({steps_[i], kept_[i - 1].tag, family_ != dev_->queues.front()->family, t[i - 1], t[i], {kept_[i - 1].moved[0], kept_[i - 1].moved[1], kept_[i - 1].moved[2]}});
            }
    }
    steps_.clear(), since_.clear(), kept_.clear(), pending_ = false, tag_ = "";
    moved_[0] = moved_[1] = moved_[2] = 0;
}

Status Cmd::begin() {
    if (!cmd_) return bad("empty Cmd");
    if (dev_->lost) return gone();
    harvest();
    if (VkResult r = dev_->f.vkResetCommandPool(dev_->dev, as<VkCommandPool>(pool_), 0); r != VK_SUCCESS) return dev_->fail(r, "vkResetCommandPool");
    dev_->f.vkResetQueryPool(dev_->dev, as<VkQueryPool>(queries_), 0, 2 * kTimestamps);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    const VkResult r = dev_->f.vkBeginCommandBuffer(static_cast<VkCommandBuffer>(cmd_), &bi);
    if (r != VK_SUCCESS) return dev_->fail(r, "vkBeginCommandBuffer");
    if (dev_->profiling) {
        steps_.push_back({});
        dev_->f.vkCmdWriteTimestamp2(static_cast<VkCommandBuffer>(cmd_), VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, as<VkQueryPool>(queries_), kTimestamps);
    }
    return {};
}

Status Cmd::end() {
    if (!cmd_) return bad("empty Cmd");
    if (dev_->tracing && (pending_ || moved_[0] + moved_[1] + moved_[2])) stamp();
    const VkResult r = dev_->f.vkEndCommandBuffer(static_cast<VkCommandBuffer>(cmd_));
    return r == VK_SUCCESS ? Status{} : dev_->fail(r, "vkEndCommandBuffer");
}

void Cmd::copy(const Buffer& src, uint64_t src_off, const Buffer& dst, uint64_t dst_off, uint64_t bytes) {
    const VkBufferCopy c{src_off, dst_off, bytes};
    dev_->f.vkCmdCopyBuffer(static_cast<VkCommandBuffer>(cmd_), as<VkBuffer>(src.buffer_), as<VkBuffer>(dst.buffer_), 1, &c);
}

void Cmd::fill(const Buffer& dst, uint64_t off, uint64_t bytes, uint32_t value) {
    dev_->f.vkCmdFillBuffer(static_cast<VkCommandBuffer>(cmd_), as<VkBuffer>(dst.buffer_), off, bytes, value);
}

void Cmd::dispatch(const Pipeline& p, const void* push, uint32_t push_bytes, uint32_t x, uint32_t y, uint32_t z) {
    const VkCommandBuffer c = static_cast<VkCommandBuffer>(cmd_);
    dev_->f.vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, as<VkPipeline>(p.pipeline_));
    if (push_bytes) dev_->f.vkCmdPushConstants(c, as<VkPipelineLayout>(p.layout_), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    dev_->f.vkCmdDispatch(c, x, y, z);
    if (dev_->tracing) pending_ = true;
    else if (dev_->profiling) since_ += (since_.empty() ? "" : " + ") + p.name_;
}

void Cmd::barrier() {
    const bool dma = family_ == dev_->queues.back()->family && dev_->info.dedicated_transfer;
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    const VkPipelineStageFlags2 work = VK_PIPELINE_STAGE_2_TRANSFER_BIT | (dma ? 0 : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    m.srcStageMask = work;
    m.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | (dma ? 0 : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    m.dstStageMask = work | VK_PIPELINE_STAGE_2_HOST_BIT;
    m.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT |
                      (dma ? 0 : VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &m;
    dev_->f.vkCmdPipelineBarrier2(static_cast<VkCommandBuffer>(cmd_), &d);
    if (!dma && !dev_->tracing && !since_.empty()) stamp();
}

void Cmd::tag(const char* name) {
    if (dev_->tracing && pending_ && name != tag_) stamp();
    tag_ = name;
}

void Cmd::stamp() {
    pending_ = false;
    if (!dev_->profiling || steps_.empty() || steps_.size() >= kTimestamps) return;
    const bool dma = family_ != dev_->queues.front()->family;
    dev_->f.vkCmdWriteTimestamp2(static_cast<VkCommandBuffer>(cmd_), dma ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, as<VkQueryPool>(queries_),
                                 kTimestamps + static_cast<uint32_t>(steps_.size()));
    steps_.push_back(std::move(since_));
    if (dev_->tracing) kept_.push_back({tag_, {moved_[0], moved_[1], moved_[2]}});
    moved_[0] = moved_[1] = moved_[2] = 0;
    since_.clear();
}

void Cmd::timestamp(uint32_t slot) {
    if (slot >= kTimestamps) return;
    // Wait for all earlier work, then stamp at the top of the pipe. A stamp at ALL_COMMANDS or
    // COMPUTE_SHADER does not hold back the next dispatch, and this driver then often writes it only
    // when that dispatch is over: 15 ms of work were measured as 16 us.
    barrier();
    dev_->f.vkCmdWriteTimestamp2(static_cast<VkCommandBuffer>(cmd_), VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, as<VkQueryPool>(queries_), slot);
}

Result<double> Cmd::seconds(uint32_t from, uint32_t to) const {
    if (!cmd_ || from >= kTimestamps || to >= kTimestamps) return bad("bad timestamp slot");
    if (dev_->lost) return gone();
    uint64_t t[2] = {};
    const uint32_t slot[2] = {from, to};
    for (int i = 0; i < 2; ++i) {
        const VkResult r = dev_->f.vkGetQueryPoolResults(dev_->dev, as<VkQueryPool>(queries_), slot[i], 1, 8, &t[i], 8, VK_QUERY_RESULT_64_BIT);
        if (r == VK_NOT_READY) return Status{Err::InvalidArgument, "timestamp not written yet"};
        if (r != VK_SUCCESS) return dev_->fail(r, "vkGetQueryPoolResults");
    }
    return static_cast<double>(t[1] - t[0]) * dev_->info.timestamp_ns * 1e-9;
}

// ---- Device ----------------------------------------------------------------------------------

Device::Device(std::unique_ptr<DeviceImpl> i) : impl_(std::move(i)) {}
Device::~Device() = default;

Result<std::unique_ptr<Device>> Device::create(const DeviceOptions& opt) {
    auto impl = std::make_unique<DeviceImpl>();
    impl->opt = opt;
    if (Status s = impl->make_instance(); !s.ok()) return s;
    if (Status s = impl->pick_device(); !s.ok()) return s;
    if (Status s = impl->make_device(); !s.ok()) return s;
    return std::unique_ptr<Device>(new Device(std::move(impl)));
}

const DeviceInfo& Device::info() const { return impl_->info; }
void Device::profile(bool on) { impl_->profiling = on, impl_->steps.clear(); }
std::vector<Device::Step> Device::profile() const {
    auto out = impl_->steps;
    std::sort(out.begin(), out.end(), [](const Step& a, const Step& b) { return a.ms > b.ms; });
    return out;
}
bool Device::trace(bool on) {
    DeviceImpl& d = *impl_;
    if (!d.clocks && d.calibrated) {
        d.clocks = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(d.f.vkGetDeviceProcAddr(d.dev, "vkGetCalibratedTimestampsKHR"));
        if (!d.clocks) d.clocks = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(d.f.vkGetDeviceProcAddr(d.dev, "vkGetCalibratedTimestampsEXT"));
    }
    d.raw.clear();
    profile(on);
    return (d.tracing = on && d.read_clocks(d.origin)) || !on;
}
std::vector<Device::Span> Device::spans() {
    DeviceImpl& d = *impl_;
    std::vector<Span> out;
    DeviceImpl::Pair now;
    if (d.tracing && d.read_clocks(now) && now.card != d.origin.card) {
        const double us = (now.host - d.origin.host) / static_cast<double>(now.card - d.origin.card);   // measured, not nominal
        const auto host = [&](uint64_t t) { return d.origin.host + static_cast<double>(static_cast<int64_t>(t - d.origin.card)) * us; };
        for (auto& r : d.raw) out.push_back({r.name, r.tag, r.transfer, host(r.t0), host(r.t1), r.moved[0], r.moved[1], r.moved[2]});
    }
    d.raw.clear();
    return out;
}
bool Device::lost() const { return impl_->lost; }
uint32_t Device::compute_queues() const { return impl_->info.compute_queues; }
uint32_t Device::transfer_queue() const { return impl_->info.compute_queues; }
bool Device::validation_active() const { return impl_->messenger != VK_NULL_HANDLE; }

MemoryBudget Device::budget() const {
    std::lock_guard lock(impl_->alloc_mutex);
    return impl_->budget();
}

std::vector<std::string> Device::validation_messages() const {
    std::lock_guard lock(impl_->msg_mutex);
    return impl_->messages;
}

Result<Buffer> Device::buffer(uint64_t bytes, Memory where, const char* name) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (bytes == 0) return bad("empty buffer");
    bytes = (bytes + 255) & ~255ull;   // room for shaders that load whole dwords past an odd end
    if (bytes > d.info.max_buffer || bytes > d.info.max_allocation)
        return Status{Err::InvalidArgument, std::string(name) + ": " + mib(bytes) + " is above the device limit of " + mib(std::min(d.info.max_buffer, d.info.max_allocation)) + " per buffer"};
    Buffer b;
    b.dev_ = &d;
    b.size_ = bytes;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = bytes;
    ci.usage = kUsage;
    ci.sharingMode = d.families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    ci.queueFamilyIndexCount = static_cast<uint32_t>(d.families.size());
    ci.pQueueFamilyIndices = d.families.data();
    VkBuffer h = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreateBuffer(d.dev, &ci, nullptr, &h); r != VK_SUCCESS) return d.fail(r, "vkCreateBuffer");
    b.buffer_ = to_int(h);
    VkMemoryRequirements mr{};
    d.f.vkGetBufferMemoryRequirements(d.dev, h, &mr);
    const int type = d.memory_type(mr.memoryTypeBits, where);
    if (type < 0) return Status{Err::Unsupported, "no suitable memory type"};

    // Freed after the lock below: ~Buffer takes the same mutex.
    std::unique_lock lock(d.alloc_mutex);
    const bool vram = (d.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    if (vram) {
        const MemoryBudget m = d.budget();
        std::string why;
        if (m.ours + mr.size > m.cap)
            why = "our cap is " + mib(m.cap) + ", " + mib(m.ours) + " already allocated";
        else if (d.mem.memoryTypes[type].heapIndex == d.vram_heap && m.usage + mr.size + d.opt.vram_reserve > m.budget)
            why = "the OS budget is " + mib(m.budget) + ", " + mib(m.usage) + " used, " + mib(d.opt.vram_reserve) + " kept in reserve";
        if (!why.empty()) {
            lock.unlock();
            return Status{Err::BudgetExceeded, std::string(name) + ": " + mib(mr.size) + " of VRAM refused: " + why};
        }
    }
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryPriorityAllocateInfoEXT pi{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    pi.priority = 1.0f;
    if (vram && d.info.memory_priority) fi.pNext = &pi;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &fi;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = static_cast<uint32_t>(type);
    Status s = d.finish_buffer(b, ai);
    if (s.ok() && vram) { b.charged_ = mr.size; d.vram_ours += mr.size; }
    if (s.ok() && where != Memory::Device) {
        const VkResult r = d.f.vkMapMemory(d.dev, as<VkDeviceMemory>(b.memory_), 0, VK_WHOLE_SIZE, 0, &b.mapped_);
        if (r != VK_SUCCESS) s = d.fail(r, "vkMapMemory");
    }
    lock.unlock();
    if (!s.ok()) return s;
    return b;
}

Result<Buffer> Device::import_host(void* p, uint64_t bytes) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (!d.info.host_import) return Status{Err::Unsupported, "VK_EXT_external_memory_host not available"};
    const uint64_t a = d.info.host_import_alignment;
    if (!p || !bytes || reinterpret_cast<uint64_t>(p) % a || bytes % a) return bad("host pointer and size must be aligned to host_import_alignment");
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (VkResult r = d.f.vkGetMemoryHostPointerPropertiesEXT(d.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, p, &hp); r != VK_SUCCESS)
        return d.fail(r, "vkGetMemoryHostPointerPropertiesEXT");
    Buffer b;
    b.dev_ = &d;
    b.size_ = bytes;
    VkExternalMemoryBufferCreateInfo xi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    xi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.pNext = &xi;
    ci.size = bytes;
    ci.usage = kUsage;
    ci.sharingMode = d.families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    ci.queueFamilyIndexCount = static_cast<uint32_t>(d.families.size());
    ci.pQueueFamilyIndices = d.families.data();
    VkBuffer h = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreateBuffer(d.dev, &ci, nullptr, &h); r != VK_SUCCESS) return d.fail(r, "vkCreateBuffer");
    b.buffer_ = to_int(h);
    VkMemoryRequirements mr{};
    d.f.vkGetBufferMemoryRequirements(d.dev, h, &mr);
    const uint32_t bits = mr.memoryTypeBits & hp.memoryTypeBits;
    int type = d.memory_type(bits, Memory::Readback);
    if (type < 0) type = d.memory_type(bits, Memory::Upload);
    if (type < 0) return Status{Err::Unsupported, "no memory type accepts this host pointer"};
    VkImportMemoryHostPointerInfoEXT ii{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    ii.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    ii.pHostPointer = p;
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    fi.pNext = &ii;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &fi;
    ai.allocationSize = bytes;
    ai.memoryTypeIndex = static_cast<uint32_t>(type);
    if (Status s = d.finish_buffer(b, ai); !s.ok()) return s;
    b.mapped_ = p;
    return b;
}

Result<Pipeline> Device::pipeline(const PipelineDesc& pd) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    Pipeline p;
    p.dev_ = &d, p.name_ = pd.name;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pd.push_bytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = pd.push_bytes ? 1 : 0;
    li.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreatePipelineLayout(d.dev, &li, nullptr, &layout); r != VK_SUCCESS) return d.fail(r, "vkCreatePipelineLayout");
    p.layout_ = to_int(layout);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = pd.spirv.size_bytes();
    mi.pCode = pd.spirv.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreateShaderModule(d.dev, &mi, nullptr, &module); r != VK_SUCCESS) return d.fail(r, "vkCreateShaderModule");

    std::vector<VkSpecializationMapEntry> map;
    std::vector<uint32_t> data;
    for (const auto& [id, value] : pd.constants) {
        map.push_back({id, static_cast<uint32_t>(data.size() * 4), 4});
        data.push_back(value);
    }
    const VkSpecializationInfo spec{static_cast<uint32_t>(map.size()), map.data(), data.size() * 4, data.data()};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sg.requiredSubgroupSize = pd.subgroup;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    if (d.info.pipeline_stats) ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = map.empty() ? nullptr : &spec;
    if (pd.subgroup) {
        ci.stage.pNext = &sg;
        ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    ci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult r = d.f.vkCreateComputePipelines(d.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
    d.f.vkDestroyShaderModule(d.dev, module, nullptr);
    if (r != VK_SUCCESS) {
        Status s = d.fail(r, "vkCreateComputePipelines");
        s.msg += std::string(" [") + pd.name + "]";
        return s;
    }
    p.pipeline_ = to_int(pipe);
    return p;
}

std::string Device::pipeline_report(const Pipeline& p, bool disassembly) const {
    const DeviceImpl& d = *impl_;
    if (!d.info.pipeline_stats || !p) return "pipeline statistics not enabled\n";
    std::string out;
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = as<VkPipeline>(p.pipeline_);
    uint32_t n = 0;
    d.f.vkGetPipelineExecutablePropertiesKHR(d.dev, &pi, &n, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> ex(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    d.f.vkGetPipelineExecutablePropertiesKHR(d.dev, &pi, &n, ex.data());
    for (uint32_t e = 0; e < n; ++e) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pi.pipeline;
        ei.executableIndex = e;
        uint32_t ns = 0;
        d.f.vkGetPipelineExecutableStatisticsKHR(d.dev, &ei, &ns, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> st(ns, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        d.f.vkGetPipelineExecutableStatisticsKHR(d.dev, &ei, &ns, st.data());
        out += std::string(ex[e].name) + " (subgroup " + std::to_string(ex[e].subgroupSize) + ")\n";
        for (const auto& s : st) {
            out += std::string("  ") + s.name + " = ";
            out += s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR ? std::to_string(s.value.f64) : std::to_string(s.value.u64);
            out += '\n';
        }
        if (!disassembly) continue;
        uint32_t ni = 0;
        d.f.vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &ni, nullptr);
        std::vector<VkPipelineExecutableInternalRepresentationKHR> ir(ni, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        d.f.vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &ni, ir.data());
        std::vector<std::vector<char>> text(ni);
        for (uint32_t i = 0; i < ni; ++i) { text[i].resize(ir[i].dataSize + 1); ir[i].pData = text[i].data(); }
        d.f.vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &ni, ir.data());
        for (uint32_t i = 0; i < ni; ++i)
            if (ir[i].isText) out += std::string("--- ") + ir[i].name + " ---\n" + text[i].data() + "\n";
    }
    return out;
}

Result<Cmd> Device::cmd(uint32_t queue) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (queue >= d.queues.size()) return bad("no such queue");
    Cmd c;
    c.dev_ = &d;
    c.family_ = d.queues[queue]->family;
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = c.family_;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreateCommandPool(d.dev, &pi, nullptr, &pool); r != VK_SUCCESS) return d.fail(r, "vkCreateCommandPool");
    c.pool_ = to_int(pool);
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2 * Cmd::kTimestamps;
    VkQueryPool q = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkCreateQueryPool(d.dev, &qi, nullptr, &q); r != VK_SUCCESS) return d.fail(r, "vkCreateQueryPool");
    c.queries_ = to_int(q);
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (VkResult r = d.f.vkAllocateCommandBuffers(d.dev, &ai, &cb); r != VK_SUCCESS) return d.fail(r, "vkAllocateCommandBuffers");
    c.cmd_ = cb;
    return c;
}

Result<Ticket> Device::submit(uint32_t queue, Cmd& c, std::span<const Ticket> after) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (queue >= d.queues.size() || !c || c.family_ != d.queues[queue]->family) return bad("Cmd and queue do not match");
    std::vector<VkSemaphoreSubmitInfo> waits;
    for (const Ticket& t : after) {
        if (!t.value) continue;
        if (t.queue >= d.queues.size()) return bad("bad ticket");
        VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        w.semaphore = d.queues[t.queue]->timeline;
        w.value = t.value;
        w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        waits.push_back(w);
    }
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = static_cast<VkCommandBuffer>(c.cmd_);
    QueueState& q = *d.queues[queue];
    std::lock_guard lock(q.mutex);
    VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    sig.semaphore = q.timeline;
    sig.value = q.next;
    sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = static_cast<uint32_t>(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    VkResult r = VK_SUCCESS;
    switch (static_cast<Err>(d.injected.exchange(0))) {
        case Err::DeviceLost: r = VK_ERROR_DEVICE_LOST; break;
        case Err::OutOfDeviceMemory: r = VK_ERROR_OUT_OF_DEVICE_MEMORY; break;
        default: r = d.f.vkQueueSubmit2(q.queue, 1, &si, VK_NULL_HANDLE); break;
    }
    if (r != VK_SUCCESS) return d.fail(r, "vkQueueSubmit2");
    return Ticket{queue, q.next++};
}

Result<Ticket> Device::submit_each(uint32_t queue, std::span<Cmd* const> cmds) {
    constexpr std::size_t kMost = 32;
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (cmds.empty() || cmds.size() > kMost || queue >= d.queues.size()) return bad("submit_each: 1 to 32 command buffers");
    for (const Cmd* c : cmds)
        if (!*c || c->family_ != d.queues[queue]->family) return bad("Cmd and queue do not match");
    QueueState& q = *d.queues[queue];
    std::lock_guard lock(q.mutex);
    VkCommandBufferSubmitInfo ci[kMost];
    VkSemaphoreSubmitInfo sig[kMost];
    VkSubmitInfo2 si[kMost];
    for (std::size_t i = 0; i < cmds.size(); ++i) {
        ci[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        ci[i].commandBuffer = static_cast<VkCommandBuffer>(cmds[i]->cmd_);
        sig[i] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sig[i].semaphore = q.timeline;
        sig[i].value = q.next + i;
        sig[i].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        si[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si[i].commandBufferInfoCount = 1;
        si[i].pCommandBufferInfos = &ci[i];
        si[i].signalSemaphoreInfoCount = 1;
        si[i].pSignalSemaphoreInfos = &sig[i];
    }
    const VkResult r = d.f.vkQueueSubmit2(q.queue, static_cast<uint32_t>(cmds.size()), si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return d.fail(r, "vkQueueSubmit2");
    const Ticket first{queue, q.next};
    q.next += cmds.size();
    return first;
}

Status Device::wait(Ticket t, uint64_t timeout_ns) {
    DeviceImpl& d = *impl_;
    if (d.lost) return gone();
    if (!t.value) return {};
    if (t.queue >= d.queues.size()) return bad("bad ticket");
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &d.queues[t.queue]->timeline;
    wi.pValues = &t.value;
    const VkResult r = d.f.vkWaitSemaphores(d.dev, &wi, timeout_ns);
    return r == VK_SUCCESS ? Status{} : d.fail(r, "vkWaitSemaphores");
}

bool Device::done(Ticket t) {
    DeviceImpl& d = *impl_;
    if (!t.value || d.lost) return true;
    if (t.queue >= d.queues.size()) return true;
    uint64_t v = 0;
    const VkResult r = d.f.vkGetSemaphoreCounterValue(d.dev, d.queues[t.queue]->timeline, &v);
    if (r != VK_SUCCESS) { (void)d.fail(r, "vkGetSemaphoreCounterValue"); return true; }
    return v >= t.value;
}

void Device::inject_submit_error(Err e) { impl_->injected = static_cast<int>(e); }

}  // namespace eng::vk
