#pragma once
#include <cstdint>

namespace strata::poly {
struct VramBudget {
    bool valid = false;
    bool dxgi_valid = false;
    int64_t budget = 0, local = 0, shared = 0, shared_budget = 0, physical_free = 0, physical_total = 0;
};
}

#if defined(_WIN32) && !defined(__HIP_PLATFORM_AMD__)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <cuda.h>
#include <array>
#include <cstring>
#include <memory>

namespace strata::poly {
// Both sources identify the CUDA adapter by LUID / PCI bus ID. No GPU-index assumptions and no allocation probes.
// DXGI usage belongs to this worker; NVML also sees competing processes on the adapter.
class WindowsVram {
    HMODULE dxgi_ = nullptr, nvml_ = nullptr;
    IDXGIAdapter3* adapter_ = nullptr;
    void* device_ = nullptr;
    using Init = int(*)();
    using Handle = int(*)(const char*,void**);
    struct Memory { unsigned long long total, free, used; };
    using Info = int(*)(void*,Memory*);
    Info info_ = nullptr;
    Init shutdown_ = nullptr;
    bool initialized_ = false;
    int ordinal_;
public:
    explicit WindowsVram(int ordinal) : ordinal_(ordinal) {
        CUdevice dev; char luid[8]{}, bus[32]{}; unsigned mask=0;
        if(cuDeviceGet(&dev,ordinal)!=CUDA_SUCCESS || cuDeviceGetLuid(luid,&mask,dev)!=CUDA_SUCCESS)return;
        dxgi_=LoadLibraryExA("dxgi.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(dxgi_){
            using Factory=HRESULT(WINAPI*)(REFIID,void**);
            auto create=reinterpret_cast<Factory>(GetProcAddress(dxgi_,"CreateDXGIFactory1"));
            IDXGIFactory1* factory=nullptr;
            if(create && SUCCEEDED(create(__uuidof(IDXGIFactory1),reinterpret_cast<void**>(&factory)))){
                for(UINT i=0;;++i){
                    IDXGIAdapter1* a=nullptr;if(factory->EnumAdapters1(i,&a)!=S_OK)break;
                    DXGI_ADAPTER_DESC1 d{};
                    if(SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid,luid,8)==0)
                        a->QueryInterface(__uuidof(IDXGIAdapter3),reinterpret_cast<void**>(&adapter_));
                    a->Release();if(adapter_)break;
                }
                factory->Release();
            }
        }
        if(cuDeviceGetPCIBusId(bus,sizeof(bus),dev)!=CUDA_SUCCESS)return;
        nvml_=LoadLibraryExA("nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!nvml_)return;
        auto init=reinterpret_cast<Init>(GetProcAddress(nvml_,"nvmlInit_v2"));
        auto handle=reinterpret_cast<Handle>(GetProcAddress(nvml_,"nvmlDeviceGetHandleByPciBusId_v2"));
        info_=reinterpret_cast<Info>(GetProcAddress(nvml_,"nvmlDeviceGetMemoryInfo"));
        shutdown_=reinterpret_cast<Init>(GetProcAddress(nvml_,"nvmlShutdown"));
        if(!init || !handle || !info_ || !shutdown_ || init()!=0)return;
        initialized_=true;
        (void)handle(bus,&device_);
    }
    ~WindowsVram(){if(adapter_)adapter_->Release();if(initialized_)shutdown_();if(nvml_)FreeLibrary(nvml_);if(dxgi_)FreeLibrary(dxgi_);}
    VramBudget sample(int ordinal) const {
        VramBudget r;DXGI_QUERY_VIDEO_MEMORY_INFO local{},shared{};
        if(ordinal!=ordinal_ || !adapter_ ||
           FAILED(adapter_->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local)) ||
           FAILED(adapter_->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&shared)) ||
           !local.Budget)return r;
        r.dxgi_valid=true;r.budget=int64_t(local.Budget);r.local=int64_t(local.CurrentUsage);
        r.shared=int64_t(shared.CurrentUsage);r.shared_budget=int64_t(shared.Budget);
        Memory m{};
        if(device_ && info_ && info_(device_,&m)==0 && m.free<=m.total){
            r.valid=true;r.physical_free=int64_t(m.free);r.physical_total=int64_t(m.total);
        }
        return r;
    }
};
inline VramBudget windows_vram(int device){
    if(device<0 || device>=16)return {};
    static thread_local std::array<std::unique_ptr<WindowsVram>,16> monitors;
    if(!monitors[size_t(device)])monitors[size_t(device)]=std::make_unique<WindowsVram>(device);
    return monitors[size_t(device)]->sample(device);
}
}
#else
namespace strata::poly { inline VramBudget windows_vram(int){return {};} }
#endif
