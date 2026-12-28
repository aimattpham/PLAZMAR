#import "hal_macos.hpp"
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <vector>

namespace aether {

struct CoreAudioHal::Impl {
    AudioComponentInstance unit{nullptr};
    AudioRenderCallback callback;
    std::atomic<bool> running{false};
    double sample_rate{48000.0};
    int buffer_frames{256};
    std::atomic<uint64_t> callbacks{0};
    std::atomic<uint64_t> xruns{0};
    std::atomic<double> avg_ms{0.0};
    std::atomic<double> max_ms{0.0};
    std::atomic<float>* monitor_gain_ptr{nullptr};
    std::vector<float> scratch_l;
    std::vector<float> scratch_r;

    static OSStatus render_proc(
        void* refcon,
        AudioUnitRenderActionFlags* /*ioActionFlags*/,
        const AudioTimeStamp* /*inTimeStamp*/,
        UInt32 /*inBusNumber*/,
        UInt32 inNumberFrames,
        AudioBufferList* ioData
    ) {
        auto* self = static_cast<Impl*>(refcon);
        if (!self || !self->running.load(std::memory_order_relaxed) || !ioData || ioData->mNumberBuffers == 0) {
            return noErr;
        }
        auto t0 = std::chrono::steady_clock::now();
        const int n = static_cast<int>(std::min<UInt32>(inNumberFrames, static_cast<UInt32>(self->scratch_l.size())));
        std::fill_n(self->scratch_l.data(), n, 0.0f);
        std::fill_n(self->scratch_r.data(), n, 0.0f);

        if (self->callback) {
            self->callback(self->scratch_l.data(), self->scratch_r.data(), n);
        }

        const float mg = self->monitor_gain_ptr ? self->monitor_gain_ptr->load(std::memory_order_relaxed) : 0.25f;
        if (ioData->mNumberBuffers >= 2) {
            auto* out_l = static_cast<float*>(ioData->mBuffers[0].mData);
            auto* out_r = static_cast<float*>(ioData->mBuffers[1].mData);
            for (int i = 0; i < n; ++i) {
                float l = self->scratch_l[static_cast<size_t>(i)] * mg;
                float r = self->scratch_r[static_cast<size_t>(i)] * mg;
                out_l[i] = (std::isfinite(l) ? std::clamp(l, -1.0f, 1.0f) : 0.0f);
                out_r[i] = (std::isfinite(r) ? std::clamp(r, -1.0f, 1.0f) : 0.0f);
            }
        } else {
            auto* out = static_cast<float*>(ioData->mBuffers[0].mData);
            int ch = static_cast<int>(ioData->mBuffers[0].mNumberChannels);
            for (int i = 0; i < n; ++i) {
                float l = self->scratch_l[static_cast<size_t>(i)] * mg;
                float r = self->scratch_r[static_cast<size_t>(i)] * mg;
                l = (std::isfinite(l) ? std::clamp(l, -1.0f, 1.0f) : 0.0f);
                r = (std::isfinite(r) ? std::clamp(r, -1.0f, 1.0f) : 0.0f);
                if (ch >= 2) {
                    out[i * ch] = l;
                    out[i * ch + 1] = r;
                } else {
                    out[i] = 0.5f * (l + r);
                }
            }
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double budget = (static_cast<double>(inNumberFrames) / self->sample_rate) * 1000.0;
        if (ms > budget) self->xruns.fetch_add(1, std::memory_order_relaxed);
        uint64_t c = self->callbacks.fetch_add(1, std::memory_order_relaxed) + 1;
        double old_avg = self->avg_ms.load(std::memory_order_relaxed);
        self->avg_ms.store(old_avg + (ms - old_avg) / static_cast<double>(std::min<uint64_t>(c, 128)), std::memory_order_relaxed);
        if (ms > self->max_ms.load(std::memory_order_relaxed)) self->max_ms.store(ms, std::memory_order_relaxed);
        return noErr;
    }
};

CoreAudioHal::CoreAudioHal() : impl_(new Impl()) {
    impl_->monitor_gain_ptr = &monitor_gain_;
}

CoreAudioHal::~CoreAudioHal() {
    stop();
    delete impl_;
}

std::string CoreAudioHal::default_output_device_name() {
    AudioDeviceID dev_id = kAudioObjectUnknown;
    UInt32 sz = sizeof(dev_id);
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDefaultOutputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &sz, &dev_id) != noErr) {
        return "Default Output";
    }
    CFStringRef name_ref = nullptr;
    sz = sizeof(name_ref);
    AudioObjectPropertyAddress naddr = {
        kAudioDevicePropertyDeviceNameCFString,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(dev_id, &naddr, 0, nullptr, &sz, &name_ref) == noErr && name_ref) {
        char buf[256]{};
        CFStringGetCString(name_ref, buf, sizeof(buf), kCFStringEncodingUTF8);
        CFRelease(name_ref);
        return std::string(buf);
    }
    return "CoreAudio Output";
}

bool CoreAudioHal::start(double sample_rate, int buffer_frames, AudioRenderCallback cb) {
    stop();
    impl_->sample_rate = sample_rate > 0.0 ? sample_rate : 48000.0;
    impl_->buffer_frames = std::clamp(buffer_frames, 32, 2048);
    impl_->callback = std::move(cb);
    impl_->scratch_l.assign(4096, 0.0f);
    impl_->scratch_r.assign(4096, 0.0f);
    impl_->callbacks.store(0);
    impl_->xruns.store(0);
    impl_->avg_ms.store(0.0);
    impl_->max_ms.store(0.0);

    AudioComponentDescription desc{};
    desc.componentType = kAudioUnitType_Output;
    desc.componentSubType = kAudioUnitSubType_DefaultOutput;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;
    AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
    if (!comp) return false;
    if (AudioComponentInstanceNew(comp, &impl_->unit) != noErr) return false;

    AudioStreamBasicDescription asbd{};
    asbd.mSampleRate = impl_->sample_rate;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    asbd.mFramesPerPacket = 1;
    asbd.mChannelsPerFrame = 2;
    asbd.mBitsPerChannel = 32;
    asbd.mBytesPerFrame = 4;
    asbd.mBytesPerPacket = 4;
    AudioUnitSetProperty(impl_->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &asbd, sizeof(asbd));

    UInt32 max_frames = static_cast<UInt32>(impl_->buffer_frames);
    AudioUnitSetProperty(impl_->unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &max_frames, sizeof(max_frames));

    AURenderCallbackStruct cb_struct{};
    cb_struct.inputProc = Impl::render_proc;
    cb_struct.inputProcRefCon = impl_;
    AudioUnitSetProperty(impl_->unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb_struct, sizeof(cb_struct));

    if (AudioUnitInitialize(impl_->unit) != noErr) return false;
    impl_->running.store(true, std::memory_order_release);
    if (AudioOutputUnitStart(impl_->unit) != noErr) {
        impl_->running.store(false);
        return false;
    }
    return true;
}

void CoreAudioHal::stop() {
    if (!impl_) return;
    impl_->running.store(false, std::memory_order_release);
    if (impl_->unit) {
        AudioOutputUnitStop(impl_->unit);
        AudioUnitUninitialize(impl_->unit);
        AudioComponentInstanceDispose(impl_->unit);
        impl_->unit = nullptr;
    }
}

AudioDeviceStats CoreAudioHal::get_stats() const {
    AudioDeviceStats s;
    s.running = impl_->running.load(std::memory_order_acquire);
    s.device_name = default_output_device_name();
    s.sample_rate = impl_->sample_rate;
    s.buffer_frames = impl_->buffer_frames;
    s.block_period_ms = (static_cast<double>(impl_->buffer_frames) / impl_->sample_rate) * 1000.0;
    s.software_render_avg_ms = impl_->avg_ms.load(std::memory_order_relaxed);
    s.software_render_max_ms = impl_->max_ms.load(std::memory_order_relaxed);
    s.xruns = impl_->xruns.load(std::memory_order_relaxed);
    s.callbacks = impl_->callbacks.load(std::memory_order_relaxed);
    s.route_changed_safety_attenuated = safety_attenuated_.load(std::memory_order_relaxed);
    return s;
}

} // namespace aether
