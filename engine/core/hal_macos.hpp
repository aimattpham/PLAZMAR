#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace aether {

struct AudioDeviceStats {
    bool running{false};
    std::string device_name;
    double sample_rate{48000.0};
    int buffer_frames{256};
    double block_period_ms{5.333};
    double software_render_avg_ms{0.0};
    double software_render_max_ms{0.0};
    double hardware_roundtrip_ms{0.0}; // separate from block period!
    uint64_t xruns{0};
    uint64_t callbacks{0};
    bool route_changed_safety_attenuated{false};
};

using AudioRenderCallback = std::function<void(float* out_l, float* out_r, int frames)>;

// Native macOS CoreAudio HAL output engine + CoreMIDI virtual input port.
// Reports block period, software scheduling time, and hardware latency separately.
class CoreAudioHal {
public:
    CoreAudioHal();
    ~CoreAudioHal();

    bool start(double sample_rate, int buffer_frames, AudioRenderCallback cb);
    void stop();
    void set_monitor_gain(float gain) noexcept { monitor_gain_.store(gain, std::memory_order_release); }
    float monitor_gain() const noexcept { return monitor_gain_.load(std::memory_order_acquire); }

    // Headphone disconnect guard: drops monitor gain to safe default (-18 dB)
    void trigger_route_change_safety() noexcept {
        monitor_gain_.store(0.125f, std::memory_order_release);
        safety_attenuated_.store(true, std::memory_order_release);
    }

    AudioDeviceStats get_stats() const;
    static std::string default_output_device_name();

private:
    struct Impl;
    Impl* impl_{nullptr};
    std::atomic<float> monitor_gain_{0.25f}; // conservative safe start (-12 dB)
    std::atomic<bool> safety_attenuated_{false};
};

} // namespace aether
