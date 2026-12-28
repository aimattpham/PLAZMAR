#pragma once
#include <atomic>
#include <cstdint>

namespace aether {

// Shared-memory lock-free audio block exchanged between AETHER host and isolated plugin worker.
struct alignas(64) PluginShmBlock {
    static constexpr uint32_t kMagic = 0xAE74DA30u;
    static constexpr uint32_t kMaxFrames = 2048;

    uint32_t magic{kMagic};
    std::atomic<uint32_t> host_seq{0};
    std::atomic<uint32_t> worker_seq{0};
    std::atomic<uint32_t> worker_alive{0};
    std::atomic<uint32_t> shutdown{0};
    double sample_rate{48000.0};
    uint32_t frames{256};
    uint32_t is_instrument{0};
    float param_gain{1.0f};

    float in_l[kMaxFrames]{};
    float in_r[kMaxFrames]{};
    float out_l[kMaxFrames]{};
    float out_r[kMaxFrames]{};
};

} // namespace aether
