#include "transport.hpp"
#include <algorithm>
#include <cmath>

namespace aether {

void TransportClock::queue_deck_slot(int slot, QuantizeSwitchMode mode) noexcept {
    slot = std::clamp(slot, 0, 4);
    if (!playing_.load(std::memory_order_acquire)) {
        active_deck_.store(slot, std::memory_order_release);
        queued_deck_.store(-1, std::memory_order_release);
        frames_to_switch_.store(0, std::memory_order_release);
        return;
    }
    queued_deck_.store(slot, std::memory_order_release);
    switch_mode_.store(static_cast<int>(mode), std::memory_order_release);

    const double sr = sample_rate();
    const double bpm = tempo_map_.bpm_at_tick(0);
    const int64_t beat_frames = std::max<int64_t>(1, static_cast<int64_t>(std::llround((60.0 / bpm) * sr)));
    const int64_t bar_frames = beat_frames * 4;
    const int64_t cur = frame_pos_.load(std::memory_order_acquire);

    int64_t rem = 0;
    if (mode == QuantizeSwitchMode::NextBeat) {
        rem = beat_frames - (cur % beat_frames);
    } else if (mode == QuantizeSwitchMode::NextBar) {
        rem = bar_frames - (cur % bar_frames);
    } else {
        const int64_t le = loop_end_.load(std::memory_order_acquire);
        rem = (le > cur) ? (le - cur) : beat_frames;
    }
    frames_to_switch_.store(rem, std::memory_order_release);
}

TransportClock::BlockAdvanceResult TransportClock::advance_block(int frames) noexcept {
    BlockAdvanceResult res;
    res.start_frame = frame_pos_.load(std::memory_order_acquire);
    res.prev_deck_slot = active_deck_.load(std::memory_order_acquire);
    res.new_deck_slot = res.prev_deck_slot;

    if (!playing_.load(std::memory_order_acquire) || frames <= 0) {
        return res;
    }

    int64_t cur = res.start_frame;
    int64_t next = cur + frames;

    // Handle quantized 4-way deck switch countdown
    int q = queued_deck_.load(std::memory_order_acquire);
    if (q >= 0) {
        int64_t fts = frames_to_switch_.load(std::memory_order_relaxed);
        fts -= frames;
        if (fts <= 0) {
            active_deck_.store(q, std::memory_order_release);
            queued_deck_.store(-1, std::memory_order_release);
            frames_to_switch_.store(0, std::memory_order_release);
            res.deck_switched_in_block = true;
            res.new_deck_slot = q;
        } else {
            frames_to_switch_.store(fts, std::memory_order_release);
        }
    }

    // Handle loop wrap cleanly (start inclusive, end exclusive)
    if (loop_enabled_.load(std::memory_order_acquire)) {
        const int64_t ls = loop_start_.load(std::memory_order_acquire);
        const int64_t le = loop_end_.load(std::memory_order_acquire);
        if (le > ls && cur < le && next >= le) {
            res.looped_in_block = true;
            res.loop_split_offset = le - cur;
            int64_t overshoot = next - le;
            int64_t len = le - ls;
            next = ls + (overshoot % len);
        }
    }

    frame_pos_.store(next, std::memory_order_release);
    return res;
}

} // namespace aether
