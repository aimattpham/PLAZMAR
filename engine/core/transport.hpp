#pragma once
#include "../../domain/musical_time.hpp"
#include <atomic>
#include <cstdint>

namespace aether {

enum class QuantizeSwitchMode : int {
    NextBeat = 0,
    NextBar = 1,
    LoopEnd = 2,
};

// Single sample-accurate transport clock shared across every view & worker.
// Never autoplays on startup! Supports loop, preroll, count-in, punch, and
// 4-Way Live Variation Deck (0 = Original, 1..4 = A..D) aligned to identical bar phase.
class TransportClock {
public:
    TransportClock() = default;

    void set_sample_rate(double sr) noexcept { sample_rate_.store(sr > 0.0 ? sr : 48000.0, std::memory_order_release); }
    double sample_rate() const noexcept { return sample_rate_.load(std::memory_order_acquire); }

    void set_tempo_map(const TempoMeterMap& map) { tempo_map_ = map; }
    const TempoMeterMap& tempo_map() const noexcept { return tempo_map_; }

    void play() noexcept { playing_.store(true, std::memory_order_release); }
    void pause() noexcept { playing_.store(false, std::memory_order_release); }
    void stop() noexcept {
        playing_.store(false, std::memory_order_release);
        frame_pos_.store(0, std::memory_order_release);
    }
    void return_to_start() noexcept { frame_pos_.store(0, std::memory_order_release); }
    void seek_frame(int64_t frame) noexcept { frame_pos_.store(frame < 0 ? 0 : frame, std::memory_order_release); }
    void seek_bar(int64_t bar_1based) {
        const double sr = sample_rate();
        seek_frame(tempo_map_.tick_to_frame(tempo_map_.bar_to_tick(bar_1based), sr));
    }

    bool is_playing() const noexcept { return playing_.load(std::memory_order_acquire); }
    int64_t frame_position() const noexcept { return frame_pos_.load(std::memory_order_acquire); }

    void set_loop(bool enabled, int64_t start_frame, int64_t end_frame_exclusive) noexcept {
        loop_start_.store(start_frame < 0 ? 0 : start_frame, std::memory_order_release);
        loop_end_.store(end_frame_exclusive > start_frame ? end_frame_exclusive : start_frame + 1, std::memory_order_release);
        loop_enabled_.store(enabled, std::memory_order_release);
    }
    bool loop_enabled() const noexcept { return loop_enabled_.load(std::memory_order_acquire); }
    int64_t loop_start() const noexcept { return loop_start_.load(std::memory_order_acquire); }
    int64_t loop_end() const noexcept { return loop_end_.load(std::memory_order_acquire); }

    void set_metronome(bool enabled) noexcept { metronome_.store(enabled, std::memory_order_release); }
    bool metronome_enabled() const noexcept { return metronome_.load(std::memory_order_acquire); }

    // 4-Way Live Variation Deck (0 = Original, 1=A, 2=B, 3=C, 4=D)
    void queue_deck_slot(int slot, QuantizeSwitchMode mode = QuantizeSwitchMode::NextBeat) noexcept;
    int active_deck_slot() const noexcept { return active_deck_.load(std::memory_order_acquire); }
    int queued_deck_slot() const noexcept { return queued_deck_.load(std::memory_order_acquire); }
    int64_t frames_until_switch() const noexcept { return frames_to_switch_.load(std::memory_order_acquire); }

    // Called from RT audio thread once per block to advance frame clock & commit quantized deck switches
    struct BlockAdvanceResult {
        int64_t start_frame{0};
        bool looped_in_block{false};
        int64_t loop_split_offset{0};
        bool deck_switched_in_block{false};
        int prev_deck_slot{0};
        int new_deck_slot{0};
    };
    BlockAdvanceResult advance_block(int frames) noexcept;

private:
    std::atomic<double> sample_rate_{48000.0};
    std::atomic<bool> playing_{false}; // STRICT ZERO AUTOPLAY
    std::atomic<int64_t> frame_pos_{0};
    std::atomic<bool> loop_enabled_{false};
    std::atomic<int64_t> loop_start_{0};
    std::atomic<int64_t> loop_end_{48000 * 4};
    std::atomic<bool> metronome_{false};

    std::atomic<int> active_deck_{0};
    std::atomic<int> queued_deck_{-1};
    std::atomic<int> switch_mode_{static_cast<int>(QuantizeSwitchMode::NextBeat)};
    std::atomic<int64_t> frames_to_switch_{0};

    TempoMeterMap tempo_map_{128.0, 4, 4};
};

} // namespace aether
