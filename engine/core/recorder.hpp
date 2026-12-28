#pragma once
#include "audio_io.hpp"
#include "spsc_queue.hpp"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace aether {

struct StereoFramePair {
    float l{0.0f};
    float r{0.0f};
};

struct RecoveredTake {
    std::string take_id;
    std::string wav_path;
    int64_t frames{0};
    double sample_rate{48000.0};
    int64_t clipped_samples{0};
    bool recovered_from_crash{false};
};

// Crash-recoverable chunked audio recorder.
// - Input monitoring is ALWAYS OFF by default to prevent feedback loops.
// - RT audio callback pushes into a lock-free SPSC ring (zero disk I/O, zero locks).
// - Background disk thread writes recoverable .chunk files + journal metadata.
// - Headphone-disconnect route guard clamps output gain conservatively.
class ChunkRecorder {
public:
    ChunkRecorder();
    ~ChunkRecorder();

    bool start_recording(const std::string& session_dir, const std::string& take_id, double sample_rate, int64_t latency_comp_frames = 0);
    RecoveredTake stop_recording();

    bool is_recording() const noexcept { return recording_.load(std::memory_order_acquire); }
    bool input_monitoring_enabled() const noexcept { return monitor_enabled_.load(std::memory_order_acquire); }
    void set_input_monitoring(bool enabled) noexcept { monitor_enabled_.store(enabled, std::memory_order_release); }
    int64_t clipped_samples() const noexcept { return clipped_.load(std::memory_order_relaxed); }

    // Called from RT audio callback (lock-free, zero allocations)
    void push_from_rt(const float* left, const float* right, int frames) noexcept;

    // Recover orphaned .chunk files left behind after crash / simulated power loss
    static std::vector<RecoveredTake> recover_orphaned_takes(const std::string& session_dir, double sample_rate = 48000.0);

private:
    void disk_thread_main();

    SpscQueue<StereoFramePair, 65536> ring_;
    std::atomic<bool> recording_{false};
    std::atomic<bool> monitor_enabled_{false}; // STRICT DEFAULT OFF
    std::atomic<bool> stop_flag_{false};
    std::atomic<int64_t> clipped_{0};
    std::atomic<int64_t> frames_written_{0};

    std::string session_dir_;
    std::string take_id_;
    std::string chunk_path_;
    std::string journal_path_;
    double sample_rate_{48000.0};
    int64_t latency_comp_frames_{0};
    std::thread writer_;
    std::mutex ctrl_mu_;
};

} // namespace aether
