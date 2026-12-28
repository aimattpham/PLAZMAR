#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace aether {

// Lock-free Single-Producer Single-Consumer ring buffer.
// Safe for audio callback communication with zero heap allocation and zero mutexes.
// Capacity must be a power of two.
template <typename T, size_t Capacity>
class SpscQueue {
    static_assert((Capacity & (Capacity - 1)) == 0, "SpscQueue capacity must be power of two");
    static_assert(Capacity >= 2, "SpscQueue capacity must be >= 2");

public:
    bool push(const T& item) noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            overflow_count_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& out) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buffer_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    size_t size_approx() const noexcept {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_acquire);
        return (h - t) & kMask;
    }

    uint64_t overflow_count() const noexcept {
        return overflow_count_.load(std::memory_order_relaxed);
    }

    void reset_overflow() noexcept {
        overflow_count_.store(0, std::memory_order_relaxed);
    }

    void clear_non_rt() noexcept {
        tail_.store(head_.load(std::memory_order_relaxed), std::memory_order_release);
    }

private:
    static constexpr size_t kMask = Capacity - 1;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
    alignas(64) std::atomic<uint64_t> overflow_count_{0};
    std::array<T, Capacity> buffer_{};
};

} // namespace aether
