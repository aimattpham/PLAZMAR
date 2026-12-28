#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

inline constexpr int64_t kTicksPerQuarter = 960;

struct TimeRangeTicks {
    int64_t start{0};           // inclusive
    int64_t end_exclusive{0};   // exclusive

    bool contains(int64_t t) const noexcept { return t >= start && t < end_exclusive; }
    int64_t length() const noexcept { return end_exclusive > start ? end_exclusive - start : 0; }
};

struct TimeRangeFrames {
    int64_t start{0};           // inclusive
    int64_t end_exclusive{0};   // exclusive

    bool contains(int64_t f) const noexcept { return f >= start && f < end_exclusive; }
    int64_t length() const noexcept { return end_exclusive > start ? end_exclusive - start : 0; }
};

struct TempoPoint {
    int64_t tick{0};
    double bpm{128.0};
    bool ramp_to_next{false};
};

struct MeterPoint {
    int64_t bar_1based{1};
    int numerator{4};
    int denominator{4};
};

// Piecewise exact musical time <-> sample frame converter.
// Supports tempo ramps and meter changes (4/4, 3/4, 7/8, etc.) with zero cumulative rounding drift.
class TempoMeterMap {
public:
    explicit TempoMeterMap(double initial_bpm = 128.0, int numerator = 4, int denominator = 4);

    void set_initial(double bpm, int numerator = 4, int denominator = 4);
    void add_tempo_point(int64_t tick, double bpm, bool ramp_to_next = false);
    void add_meter_point(int64_t bar_1based, int numerator, int denominator);

    double bpm_at_tick(int64_t tick) const;
    MeterPoint meter_at_bar(int64_t bar_1based) const;

    int64_t ticks_per_bar(int64_t bar_1based) const;
    int64_t bar_to_tick(int64_t bar_1based) const;
    int64_t tick_to_bar(int64_t tick) const;

    double tick_to_seconds(int64_t tick) const;
    int64_t seconds_to_tick(double seconds) const;

    int64_t tick_to_frame(int64_t tick, double sample_rate) const;
    int64_t frame_to_tick(int64_t frame, double sample_rate) const;

    TimeRangeTicks bars_range_to_ticks(int64_t from_bar_inclusive, int64_t end_bar_exclusive) const;
    TimeRangeFrames bars_range_to_frames(int64_t from_bar_inclusive, int64_t end_bar_exclusive, double sample_rate) const;

    const std::vector<TempoPoint>& tempo_points() const noexcept { return tempos_; }
    const std::vector<MeterPoint>& meter_points() const noexcept { return meters_; }

    std::string serialize_json() const;

private:
    void sort_points();
    std::vector<TempoPoint> tempos_;
    std::vector<MeterPoint> meters_;
};

} // namespace aether
