#include "musical_time.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace aether {

TempoMeterMap::TempoMeterMap(double initial_bpm, int numerator, int denominator) {
    set_initial(initial_bpm, numerator, denominator);
}

void TempoMeterMap::set_initial(double bpm, int numerator, int denominator) {
    tempos_.clear();
    meters_.clear();
    tempos_.push_back({0, std::clamp(bpm, 20.0, 999.0), false});
    meters_.push_back({1, std::clamp(numerator, 1, 32), (denominator == 1 || denominator == 2 || denominator == 4 || denominator == 8 || denominator == 16) ? denominator : 4});
}

void TempoMeterMap::sort_points() {
    std::sort(tempos_.begin(), tempos_.end(), [](const TempoPoint& a, const TempoPoint& b) {
        return a.tick < b.tick;
    });
    std::sort(meters_.begin(), meters_.end(), [](const MeterPoint& a, const MeterPoint& b) {
        return a.bar_1based < b.bar_1based;
    });
}

void TempoMeterMap::add_tempo_point(int64_t tick, double bpm, bool ramp_to_next) {
    tick = std::max<int64_t>(0, tick);
    bpm = std::clamp(bpm, 20.0, 999.0);
    for (auto& pt : tempos_) {
        if (pt.tick == tick) {
            pt.bpm = bpm;
            pt.ramp_to_next = ramp_to_next;
            return;
        }
    }
    tempos_.push_back({tick, bpm, ramp_to_next});
    sort_points();
}

void TempoMeterMap::add_meter_point(int64_t bar_1based, int numerator, int denominator) {
    bar_1based = std::max<int64_t>(1, bar_1based);
    numerator = std::clamp(numerator, 1, 32);
    if (denominator != 1 && denominator != 2 && denominator != 4 && denominator != 8 && denominator != 16) {
        denominator = 4;
    }
    for (auto& mp : meters_) {
        if (mp.bar_1based == bar_1based) {
            mp.numerator = numerator;
            mp.denominator = denominator;
            return;
        }
    }
    meters_.push_back({bar_1based, numerator, denominator});
    sort_points();
}

double TempoMeterMap::bpm_at_tick(int64_t tick) const {
    if (tempos_.empty()) return 128.0;
    if (tick <= tempos_.front().tick) return tempos_.front().bpm;
    for (size_t i = 0; i + 1 < tempos_.size(); ++i) {
        const auto& a = tempos_[i];
        const auto& b = tempos_[i + 1];
        if (tick >= a.tick && tick < b.tick) {
            if (!a.ramp_to_next || b.tick <= a.tick) return a.bpm;
            double frac = static_cast<double>(tick - a.tick) / static_cast<double>(b.tick - a.tick);
            return a.bpm + frac * (b.bpm - a.bpm);
        }
    }
    return tempos_.back().bpm;
}

MeterPoint TempoMeterMap::meter_at_bar(int64_t bar_1based) const {
    MeterPoint cur{1, 4, 4};
    for (const auto& mp : meters_) {
        if (mp.bar_1based <= bar_1based) cur = mp;
        else break;
    }
    return cur;
}

int64_t TempoMeterMap::ticks_per_bar(int64_t bar_1based) const {
    const auto m = meter_at_bar(bar_1based);
    // Quarter note = 960 ticks; whole note = 3840 ticks
    return static_cast<int64_t>(std::llround(static_cast<double>(m.numerator) * (4.0 / static_cast<double>(m.denominator)) * static_cast<double>(kTicksPerQuarter)));
}

int64_t TempoMeterMap::bar_to_tick(int64_t bar_1based) const {
    if (bar_1based <= 1) return 0;
    int64_t total = 0;
    int64_t cur_bar = 1;
    for (size_t i = 0; i < meters_.size(); ++i) {
        int64_t next_bar = (i + 1 < meters_.size()) ? meters_[i + 1].bar_1based : bar_1based;
        if (next_bar > bar_1based) next_bar = bar_1based;
        if (next_bar > cur_bar) {
            int64_t tpb = ticks_per_bar(cur_bar);
            total += (next_bar - cur_bar) * tpb;
            cur_bar = next_bar;
        }
        if (cur_bar >= bar_1based) break;
    }
    if (cur_bar < bar_1based) {
        total += (bar_1based - cur_bar) * ticks_per_bar(cur_bar);
    }
    return total;
}

int64_t TempoMeterMap::tick_to_bar(int64_t tick) const {
    if (tick <= 0) return 1;
    int64_t rem = tick;
    int64_t cur_bar = 1;
    for (size_t i = 0; i < meters_.size(); ++i) {
        int64_t tpb = ticks_per_bar(meters_[i].bar_1based);
        if (i + 1 < meters_.size()) {
            int64_t seg_bars = meters_[i + 1].bar_1based - meters_[i].bar_1based;
            int64_t seg_ticks = seg_bars * tpb;
            if (rem < seg_ticks) return cur_bar + rem / tpb;
            rem -= seg_ticks;
            cur_bar = meters_[i + 1].bar_1based;
        } else {
            return cur_bar + rem / tpb;
        }
    }
    return cur_bar;
}

static double segment_duration_sec(int64_t dt, double b0, double b1, bool ramp) {
    if (dt <= 0) return 0.0;
    const double beats = static_cast<double>(dt) / static_cast<double>(kTicksPerQuarter);
    if (!ramp || std::abs(b1 - b0) < 1e-6) {
        return beats * (60.0 / b0);
    }
    // Exact integral of 60 / (b0 + (b1 - b0) * u) du from 0..1
    return beats * 60.0 * std::log(b1 / b0) / (b1 - b0);
}

double TempoMeterMap::tick_to_seconds(int64_t tick) const {
    if (tick <= 0) return 0.0;
    if (tempos_.empty()) return (static_cast<double>(tick) / kTicksPerQuarter) * (60.0 / 128.0);
    double sec = 0.0;
    for (size_t i = 0; i < tempos_.size(); ++i) {
        const auto& a = tempos_[i];
        int64_t seg_end = (i + 1 < tempos_.size()) ? tempos_[i + 1].tick : tick;
        if (tick <= a.tick) break;
        int64_t hi = std::min(tick, seg_end);
        int64_t dt = hi - a.tick;
        if (dt > 0) {
            double b_end = a.bpm;
            if (a.ramp_to_next && i + 1 < tempos_.size() && tempos_[i + 1].tick > a.tick) {
                double frac = static_cast<double>(hi - a.tick) / static_cast<double>(tempos_[i + 1].tick - a.tick);
                b_end = a.bpm + frac * (tempos_[i + 1].bpm - a.bpm);
            }
            sec += segment_duration_sec(dt, a.bpm, b_end, a.ramp_to_next);
        }
        if (tick <= seg_end) break;
    }
    return sec;
}

int64_t TempoMeterMap::seconds_to_tick(double seconds) const {
    if (seconds <= 0.0) return 0;
    if (tempos_.empty()) return static_cast<int64_t>(std::llround(seconds * (128.0 / 60.0) * kTicksPerQuarter));
    double rem = seconds;
    for (size_t i = 0; i < tempos_.size(); ++i) {
        const auto& a = tempos_[i];
        if (i + 1 < tempos_.size()) {
            const auto& b = tempos_[i + 1];
            int64_t dt = b.tick - a.tick;
            double seg_sec = segment_duration_sec(dt, a.bpm, b.bpm, a.ramp_to_next);
            if (rem <= seg_sec) {
                if (!a.ramp_to_next || std::abs(b.bpm - a.bpm) < 1e-6) {
                    double beats = rem * (a.bpm / 60.0);
                    return a.tick + static_cast<int64_t>(std::llround(beats * kTicksPerQuarter));
                }
                // Invert integral via binary search (exact to <1 tick)
                int64_t lo = a.tick, hi = b.tick;
                double base_sec = tick_to_seconds(a.tick);
                double target = base_sec + rem;
                while (hi - lo > 1) {
                    int64_t mid = (lo + hi) / 2;
                    if (tick_to_seconds(mid) < target) lo = mid;
                    else hi = mid;
                }
                return lo;
            }
            rem -= seg_sec;
        } else {
            double beats = rem * (a.bpm / 60.0);
            return a.tick + static_cast<int64_t>(std::llround(beats * kTicksPerQuarter));
        }
    }
    return 0;
}

int64_t TempoMeterMap::tick_to_frame(int64_t tick, double sample_rate) const {
    return static_cast<int64_t>(std::llround(tick_to_seconds(tick) * sample_rate));
}

int64_t TempoMeterMap::frame_to_tick(int64_t frame, double sample_rate) const {
    if (sample_rate <= 0.0 || frame <= 0) return 0;
    return seconds_to_tick(static_cast<double>(frame) / sample_rate);
}

TimeRangeTicks TempoMeterMap::bars_range_to_ticks(int64_t from_bar_inclusive, int64_t end_bar_exclusive) const {
    return {bar_to_tick(from_bar_inclusive), bar_to_tick(end_bar_exclusive)};
}

TimeRangeFrames TempoMeterMap::bars_range_to_frames(int64_t from_bar_inclusive, int64_t end_bar_exclusive, double sample_rate) const {
    auto r = bars_range_to_ticks(from_bar_inclusive, end_bar_exclusive);
    return {tick_to_frame(r.start, sample_rate), tick_to_frame(r.end_exclusive, sample_rate)};
}

std::string TempoMeterMap::serialize_json() const {
    std::ostringstream oss;
    oss << "{\"tempos\":[";
    for (size_t i = 0; i < tempos_.size(); ++i) {
        if (i) oss << ",";
        oss << "{\"tick\":" << tempos_[i].tick << ",\"bpm\":" << tempos_[i].bpm
            << ",\"ramp\":" << (tempos_[i].ramp_to_next ? "true" : "false") << "}";
    }
    oss << "],\"meters\":[";
    for (size_t i = 0; i < meters_.size(); ++i) {
        if (i) oss << ",";
        oss << "{\"bar\":" << meters_[i].bar_1based << ",\"num\":" << meters_[i].numerator
            << ",\"den\":" << meters_[i].denominator << "}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace aether
