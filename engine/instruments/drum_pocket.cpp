#include "drum_pocket.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace aether {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

StereoBuffer synthesize_kick_layer(double sample_rate, const KickParams& p, double length_sec) {
    const int64_t n = std::max<int64_t>(1, static_cast<int64_t>(std::llround(length_sec * sample_rate)));
    StereoBuffer buf;
    buf.sample_rate = sample_rate;
    buf.resize(n);

    std::mt19937 rng(9001u);
    std::uniform_real_distribution<double> nse(-1.0, 1.0);

    double phase = 0.0;
    const double p_tau = std::max(0.004, p.pitch_decay_ms * 0.001);
    const double b_tau = std::max(0.03, p.body_decay_ms * 0.001);
    const double drive_k = 1.0 + std::clamp(p.drive, 0.0f, 1.5f) * 3.0;
    const double drive_norm = 1.0 / std::tanh(drive_k);

    for (int64_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sample_rate;
        double freq = p.pitch_end_hz + (p.pitch_start_hz - p.pitch_end_hz) * std::exp(-t / p_tau);
        phase += freq / sample_rate;
        if (phase >= 1.0) phase -= 1.0;

        double click = nse(rng) * std::exp(-t / 0.0045) * p.click_amount * 0.65;
        double body_env = std::exp(-t / b_tau);
        double body = std::sin(2.0 * kPi * phase) * body_env * (t < 0.09 ? 1.0 : 0.0);
        double tail = std::sin(2.0 * kPi * phase) * body_env * (t >= 0.09 ? 1.0 : 0.0);

        // Smooth crossfade boundary at 90 ms
        if (t >= 0.08 && t <= 0.10) {
            double xf = (t - 0.08) / 0.02;
            body = std::sin(2.0 * kPi * phase) * body_env * (1.0 - xf);
            tail = std::sin(2.0 * kPi * phase) * body_env * xf;
        }

        double s = 0.0;
        if (p.solo == DrumLayerSolo::Click) s = click;
        else if (p.solo == DrumLayerSolo::Body) s = body;
        else if (p.solo == DrumLayerSolo::Tail) s = tail;
        else s = click + body + tail;

        s = std::tanh(s * drive_k) * drive_norm * 0.85;
        buf.left[static_cast<size_t>(i)] = static_cast<float>(s);
        buf.right[static_cast<size_t>(i)] = static_cast<float>(s);
    }
    return buf;
}

StereoBuffer synthesize_drum_oneshot(const std::string& type, double sample_rate, uint32_t seed) {
    if (type == "kick") return synthesize_kick_layer(sample_rate, KickParams{}, 0.45);
    const double len = (type == "hat") ? 0.12 : 0.28;
    const int64_t n = static_cast<int64_t>(std::llround(len * sample_rate));
    StereoBuffer buf;
    buf.sample_rate = sample_rate;
    buf.resize(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> nse(-1.0, 1.0);
    double phase = 0.0;

    for (int64_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / sample_rate;
        double s = 0.0;
        if (type == "snare") {
            phase += (185.0 + 120.0 * std::exp(-t / 0.015)) / sample_rate;
            s = 0.55 * std::sin(2.0 * kPi * phase) * std::exp(-t / 0.055) + 0.55 * nse(rng) * std::exp(-t / 0.09);
        } else if (type == "clap") {
            double burst = (t < 0.01 ? 1.0 : (t < 0.022 ? 0.7 : (t < 0.036 ? 0.8 : 0.0))) + std::exp(-t / 0.07) * 0.5;
            s = nse(rng) * burst * 0.45;
        } else {
            // hat
            s = nse(rng) * std::exp(-t / 0.025) * 0.45;
        }
        buf.left[static_cast<size_t>(i)] = static_cast<float>(std::clamp(s, -0.95, 0.95));
        buf.right[static_cast<size_t>(i)] = static_cast<float>(std::clamp(s, -0.95, 0.95));
    }
    return buf;
}

std::vector<bool> generate_euclidean_pattern(int pulses, int steps, int rotation) {
    if (steps <= 0) return {};
    pulses = std::clamp(pulses, 0, steps);
    std::vector<bool> pat(static_cast<size_t>(steps), false);
    if (pulses == 0) return pat;
    if (pulses == steps) {
        std::fill(pat.begin(), pat.end(), true);
        return pat;
    }

    // Even Bresenham/Euclidean distribution
    int bucket = 0;
    for (int i = 0; i < steps; ++i) {
        bucket += pulses;
        if (bucket >= steps) {
            bucket -= steps;
            pat[static_cast<size_t>(i)] = true;
        }
    }

    // Apply rotation cleanly for positive or negative offsets
    int rot = ((rotation % steps) + steps) % steps;
    if (rot == 0) return pat;
    std::vector<bool> rotated(static_cast<size_t>(steps), false);
    for (int i = 0; i < steps; ++i) {
        rotated[static_cast<size_t>((i + rot) % steps)] = pat[static_cast<size_t>(i)];
    }
    return rotated;
}

std::vector<MidiNoteEvent> generate_pocket_drum_midi(const PocketParams& p) {
    const int steps = std::clamp(p.steps, 4, 64);
    const int64_t step_ticks = 960 / 4; // 16th note = 240 ticks
    const int64_t pocket_ticks = static_cast<int64_t>(std::llround((std::clamp(p.pocket_ms, -25.0f, 25.0f) / 1000.0) * (p.bpm / 60.0) * 960.0));
    const int64_t swing_ticks = static_cast<int64_t>(std::llround(std::clamp(p.bounce, 0.0f, 0.65f) * 80.0));

    std::vector<bool> kick_pat = generate_euclidean_pattern(
        p.style == "half_time" ? 2 : 4, steps, 0);
    std::vector<bool> hat_pat = generate_euclidean_pattern(
        std::clamp(static_cast<int>(std::llround(4 + p.density * (steps - 4))), 1, steps), steps, 1);

    std::mt19937 rng(p.seed);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    std::vector<MidiNoteEvent> notes;

    for (int i = 0; i < steps; ++i) {
        int64_t base_t = static_cast<int64_t>(i) * step_ticks;
        if (i % 2 == 1) base_t += swing_ticks;

        if (kick_pat[static_cast<size_t>(i)]) {
            notes.push_back({36, 118, std::max<int64_t>(0, base_t), 180, 9, 1.0f, false});
        }
        // Clap on beats 2 & 4 (steps 4 and 12 in 4/4)
        if ((i == 4 || i == 12) && p.style != "half_time") {
            notes.push_back({39, 106, std::max<int64_t>(0, base_t + pocket_ticks), 140, 9, 1.0f, false});
        } else if (p.style == "half_time" && i == 8) {
            notes.push_back({39, 112, std::max<int64_t>(0, base_t + pocket_ticks), 180, 9, 1.0f, false});
        }
        if (hat_pat[static_cast<size_t>(i)]) {
            int vel = (i % 4 == 2) ? 98 : 74;
            notes.push_back({42, vel, std::max<int64_t>(0, base_t + pocket_ticks), 90, 9, 0.9f, false});
        }
        // Optional fill near bar boundary (never overwrites step 0 of next bar!)
        if (i >= steps - 2 && p.fill_energy > 0.4f && prob(rng) < p.fill_energy) {
            notes.push_back({38, 86, std::max<int64_t>(0, base_t + step_ticks / 2), 80, 9, 0.8f, false});
        }
    }
    return notes;
}

} // namespace aether
