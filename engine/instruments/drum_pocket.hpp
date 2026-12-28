#pragma once
#include "../core/audio_io.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

enum class DrumLayerSolo { All, Click, Body, Tail };

struct KickParams {
    float pitch_start_hz{168.0f};
    float pitch_end_hz{48.0f};
    float pitch_decay_ms{36.0f};
    float body_decay_ms{240.0f};
    float click_amount{0.55f};
    float drive{0.25f};
    DrumLayerSolo solo{DrumLayerSolo::All};
};

// Multi-layer pitch-envelope drum synthesizer with soloable Click / Body / Tail
StereoBuffer synthesize_kick_layer(double sample_rate, const KickParams& p, double length_sec = 0.5);
StereoBuffer synthesize_drum_oneshot(const std::string& type, double sample_rate, uint32_t seed = 42u);

// Exact Euclidean rhythm generator handling 0 pulses, 1 pulse, full steps, odd cycles, rotation.
// Returns boolean pattern of length `steps` (empty if steps <= 0).
std::vector<bool> generate_euclidean_pattern(int pulses, int steps, int rotation = 0);

struct PocketParams {
    double bpm{128.0};
    int steps{16};
    float density{0.55f};      // 0..1 adds/removes unlocked secondary hits
    float bounce{0.18f};       // 0..1 swing pair ratio
    float pocket_ms{0.0f};     // -25..+25 ms lane shift
    float fill_energy{0.35f};  // 0..1 optional fill approaching end of bar
    uint32_t seed{2026u};
    std::string style{"straight_house"}; // straight_house | shuffled_garage | rolling_techno | half_time
};

// Convert Pocket Lab controls to exact MIDI events (preserving anchor hits & tick phase)
std::vector<MidiNoteEvent> generate_pocket_drum_midi(const PocketParams& p);

} // namespace aether
