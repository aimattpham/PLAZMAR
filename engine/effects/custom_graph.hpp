#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

// Strict allowlisted typed custom DSP graph (never executes raw LLM code or shell strings!).
struct CustomDspGraphSpec {
    std::string id;
    std::string name;
    std::string archetype{"comb_neuro_bass"};
    bool has_illegal_import{false};
    bool has_unbounded_delay{false};
    bool has_runaway_feedback{false};
    bool bypass{false};

    // Safe user-facing macro knobs (0..1)
    float tone{0.55f};
    float motion{0.45f};
    float resonance{0.42f};
    float mix{0.5f};

    // Internal bounded limits
    double comb_base_ms{6.5};
    double comb_feedback{0.58}; // clamped <= 0.88 strictly
    double lfo_beats{0.5};      // tempo-synced pitch motion
};

struct SafetyTestItem {
    std::string name;
    bool passed{false};
    std::string detail;
};

struct CustomDspVerifyReport {
    bool approved{false};
    bool rejected_illegal_spec{false};
    std::string reject_reason;
    std::vector<SafetyTestItem> checks;
};

// Build typed native graph from user request ("resonant comb-filter neuro bass effect...")
CustomDspGraphSpec build_custom_dsp_from_intent(const std::string& prompt);

// Run mandatory 9-test promotion suite:
// silence, impulse, swept sine, bounded noise, parameter extremes, bypass,
// sample-rate change, long tail, and rapid tempo automation.
CustomDspVerifyReport verify_custom_dsp_graph(const CustomDspGraphSpec& spec, double sample_rate = 48000.0);

// Execute approved custom graph on stereo buffers (smoothly falls back to dry on worker error).
void process_custom_dsp_graph(
    float* left,
    float* right,
    int64_t frames,
    double sample_rate,
    double bpm,
    const CustomDspGraphSpec& spec,
    bool simulate_worker_failure = false
);

} // namespace aether
