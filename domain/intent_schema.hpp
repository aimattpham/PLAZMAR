#pragma once
#include "../engine/instruments/poly_synth.hpp"
#include "../engine/core/meters.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

struct IntentAction {
    std::string op; // set_macro | add_ducker | lock_group | select_recipe | set_eq
    std::string target_track;
    std::string param_name;
    double value{0.0};
    double delta{0.0};
    std::string detector_track;
};

struct IntentEnvelopeV1 {
    int version{1};
    std::string request_id;
    uint64_t base_revision{0};
    std::string mode{"preview"}; // explain | preview | commit
    int64_t from_bar{1};
    int64_t end_bar_exclusive{9};
    std::vector<std::string> read_only_tracks;
    std::vector<IntentAction> actions;
    int candidate_count{4};
    int max_refinements{2};
};

struct IntentValidationResult {
    bool ok{false};
    std::string error_code;
    std::string error_message;
};

struct ParsedSoundPrompt {
    std::string raw_prompt;
    std::string role{"pluck"};
    std::vector<std::string> adjectives;
    bool exclude_reverb{false};
    bool lock_length{false};
    bool lock_rhythm{false};
    bool brighter_not_harsher{false};
    bool relative_half_length{false};
    bool wider_above_bass{false};
    bool more_glassy{false};
    bool unknown_terms_present{false};
    std::string parser_label{"OFFLINE-GRAMMAR"}; // explicitly labeled offline parser
};

struct SoundCandidate {
    int index{0};
    std::string label; // Close | Contrasting | Bold | Experimental
    SynthPatch patch;
    AudioMetrics metrics;
    double level_match_gain_db{0.0};
    std::string diff_summary;
    bool constraints_ok{true};
};

// Shared v1 Intent Contract validator (rejects unknown ops, lock violations, stale base_revision, unsafe values).
IntentValidationResult validate_intent_v1(
    const IntentEnvelopeV1& intent,
    uint64_t current_revision
);

// Stage 1: Offline grammar & curated vocabulary prompt parser (zero LLM required).
ParsedSoundPrompt parse_sound_prompt_offline(const std::string& prompt);

// Stages 2-4: Resolve relative edits against current patch, enforce locks, render 4
// level-matched candidates using identical MIDI note input, and measure back computationally.
std::vector<SoundCandidate> compile_prompt_to_candidates(
    const std::string& prompt,
    const SynthPatch* current_patch,
    double sample_rate = 48000.0,
    int audition_midi_note = 53,
    uint32_t seed = 2026u
);

} // namespace aether
