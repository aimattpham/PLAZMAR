#include "intent_schema.hpp"
#include "../engine/instruments/morph_orb.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_set>

namespace aether {

namespace {
std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return s;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}
} // namespace

IntentValidationResult validate_intent_v1(const IntentEnvelopeV1& intent, uint64_t current_revision) {
    if (intent.version != 1) {
        return {false, "unsupported_version", "Intent schema version must be 1."};
    }
    if (intent.request_id.empty()) {
        return {false, "missing_request_id", "Intent requires a unique request_id."};
    }
    if (intent.base_revision != current_revision) {
        return {false, "stale_revision", "Intent base_revision does not match current project revision."};
    }
    if (intent.end_bar_exclusive <= intent.from_bar || intent.from_bar < 1) {
        return {false, "invalid_bar_range", "Bar range must satisfy 1 <= from_bar < end_bar_exclusive."};
    }
    if (intent.candidate_count < 1 || intent.candidate_count > 8) {
        return {false, "invalid_limits", "candidate_count must be between 1 and 8."};
    }
    if (intent.max_refinements < 0 || intent.max_refinements > 4) {
        return {false, "invalid_limits", "max_refinements must be between 0 and 4."};
    }

    static const std::unordered_set<std::string> kAllowedOps = {
        "set_macro", "add_ducker", "lock_group", "select_recipe", "set_eq", "add_track", "generate_notes"
    };
    std::unordered_set<std::string> locked(intent.read_only_tracks.begin(), intent.read_only_tracks.end());

    for (const auto& act : intent.actions) {
        if (!kAllowedOps.count(act.op)) {
            return {false, "unknown_op", "Rejected disallowed or unknown op: " + act.op};
        }
        if (!act.target_track.empty() && locked.count(act.target_track)) {
            return {false, "protected_track_violation", "Cannot modify read-only protected track: " + act.target_track};
        }
        if (act.op == "add_ducker") {
            if (act.value < 0.0 || act.value > 24.0) {
                return {false, "unsafe_reduction_db", "add_ducker max_reduction_db must be in [0, 24]."};
            }
            if (!act.detector_track.empty() && act.detector_track == act.target_track) {
                return {false, "sidechain_cycle", "Self-sidechain cycle rejected."};
            }
        }
        if (act.op == "set_macro") {
            if (std::abs(act.delta) > 1.0 || act.value < -1.0 || act.value > 1.0) {
                return {false, "out_of_range_macro", "Macro normalized value/delta must be in [-1, 1]."};
            }
        }
    }
    return {true, "", ""};
}

ParsedSoundPrompt parse_sound_prompt_offline(const std::string& prompt) {
    ParsedSoundPrompt out;
    out.raw_prompt = prompt;
    std::string low = to_lower(prompt);

    if (contains(low, "pluck")) { out.role = "pluck"; out.adjectives.push_back("pluck"); }
    else if (contains(low, "bell")) { out.role = "glass_bell"; out.adjectives.push_back("bell"); }
    else if (contains(low, "stab")) { out.role = "metallic_stab"; out.adjectives.push_back("stab"); }
    else if (contains(low, "reese")) { out.role = "reese"; out.adjectives.push_back("reese"); }
    else if (contains(low, "sub")) { out.role = "mono_sub"; out.adjectives.push_back("sub"); }
    else if (contains(low, "supersaw")) { out.role = "supersaw"; out.adjectives.push_back("supersaw"); }
    else if (contains(low, "pad")) { out.role = "evolving_pad"; out.adjectives.push_back("pad"); }
    else if (contains(low, "lead")) { out.role = "gritty_lead"; out.adjectives.push_back("lead"); }
    else if (contains(low, "bass")) { out.role = "moving_bass"; out.adjectives.push_back("bass"); }
    else if (contains(low, "kick")) { out.role = "kick"; out.adjectives.push_back("kick"); }
    else if (contains(low, "snare")) { out.role = "snare"; out.adjectives.push_back("snare"); }
    else if (contains(low, "hat")) { out.role = "hat"; out.adjectives.push_back("hat"); }
    else if (contains(low, "clap")) { out.role = "clap"; out.adjectives.push_back("clap"); }

    if (contains(low, "tight")) out.adjectives.push_back("tight");
    if (contains(low, "dark")) out.adjectives.push_back("dark");
    if (contains(low, "bright")) out.adjectives.push_back("bright");
    if (contains(low, "short tail") || contains(low, "short")) out.adjectives.push_back("short_tail");
    if (contains(low, "wider above the bass") || contains(low, "wide")) out.wider_above_bass = true;
    if (contains(low, "glassy") || contains(low, "crystal") || contains(low, "bell-like")) out.more_glassy = true;
    if (contains(low, "no reverb") || contains(low, "dry")) out.exclude_reverb = true;
    if (contains(low, "same length") || contains(low, "keep envelope")) out.lock_length = true;
    if (contains(low, "same rhythm")) out.lock_rhythm = true;
    if (contains(low, "not harsh")) out.brighter_not_harsher = true;
    if (contains(low, "half as long")) out.relative_half_length = true;
    if (contains(low, "gritty") || contains(low, "dirty")) out.adjectives.push_back("dirty");
    if (contains(low, "warm")) out.adjectives.push_back("warm");
    if (contains(low, "airy")) out.adjectives.push_back("airy");

    if (out.adjectives.empty() && !out.wider_above_bass && !out.more_glassy) {
        out.unknown_terms_present = true;
    }
    return out;
}

std::vector<SoundCandidate> compile_prompt_to_candidates(
    const std::string& prompt,
    const SynthPatch* current_patch,
    double sample_rate,
    int audition_midi_note,
    uint32_t seed
) {
    ParsedSoundPrompt parsed = parse_sound_prompt_offline(prompt);
    SynthPatch base = current_patch ? *current_patch : find_recipe_by_id(parsed.role);

    // Stage 2: Resolve modifiers relative to current patch, strictly respecting locks!
    if (parsed.lock_length) {
        base.locks.envelope = true;
    }
    if (parsed.exclude_reverb && !base.locks.effects) {
        base.distance = 0.0f;
        base.delay_mix = 0.0f;
    }
    if (parsed.relative_half_length && !base.locks.envelope) {
        base.amp_decay_ms = std::max(25.0f, base.amp_decay_ms * 0.5f);
        base.amp_release_ms = std::max(18.0f, base.amp_release_ms * 0.5f);
    }

    auto has_adj = [&](const std::string& a) {
        return std::find(parsed.adjectives.begin(), parsed.adjectives.end(), a) != parsed.adjectives.end();
    };

    if (has_adj("tight") && !base.locks.envelope) {
        base.amp_attack_ms = std::min(base.amp_attack_ms, 3.5f);
        base.amp_sustain = std::min(base.amp_sustain, 0.14f);
    }
    if (has_adj("short_tail") && !base.locks.envelope) {
        base.amp_release_ms = std::min(base.amp_release_ms, 95.0f);
        base.flt_release_ms = std::min(base.flt_release_ms, 85.0f);
    }
    if (has_adj("dark") && !base.locks.filter) {
        base.cutoff_hz = std::min(base.cutoff_hz, 880.0f);
    }
    if (has_adj("bright") && !base.locks.filter) {
        base.cutoff_hz = std::clamp(base.cutoff_hz * 1.9f, 1800.0f, 14000.0f);
        if (parsed.brighter_not_harsher) base.resonance = std::min(base.resonance, 0.18f);
    }
    if (parsed.wider_above_bass && !base.locks.effects) {
        base.width = std::max(base.width, 0.72f);
        base.detune_cents = std::max(base.detune_cents, 16.0f);
    }
    if (parsed.more_glassy) {
        if (!base.locks.oscillator) {
            base.fm_index = std::max(base.fm_index + 0.55f, 0.75f);
            base.fm_ratio = 3.0f;
        }
        if (!base.locks.filter) {
            base.cutoff_hz = std::clamp(base.cutoff_hz * 2.1f, 2600.0f, 12500.0f);
            base.resonance = std::min(base.resonance, 0.22f);
        }
    }
    if (has_adj("dirty") && !base.locks.effects) {
        base.dirt = std::clamp(base.dirt + 0.35f, 0.0f, 0.85f);
    }
    if (has_adj("warm") && !base.locks.filter) {
        base.cutoff_hz = std::min(base.cutoff_hz, 1600.0f);
        base.sub_level = std::max(base.sub_level, 0.45f);
    }
    if (has_adj("airy") && !base.locks.effects) {
        base.distance = std::max(base.distance, 0.45f);
        base.width = std::max(base.width, 0.75f);
    }

    // Stage 3: Build 4 distinct candidates (Close, Contrasting, Bold, Experimental) respecting locks
    std::vector<SynthPatch> patches = mutate_patch_seeded(base, seed, 0.28f, 4);
    patches[0] = base; // Close matches requested edits accurately
    patches[0].name = base.name + " · Close";
    if (!base.locks.oscillator) {
        patches[1].fm_index = std::clamp(base.fm_index + 0.3f, 0.0f, 1.5f);
        patches[2].osc_wave = OscWave::Pulse;
        patches[3].osc_wave = OscWave::Triangle;
        patches[3].fm_index = std::clamp(base.fm_index + 0.85f, 0.2f, 1.6f);
    }

    // Stage 4: Render identically & measure back computationally + level-match to candidate 0
    PolySynth synth;
    synth.prepare(sample_rate);
    std::vector<SoundCandidate> results;
    double ref_lufs = -70.0;
    bool ref_valid = false;

    for (size_t i = 0; i < patches.size(); ++i) {
        synth.set_patch(patches[i]);
        StereoBuffer rendered = synth.render_note(audition_midi_note, 0.45, 0.35, 0.85f);
        AudioMetrics m = measure_stereo_metrics(rendered.left.data(), rendered.right.data(), rendered.frames(), sample_rate);
        double match_gain_db = 0.0;
        if (i == 0) {
            ref_lufs = m.integrated_lufs;
            ref_valid = m.lufs_valid;
        } else if (ref_valid && m.lufs_valid) {
            double diff = m.integrated_lufs - ref_lufs;
            if (diff > 0.0) match_gain_db = -diff; // attenuation-only match
        }

        std::ostringstream ds;
        ds << "cut=" << static_cast<int>(patches[i].cutoff_hz) << "Hz "
           << "fm=" << patches[i].fm_index << " "
           << "rel=" << static_cast<int>(patches[i].amp_release_ms) << "ms "
           << "w=" << patches[i].width;
        if (base.locks.envelope) ds << " [ENV LOCKED]";

        SoundCandidate sc;
        sc.index = static_cast<int>(i);
        sc.label = (i == 0) ? "Close" : (i == 1 ? "Contrasting" : (i == 2 ? "Bold" : "Experimental"));
        sc.patch = patches[i];
        sc.metrics = m;
        sc.level_match_gain_db = match_gain_db;
        sc.diff_summary = ds.str();
        sc.constraints_ok = (m.nonfinite_samples == 0);
        results.push_back(std::move(sc));
    }

    return results;
}

} // namespace aether
