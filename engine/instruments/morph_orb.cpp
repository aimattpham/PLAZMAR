#include "morph_orb.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace aether {

namespace {
float lerp_lin(float a, float b, float c, float d, float w0, float w1, float w2, float w3) {
    return a * w0 + b * w1 + c * w2 + d * w3;
}

float lerp_log(float a, float b, float c, float d, float w0, float w1, float w2, float w3) {
    float la = std::log(std::max(1e-3f, a));
    float lb = std::log(std::max(1e-3f, b));
    float lc = std::log(std::max(1e-3f, c));
    float ld = std::log(std::max(1e-3f, d));
    return std::exp(la * w0 + lb * w1 + lc * w2 + ld * w3);
}
} // namespace

SynthPatch evaluate_morph_orb(const MorphCorners& c, float x, float y, const PatchLocks& locks) {
    x = std::clamp(x, 0.0f, 1.0f);
    y = std::clamp(y, 0.0f, 1.0f);

    // Exact corner recall guarantee
    if (x <= 1e-4f && y <= 1e-4f) return c.tl;
    if (x >= 1.0f - 1e-4f && y <= 1e-4f) return c.tr;
    if (x <= 1e-4f && y >= 1.0f - 1e-4f) return c.bl;
    if (x >= 1.0f - 1e-4f && y >= 1.0f - 1e-4f) return c.br;

    const float w0 = (1.0f - x) * (1.0f - y);
    const float w1 = x * (1.0f - y);
    const float w2 = (1.0f - x) * y;
    const float w3 = x * y;

    SynthPatch out = c.tl;
    out.id = "morph_xy";
    out.name = "Morph Orb Blend";
    out.locks = locks;

    if (!locks.oscillator) {
        out.detune_cents = lerp_lin(c.tl.detune_cents, c.tr.detune_cents, c.bl.detune_cents, c.br.detune_cents, w0, w1, w2, w3);
        out.fm_index = lerp_lin(c.tl.fm_index, c.tr.fm_index, c.bl.fm_index, c.br.fm_index, w0, w1, w2, w3);
        out.fm_ratio = lerp_log(c.tl.fm_ratio, c.tr.fm_ratio, c.bl.fm_ratio, c.br.fm_ratio, w0, w1, w2, w3);
        out.noise_level = lerp_lin(c.tl.noise_level, c.tr.noise_level, c.bl.noise_level, c.br.noise_level, w0, w1, w2, w3);
    }
    if (!locks.sub) {
        // Shared mono-safe sub interpolation (never stacks four sub oscillators!)
        out.sub_level = std::clamp(lerp_lin(c.tl.sub_level, c.tr.sub_level, c.bl.sub_level, c.br.sub_level, w0, w1, w2, w3), 0.0f, 1.0f);
    }
    if (!locks.filter) {
        out.cutoff_hz = std::clamp(lerp_log(c.tl.cutoff_hz, c.tr.cutoff_hz, c.bl.cutoff_hz, c.br.cutoff_hz, w0, w1, w2, w3), 40.0f, 18500.0f);
        out.resonance = std::clamp(lerp_lin(c.tl.resonance, c.tr.resonance, c.bl.resonance, c.br.resonance, w0, w1, w2, w3), 0.0f, 0.88f);
        out.filter_drive = lerp_lin(c.tl.filter_drive, c.tr.filter_drive, c.bl.filter_drive, c.br.filter_drive, w0, w1, w2, w3);
        out.filter_env_amount = lerp_lin(c.tl.filter_env_amount, c.tr.filter_env_amount, c.bl.filter_env_amount, c.br.filter_env_amount, w0, w1, w2, w3);
    }
    if (!locks.envelope) {
        out.amp_attack_ms = lerp_log(c.tl.amp_attack_ms, c.tr.amp_attack_ms, c.bl.amp_attack_ms, c.br.amp_attack_ms, w0, w1, w2, w3);
        out.amp_decay_ms = lerp_log(c.tl.amp_decay_ms, c.tr.amp_decay_ms, c.bl.amp_decay_ms, c.br.amp_decay_ms, w0, w1, w2, w3);
        out.amp_sustain = lerp_lin(c.tl.amp_sustain, c.tr.amp_sustain, c.bl.amp_sustain, c.br.amp_sustain, w0, w1, w2, w3);
        out.amp_release_ms = lerp_log(c.tl.amp_release_ms, c.tr.amp_release_ms, c.bl.amp_release_ms, c.br.amp_release_ms, w0, w1, w2, w3);
        out.flt_attack_ms = out.amp_attack_ms;
        out.flt_decay_ms = lerp_log(c.tl.flt_decay_ms, c.tr.flt_decay_ms, c.bl.flt_decay_ms, c.br.flt_decay_ms, w0, w1, w2, w3);
        out.flt_release_ms = lerp_log(c.tl.flt_release_ms, c.tr.flt_release_ms, c.bl.flt_release_ms, c.br.flt_release_ms, w0, w1, w2, w3);
    }
    if (!locks.effects) {
        out.width = lerp_lin(c.tl.width, c.tr.width, c.bl.width, c.br.width, w0, w1, w2, w3);
        out.dirt = lerp_lin(c.tl.dirt, c.tr.dirt, c.bl.dirt, c.br.dirt, w0, w1, w2, w3);
        out.distance = lerp_lin(c.tl.distance, c.tr.distance, c.bl.distance, c.br.distance, w0, w1, w2, w3);
        out.delay_mix = lerp_lin(c.tl.delay_mix, c.tr.delay_mix, c.bl.delay_mix, c.br.delay_mix, w0, w1, w2, w3);
    }
    out.lfo_rate_hz = lerp_log(c.tl.lfo_rate_hz, c.tr.lfo_rate_hz, c.bl.lfo_rate_hz, c.br.lfo_rate_hz, w0, w1, w2, w3);
    out.lfo_to_cutoff = lerp_lin(c.tl.lfo_to_cutoff, c.tr.lfo_to_cutoff, c.bl.lfo_to_cutoff, c.br.lfo_to_cutoff, w0, w1, w2, w3);
    out.master_gain_db = std::clamp(lerp_lin(c.tl.master_gain_db, c.tr.master_gain_db, c.bl.master_gain_db, c.br.master_gain_db, w0, w1, w2, w3), -18.0f, -2.0f);
    return out;
}

SynthPatch breed_patches(const BreedParents& p, const PatchLocks& locks) {
    SynthPatch child = p.spectrum;
    child.id = "hybrid_" + std::to_string(p.excitation.seed ^ p.spectrum.seed);
    child.name = "Hybrid (" + p.excitation.name + " × " + p.spectrum.name + ")";
    child.locks = locks;

    if (!locks.oscillator) {
        child.osc_wave = p.excitation.osc_wave;
        child.fm_ratio = p.excitation.fm_ratio;
        child.fm_index = p.excitation.fm_index;
        child.detune_cents = p.excitation.detune_cents;
        child.noise_level = p.excitation.noise_level;
    }
    if (!locks.envelope) {
        child.amp_attack_ms = p.attack.amp_attack_ms;
        child.flt_attack_ms = p.attack.flt_attack_ms;
        child.pitch_env_semitones = p.attack.pitch_env_semitones;
        child.pitch_env_decay_ms = p.attack.pitch_env_decay_ms;
    }
    if (!locks.filter) {
        child.cutoff_hz = p.spectrum.cutoff_hz;
        child.resonance = std::clamp(p.spectrum.resonance, 0.0f, 0.88f);
        child.filter_mode = p.spectrum.filter_mode;
        child.filter_env_amount = p.spectrum.filter_env_amount;
    }
    child.lfo_rate_hz = p.modulation.lfo_rate_hz;
    child.lfo_to_cutoff = p.modulation.lfo_to_cutoff;
    if (!locks.sub) {
        child.sub_level = p.sub.sub_level;
        child.sub_octave = p.sub.sub_octave;
    }
    if (!locks.effects) {
        child.width = p.space.width;
        child.distance = p.space.distance;
        child.delay_mix = p.space.delay_mix;
    }
    child.master_gain_db = std::clamp(child.master_gain_db, -14.0f, -3.0f);
    return child;
}

std::vector<SynthPatch> mutate_patch_seeded(const SynthPatch& base, uint32_t seed, float strength, int count) {
    strength = std::clamp(strength, 0.05f, 1.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    const char* labels[4] = {"Close", "Contrasting", "Bold", "Experimental"};
    std::vector<SynthPatch> children;
    for (int i = 0; i < count; ++i) {
        SynthPatch c = base;
        float mult = strength * (0.4f + 0.55f * static_cast<float>(i));
        c.seed = seed + static_cast<uint32_t>(i * 97 + 13);
        c.id = base.id + "_var_" + std::to_string(i + 1);
        c.name = base.name + " · " + (i < 4 ? labels[i] : "Variant");

        if (!base.locks.filter) {
            c.cutoff_hz = std::clamp(base.cutoff_hz * std::pow(2.0f, uni(rng) * mult * 1.4f), 80.0f, 16000.0f);
            c.resonance = std::clamp(base.resonance + uni(rng) * mult * 0.25f, 0.05f, 0.82f);
        }
        if (!base.locks.oscillator) {
            c.fm_index = std::clamp(base.fm_index + std::abs(uni(rng)) * mult * 0.65f, 0.0f, 1.6f);
            c.detune_cents = std::clamp(base.detune_cents + uni(rng) * mult * 14.0f, 0.0f, 35.0f);
        }
        if (!base.locks.envelope) {
            c.amp_attack_ms = std::clamp(base.amp_attack_ms * std::pow(2.0f, uni(rng) * mult * 0.7f), 1.0f, 800.0f);
            c.amp_decay_ms = std::clamp(base.amp_decay_ms * std::pow(2.0f, uni(rng) * mult * 0.8f), 30.0f, 2000.0f);
            c.amp_release_ms = std::clamp(base.amp_release_ms * std::pow(2.0f, uni(rng) * mult * 0.8f), 20.0f, 2400.0f);
        }
        if (!base.locks.sub) {
            c.sub_level = std::clamp(base.sub_level + uni(rng) * mult * 0.25f, 0.0f, 1.0f);
        }
        if (!base.locks.effects) {
            c.width = std::clamp(base.width + uni(rng) * mult * 0.35f, 0.0f, 1.0f);
            c.dirt = std::clamp(base.dirt + uni(rng) * mult * 0.28f, 0.0f, 0.9f);
            c.distance = std::clamp(base.distance + uni(rng) * mult * 0.28f, 0.0f, 0.85f);
        }
        children.push_back(std::move(c));
    }
    return children;
}

SynthPatch combine_attack_body_tail(const SynthPatch& atk_src, const SynthPatch& body_src, const SynthPatch& tail_src) {
    SynthPatch out = body_src;
    out.id = "combined_abc";
    out.name = "Combined (" + atk_src.name + " / " + body_src.name + " / " + tail_src.name + ")";
    out.amp_attack_ms = atk_src.amp_attack_ms;
    out.flt_attack_ms = atk_src.flt_attack_ms;
    out.pitch_env_semitones = atk_src.pitch_env_semitones;
    out.noise_level = atk_src.noise_level;
    out.amp_release_ms = tail_src.amp_release_ms;
    out.flt_release_ms = tail_src.flt_release_ms;
    out.distance = tail_src.distance;
    out.delay_mix = tail_src.delay_mix;
    out.width = tail_src.width;
    return out;
}

std::vector<float> compute_morph_contour_grid(const MorphCorners& corners, int grid_res) {
    grid_res = std::clamp(grid_res, 4, 32);
    std::vector<float> grid(static_cast<size_t>(grid_res * grid_res), 0.0f);
    for (int gy = 0; gy < grid_res; ++gy) {
        for (int gx = 0; gx < grid_res; ++gx) {
            float x = static_cast<float>(gx) / static_cast<float>(grid_res - 1);
            float y = static_cast<float>(gy) / static_cast<float>(grid_res - 1);
            SynthPatch p = evaluate_morph_orb(corners, x, y);
            float energy = 0.55f * p.get_macro("brightness") + 0.25f * p.fm_index + 0.2f * p.dirt;
            grid[static_cast<size_t>(gy * grid_res + gx)] = std::clamp(energy, 0.0f, 1.0f);
        }
    }
    return grid;
}

} // namespace aether
