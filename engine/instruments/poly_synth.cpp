#include "poly_synth.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace aether {

namespace {
constexpr double kPi = 3.14159265358979323846;

double midi_to_hz(double midi) noexcept {
    return 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
}
} // namespace

float SynthPatch::get_macro(const std::string& m) const {
    if (m == "brightness" || m == "energy") {
        return static_cast<float>(std::clamp(static_cast<double>(std::log(cutoff_hz / 60.0f) / std::log(18000.0f / 60.0f)), 0.0, 1.0));
    }
    if (m == "body") return std::clamp(sub_level, 0.0f, 1.0f);
    if (m == "length") return std::clamp((amp_release_ms - 10.0f) / 2500.0f, 0.0f, 1.0f);
    if (m == "snap") return std::clamp(1.0f - (amp_attack_ms / 180.0f), 0.0f, 1.0f);
    if (m == "width" || m == "space") return std::clamp(width, 0.0f, 1.0f);
    if (m == "movement") return std::clamp(lfo_to_cutoff * 1.5f, 0.0f, 1.0f);
    if (m == "distance") return std::clamp(distance, 0.0f, 1.0f);
    if (m == "dirt") return std::clamp(dirt, 0.0f, 1.0f);
    return 0.5f;
}

void SynthPatch::set_macro(const std::string& m, float norm) {
    const float v = std::clamp(norm, 0.0f, 1.0f);
    if (m == "brightness") {
        if (locks.filter) return;
        cutoff_hz = static_cast<float>(60.0 * std::pow(18000.0 / 60.0, v));
        fm_index = std::min(1.5f, fm_index * 0.6f + v * 0.35f);
    } else if (m == "energy") {
        if (!locks.filter) cutoff_hz = static_cast<float>(80.0 * std::pow(18000.0 / 80.0, v));
        dirt = std::clamp(v * 0.65f, 0.0f, 1.0f);
        filter_env_amount = std::clamp(0.25f + v * 0.65f, 0.0f, 1.0f);
    } else if (m == "body") {
        if (locks.sub) return;
        sub_level = v;
    } else if (m == "length") {
        if (locks.envelope) return;
        amp_release_ms = 10.0f + v * 2500.0f;
        flt_release_ms = 10.0f + v * 2200.0f;
    } else if (m == "snap") {
        if (locks.envelope) return;
        amp_attack_ms = 1.0f + (1.0f - v) * 180.0f;
        amp_decay_ms = 40.0f + (1.0f - v) * 650.0f;
        pitch_env_semitones = v * 12.0f;
    } else if (m == "width") {
        if (locks.effects) return;
        width = v;
        detune_cents = 2.0f + v * 28.0f;
    } else if (m == "space") {
        if (locks.effects) return;
        width = v;
        distance = v * 0.7f;
        delay_mix = v * 0.35f;
    } else if (m == "movement") {
        lfo_to_cutoff = v * 0.75f;
        lfo_rate_hz = 0.25f + v * 7.5f;
    } else if (m == "distance") {
        if (locks.effects) return;
        distance = v;
    } else if (m == "dirt") {
        if (locks.effects) return;
        dirt = v;
        filter_drive = v * 0.9f;
    }
}

std::string SynthPatch::serialize_text() const {
    std::ostringstream oss;
    oss << "AETHER_PATCH_V1\n"
        << "id=" << id << "\n"
        << "name=" << name << "\n"
        << "role=" << role << "\n"
        << "seed=" << seed << "\n"
        << "osc_wave=" << static_cast<int>(osc_wave) << "\n"
        << "detune_cents=" << detune_cents << "\n"
        << "sub_level=" << sub_level << "\n"
        << "noise_level=" << noise_level << "\n"
        << "fm_ratio=" << fm_ratio << "\n"
        << "fm_index=" << fm_index << "\n"
        << "unison_voices=" << unison_voices << "\n"
        << "cutoff_hz=" << cutoff_hz << "\n"
        << "resonance=" << resonance << "\n"
        << "filter_drive=" << filter_drive << "\n"
        << "filter_env_amount=" << filter_env_amount << "\n"
        << "amp_attack_ms=" << amp_attack_ms << "\n"
        << "amp_decay_ms=" << amp_decay_ms << "\n"
        << "amp_sustain=" << amp_sustain << "\n"
        << "amp_release_ms=" << amp_release_ms << "\n"
        << "lfo_rate_hz=" << lfo_rate_hz << "\n"
        << "lfo_to_cutoff=" << lfo_to_cutoff << "\n"
        << "width=" << width << "\n"
        << "dirt=" << dirt << "\n"
        << "distance=" << distance << "\n"
        << "delay_mix=" << delay_mix << "\n"
        << "master_gain_db=" << master_gain_db << "\n"
        << "lock_env=" << (locks.envelope ? 1 : 0) << "\n"
        << "lock_osc=" << (locks.oscillator ? 1 : 0) << "\n"
        << "lock_filter=" << (locks.filter ? 1 : 0) << "\n"
        << "lock_sub=" << (locks.sub ? 1 : 0) << "\n"
        << "lock_fx=" << (locks.effects ? 1 : 0) << "\n";
    return oss.str();
}

SynthPatch SynthPatch::deserialize_text(const std::string& text, bool* ok_out) {
    SynthPatch p;
    if (text.rfind("AETHER_PATCH_V1", 0) != 0) {
        if (ok_out) *ok_out = false;
        return p;
    }
    std::istringstream iss(text);
    std::string line;
    std::getline(iss, line); // header
    while (std::getline(iss, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        try {
            if (k == "id") p.id = v;
            else if (k == "name") p.name = v;
            else if (k == "role") p.role = v;
            else if (k == "seed") p.seed = static_cast<uint32_t>(std::stoul(v));
            else if (k == "osc_wave") p.osc_wave = static_cast<OscWave>(std::stoi(v));
            else if (k == "detune_cents") p.detune_cents = std::stof(v);
            else if (k == "sub_level") p.sub_level = std::stof(v);
            else if (k == "noise_level") p.noise_level = std::stof(v);
            else if (k == "fm_ratio") p.fm_ratio = std::stof(v);
            else if (k == "fm_index") p.fm_index = std::stof(v);
            else if (k == "unison_voices") p.unison_voices = std::clamp(std::stoi(v), 1, 3);
            else if (k == "cutoff_hz") p.cutoff_hz = std::clamp(std::stof(v), 30.0f, 19000.0f);
            else if (k == "resonance") p.resonance = std::clamp(std::stof(v), 0.0f, 0.92f);
            else if (k == "filter_drive") p.filter_drive = std::clamp(std::stof(v), 0.0f, 1.5f);
            else if (k == "filter_env_amount") p.filter_env_amount = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "amp_attack_ms") p.amp_attack_ms = std::clamp(std::stof(v), 0.5f, 4000.0f);
            else if (k == "amp_decay_ms") p.amp_decay_ms = std::clamp(std::stof(v), 10.0f, 5000.0f);
            else if (k == "amp_sustain") p.amp_sustain = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "amp_release_ms") p.amp_release_ms = std::clamp(std::stof(v), 5.0f, 6000.0f);
            else if (k == "lfo_rate_hz") p.lfo_rate_hz = std::clamp(std::stof(v), 0.05f, 40.0f);
            else if (k == "lfo_to_cutoff") p.lfo_to_cutoff = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "width") p.width = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "dirt") p.dirt = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "distance") p.distance = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "delay_mix") p.delay_mix = std::clamp(std::stof(v), 0.0f, 1.0f);
            else if (k == "master_gain_db") p.master_gain_db = std::clamp(std::stof(v), -48.0f, 6.0f);
            else if (k == "lock_env") p.locks.envelope = (v == "1");
            else if (k == "lock_osc") p.locks.oscillator = (v == "1");
            else if (k == "lock_filter") p.locks.filter = (v == "1");
            else if (k == "lock_sub") p.locks.sub = (v == "1");
            else if (k == "lock_fx") p.locks.effects = (v == "1");
        } catch (...) {
            if (ok_out) *ok_out = false;
            return p;
        }
    }
    if (ok_out) *ok_out = true;
    return p;
}

std::vector<SynthPatch> build_original_recipe_library() {
    auto mk = [](const char* id, const char* name, const char* role, OscWave w, float cut, float res,
                 float atk, float dec, float sus, float rel, float sub, float fm_idx, float fm_rat,
                 float width, float dirt, float dist, float detune, float lfo_amt, float p_env) {
        SynthPatch p;
        p.id = id; p.name = name; p.role = role; p.osc_wave = w;
        p.cutoff_hz = cut; p.resonance = res;
        p.amp_attack_ms = atk; p.amp_decay_ms = dec; p.amp_sustain = sus; p.amp_release_ms = rel;
        p.flt_attack_ms = atk; p.flt_decay_ms = dec * 0.85f; p.flt_sustain = sus * 0.6f; p.flt_release_ms = rel * 0.85f;
        p.sub_level = sub; p.fm_index = fm_idx; p.fm_ratio = fm_rat;
        p.width = width; p.dirt = dirt; p.distance = dist; p.detune_cents = detune;
        p.lfo_to_cutoff = lfo_amt; p.pitch_env_semitones = p_env;
        return p;
    };
    return {
        mk("pluck", "Tight Dark Pluck", "pluck", OscWave::Saw, 980.0f, 0.24f, 3.0f, 165.0f, 0.08f, 110.0f, 0.22f, 0.12f, 2.0f, 0.55f, 0.12f, 0.14f, 12.0f, 0.04f, 1.5f),
        mk("glass_bell", "Glassy FM Bell", "bell", OscWave::Sine, 6200.0f, 0.14f, 2.0f, 520.0f, 0.12f, 480.0f, 0.08f, 1.25f, 3.0f, 0.68f, 0.04f, 0.32f, 6.0f, 0.05f, 0.0f),
        mk("metallic_stab", "Metallic Rave Stab", "stab", OscWave::Square, 2400.0f, 0.42f, 2.0f, 210.0f, 0.15f, 160.0f, 0.15f, 0.95f, 2.5f, 0.65f, 0.35f, 0.22f, 16.0f, 0.08f, 4.0f),
        mk("moving_bass", "Moving Acid Bass", "bass", OscWave::Saw, 520.0f, 0.48f, 4.0f, 260.0f, 0.58f, 130.0f, 0.65f, 0.18f, 1.0f, 0.12f, 0.32f, 0.04f, 4.0f, 0.35f, 0.0f),
        mk("mono_sub", "Pure Mono Sub", "sub", OscWave::Sine, 280.0f, 0.05f, 6.0f, 220.0f, 0.92f, 90.0f, 0.85f, 0.0f, 1.0f, 0.0f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f),
        mk("reese", "Dark Reese Bass", "bass", OscWave::Saw, 740.0f, 0.28f, 14.0f, 420.0f, 0.78f, 220.0f, 0.7f, 0.1f, 0.5f, 0.42f, 0.38f, 0.08f, 22.0f, 0.28f, 0.0f),
        mk("supersaw", "Wide Anthem Supersaw", "lead", OscWave::Saw, 5600.0f, 0.18f, 8.0f, 400.0f, 0.82f, 340.0f, 0.25f, 0.05f, 2.0f, 0.92f, 0.2f, 0.3f, 26.0f, 0.06f, 0.0f),
        mk("gritty_lead", "Gritty Festival Lead", "lead", OscWave::Pulse, 3800.0f, 0.35f, 5.0f, 280.0f, 0.7f, 200.0f, 0.18f, 0.42f, 1.5f, 0.62f, 0.52f, 0.24f, 14.0f, 0.12f, 2.0f),
        mk("evolving_pad", "Airy Evolving Pad", "pad", OscWave::Triangle, 1900.0f, 0.18f, 480.0f, 1200.0f, 0.85f, 1400.0f, 0.2f, 0.15f, 2.0f, 0.88f, 0.05f, 0.55f, 18.0f, 0.32f, 0.0f),
        mk("noise_sweep", "Tension Noise Sweep", "fx", OscWave::Saw, 1400.0f, 0.6f, 900.0f, 600.0f, 0.5f, 500.0f, 0.0f, 0.0f, 1.0f, 0.75f, 0.25f, 0.48f, 0.0f, 0.55f, 0.0f),
        mk("kick", "Club Punch Kick", "kick", OscWave::Sine, 2200.0f, 0.1f, 1.0f, 220.0f, 0.0f, 60.0f, 0.9f, 0.0f, 1.0f, 0.0f, 0.28f, 0.0f, 0.0f, 0.0f, 28.0f),
        mk("clap", "Crisp Layered Clap", "clap", OscWave::Pulse, 4800.0f, 0.22f, 2.0f, 130.0f, 0.0f, 120.0f, 0.0f, 0.2f, 3.5f, 0.5f, 0.25f, 0.22f, 0.0f, 0.0f, 0.0f),
        mk("hat", "Tight Closed Hat", "hat", OscWave::Square, 9800.0f, 0.18f, 1.0f, 55.0f, 0.0f, 38.0f, 0.0f, 1.4f, 5.1f, 0.4f, 0.15f, 0.06f, 0.0f, 0.0f, 0.0f),
        mk("snare", "Modern EDM Snare", "snare", OscWave::Triangle, 5400.0f, 0.2f, 1.0f, 175.0f, 0.0f, 130.0f, 0.25f, 0.65f, 2.8f, 0.28f, 0.3f, 0.16f, 0.0f, 0.0f, 12.0f),
        mk("impact", "Sub Drop Impact", "impact", OscWave::Sine, 1600.0f, 0.12f, 2.0f, 1400.0f, 0.0f, 1100.0f, 0.95f, 0.1f, 1.0f, 0.55f, 0.3f, 0.45f, 6.0f, 0.1f, 24.0f),
        mk("texture", "Granular Shimmer Texture", "texture", OscWave::Triangle, 3400.0f, 0.25f, 320.0f, 950.0f, 0.68f, 1200.0f, 0.0f, 0.72f, 4.0f, 0.92f, 0.08f, 0.62f, 20.0f, 0.45f, 0.0f),
    };
}

SynthPatch find_recipe_by_id(const std::string& id) {
    auto lib = build_original_recipe_library();
    for (const auto& p : lib) {
        if (p.id == id || p.role == id) return p;
    }
    return lib.front();
}

std::vector<float> extract_wavetable_cycle(const float* mono, int64_t frames, int table_size) {
    std::vector<float> wt(static_cast<size_t>(std::max(16, table_size)), 0.0f);
    if (!mono || frames < 16) {
        for (size_t i = 0; i < wt.size(); ++i) wt[i] = static_cast<float>(std::sin(2.0 * kPi * i / wt.size()));
        return wt;
    }
    // Find first positive-going zero crossing
    int64_t start = 0;
    for (int64_t i = 1; i < frames / 2; ++i) {
        if (mono[i - 1] <= 0.0f && mono[i] > 0.0f) { start = i; break; }
    }
    int64_t len = std::min<int64_t>(frames - start, 512);
    if (len < 16) { start = 0; len = frames; }
    double max_abs = 0.0;
    for (size_t i = 0; i < wt.size(); ++i) {
        double pos = static_cast<double>(start) + (static_cast<double>(i) / wt.size()) * static_cast<double>(len - 1);
        int64_t i0 = std::clamp<int64_t>(static_cast<int64_t>(pos), 0, frames - 1);
        int64_t i1 = std::min<int64_t>(i0 + 1, frames - 1);
        double frac = pos - std::floor(pos);
        double v = mono[i0] * (1.0 - frac) + mono[i1] * frac;
        wt[i] = static_cast<float>(v);
        max_abs = std::max(max_abs, std::abs(v));
    }
    if (max_abs > 1e-6) {
        for (float& s : wt) s = static_cast<float>(s / max_abs);
    }
    return wt;
}

PolySynth::PolySynth() {
    patch_ = find_recipe_by_id("pluck");
}

void PolySynth::prepare(double sample_rate) {
    sample_rate_ = sample_rate > 0.0 ? sample_rate : 48000.0;
    smoothed_cutoff_ = patch_.cutoff_hz;
    smoothed_gain_ = static_cast<float>(dbfs_to_linear(patch_.master_gain_db));
    comb_l_.fill(0.0f);
    comb_r_.fill(0.0f);
    comb_idx_ = 0;
}

void PolySynth::set_patch(const SynthPatch& patch) {
    patch_ = patch;
}

float PolySynth::next_noise() noexcept {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    return (static_cast<float>(rng_state_ & 0xFFFFu) / 32768.0f) - 1.0f;
}

double PolySynth::polyblep(double t, double dt) const noexcept {
    if (t < dt) {
        t /= dt;
        return t + t - t * t - 1.0;
    }
    if (t > 1.0 - dt) {
        t = (t - 1.0) / dt;
        return t * t + t + t + 1.0;
    }
    return 0.0;
}

double PolySynth::eval_osc(OscWave w, double phase, double dt) const noexcept {
    switch (w) {
        case OscWave::Sine:
            return std::sin(2.0 * kPi * phase);
        case OscWave::Triangle: {
            double v = 4.0 * phase - 1.0;
            if (phase >= 0.5) v = 3.0 - 4.0 * phase;
            return v;
        }
        case OscWave::Saw: {
            double v = 2.0 * phase - 1.0;
            return v - polyblep(phase, dt);
        }
        case OscWave::Square: {
            double v = phase < 0.5 ? 1.0 : -1.0;
            v += polyblep(phase, dt);
            v -= polyblep(std::fmod(phase + 0.5, 1.0), dt);
            return v;
        }
        case OscWave::Pulse: {
            double pw = std::clamp<double>(patch_.pulse_width, 0.1, 0.9);
            double v = phase < pw ? 1.0 : -1.0;
            v += polyblep(phase, dt);
            v -= polyblep(std::fmod(phase + (1.0 - pw), 1.0), dt);
            return v;
        }
        case OscWave::Wavetable: {
            if (patch_.wavetable.empty()) return std::sin(2.0 * kPi * phase);
            double idx = phase * static_cast<double>(patch_.wavetable.size());
            size_t i0 = static_cast<size_t>(idx) % patch_.wavetable.size();
            size_t i1 = (i0 + 1) % patch_.wavetable.size();
            double frac = idx - std::floor(idx);
            return patch_.wavetable[i0] * (1.0 - frac) + patch_.wavetable[i1] * frac;
        }
    }
    return 0.0;
}

int PolySynth::allocate_voice(int midi_note) noexcept {
    for (int i = 0; i < kMaxVoices; ++i) {
        if (!voices_[i].active) return i;
    }
    // Prefer oldest releasing voice, else oldest active voice (click-free steal fade)
    int best = 0;
    uint64_t oldest_age = UINT64_MAX;
    for (int i = 0; i < kMaxVoices; ++i) {
        if (voices_[i].note == midi_note) return i;
        if (voices_[i].age < oldest_age) {
            oldest_age = voices_[i].age;
            best = i;
        }
    }
    return best;
}

void PolySynth::note_on(int midi_note, float velocity) noexcept {
    const int idx = allocate_voice(midi_note);
    Voice& v = voices_[idx];
    v.active = true;
    v.gate = true;
    v.note = std::clamp(midi_note, 12, 120);
    v.velocity = std::clamp(velocity, 0.05f, 1.0f);
    v.age = ++voice_clock_;
    v.phase = 0.0;
    v.sub_phase = 0.0;
    v.fm_phase = 0.0;
    v.unison_phases[0] = 0.0;
    v.unison_phases[1] = 0.21;
    v.unison_phases[2] = 0.47;
    v.amp_stage = 1;
    v.flt_stage = 1;
    v.pitch_env = 1.0;
    v.steal_fade = 0.0;
    v.svf_ic1_l = v.svf_ic2_l = v.svf_ic1_r = v.svf_ic2_r = 0.0;
}

void PolySynth::note_off(int midi_note) noexcept {
    for (auto& v : voices_) {
        if (v.active && v.gate && v.note == midi_note) {
            v.gate = false;
            v.amp_stage = 4;
            v.flt_stage = 4;
        }
    }
}

void PolySynth::panic() noexcept {
    for (auto& v : voices_) {
        v.active = false;
        v.gate = false;
        v.amp_env = 0.0;
        v.amp_stage = 0;
        v.flt_env = 0.0;
        v.flt_stage = 0;
        v.svf_ic1_l = v.svf_ic2_l = v.svf_ic1_r = v.svf_ic2_r = 0.0;
    }
    comb_l_.fill(0.0f);
    comb_r_.fill(0.0f);
}

int PolySynth::active_voice_count() const noexcept {
    int c = 0;
    for (const auto& v : voices_) if (v.active) c++;
    return c;
}

void PolySynth::render_block(float* out_l, float* out_r, int frames, bool overwrite) noexcept {
    if (!out_l || !out_r || frames <= 0) return;
    if (overwrite) {
        std::fill_n(out_l, frames, 0.0f);
        std::fill_n(out_r, frames, 0.0f);
    }

    const double sr = sample_rate_;
    const double atk_rate = 1.0 / std::max(1.0, patch_.amp_attack_ms * 0.001 * sr);
    const double dec_coeff = std::exp(-4.5 / std::max(1.0, patch_.amp_decay_ms * 0.001 * sr));
    const double rel_coeff = std::exp(-4.5 / std::max(1.0, patch_.amp_release_ms * 0.001 * sr));
    const double f_atk_rate = 1.0 / std::max(1.0, patch_.flt_attack_ms * 0.001 * sr);
    const double f_dec_coeff = std::exp(-4.5 / std::max(1.0, patch_.flt_decay_ms * 0.001 * sr));
    const double f_rel_coeff = std::exp(-4.5 / std::max(1.0, patch_.flt_release_ms * 0.001 * sr));
    const double p_dec_coeff = std::exp(-4.0 / std::max(1.0, patch_.pitch_env_decay_ms * 0.001 * sr));

    const double target_gain = dbfs_to_linear(patch_.master_gain_db);
    const double drive_k = 1.0 + std::clamp(patch_.dirt, 0.0f, 1.0f) * 3.0f;
    const double drive_norm = 1.0 / std::tanh(drive_k);
    const int n_uni = std::clamp(patch_.unison_voices, 1, 3);
    const double detune_ratio = std::pow(2.0, patch_.detune_cents / 1200.0);
    const double width = std::clamp(patch_.width, 0.0f, 1.0f);
    const double dist = std::clamp(patch_.distance, 0.0f, 1.0f);
    const double d_mix = std::clamp(patch_.delay_mix, 0.0f, 0.6f);

    for (int i = 0; i < frames; ++i) {
        // Click-free parameter smoothing
        smoothed_cutoff_ += 0.005f * (patch_.cutoff_hz - smoothed_cutoff_);
        smoothed_gain_ += 0.005f * (static_cast<float>(target_gain) - smoothed_gain_);

        lfo_phase_ += patch_.lfo_rate_hz / sr;
        if (lfo_phase_ >= 1.0) lfo_phase_ -= 1.0;
        const double lfo = std::sin(2.0 * kPi * lfo_phase_);

        double sum_l = 0.0, sum_r = 0.0;
        for (auto& v : voices_) {
            if (!v.active) continue;

            // Amp ADSR
            if (v.amp_stage == 1) {
                v.amp_env += atk_rate;
                if (v.amp_env >= 1.0) { v.amp_env = 1.0; v.amp_stage = 2; }
            } else if (v.amp_stage == 2) {
                v.amp_env = patch_.amp_sustain + (v.amp_env - patch_.amp_sustain) * dec_coeff;
                if (std::abs(v.amp_env - patch_.amp_sustain) < 1e-4) v.amp_stage = 3;
            } else if (v.amp_stage == 4) {
                v.amp_env *= rel_coeff;
                if (v.amp_env < 1e-4) { v.active = false; v.amp_stage = 0; continue; }
            }

            // Filter ADSR
            if (v.flt_stage == 1) {
                v.flt_env += f_atk_rate;
                if (v.flt_env >= 1.0) { v.flt_env = 1.0; v.flt_stage = 2; }
            } else if (v.flt_stage == 2) {
                v.flt_env = patch_.flt_sustain + (v.flt_env - patch_.flt_sustain) * f_dec_coeff;
            } else if (v.flt_stage == 4) {
                v.flt_env *= f_rel_coeff;
            }

            v.pitch_env *= p_dec_coeff;
            v.steal_fade = std::min(1.0, v.steal_fade + 0.02);

            double pitch_midi = static_cast<double>(v.note) + patch_.pitch_env_semitones * v.pitch_env + (patch_.lfo_to_pitch_cents * lfo) / 100.0;
            double freq = midi_to_hz(pitch_midi);
            double dt = std::min(0.45, freq / sr);

            // FM carrier modulator phase
            v.fm_phase += dt * patch_.fm_ratio;
            if (v.fm_phase >= 1.0) v.fm_phase -= 1.0;
            double fm_mod = patch_.fm_index > 0.001f ? std::sin(2.0 * kPi * v.fm_phase) * patch_.fm_index * 0.25 * (0.2 + v.flt_env * 0.8) : 0.0;

            double osc_l = 0.0, osc_r = 0.0;
            for (int u = 0; u < n_uni; ++u) {
                double mul = 1.0;
                double pan = 0.0;
                if (n_uni == 3) {
                    if (u == 1) { mul = detune_ratio; pan = width; }
                    else if (u == 2) { mul = 1.0 / detune_ratio; pan = -width; }
                } else if (n_uni == 2) {
                    mul = (u == 0) ? detune_ratio : (1.0 / detune_ratio);
                    pan = (u == 0) ? width : -width;
                }
                v.unison_phases[u] += dt * mul;
                if (v.unison_phases[u] >= 1.0) v.unison_phases[u] -= 1.0;
                double ph = std::fmod(v.unison_phases[u] + fm_mod + 10.0, 1.0);
                double s = eval_osc(patch_.osc_wave, ph, dt * mul);
                osc_l += s * (1.0 - 0.45 * pan);
                osc_r += s * (1.0 + 0.45 * pan);
            }
            osc_l /= n_uni;
            osc_r /= n_uni;

            // Dedicated mono-safe sub oscillator (centered strictly L==R!)
            double sub_dt = std::min(0.45, (freq * std::pow(2.0, patch_.sub_octave)) / sr);
            v.sub_phase += sub_dt;
            if (v.sub_phase >= 1.0) v.sub_phase -= 1.0;
            double sub = std::sin(2.0 * kPi * v.sub_phase) * patch_.sub_level * 0.55;

            double nse = next_noise() * patch_.noise_level * (0.25 + v.flt_env * 0.75);
            double sig_l = osc_l + nse;
            double sig_r = osc_r + nse;

            // Zero-delay-feedback Cytomic SVF (bounded resonance for stability)
            double env_mod = std::pow(2.0, (v.flt_env * patch_.filter_env_amount * 4.5) + (lfo * patch_.lfo_to_cutoff * 2.5));
            double kt_mod = std::pow(2.0, ((v.note - 60) / 12.0) * patch_.key_track);
            double fc = std::clamp(smoothed_cutoff_ * env_mod * kt_mod, 35.0, sr * 0.44);
            double g = std::tan(kPi * fc / sr);
            double k = 2.0 - 1.85 * std::clamp<double>(patch_.resonance, 0.0, 0.92);
            double a1 = 1.0 / (1.0 + g * (g + k));
            double a2 = g * a1;
            double a3 = g * a2;

            auto run_svf = [&](double in, double& ic1, double& ic2) -> double {
                double v3 = in - ic2;
                double v1 = a1 * ic1 + a2 * v3;
                double v2 = ic2 + a2 * ic1 + a3 * v3;
                ic1 = 2.0 * v1 - ic1;
                ic2 = 2.0 * v2 - ic2;
                if (patch_.filter_mode == FilterMode::HighPass) return in - k * v1 - v2;
                if (patch_.filter_mode == FilterMode::BandPass) return v1;
                return v2;
            };

            sig_l = run_svf(sig_l, v.svf_ic1_l, v.svf_ic2_l);
            sig_r = run_svf(sig_r, v.svf_ic1_r, v.svf_ic2_r);

            // Recombine mono sub cleanly after stereo high-band filtering
            sig_l += sub;
            sig_r += sub;

            if (patch_.dirt > 0.01f) {
                sig_l = std::tanh(sig_l * drive_k) * drive_norm;
                sig_r = std::tanh(sig_r * drive_k) * drive_norm;
            }

            double env_gain = v.amp_env * v.velocity * v.steal_fade;
            sum_l += sig_l * env_gain;
            sum_r += sig_r * env_gain;
        }

        // Subtle bounded stereo comb reflection (space / distance) + echo delay
        const size_t d_l = 4321;
        const size_t d_r = 5797;
        float wet_l = comb_l_[(comb_idx_ + comb_l_.size() - d_l) & (comb_l_.size() - 1)];
        float wet_r = comb_r_[(comb_idx_ + comb_r_.size() - d_r) & (comb_r_.size() - 1)];
        const float fb = static_cast<float>(std::clamp(0.18 + dist * 0.42 + d_mix * 0.25, 0.0, 0.65));
        comb_l_[comb_idx_] = sanitize_sample(static_cast<float>(sum_l) + wet_r * fb, 2.0f);
        comb_r_[comb_idx_] = sanitize_sample(static_cast<float>(sum_r) + wet_l * fb, 2.0f);
        comb_idx_ = (comb_idx_ + 1) & (comb_l_.size() - 1);

        const float space_amt = static_cast<float>(dist * 0.35 + d_mix * 0.3);
        float outL = sanitize_sample(static_cast<float>(sum_l * (1.0 - space_amt * 0.3) + wet_l * space_amt) * smoothed_gain_, 1.5f);
        float outR = sanitize_sample(static_cast<float>(sum_r * (1.0 - space_amt * 0.3) + wet_r * space_amt) * smoothed_gain_, 1.5f);
        out_l[i] += outL;
        out_r[i] += outR;
    }
}

StereoBuffer PolySynth::render_note(int midi_note, double note_sec, double tail_sec, float velocity) {
    panic();
    const int64_t note_frames = static_cast<int64_t>(std::llround(std::max(0.05, note_sec) * sample_rate_));
    const int64_t total_frames = note_frames + static_cast<int64_t>(std::llround(std::max(0.05, tail_sec) * sample_rate_));
    StereoBuffer buf;
    buf.sample_rate = sample_rate_;
    buf.resize(total_frames);

    note_on(midi_note, velocity);
    constexpr int kBlk = 256;
    for (int64_t pos = 0; pos < total_frames; pos += kBlk) {
        if (pos <= note_frames && pos + kBlk > note_frames) {
            int pre = static_cast<int>(note_frames - pos);
            if (pre > 0) render_block(buf.left.data() + pos, buf.right.data() + pos, pre, true);
            note_off(midi_note);
            int rem = static_cast<int>(std::min<int64_t>(kBlk - pre, total_frames - note_frames));
            if (rem > 0) render_block(buf.left.data() + note_frames, buf.right.data() + note_frames, rem, true);
        } else {
            int n = static_cast<int>(std::min<int64_t>(kBlk, total_frames - pos));
            render_block(buf.left.data() + pos, buf.right.data() + pos, n, true);
        }
    }
    return buf;
}

StereoBuffer PolySynth::render_midi(const std::vector<MidiNoteEvent>& notes, double bpm, int64_t total_frames) {
    panic();
    StereoBuffer buf;
    buf.sample_rate = sample_rate_;
    buf.resize(std::max<int64_t>(1, total_frames));

    struct Ev { int64_t frame; bool on; int pitch; float vel; };
    std::vector<Ev> evs;
    const double sec_per_tick = (60.0 / std::max(20.0, bpm)) / 960.0;
    for (const auto& n : notes) {
        if (n.muted) continue;
        int64_t f0 = static_cast<int64_t>(std::llround(n.start_tick * sec_per_tick * sample_rate_));
        int64_t f1 = static_cast<int64_t>(std::llround((n.start_tick + std::max<int64_t>(1, n.duration_tick)) * sec_per_tick * sample_rate_));
        if (f0 >= 0 && f0 < total_frames) evs.push_back({f0, true, n.pitch, n.velocity / 127.0f});
        if (f1 > f0 && f1 < total_frames) evs.push_back({f1, false, n.pitch, 0.0f});
    }
    std::sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) {
        if (a.frame != b.frame) return a.frame < b.frame;
        return !a.on && b.on; // note-off first on ties
    });

    size_t ei = 0;
    int64_t pos = 0;
    while (pos < total_frames) {
        while (ei < evs.size() && evs[ei].frame <= pos) {
            if (evs[ei].on) note_on(evs[ei].pitch, evs[ei].vel);
            else note_off(evs[ei].pitch);
            ++ei;
        }
        int64_t next_ev = (ei < evs.size()) ? evs[ei].frame : total_frames;
        int n = static_cast<int>(std::min<int64_t>({256, next_ev - pos, total_frames - pos}));
        if (n > 0) {
            render_block(buf.left.data() + pos, buf.right.data() + pos, n, true);
            pos += n;
        } else {
            break;
        }
    }
    return buf;
}

} // namespace aether
