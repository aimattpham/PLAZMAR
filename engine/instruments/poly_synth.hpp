#pragma once
#include "../core/audio_io.hpp"
#include "../core/meters.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

enum class OscWave : int {
    Sine = 0,
    Triangle = 1,
    Saw = 2,
    Square = 3,
    Pulse = 4,
    Wavetable = 5,
};

enum class FilterMode : int {
    LowPass = 0,
    HighPass = 1,
    BandPass = 2,
};

struct PatchLocks {
    bool oscillator{false};
    bool envelope{false};
    bool filter{false};
    bool sub{false};
    bool effects{false};
    bool midi{false};
    bool automation{false};
};

struct SynthPatch {
    std::string id{"pluck_dark"};
    std::string name{"Tight Dark Pluck"};
    std::string role{"pluck"};
    uint32_t seed{1337u};

    // Oscillators
    OscWave osc_wave{OscWave::Saw};
    float detune_cents{10.0f};
    float pulse_width{0.5f};
    float sub_level{0.35f};
    int sub_octave{-1};
    float noise_level{0.03f};
    float fm_ratio{2.0f};
    float fm_index{0.0f}; // >0 blends 2-op FM glass/metallic timbre
    int unison_voices{3};

    // Filter
    FilterMode filter_mode{FilterMode::LowPass};
    float cutoff_hz{1200.0f};
    float resonance{0.22f};
    float filter_drive{0.18f};
    float filter_env_amount{0.55f};
    float key_track{0.35f};

    // Amplitude & Filter Envelopes (ms, sustain 0..1)
    float amp_attack_ms{4.0f};
    float amp_decay_ms{180.0f};
    float amp_sustain{0.18f};
    float amp_release_ms{140.0f};

    float flt_attack_ms{3.0f};
    float flt_decay_ms{140.0f};
    float flt_sustain{0.12f};
    float flt_release_ms{120.0f};

    // Modulation
    float lfo_rate_hz{2.5f};
    float lfo_to_cutoff{0.08f};
    float lfo_to_pitch_cents{0.0f};
    float pitch_env_semitones{0.0f};
    float pitch_env_decay_ms{28.0f};

    // Space & Color (mono-safe sub preserved!)
    float width{0.35f};     // 0..1 high-band stereo unison/M-S
    float dirt{0.15f};      // 0..1 saturation + level comp
    float distance{0.15f};  // 0..1 early reflections / reverb
    float delay_mix{0.08f};
    float master_gain_db{-6.0f};

    // Optional imported single-cycle wavetable (256 samples)
    std::vector<float> wavetable;

    PatchLocks locks;

    // 8 concrete macro getters/setters (0..1 normalized)
    float get_macro(const std::string& macro_name) const;
    void set_macro(const std::string& macro_name, float norm_0_to_1);
    std::string serialize_text() const;
    static SynthPatch deserialize_text(const std::string& text, bool* ok_out = nullptr);
};

// Full library of 16 original playable recipes (no commercial copies!)
std::vector<SynthPatch> build_original_recipe_library();
SynthPatch find_recipe_by_id(const std::string& id);

// Import single-cycle wavetable from owned audio buffer (band-limited normalization)
std::vector<float> extract_wavetable_cycle(const float* mono, int64_t frames, int table_size = 256);

// 16-voice real-time safe native polyphonic synthesizer.
// Zero heap allocation inside render_block().
class PolySynth {
public:
    static constexpr int kMaxVoices = 16;

    PolySynth();

    void prepare(double sample_rate);
    void set_patch(const SynthPatch& patch);
    const SynthPatch& patch() const noexcept { return patch_; }

    void note_on(int midi_note, float velocity = 0.85f) noexcept;
    void note_off(int midi_note) noexcept;
    void panic() noexcept; // Immediate stuck-note release & ramp silence

    // Render stereo block into caller-supplied preallocated buffers (adds or overwrites)
    void render_block(float* out_l, float* out_r, int frames, bool overwrite = true) noexcept;

    // Offline convenience: render a single note or MIDI clip to StereoBuffer
    StereoBuffer render_note(int midi_note, double note_sec, double tail_sec, float velocity = 0.85f);
    StereoBuffer render_midi(const std::vector<MidiNoteEvent>& notes, double bpm, int64_t total_frames);

    int active_voice_count() const noexcept;

private:
    struct Voice {
        bool active{false};
        bool gate{false};
        int note{60};
        float velocity{0.8f};
        uint64_t age{0};
        double phase{0.0};
        double sub_phase{0.0};
        double fm_phase{0.0};
        double unison_phases[3]{0.0, 0.17, 0.31};
        double amp_env{0.0};
        int amp_stage{0}; // 0=idle,1=atk,2=dec,3=sus,4=rel
        double flt_env{0.0};
        int flt_stage{0};
        double pitch_env{0.0};
        double svf_ic1_l{0.0}, svf_ic2_l{0.0};
        double svf_ic1_r{0.0}, svf_ic2_r{0.0};
        double steal_fade{1.0};
    };

    double sample_rate_{48000.0};
    SynthPatch patch_;
    std::array<Voice, kMaxVoices> voices_{};
    uint64_t voice_clock_{0};
    double lfo_phase_{0.0};
    uint32_t rng_state_{0x12345678u};
    float smoothed_cutoff_{1200.0f};
    float smoothed_gain_{0.5f};

    // Tiny preallocated stereo delay/reverb comb lines (mono-safe high-passed)
    std::array<float, 16384> comb_l_{};
    std::array<float, 16384> comb_r_{};
    size_t comb_idx_{0};

    float next_noise() noexcept;
    double polyblep(double t, double dt) const noexcept;
    double eval_osc(OscWave w, double phase, double dt) const noexcept;
    int allocate_voice(int midi_note) noexcept;
};

} // namespace aether
