#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

// Exact float bypass identity guaranteed across all processors when bypass == true!

struct BiquadFilter {
    double b0{1}, b1{0}, b2{0}, a1{0}, a2{0};
    double z1_l{0}, z2_l{0}, z1_r{0}, z2_r{0};

    void set_low_shelf(double sr, double freq_hz, double gain_db, double q = 0.707);
    void set_high_shelf(double sr, double freq_hz, double gain_db, double q = 0.707);
    void set_peaking(double sr, double freq_hz, double gain_db, double q = 1.2);
    void set_lowpass(double sr, double freq_hz, double q = 0.707);
    void set_highpass(double sr, double freq_hz, double q = 0.707);
    void reset() noexcept { z1_l = z2_l = z1_r = z2_r = 0.0; }
    void process_stereo(float* l, float* r, int n) noexcept;
};

struct MixFixParams {
    std::string mode{"none"}; // none | static_eq | dynamic_eq | gain_ducking
    bool bypass{false};
    double freq_hz{65.0};
    double max_reduction_db{-8.0};
    double q{1.5};
    double attack_ms{4.0};
    double hold_ms{12.0};
    double release_ms{110.0};
};

struct MixFixResult {
    std::vector<float> gr_curve_db; // measured gain reduction per 10 ms hop
    double max_gr_db{0.0};
};

// Apply reversible bass fix driven by isolated kick sidechain envelope.
MixFixResult apply_kick_bass_fix(
    float* bass_l,
    float* bass_r,
    const float* kick_l,
    const float* kick_r,
    int64_t frames,
    double sample_rate,
    const MixFixParams& params
);

struct KickBassOverlap {
    double overlap_score{0.0}; // 0..100
    std::string dominant_band;
    double band_low_hz{30.0};
    double band_high_hz{70.0};
    double suggested_freq_hz{55.0};
    double kick_band_db{-120.0};
    double bass_band_db{-120.0};
    bool polarity_flip_recommended{false};
    std::vector<double> kick_onsets_sec;
};

KickBassOverlap analyze_kick_bass_overlap(
    const float* kick_l,
    const float* kick_r,
    const float* bass_l,
    const float* bass_r,
    int64_t frames,
    double sample_rate
);

struct MasterChainParams {
    bool bypass{false};
    std::string mode{"balanced"}; // balanced | punch | louder
    double gain_trim_db{0.0};
    double low_shelf_db{0.0};
    double high_shelf_db{0.4};
    double multiband_amount{0.3};
    double saturation_drive{0.1};
    double stereo_width{1.05};
    double mono_bass_hz{120.0};
    double soft_clip_amount{0.12};
    double ceiling_dbtp{-1.0};
    double target_lufs{-9.0};
};

struct MasterDiagnostics {
    bool bypassed{false};
    double max_limiter_gr_db{0.0};
    double true_peak_after_dbtp{-120.0};
    double integrated_lufs_after{-70.0};
    bool excessive_limiting_warning{false};
    std::string note;
};

// Nondestructive stereo mastering chain with final 4x oversampled true-peak ceiling guard.
// Zero post-limiter stages can invalidate ceiling_dbtp.
MasterDiagnostics process_master_chain(
    float* left,
    float* right,
    int64_t frames,
    double sample_rate,
    const MasterChainParams& params
);

// Stereo utility helpers (for testing & listening aids)
void apply_mono_sum(float* left, float* right, int64_t frames) noexcept;
void apply_polarity_invert(float* left, float* right, int64_t frames) noexcept;
void apply_channel_swap(float* left, float* right, int64_t frames) noexcept;
void apply_small_speaker_sim(float* left, float* right, int64_t frames, double sample_rate);

} // namespace aether
