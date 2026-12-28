#pragma once
#include <cstdint>
#include <vector>

namespace aether {

struct AudioMetrics {
    double sample_rate{48000.0};
    int64_t frames{0};
    double duration_sec{0.0};
    double sample_peak_dbfs{-120.0};
    double true_peak_dbtp{-120.0};
    double rms_dbfs{-120.0};
    double integrated_lufs{-70.0};
    double short_term_lufs{-70.0};
    double momentary_lufs{-70.0};
    double crest_factor_db{0.0};
    double stereo_correlation{1.0};
    double mono_drop_db{0.0};
    double spectral_centroid_hz{0.0};
    double high_harshness_ratio{0.0};
    double attack_ms{0.0};
    double dc_offset{0.0};
    int64_t clipping_samples{0};
    int64_t nonfinite_samples{0};
    bool is_silent{true};
    bool lufs_valid{false}; // false when silent or shorter than 0.4 s
};

struct LevelMatchResult {
    bool valid{false};
    double gain_a_db{0.0}; // attenuation-only (<= 0.0)
    double gain_b_db{0.0}; // attenuation-only (<= 0.0)
    double delta_lu{0.0};
    const char* reason{""};
};

// Sanitize non-finite values & extreme spikes in place (RT-safe).
inline float sanitize_sample(float x, float clamp_limit = 4.0f) noexcept {
    if (!(x == x) || x > 1e6f || x < -1e6f) return 0.0f;
    if (x > clamp_limit) return clamp_limit;
    if (x < -clamp_limit) return -clamp_limit;
    return x;
}

double linear_to_dbfs(double lin) noexcept;
double dbfs_to_linear(double db) noexcept;

// Full BS.1770-4 K-weighted loudness, 4x oversampled true peak, correlation, crest, centroid.
AudioMetrics measure_stereo_metrics(const float* left, const float* right, int64_t frames, double sample_rate);

// Attenuation-only level matching within <= 0.2 LU. Refuses on silence / too-short clips.
LevelMatchResult compute_level_match(const AudioMetrics& a, const AudioMetrics& b);

// Compute 64-bin log-spaced magnitude spectrum (0..1 normalized) for HUD/X-Ray.
std::vector<float> compute_spectrum_bins(const float* mono, int64_t frames, double sample_rate, int num_bins = 64);

// Peak-frequency estimator (autocorrelation / FFT peak) for calibration verification.
double estimate_dominant_frequency_hz(const float* mono, int64_t frames, double sample_rate);

} // namespace aether
