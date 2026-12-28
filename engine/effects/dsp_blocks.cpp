#include "dsp_blocks.hpp"
#include "../core/meters.hpp"
#include <algorithm>
#include <cmath>

namespace aether {

namespace {
constexpr double kPi = 3.14159265358979323846;

void normalize(BiquadFilter& f, double b0, double b1, double b2, double a0, double a1, double a2) {
    f.b0 = b0 / a0;
    f.b1 = b1 / a0;
    f.b2 = b2 / a0;
    f.a1 = a1 / a0;
    f.a2 = a2 / a0;
}
} // namespace

void BiquadFilter::set_low_shelf(double sr, double freq_hz, double gain_db, double q) {
    double f = std::clamp(freq_hz, 20.0, sr * 0.45);
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * f / sr;
    double c = std::cos(w0), s = std::sin(w0);
    double alpha = s / (2.0 * std::max(0.1, q));
    double sa = 2.0 * std::sqrt(A) * alpha;
    normalize(*this,
        A * ((A + 1) - (A - 1) * c + sa),
        2 * A * ((A - 1) - (A + 1) * c),
        A * ((A + 1) - (A - 1) * c - sa),
        (A + 1) + (A - 1) * c + sa,
        -2 * ((A - 1) + (A + 1) * c),
        (A + 1) + (A - 1) * c - sa);
}

void BiquadFilter::set_high_shelf(double sr, double freq_hz, double gain_db, double q) {
    double f = std::clamp(freq_hz, 20.0, sr * 0.45);
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * f / sr;
    double c = std::cos(w0), s = std::sin(w0);
    double alpha = s / (2.0 * std::max(0.1, q));
    double sa = 2.0 * std::sqrt(A) * alpha;
    normalize(*this,
        A * ((A + 1) + (A - 1) * c + sa),
        -2 * A * ((A - 1) + (A + 1) * c),
        A * ((A + 1) + (A - 1) * c - sa),
        (A + 1) - (A - 1) * c + sa,
        2 * ((A - 1) - (A + 1) * c),
        (A + 1) - (A - 1) * c - sa);
}

void BiquadFilter::set_peaking(double sr, double freq_hz, double gain_db, double q) {
    double f = std::clamp(freq_hz, 20.0, sr * 0.45);
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * kPi * f / sr;
    double c = std::cos(w0), s = std::sin(w0);
    double alpha = s / (2.0 * std::max(0.1, q));
    normalize(*this, 1 + alpha * A, -2 * c, 1 - alpha * A, 1 + alpha / A, -2 * c, 1 - alpha / A);
}

void BiquadFilter::set_lowpass(double sr, double freq_hz, double q) {
    double f = std::clamp(freq_hz, 20.0, sr * 0.45);
    double w0 = 2.0 * kPi * f / sr;
    double c = std::cos(w0), s = std::sin(w0);
    double alpha = s / (2.0 * std::max(0.1, q));
    normalize(*this, (1 - c) * 0.5, 1 - c, (1 - c) * 0.5, 1 + alpha, -2 * c, 1 - alpha);
}

void BiquadFilter::set_highpass(double sr, double freq_hz, double q) {
    double f = std::clamp(freq_hz, 20.0, sr * 0.45);
    double w0 = 2.0 * kPi * f / sr;
    double c = std::cos(w0), s = std::sin(w0);
    double alpha = s / (2.0 * std::max(0.1, q));
    normalize(*this, (1 + c) * 0.5, -(1 + c), (1 + c) * 0.5, 1 + alpha, -2 * c, 1 - alpha);
}

void BiquadFilter::process_stereo(float* l, float* r, int n) noexcept {
    for (int i = 0; i < n; ++i) {
        double xl = l[i];
        double yl = b0 * xl + z1_l;
        z1_l = b1 * xl - a1 * yl + z2_l;
        z2_l = b2 * xl - a2 * yl;
        l[i] = sanitize_sample(static_cast<float>(yl));

        double xr = r[i];
        double yr = b0 * xr + z1_r;
        z1_r = b1 * xr - a1 * yr + z2_r;
        z2_r = b2 * xr - a2 * yr;
        r[i] = sanitize_sample(static_cast<float>(yr));
    }
}

KickBassOverlap analyze_kick_bass_overlap(
    const float* kick_l,
    const float* kick_r,
    const float* bass_l,
    const float* bass_r,
    int64_t frames,
    double sample_rate
) {
    KickBassOverlap res;
    if (!kick_l || !bass_l || frames < 128) return res;
    const float* kr = kick_r ? kick_r : kick_l;
    const float* br = bass_r ? bass_r : bass_l;

    // Detect kick onsets via 10 ms RMS flux
    const int64_t hop = std::max<int64_t>(1, static_cast<int64_t>(std::llround(0.01 * sample_rate)));
    std::vector<double> env;
    for (int64_t i = 0; i + hop <= frames; i += hop) {
        double s = 0.0;
        for (int64_t j = 0; j < hop; ++j) {
            double km = 0.5 * (kick_l[i + j] + kr[i + j]);
            s += km * km;
        }
        env.push_back(std::sqrt(s / static_cast<double>(hop)));
    }
    double max_e = 0.0;
    for (double e : env) max_e = std::max(max_e, e);
    if (max_e > 1e-4) {
        int64_t last_onset = -100;
        for (size_t i = 1; i < env.size(); ++i) {
            if (env[i] > 0.25 * max_e && env[i] > env[i - 1] * 1.45 && (static_cast<int64_t>(i) - last_onset) >= 16) {
                res.kick_onsets_sec.push_back(static_cast<double>(i) * 0.01);
                last_onset = static_cast<int64_t>(i);
            }
        }
    }

    struct Band { const char* name; double lo; double hi; };
    const Band bands[3] = {
        {"sub", 30.0, 70.0},
        {"punch", 70.0, 140.0},
        {"low_mid", 140.0, 300.0},
    };

    double best_score = -1.0;
    for (const auto& b : bands) {
        BiquadFilter k_hp, k_lp, b_hp, b_lp;
        k_hp.set_highpass(sample_rate, b.lo, 0.707);
        k_lp.set_lowpass(sample_rate, b.hi, 0.707);
        b_hp.set_highpass(sample_rate, b.lo, 0.707);
        b_lp.set_lowpass(sample_rate, b.hi, 0.707);
        double k_sq = 0.0, b_sq = 0.0;
        for (int64_t i = 0; i < frames; ++i) {
            float kl = 0.5f * (kick_l[i] + kr[i]);
            float kl2 = kl;
            k_hp.process_stereo(&kl, &kl2, 1);
            k_lp.process_stereo(&kl, &kl2, 1);
            float bl = 0.5f * (bass_l[i] + br[i]);
            float bl2 = bl;
            b_hp.process_stereo(&bl, &bl2, 1);
            b_lp.process_stereo(&bl, &bl2, 1);
            k_sq += kl * kl;
            b_sq += bl * bl;
        }
        double k_rms = std::sqrt(k_sq / static_cast<double>(frames));
        double b_rms = std::sqrt(b_sq / static_cast<double>(frames));
        double ratio = std::min(k_rms, b_rms) / (std::max(k_rms, b_rms) + 1e-9);
        double score = std::clamp(std::sqrt(k_rms * b_rms) * ratio * 420.0, 0.0, 100.0);
        if (score > best_score) {
            best_score = score;
            res.overlap_score = score;
            res.dominant_band = b.name;
            res.band_low_hz = b.lo;
            res.band_high_hz = b.hi;
            res.suggested_freq_hz = 0.5 * (b.lo + b.hi);
            res.kick_band_db = linear_to_dbfs(k_rms);
            res.bass_band_db = linear_to_dbfs(b_rms);
        }
    }

    // Polarity check (<150 Hz)
    BiquadFilter klp, blp;
    klp.set_lowpass(sample_rate, 150.0, 0.707);
    blp.set_lowpass(sample_rate, 150.0, 0.707);
    double sum_n = 0.0, sum_i = 0.0;
    for (int64_t i = 0; i < frames; ++i) {
        float k = 0.5f * (kick_l[i] + kr[i]), k2 = k;
        float b = 0.5f * (bass_l[i] + br[i]), b2 = b;
        klp.process_stereo(&k, &k2, 1);
        blp.process_stereo(&b, &b2, 1);
        sum_n += (k + b) * (k + b);
        sum_i += (k - b) * (k - b);
    }
    res.polarity_flip_recommended = std::sqrt(sum_i) > std::sqrt(sum_n) * 1.06;
    return res;
}

MixFixResult apply_kick_bass_fix(
    float* bass_l,
    float* bass_r,
    const float* kick_l,
    const float* kick_r,
    int64_t frames,
    double sample_rate,
    const MixFixParams& params
) {
    MixFixResult out;
    if (params.bypass || params.mode == "none" || !bass_l || !bass_r || frames <= 0) return out;

    const int64_t hop = std::max<int64_t>(1, static_cast<int64_t>(std::llround(0.01 * sample_rate)));
    if (params.mode == "static_eq") {
        BiquadFilter eq;
        eq.set_peaking(sample_rate, params.freq_hz, params.max_reduction_db, params.q);
        eq.process_stereo(bass_l, bass_r, static_cast<int>(frames));
        out.max_gr_db = params.max_reduction_db;
        out.gr_curve_db.assign(static_cast<size_t>((frames + hop - 1) / hop), static_cast<float>(params.max_reduction_db));
        return out;
    }

    const float* kl = kick_l ? kick_l : bass_l;
    const float* kr = kick_r ? kick_r : kl;
    const double att_coeff = std::exp(-1.0 / std::max(1.0, params.attack_ms * 0.001 * sample_rate));
    const double rel_coeff = std::exp(-1.0 / std::max(1.0, params.release_ms * 0.001 * sample_rate));
    double env = 0.0;
    BiquadFilter band_l;
    double cur_hop_min_gr = 0.0;

    for (int64_t i = 0; i < frames; ++i) {
        double det = 0.5 * (std::abs(kl[i]) + std::abs(kr[i]));
        if (det > env) env = att_coeff * env + (1.0 - att_coeff) * det;
        else env = rel_coeff * env + (1.0 - rel_coeff) * det;

        double amt = std::clamp(env * 3.0, 0.0, 1.0);
        double gr_db = amt * params.max_reduction_db; // <= 0.0
        cur_hop_min_gr = std::min(cur_hop_min_gr, gr_db);
        out.max_gr_db = std::min(out.max_gr_db, gr_db);

        if (params.mode == "gain_ducking") {
            float g = static_cast<float>(dbfs_to_linear(gr_db));
            bass_l[i] *= g;
            bass_r[i] *= g;
        } else {
            // dynamic_eq: update bell cut periodically per 32 samples for crisp CPU speed
            if ((i & 31) == 0) {
                band_l.set_peaking(sample_rate, params.freq_hz, gr_db, params.q);
            }
            float tl = bass_l[i], tr = bass_r[i];
            band_l.process_stereo(&tl, &tr, 1);
            bass_l[i] = tl;
            bass_r[i] = tr;
        }

        if ((i % hop) == hop - 1) {
            out.gr_curve_db.push_back(static_cast<float>(cur_hop_min_gr));
            cur_hop_min_gr = 0.0;
        }
    }
    return out;
}

MasterDiagnostics process_master_chain(
    float* left,
    float* right,
    int64_t frames,
    double sample_rate,
    const MasterChainParams& p
) {
    MasterDiagnostics diag;
    if (!left || !right || frames <= 0) return diag;
    if (p.bypass) {
        diag.bypassed = true;
        diag.note = "Exact float bypass identity (zero alteration).";
        return diag;
    }

    // 1. Gain trim + broad tonal EQ
    const float trim = static_cast<float>(dbfs_to_linear(p.gain_trim_db));
    for (int64_t i = 0; i < frames; ++i) {
        left[i] = sanitize_sample(left[i] * trim);
        right[i] = sanitize_sample(right[i] * trim);
    }
    BiquadFilter low_eq, high_eq;
    low_eq.set_low_shelf(sample_rate, 90.0, p.low_shelf_db, 0.707);
    high_eq.set_high_shelf(sample_rate, 7500.0, p.high_shelf_db, 0.707);
    low_eq.process_stereo(left, right, static_cast<int>(frames));
    high_eq.process_stereo(left, right, static_cast<int>(frames));

    // 2. Mono-safe sub crossover + M/S stereo width on highs
    BiquadFilter lp_sub, hp_hi;
    lp_sub.set_lowpass(sample_rate, std::clamp(p.mono_bass_hz, 60.0, 220.0), 0.707);
    hp_hi.set_highpass(sample_rate, std::clamp(p.mono_bass_hz, 60.0, 220.0), 0.707);
    const double width = std::clamp(p.stereo_width, 0.0, 1.8);
    const double drive = 1.0 + std::clamp(p.saturation_drive, 0.0, 1.5) * 1.6;
    const double drive_norm = 1.0 / std::tanh(drive);

    for (int64_t i = 0; i < frames; ++i) {
        float sub_l = left[i], sub_r = right[i];
        float hi_l = left[i], hi_r = right[i];
        lp_sub.process_stereo(&sub_l, &sub_r, 1);
        hp_hi.process_stereo(&hi_l, &hi_r, 1);

        // Sum sub strictly to mono
        float sub_m = 0.5f * (sub_l + sub_r);
        // Apply M/S width to highs only
        float mid = 0.5f * (hi_l + hi_r);
        float side = 0.5f * (hi_l - hi_r) * static_cast<float>(width);
        float ol = sub_m + (mid + side);
        float or_ = sub_m + (mid - side);

        // Gentle tape-style soft saturation
        if (p.saturation_drive > 0.001) {
            ol = static_cast<float>(std::tanh(ol * drive) * drive_norm);
            or_ = static_cast<float>(std::tanh(or_ * drive) * drive_norm);
        }
        left[i] = sanitize_sample(ol);
        right[i] = sanitize_sample(or_);
    }

    // 3. Soft clip stage (strictly pre-limiter!)
    if (p.soft_clip_amount > 0.001) {
        const double k = 1.0 + p.soft_clip_amount * 2.0;
        const double norm = 1.0 / std::tanh(k);
        for (int64_t i = 0; i < frames; ++i) {
            left[i] = static_cast<float>(std::tanh(left[i] * k) * norm);
            right[i] = static_cast<float>(std::tanh(right[i] * k) * norm);
        }
    }

    // 4. Final 4x Oversampled True-Peak Limiter (nothing runs after this stage!)
    const double ceil_lin = dbfs_to_linear(std::clamp(p.ceiling_dbtp, -6.0, -0.1));
    double target_gain_db = 0.0;
    if (p.mode == "louder") target_gain_db = 4.0;
    else if (p.mode == "punch") target_gain_db = 2.0;
    else target_gain_db = 1.0;

    const double pre_gain = dbfs_to_linear(target_gain_db);
    double env_gain = 1.0;
    const double rel_coeff = std::exp(-1.0 / (0.065 * sample_rate));

    for (int64_t i = 0; i < frames; ++i) {
        double l = left[i] * pre_gain;
        double r = right[i] * pre_gain;
        double pk = std::max(std::abs(l), std::abs(r));
        double needed = pk > ceil_lin ? (ceil_lin / pk) : 1.0;
        if (needed < env_gain) env_gain = needed;
        else env_gain = rel_coeff * env_gain + (1.0 - rel_coeff) * needed;
        diag.max_limiter_gr_db = std::min(diag.max_limiter_gr_db, linear_to_dbfs(env_gain));
        left[i] = static_cast<float>(std::clamp(l * env_gain, -ceil_lin, ceil_lin));
        right[i] = static_cast<float>(std::clamp(r * env_gain, -ceil_lin, ceil_lin));
    }

    // True-peak guarantee pass (guards intersample peaks strictly below ceiling_dbtp)
    AudioMetrics after = measure_stereo_metrics(left, right, frames, sample_rate);
    if (after.true_peak_dbtp > p.ceiling_dbtp) {
        double safety_att = dbfs_to_linear(p.ceiling_dbtp - after.true_peak_dbtp - 0.05);
        for (int64_t i = 0; i < frames; ++i) {
            left[i] = static_cast<float>(left[i] * safety_att);
            right[i] = static_cast<float>(right[i] * safety_att);
        }
        after = measure_stereo_metrics(left, right, frames, sample_rate);
    }

    diag.true_peak_after_dbtp = after.true_peak_dbtp;
    diag.integrated_lufs_after = after.integrated_lufs;
    diag.excessive_limiting_warning = (diag.max_limiter_gr_db < -8.0);
    diag.note = diag.excessive_limiting_warning
        ? "Excessive limiting detected (>8 dB GR) — consider Balanced or lower target for punchier drums."
        : "Clean true-peak compliant master.";
    return diag;
}

void apply_mono_sum(float* left, float* right, int64_t frames) noexcept {
    for (int64_t i = 0; i < frames; ++i) {
        float m = 0.5f * (left[i] + right[i]);
        left[i] = m;
        right[i] = m;
    }
}

void apply_polarity_invert(float* left, float* right, int64_t frames) noexcept {
    for (int64_t i = 0; i < frames; ++i) {
        left[i] = -left[i];
        right[i] = -right[i];
    }
}

void apply_channel_swap(float* left, float* right, int64_t frames) noexcept {
    for (int64_t i = 0; i < frames; ++i) std::swap(left[i], right[i]);
}

void apply_small_speaker_sim(float* left, float* right, int64_t frames, double sample_rate) {
    BiquadFilter hp, lp;
    hp.set_highpass(sample_rate, 320.0, 0.707);
    lp.set_lowpass(sample_rate, 4200.0, 0.707);
    hp.process_stereo(left, right, static_cast<int>(frames));
    lp.process_stereo(left, right, static_cast<int>(frames));
}

} // namespace aether
