#include "meters.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>

namespace aether {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Biquad {
    double b0{1}, b1{0}, b2{0}, a1{0}, a2{0};
    double z1{0}, z2{0};

    double process(double x) noexcept {
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// ITU-R BS.1770-4 K-weighting stage 1 (high shelf) & stage 2 (high-pass RLB), derived for arbitrary sample rate.
Biquad make_k_shelf(double sr) {
    const double f0 = 1681.974450955533;
    const double G = 3.999843853973347;
    const double Q = 0.7071752369554196;
    const double K = std::tan(kPi * f0 / sr);
    const double Vh = std::pow(10.0, G / 20.0);
    const double Vb = std::pow(Vh, 0.4996667741545416);
    const double a0 = 1.0 + K / Q + K * K;
    Biquad q;
    q.b0 = (Vh + Vb * K / Q + K * K) / a0;
    q.b1 = 2.0 * (K * K - Vh) / a0;
    q.b2 = (Vh - Vb * K / Q + K * K) / a0;
    q.a1 = 2.0 * (K * K - 1.0) / a0;
    q.a2 = (1.0 - K / Q + K * K) / a0;
    return q;
}

Biquad make_k_highpass(double sr) {
    const double f0 = 38.13547087602444;
    const double Q = 0.5003270373238773;
    const double K = std::tan(kPi * f0 / sr);
    const double a0 = 1.0 + K / Q + K * K;
    Biquad q;
    q.b0 = 1.0 / a0;
    q.b1 = -2.0 / a0;
    q.b2 = 1.0 / a0;
    q.a1 = 2.0 * (K * K - 1.0) / a0;
    q.a2 = (1.0 - K / Q + K * K) / a0;
    return q;
}

void fft_inplace(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// 4-point Catmull-Rom cubic interpolation for 4x oversampled intersample true peak detection
double true_peak_4x(const float* x, int64_t n) {
    if (n <= 0) return 0.0;
    double max_p = 0.0;
    auto at = [&](int64_t idx) -> double {
        if (idx < 0 || idx >= n) return 0.0;
        double v = x[idx];
        return std::isfinite(v) ? v : 0.0;
    };
    for (int64_t i = 0; i < n; ++i) {
        const double y0 = at(i - 1);
        const double y1 = at(i);
        const double y2 = at(i + 1);
        const double y3 = at(i + 2);
        max_p = std::max(max_p, std::abs(y1));
        for (int sub = 1; sub <= 3; ++sub) {
            const double t = static_cast<double>(sub) * 0.25;
            const double t2 = t * t;
            const double t3 = t2 * t;
            const double v = 0.5 * ((2.0 * y1) + (-y0 + y2) * t + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2 + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3);
            max_p = std::max(max_p, std::abs(v));
        }
    }
    return max_p;
}

} // namespace

double linear_to_dbfs(double lin) noexcept {
    if (!(lin > 1e-9)) return -120.0;
    return 20.0 * std::log10(lin);
}

double dbfs_to_linear(double db) noexcept {
    if (db <= -120.0) return 0.0;
    return std::pow(10.0, db / 20.0);
}

AudioMetrics measure_stereo_metrics(const float* left, const float* right, int64_t frames, double sample_rate) {
    AudioMetrics m;
    m.sample_rate = sample_rate > 0.0 ? sample_rate : 48000.0;
    m.frames = std::max<int64_t>(0, frames);
    m.duration_sec = static_cast<double>(m.frames) / m.sample_rate;
    if (!left || m.frames == 0) return m;
    const float* r = right ? right : left;

    double peak = 0.0;
    double sum_sq = 0.0;
    double sum_l = 0.0, sum_r = 0.0;
    double sum_lr = 0.0, sum_ll = 0.0, sum_rr = 0.0;
    double mono_sq = 0.0;
    double max_env = 0.0;
    int64_t peak_idx = 0;

    Biquad kl1 = make_k_shelf(m.sample_rate);
    Biquad kl2 = make_k_highpass(m.sample_rate);
    Biquad kr1 = make_k_shelf(m.sample_rate);
    Biquad kr2 = make_k_highpass(m.sample_rate);

    const int64_t block_frames = std::max<int64_t>(1, static_cast<int64_t>(std::llround(0.1 * m.sample_rate)));
    std::vector<double> block_ms;
    block_ms.reserve(static_cast<size_t>(m.frames / block_frames + 2));
    double cur_block_sum = 0.0;
    int64_t cur_block_cnt = 0;

    for (int64_t i = 0; i < m.frames; ++i) {
        double lv = left[i];
        double rv = r[i];
        if (!std::isfinite(lv)) { m.nonfinite_samples++; lv = 0.0; }
        if (!std::isfinite(rv)) { m.nonfinite_samples++; rv = 0.0; }

        double al = std::abs(lv);
        double ar = std::abs(rv);
        if (al >= 0.999 || ar >= 0.999) m.clipping_samples++;
        double mx = std::max(al, ar);
        if (mx > peak) peak = mx;
        if (mx > max_env) { max_env = mx; peak_idx = i; }

        sum_l += lv;
        sum_r += rv;
        sum_ll += lv * lv;
        sum_rr += rv * rv;
        sum_lr += lv * rv;
        sum_sq += 0.5 * (lv * lv + rv * rv);
        double mono = 0.5 * (lv + rv);
        mono_sq += mono * mono;

        double kl = kl2.process(kl1.process(lv));
        double kr = kr2.process(kr1.process(rv));
        cur_block_sum += (kl * kl + kr * kr);
        cur_block_cnt++;
        if (cur_block_cnt == block_frames) {
            block_ms.push_back(cur_block_sum / static_cast<double>(block_frames));
            cur_block_sum = 0.0;
            cur_block_cnt = 0;
        }
    }
    if (cur_block_cnt > block_frames / 2) {
        block_ms.push_back(cur_block_sum / static_cast<double>(cur_block_cnt));
    }

    m.sample_peak_dbfs = linear_to_dbfs(peak);
    m.true_peak_dbtp = linear_to_dbfs(std::max(true_peak_4x(left, m.frames), true_peak_4x(r, m.frames)));
    double rms = std::sqrt(sum_sq / static_cast<double>(m.frames));
    m.rms_dbfs = linear_to_dbfs(rms);
    m.crest_factor_db = (peak > 1e-9 && rms > 1e-9) ? (m.sample_peak_dbfs - m.rms_dbfs) : 0.0;
    m.dc_offset = 0.5 * (sum_l + sum_r) / static_cast<double>(m.frames);

    double denom = std::sqrt(sum_ll * sum_rr);
    m.stereo_correlation = denom > 1e-12 ? std::clamp(sum_lr / denom, -1.0, 1.0) : 1.0;

    double mono_rms = std::sqrt(mono_sq / static_cast<double>(m.frames));
    m.mono_drop_db = (rms > 1e-9 && mono_rms > 1e-9) ? (linear_to_dbfs(mono_rms) - m.rms_dbfs) : 0.0;
    m.is_silent = (peak < 1e-6);

    // Attack time estimate: first sample >= 10% peak to peak
    if (max_env > 1e-5) {
        double thr = 0.1 * max_env;
        int64_t start_idx = peak_idx;
        for (int64_t i = 0; i <= peak_idx; ++i) {
            if (std::max(std::abs(left[i]), std::abs(r[i])) >= thr) {
                start_idx = i;
                break;
            }
        }
        m.attack_ms = static_cast<double>(peak_idx - start_idx) * 1000.0 / m.sample_rate;
    }

    // BS.1770-4 gated integrated loudness (400 ms windows built from 100 ms blocks)
    if (!m.is_silent && m.duration_sec >= 0.4 && block_ms.size() >= 4) {
        std::vector<double> win400;
        win400.reserve(block_ms.size());
        for (size_t i = 0; i + 4 <= block_ms.size(); ++i) {
            double mean4 = 0.25 * (block_ms[i] + block_ms[i + 1] + block_ms[i + 2] + block_ms[i + 3]);
            win400.push_back(mean4);
        }
        // Absolute gate -70 LUFS
        double abs_thr = std::pow(10.0, (-70.0 + 0.691) / 10.0);
        double sum_abs = 0.0;
        size_t cnt_abs = 0;
        for (double w : win400) {
            if (w > abs_thr) { sum_abs += w; cnt_abs++; }
        }
        if (cnt_abs > 0) {
            double l_abs = -0.691 + 10.0 * std::log10(sum_abs / static_cast<double>(cnt_abs));
            double rel_thr = std::pow(10.0, (l_abs - 10.0 + 0.691) / 10.0);
            double sum_rel = 0.0;
            size_t cnt_rel = 0;
            for (double w : win400) {
                if (w > rel_thr && w > abs_thr) { sum_rel += w; cnt_rel++; }
            }
            if (cnt_rel > 0) {
                m.integrated_lufs = -0.691 + 10.0 * std::log10(sum_rel / static_cast<double>(cnt_rel));
                m.lufs_valid = true;
            }
        }
        double max_mom = *std::max_element(win400.begin(), win400.end());
        if (max_mom > 1e-12) {
            m.momentary_lufs = -0.691 + 10.0 * std::log10(max_mom);
        }
        if (block_ms.size() >= 30) {
            double max_st = 0.0;
            for (size_t i = 0; i + 30 <= block_ms.size(); ++i) {
                double s = 0.0;
                for (size_t k = 0; k < 30; ++k) s += block_ms[i + k];
                max_st = std::max(max_st, s / 30.0);
            }
            if (max_st > 1e-12) m.short_term_lufs = -0.691 + 10.0 * std::log10(max_st);
        } else {
            m.short_term_lufs = m.integrated_lufs;
        }
    }

    // Spectral centroid & harshness ratio (2.5-6 kHz / total energy) via single Hann-windowed FFT
    const size_t n_fft = 2048;
    if (m.frames >= 256 && !m.is_silent) {
        std::vector<std::complex<double>> buf(n_fft, {0.0, 0.0});
        size_t copy_n = std::min<size_t>(n_fft, static_cast<size_t>(m.frames));
        size_t offset = static_cast<size_t>(m.frames) > n_fft ? (static_cast<size_t>(m.frames) - n_fft) / 3 : 0;
        for (size_t i = 0; i < copy_n; ++i) {
            double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / std::max<size_t>(1, copy_n - 1)));
            double mono = 0.5 * (left[offset + i] + r[offset + i]);
            buf[i] = {mono * w, 0.0};
        }
        fft_inplace(buf);
        double num = 0.0, den = 0.0, harsh = 0.0;
        for (size_t k = 1; k < n_fft / 2; ++k) {
            double mag = std::abs(buf[k]);
            double freq = static_cast<double>(k) * m.sample_rate / static_cast<double>(n_fft);
            num += freq * mag;
            den += mag;
            if (freq >= 2500.0 && freq <= 6000.0) harsh += mag;
        }
        if (den > 1e-12) {
            m.spectral_centroid_hz = num / den;
            m.high_harshness_ratio = harsh / den;
        }
    }

    return m;
}

LevelMatchResult compute_level_match(const AudioMetrics& a, const AudioMetrics& b) {
    LevelMatchResult res;
    if (a.is_silent || b.is_silent) {
        res.reason = "Cannot level-match silent audio.";
        return res;
    }
    if (!a.lufs_valid || !b.lufs_valid) {
        res.reason = "Insufficient duration (< 0.4 s) for reliable BS.1770 LUFS matching.";
        return res;
    }
    // Attenuation-only: turn down the louder signal to preserve headroom
    double diff = b.integrated_lufs - a.integrated_lufs;
    if (diff > 0.0) {
        res.gain_a_db = 0.0;
        res.gain_b_db = -diff;
    } else {
        res.gain_a_db = diff;
        res.gain_b_db = 0.0;
    }
    res.delta_lu = std::abs((a.integrated_lufs + res.gain_a_db) - (b.integrated_lufs + res.gain_b_db));
    res.valid = true;
    res.reason = "Matched by attenuating louder version (headroom preserved).";
    return res;
}

std::vector<float> compute_spectrum_bins(const float* mono, int64_t frames, double sample_rate, int num_bins) {
    std::vector<float> out(std::max(1, num_bins), 0.0f);
    if (!mono || frames < 128) return out;
    const size_t n_fft = 1024;
    std::vector<std::complex<double>> buf(n_fft, {0.0, 0.0});
    size_t copy_n = std::min<size_t>(n_fft, static_cast<size_t>(frames));
    for (size_t i = 0; i < copy_n; ++i) {
        double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / std::max<size_t>(1, copy_n - 1)));
        buf[i] = {static_cast<double>(mono[i]) * w, 0.0};
    }
    fft_inplace(buf);
    double f_min = 30.0;
    double f_max = std::min(20000.0, sample_rate * 0.48);
    double max_db = -90.0;
    for (int b = 0; b < num_bins; ++b) {
        double lo = f_min * std::pow(f_max / f_min, static_cast<double>(b) / num_bins);
        double hi = f_min * std::pow(f_max / f_min, static_cast<double>(b + 1) / num_bins);
        size_t k0 = std::max<size_t>(1, static_cast<size_t>(std::floor(lo * n_fft / sample_rate)));
        size_t k1 = std::min<size_t>(n_fft / 2 - 1, std::max(k0 + 1, static_cast<size_t>(std::ceil(hi * n_fft / sample_rate))));
        double peak = 0.0;
        for (size_t k = k0; k <= k1; ++k) peak = std::max(peak, std::abs(buf[k]) / (n_fft * 0.25));
        double db = linear_to_dbfs(peak);
        out[static_cast<size_t>(b)] = static_cast<float>(std::clamp((db + 72.0) / 72.0, 0.0, 1.0));
        max_db = std::max(max_db, db);
    }
    (void)max_db;
    return out;
}

double estimate_dominant_frequency_hz(const float* mono, int64_t frames, double sample_rate) {
    if (!mono || frames < 256 || sample_rate <= 0.0) return 0.0;
    const size_t n_fft = 16384;
    std::vector<std::complex<double>> buf(n_fft, {0.0, 0.0});
    size_t copy_n = std::min<size_t>(n_fft, static_cast<size_t>(frames));
    for (size_t i = 0; i < copy_n; ++i) {
        double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / std::max<size_t>(1, copy_n - 1)));
        buf[i] = {static_cast<double>(mono[i]) * w, 0.0};
    }
    fft_inplace(buf);
    size_t best_k = 1;
    double best_mag = 0.0;
    for (size_t k = 1; k < n_fft / 2; ++k) {
        double mag = std::abs(buf[k]);
        if (mag > best_mag) { best_mag = mag; best_k = k; }
    }
    // Parabolic interpolation for sub-bin Hz accuracy
    double alpha = best_k > 1 ? std::abs(buf[best_k - 1]) : best_mag;
    double beta = best_mag;
    double gamma = best_k + 1 < n_fft / 2 ? std::abs(buf[best_k + 1]) : best_mag;
    double denom = alpha - 2.0 * beta + gamma;
    double delta = std::abs(denom) > 1e-12 ? 0.5 * (alpha - gamma) / denom : 0.0;
    return (static_cast<double>(best_k) + delta) * sample_rate / static_cast<double>(n_fft);
}

} // namespace aether
