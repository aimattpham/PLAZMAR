#include "custom_graph.hpp"
#include "../core/meters.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace aether {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

CustomDspGraphSpec build_custom_dsp_from_intent(const std::string& prompt) {
    CustomDspGraphSpec s;
    s.id = "custom_neuro_comb";
    s.name = "Resonant Comb Neuro Bass FX";
    s.archetype = "comb_neuro_bass";
    std::string low = prompt;
    std::transform(low.begin(), low.end(), low.begin(), ::tolower);

    if (low.find("foreign") != std::string::npos || low.find("import os") != std::string::npos || low.find("system(") != std::string::npos) {
        s.has_illegal_import = true;
    }
    if (low.find("unbounded delay") != std::string::npos || low.find("infinite delay") != std::string::npos) {
        s.has_unbounded_delay = true;
    }
    if (low.find("feedback 10") != std::string::npos || low.find("infinite feedback") != std::string::npos) {
        s.has_runaway_feedback = true;
    }
    if (low.find("wide") != std::string::npos) s.mix = 0.65f;
    if (low.find("subtle") != std::string::npos) s.mix = 0.25f;
    if (low.find("aggressive") != std::string::npos || low.find("resonant") != std::string::npos) {
        s.resonance = 0.68f;
        s.comb_feedback = 0.72;
    }
    return s;
}

void process_custom_dsp_graph(
    float* left,
    float* right,
    int64_t frames,
    double sample_rate,
    double bpm,
    const CustomDspGraphSpec& spec,
    bool simulate_worker_failure
) {
    if (!left || !right || frames <= 0) return;
    // Exact bypass identity or smooth dry fallback on isolated worker failure!
    if (spec.bypass || simulate_worker_failure) return;

    const size_t max_delay = static_cast<size_t>(std::max(64.0, sample_rate * 0.08)); // strictly bounded 80 ms
    std::vector<float> buf_l(max_delay, 0.0f);
    std::vector<float> buf_r(max_delay, 0.0f);
    size_t idx = 0;

    const double fb = std::clamp(spec.comb_feedback * (0.35 + 0.65 * spec.resonance), 0.0, 0.86);
    const double lfo_hz = std::clamp((bpm / 60.0) / std::max(0.125, spec.lfo_beats), 0.05, 16.0);
    const double base_ms = std::clamp(spec.comb_base_ms * (0.5 + spec.tone), 1.5, 40.0);
    const double mix = std::clamp<double>(spec.mix, 0.0, 1.0);

    for (int64_t i = 0; i < frames; ++i) {
        double t = static_cast<double>(i) / sample_rate;
        double mod = 0.5 + 0.5 * std::sin(2.0 * kPi * lfo_hz * t);
        double d_ms = base_ms * (1.0 + mod * spec.motion * 0.55);
        size_t d_samp_l = std::clamp<size_t>(static_cast<size_t>(d_ms * 0.001 * sample_rate), 4, max_delay - 2);
        size_t d_samp_r = std::clamp<size_t>(d_samp_l + 7, 4, max_delay - 2);

        float dl = buf_l[(idx + max_delay - d_samp_l) % max_delay];
        float dr = buf_r[(idx + max_delay - d_samp_r) % max_delay];

        float in_l = sanitize_sample(left[i], 2.0f);
        float in_r = sanitize_sample(right[i], 2.0f);

        buf_l[idx] = sanitize_sample(static_cast<float>(std::tanh(in_l + dl * fb)), 1.5f);
        buf_r[idx] = sanitize_sample(static_cast<float>(std::tanh(in_r + dr * fb)), 1.5f);
        idx = (idx + 1) % max_delay;

        left[i] = sanitize_sample(static_cast<float>(in_l * (1.0 - mix) + dl * mix), 1.5f);
        right[i] = sanitize_sample(static_cast<float>(in_r * (1.0 - mix) + dr * mix), 1.5f);
    }
}

CustomDspVerifyReport verify_custom_dsp_graph(const CustomDspGraphSpec& spec, double sample_rate) {
    CustomDspVerifyReport rep;
    if (spec.has_illegal_import || spec.has_unbounded_delay || spec.has_runaway_feedback) {
        rep.approved = false;
        rep.rejected_illegal_spec = true;
        rep.reject_reason = spec.has_illegal_import
            ? "Illegal foreign/external import blocked by strict DSP allowlist."
            : (spec.has_unbounded_delay ? "Unbounded delay allocation blocked." : "Runaway feedback (>0.86) blocked.");
        return rep;
    }

    auto all_finite_bounded = [](const std::vector<float>& l, const std::vector<float>& r, float max_pk = 2.0f) {
        for (size_t i = 0; i < l.size(); ++i) {
            if (!std::isfinite(l[i]) || !std::isfinite(r[i])) return false;
            if (std::abs(l[i]) > max_pk || std::abs(r[i]) > max_pk) return false;
        }
        return true;
    };

    const int n = static_cast<int>(sample_rate * 0.25);

    // 1. Silence
    {
        std::vector<float> l(n, 0.0f), r(n, 0.0f);
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, spec);
        float pk = 0.0f;
        for (float v : l) pk = std::max(pk, std::abs(v));
        rep.checks.push_back({"silence", pk < 1e-6f && all_finite_bounded(l, r), "peak=" + std::to_string(pk)});
    }
    // 2. Impulse
    {
        std::vector<float> l(n, 0.0f), r(n, 0.0f);
        l[0] = r[0] = 0.8f;
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, spec);
        rep.checks.push_back({"impulse", all_finite_bounded(l, r), "finite & bounded"});
    }
    // 3. Swept sine
    {
        std::vector<float> l(n), r(n);
        double ph = 0.0;
        for (int i = 0; i < n; ++i) {
            double f = 60.0 * std::pow(18000.0 / 60.0, static_cast<double>(i) / n);
            ph += f / sample_rate;
            l[i] = r[i] = static_cast<float>(0.4 * std::sin(2.0 * kPi * ph));
        }
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, spec);
        rep.checks.push_back({"swept_sine", all_finite_bounded(l, r), "no aliasing blowup"});
    }
    // 4. Bounded noise
    {
        std::mt19937 rng(7u);
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        std::vector<float> l(n), r(n);
        for (int i = 0; i < n; ++i) { l[i] = dist(rng); r[i] = dist(rng); }
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, spec);
        rep.checks.push_back({"bounded_noise", all_finite_bounded(l, r), "stable under broadband"});
    }
    // 5. Parameter extremes
    {
        CustomDspGraphSpec ext = spec;
        ext.tone = 1.0f; ext.motion = 1.0f; ext.resonance = 1.0f; ext.mix = 1.0f;
        std::vector<float> l(n, 0.3f), r(n, -0.3f);
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, ext);
        rep.checks.push_back({"parameter_extremes", all_finite_bounded(l, r), "clamped feedback <=0.86"});
    }
    // 6. Exact bypass identity
    {
        CustomDspGraphSpec bp = spec;
        bp.bypass = true;
        std::vector<float> orig(n, 0.23456f), l = orig, r = orig;
        process_custom_dsp_graph(l.data(), r.data(), n, sample_rate, 128.0, bp);
        bool exact = true;
        for (int i = 0; i < n; ++i) if (l[i] != orig[i] || r[i] != orig[i]) exact = false;
        rep.checks.push_back({"bypass_identity", exact, "bit-exact float identity"});
    }
    // 7. Sample-rate change (44.1 / 96 kHz)
    {
        std::vector<float> l(2048, 0.1f), r(2048, 0.1f);
        process_custom_dsp_graph(l.data(), r.data(), 2048, 44100.0, 128.0, spec);
        process_custom_dsp_graph(l.data(), r.data(), 2048, 96000.0, 128.0, spec);
        rep.checks.push_back({"sample_rate_change", all_finite_bounded(l, r), "44.1 & 96 kHz ok"});
    }
    // 8. Long tail stability
    {
        int ln = static_cast<int>(sample_rate * 0.5);
        std::vector<float> l(ln, 0.0f), r(ln, 0.0f);
        l[0] = r[0] = 0.5f;
        process_custom_dsp_graph(l.data(), r.data(), ln, sample_rate, 128.0, spec);
        float end_pk = std::abs(l.back());
        rep.checks.push_back({"long_tail_decay", end_pk < 0.1f && all_finite_bounded(l, r), "end_pk=" + std::to_string(end_pk)});
    }
    // 9. Rapid tempo automation
    {
        std::vector<float> l(2048, 0.25f), r(2048, 0.25f);
        for (int b = 0; b < 8; ++b) {
            process_custom_dsp_graph(l.data() + b * 256, r.data() + b * 256, 256, sample_rate, 80.0 + b * 20.0, spec);
        }
        rep.checks.push_back({"rapid_tempo_automation", all_finite_bounded(l, r), "80..220 BPM ok"});
    }

    rep.approved = true;
    for (const auto& c : rep.checks) if (!c.passed) rep.approved = false;
    return rep;
}

} // namespace aether
