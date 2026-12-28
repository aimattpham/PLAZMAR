#include "domain/intent_schema.hpp"
#include "domain/model_registry.hpp"
#include "domain/project_store.hpp"
#include "engine/core/audio_io.hpp"
#include "engine/core/meters.hpp"
#include "engine/instruments/poly_synth.hpp"
#include <cmath>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string cmd = (argc > 1) ? argv[1] : "inventory";
    if (cmd == "inventory") {
        auto entries = aether::ModelRegistry::scan_local_caches_readonly();
        std::cout << aether::ModelRegistry::to_json(entries) << "\n";
        return 0;
    }
    if (cmd == "calibrate") {
        std::string out = (argc > 2) ? argv[2] : "/tmp/aether_cal_440.wav";
        constexpr double kSr = 48000.0;
        aether::StereoBuffer buf;
        buf.sample_rate = kSr;
        buf.resize(48000);
        double amp = aether::dbfs_to_linear(-18.0);
        for (int64_t i = 0; i < 48000; ++i) {
            float s = static_cast<float>(amp * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / kSr));
            buf.left[i] = buf.right[i] = s;
        }
        std::string err;
        if (!aether::save_audio_file(out, buf, aether::AudioExportFormat::Wav24, true, true, &err)) {
            std::cerr << "{\"ok\":false,\"error\":\"" << err << "\"}\n";
            return 1;
        }
        auto m = aether::measure_stereo_metrics(buf.left.data(), buf.right.data(), buf.frames(), kSr);
        double hz = aether::estimate_dominant_frequency_hz(buf.left.data(), buf.frames(), kSr);
        std::cout << "{\"ok\":true,\"path\":\"" << out << "\",\"freq_hz\":" << hz
                  << ",\"peak_dbfs\":" << m.sample_peak_dbfs << ",\"lufs\":" << m.integrated_lufs << "}\n";
        return 0;
    }
    if (cmd == "prompt") {
        std::string p = (argc > 2) ? argv[2] : "tight dark pluck, short tail, wider above the bass";
        auto cands = aether::compile_prompt_to_candidates(p, nullptr, 48000.0, 53, 2026u);
        std::cout << "{\"ok\":true,\"prompt\":\"" << p << "\",\"parser\":\"OFFLINE-GRAMMAR\",\"candidates\":[";
        for (size_t i = 0; i < cands.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << "{\"label\":\"" << cands[i].label << "\",\"cutoff_hz\":" << cands[i].patch.cutoff_hz
                      << ",\"fm_index\":" << cands[i].patch.fm_index << ",\"width\":" << cands[i].patch.width
                      << ",\"release_ms\":" << cands[i].patch.amp_release_ms
                      << ",\"lufs\":" << cands[i].metrics.integrated_lufs << "}";
        }
        std::cout << "]}\n";
        return 0;
    }
    if (cmd == "recipes") {
        auto lib = aether::build_original_recipe_library();
        std::cout << "{\"ok\":true,\"count\":" << lib.size() << ",\"recipes\":[";
        for (size_t i = 0; i < lib.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << "{\"id\":\"" << lib[i].id << "\",\"name\":\"" << lib[i].name << "\",\"role\":\"" << lib[i].role << "\"}";
        }
        std::cout << "]}\n";
        return 0;
    }
    std::cerr << "Usage: aether_cli [inventory | calibrate <out.wav> | prompt <text> | recipes]\n";
    return 1;
}
