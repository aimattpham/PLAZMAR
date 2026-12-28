#include "model_registry.hpp"
#include <cstdlib>
#include <filesystem>
#include <sstream>

namespace aether {

namespace fs = std::filesystem;

namespace {

uint64_t dir_size_bounded(const fs::path& p, size_t max_entries = 200) {
    uint64_t total = 0;
    size_t count = 0;
    std::error_code ec;
    if (!fs::is_directory(p, ec)) return 0;
    for (auto it = fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator() && count < max_entries; ++it, ++count) {
        if (it->is_regular_file(ec)) {
            total += it->file_size(ec);
        }
    }
    return total;
}

bool has_snapshot_weights(const fs::path& model_dir) {
    std::error_code ec;
    fs::path snaps = model_dir / "snapshots";
    if (!fs::is_directory(snaps, ec)) return false;
    for (const auto& rev : fs::directory_iterator(snaps, ec)) {
        if (!rev.is_directory(ec)) continue;
        for (const auto& f : fs::directory_iterator(rev.path(), ec)) {
            auto ext = f.path().extension().string();
            if (ext == ".safetensors" || ext == ".npz" || ext == ".bin" || ext == ".pt" || ext == ".gguf") {
                return true;
            }
        }
    }
    return false;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

} // namespace

std::vector<ModelInventoryEntry> ModelRegistry::scan_local_caches_readonly() {
    std::vector<ModelInventoryEntry> out;

    // Built-in native engine is always available offline
    out.push_back({
        "native-aether-dsp",
        "synthesis_mixing_mastering",
        "REALTIME-DSP",
        "local://engine/",
        "1.0.0",
        "built-in",
        true,
        0,
        0.1,
        "First-party private C++20 DSP engine (zero subscriptions)",
        "Always available offline"
    });

    const char* hf_env = std::getenv("HF_HOME");
    const char* home = std::getenv("HOME");
    fs::path hf_hub;
    if (hf_env && *hf_env) {
        hf_hub = fs::path(hf_env) / "hub";
    } else if (home && *home) {
        hf_hub = fs::path(home) / ".cache" / "huggingface" / "hub";
    }

    std::error_code ec;
    if (!hf_hub.empty() && fs::is_directory(hf_hub, ec)) {
        for (const auto& entry : fs::directory_iterator(hf_hub, ec)) {
            if (!entry.is_directory(ec)) continue;
            std::string name = entry.path().filename().string();
            if (name.rfind("models--", 0) != 0) continue;

            std::string repo = name.substr(8);
            for (size_t pos = 0; (pos = repo.find("--", pos)) != std::string::npos; pos += 1) {
                repo.replace(pos, 2, "/");
            }
            bool complete = has_snapshot_weights(entry.path());
            uint64_t bytes = dir_size_bounded(entry.path());

            std::string task = "optional_local_ml";
            double ram_gb = 4.0;
            if (repo.find("whisper") != std::string::npos || repo.find("parakeet") != std::string::npos) {
                task = "push_to_talk_stt";
                ram_gb = 0.8;
            } else if (repo.find("Qwen") != std::string::npos || repo.find("gemma") != std::string::npos) {
                task = "local_commands_director";
                ram_gb = 22.0;
            } else if (repo.find("ACE-Step") != std::string::npos) {
                task = "section_song_generation";
                ram_gb = 16.0;
            } else if (repo.find("chatterbox") != std::string::npos || repo.find("Kokoro") != std::string::npos || repo.find("pocket-tts") != std::string::npos) {
                task = "spoken_tts_not_singing";
                ram_gb = 1.5;
            }

            out.push_back({
                name,
                task,
                complete ? "LOCAL-ML" : "UNAVAILABLE",
                repo,
                complete ? "cached-snapshot-present" : "incomplete-empty-snapshot",
                entry.path().string(),
                complete,
                bytes,
                ram_gb,
                "External shared read-only cache — verify exact weight license before commercial release",
                "Native deterministic grammar & C++20 DSP engine"
            });
        }
    }

    return out;
}

std::string ModelRegistry::to_json(const std::vector<ModelInventoryEntry>& entries) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i) oss << ",";
        oss << "{\"id\":\"" << json_escape(e.id) << "\""
            << ",\"task\":\"" << json_escape(e.task) << "\""
            << ",\"label\":\"" << json_escape(e.label) << "\""
            << ",\"repo\":\"" << json_escape(e.repo) << "\""
            << ",\"revision\":\"" << json_escape(e.revision) << "\""
            << ",\"snapshot_complete\":" << (e.snapshot_complete ? "true" : "false")
            << ",\"disk_bytes\":" << e.disk_bytes
            << ",\"ram_estimate_gb\":" << e.ram_estimate_gb
            << ",\"license_note\":\"" << json_escape(e.license_note) << "\""
            << ",\"fallback\":\"" << json_escape(e.fallback) << "\"}";
    }
    oss << "]";
    return oss.str();
}

} // namespace aether
