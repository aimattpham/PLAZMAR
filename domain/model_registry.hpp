#pragma once
#include <string>
#include <vector>

namespace aether {

struct ModelInventoryEntry {
    std::string id;
    std::string task;
    std::string label;        // REALTIME-DSP | OFFLINE-DSP | LOCAL-ML | ESTIMATE | FIXTURE | UNAVAILABLE
    std::string repo;
    std::string revision;
    std::string cache_path;
    bool snapshot_complete{false};
    uint64_t disk_bytes{0};
    double ram_estimate_gb{0.0};
    std::string license_note;
    std::string fallback;
};

// Read-only scanner of HF_HOME, ~/.cache/huggingface/hub, and ~/models.
// Never moves, modifies, deletes, or claims ownership of shared external caches.
class ModelRegistry {
public:
    static std::vector<ModelInventoryEntry> scan_local_caches_readonly();
    static std::string to_json(const std::vector<ModelInventoryEntry>& entries);
};

} // namespace aether
