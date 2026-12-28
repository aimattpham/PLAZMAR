#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aether {

struct GraphNodeDesc {
    std::string id;
    std::string kind; // source | effect | bus | master | sidechain | delay_fb
    int64_t latency_frames{0};
    bool is_bounded_delay{false};
};

struct GraphEdgeDesc {
    std::string from_id;
    std::string to_id;
    bool is_sidechain{false};
};

struct CompiledGraphPlan {
    bool valid{false};
    std::string error;
    std::vector<std::string> topo_order;
    int64_t total_latency_frames{0};
    std::vector<std::pair<std::string, int64_t>> node_pdc_delay_frames; // compensation added to each branch
};

// Build topological order, reject feedback cycles (unless bounded delay_fb node),
// and compute exact Plugin Delay Compensation (PDC) across unequal paths/sends/sidechains.
CompiledGraphPlan compile_audio_graph(
    const std::vector<GraphNodeDesc>& nodes,
    const std::vector<GraphEdgeDesc>& edges
);

// Immutable graph snapshot wrapper swapped atomically at audio block boundaries.
struct GraphSnapshot {
    uint64_t revision{1};
    CompiledGraphPlan plan;
    std::vector<float> track_gains;
    std::vector<bool> track_mutes;
};

class AtomicGraphSwapper {
public:
    AtomicGraphSwapper();

    // Off-thread writer publishes new immutable snapshot; old snapshot reclaimed off-thread.
    void publish(std::shared_ptr<const GraphSnapshot> next);

    // RT-safe lock-free reader pointer
    std::shared_ptr<const GraphSnapshot> current() const noexcept;

    uint64_t current_revision() const noexcept;

private:
    std::shared_ptr<const GraphSnapshot> active_;
    std::atomic<uint64_t> revision_{0};
};

} // namespace aether
