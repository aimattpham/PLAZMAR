#include "audio_graph.hpp"
#include <algorithm>
#include <atomic>
#include <queue>
#include <unordered_map>

namespace aether {

CompiledGraphPlan compile_audio_graph(
    const std::vector<GraphNodeDesc>& nodes,
    const std::vector<GraphEdgeDesc>& edges
) {
    CompiledGraphPlan plan;
    if (nodes.empty()) {
        plan.valid = true;
        return plan;
    }

    std::unordered_map<std::string, size_t> idx_by_id;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (idx_by_id.count(nodes[i].id)) {
            plan.error = "Duplicate graph node id: " + nodes[i].id;
            return plan;
        }
        idx_by_id[nodes[i].id] = i;
    }

    std::vector<std::vector<size_t>> adj(nodes.size());
    std::vector<std::vector<size_t>> rev(nodes.size());
    std::vector<int> indeg(nodes.size(), 0);

    for (const auto& e : edges) {
        auto fi = idx_by_id.find(e.from_id);
        auto ti = idx_by_id.find(e.to_id);
        if (fi == idx_by_id.end() || ti == idx_by_id.end()) {
            plan.error = "Edge references missing node: " + e.from_id + " -> " + e.to_id;
            return plan;
        }
        // Bounded delay feedback nodes break cycles intentionally
        if (nodes[fi->second].is_bounded_delay) continue;
        adj[fi->second].push_back(ti->second);
        rev[ti->second].push_back(fi->second);
        indeg[ti->second]++;
    }

    std::queue<size_t> q;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (indeg[i] == 0) q.push(i);
    }

    std::vector<size_t> order;
    while (!q.empty()) {
        size_t u = q.front();
        q.pop();
        order.push_back(u);
        for (size_t v : adj[u]) {
            if (--indeg[v] == 0) q.push(v);
        }
    }

    if (order.size() != nodes.size()) {
        plan.error = "Feedback cycle detected in audio graph (only explicit bounded delay nodes may loop).";
        return plan;
    }

    // Compute cumulative arrival latency for every node (PDC)
    std::vector<int64_t> arrival(nodes.size(), 0);
    std::vector<int64_t> exit_lat(nodes.size(), 0);
    for (size_t u : order) {
        int64_t max_in = 0;
        for (size_t p : rev[u]) max_in = std::max(max_in, exit_lat[p]);
        arrival[u] = max_in;
        exit_lat[u] = max_in + std::max<int64_t>(0, nodes[u].latency_frames);
        plan.topo_order.push_back(nodes[u].id);
        plan.total_latency_frames = std::max(plan.total_latency_frames, exit_lat[u]);
    }

    // For every edge u -> v, compute exact branch compensation delay = arrival[v] - exit_lat[u]
    for (const auto& e : edges) {
        auto fi = idx_by_id[e.from_id];
        auto ti = idx_by_id[e.to_id];
        if (nodes[fi].is_bounded_delay) continue;
        int64_t comp = std::max<int64_t>(0, arrival[ti] - exit_lat[fi]);
        plan.node_pdc_delay_frames.push_back({e.from_id + "->" + e.to_id, comp});
    }

    plan.valid = true;
    return plan;
}

AtomicGraphSwapper::AtomicGraphSwapper() {
    auto initial = std::make_shared<GraphSnapshot>();
    std::atomic_store_explicit(&active_, std::shared_ptr<const GraphSnapshot>(initial), std::memory_order_release);
}

void AtomicGraphSwapper::publish(std::shared_ptr<const GraphSnapshot> next) {
    if (!next) return;
    revision_.store(next->revision, std::memory_order_release);
    std::atomic_store_explicit(&active_, std::move(next), std::memory_order_release);
}

std::shared_ptr<const GraphSnapshot> AtomicGraphSwapper::current() const noexcept {
    return std::atomic_load_explicit(&active_, std::memory_order_acquire);
}

uint64_t AtomicGraphSwapper::current_revision() const noexcept {
    return revision_.load(std::memory_order_acquire);
}

} // namespace aether
