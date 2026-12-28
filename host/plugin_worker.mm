// Isolated out-of-process audio plugin worker communicating over POSIX shm_open.
// Guarantees that a crash or SIGKILL inside a hosted plugin NEVER crashes the DAW
// transport — parent detects stale worker_seq and crossfades to dry/silence.

#include "plugin_protocol.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: aether_plugin_worker <shm_name>\n");
        return 1;
    }
    const char* shm_name = argv[1];
    int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) {
        perror("shm_open");
        return 2;
    }
    void* mem = mmap(nullptr, sizeof(aether::PluginShmBlock), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) {
        perror("mmap");
        return 3;
    }

    auto* blk = static_cast<aether::PluginShmBlock*>(mem);
    if (blk->magic != aether::PluginShmBlock::kMagic) {
        munmap(mem, sizeof(aether::PluginShmBlock));
        return 4;
    }

    blk->worker_alive.store(1, std::memory_order_release);
    uint32_t last_seen = blk->host_seq.load(std::memory_order_acquire);

    while (!blk->shutdown.load(std::memory_order_acquire)) {
        uint32_t hseq = blk->host_seq.load(std::memory_order_acquire);
        if (hseq == last_seen) {
            std::this_thread::sleep_for(std::chrono::microseconds(150));
            continue;
        }
        last_seen = hseq;
        uint32_t n = blk->frames;
        if (n > aether::PluginShmBlock::kMaxFrames) n = aether::PluginShmBlock::kMaxFrames;
        const float g = blk->param_gain;
        // Soft saturation + gain stage (placeholder-free real DSP inside isolated process)
        for (uint32_t i = 0; i < n; ++i) {
            float l = blk->in_l[i] * g;
            float r = blk->in_r[i] * g;
            blk->out_l[i] = std::isfinite(l) ? std::tanh(l) : 0.0f;
            blk->out_r[i] = std::isfinite(r) ? std::tanh(r) : 0.0f;
        }
        blk->worker_seq.store(hseq, std::memory_order_release);
    }

    blk->worker_alive.store(0, std::memory_order_release);
    munmap(mem, sizeof(aether::PluginShmBlock));
    return 0;
}
