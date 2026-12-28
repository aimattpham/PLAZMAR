#include "recorder.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace aether {

namespace fs = std::filesystem;

ChunkRecorder::ChunkRecorder() = default;

ChunkRecorder::~ChunkRecorder() {
    if (recording_.load()) stop_recording();
}

void ChunkRecorder::push_from_rt(const float* left, const float* right, int frames) noexcept {
    if (!recording_.load(std::memory_order_relaxed) || !left) return;
    const float* r = right ? right : left;
    for (int i = 0; i < frames; ++i) {
        float lv = left[i];
        float rv = r[i];
        if (!std::isfinite(lv)) lv = 0.0f;
        if (!std::isfinite(rv)) rv = 0.0f;
        if (std::abs(lv) >= 0.999f || std::abs(rv) >= 0.999f) {
            clipped_.fetch_add(1, std::memory_order_relaxed);
        }
        ring_.push({lv, rv});
    }
}

bool ChunkRecorder::start_recording(const std::string& session_dir, const std::string& take_id, double sample_rate, int64_t latency_comp_frames) {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    if (recording_.load()) return false;

    fs::create_directories(session_dir);
    session_dir_ = session_dir;
    take_id_ = take_id;
    sample_rate_ = sample_rate > 0.0 ? sample_rate : 48000.0;
    latency_comp_frames_ = latency_comp_frames;
    chunk_path_ = (fs::path(session_dir) / (take_id + ".chunk")).string();
    journal_path_ = (fs::path(session_dir) / (take_id + ".journal")).string();

    ring_.clear_non_rt();
    ring_.reset_overflow();
    clipped_.store(0);
    frames_written_.store(0);
    stop_flag_.store(false);

    // Write journal file so crash recovery knows the exact take sample rate & active state
    {
        std::ofstream jf(journal_path_, std::ios::trunc);
        jf << "take_id=" << take_id_ << "\n"
           << "sample_rate=" << sample_rate_ << "\n"
           << "status=RECORDING\n";
    }

    recording_.store(true, std::memory_order_release);
    writer_ = std::thread(&ChunkRecorder::disk_thread_main, this);
    return true;
}

void ChunkRecorder::disk_thread_main() {
    std::ofstream cf(chunk_path_, std::ios::binary | std::ios::trunc);
    if (!cf) {
        recording_.store(false);
        return;
    }
    StereoFramePair pair;
    std::vector<float> batch;
    batch.reserve(2048);

    while (!stop_flag_.load(std::memory_order_acquire) || ring_.size_approx() > 0) {
        batch.clear();
        while (batch.size() < 2048 && ring_.pop(pair)) {
            batch.push_back(pair.l);
            batch.push_back(pair.r);
        }
        if (!batch.empty()) {
            cf.write(reinterpret_cast<const char*>(batch.data()), static_cast<std::streamsize>(batch.size() * sizeof(float)));
            cf.flush();
            frames_written_.fetch_add(static_cast<int64_t>(batch.size() / 2), std::memory_order_relaxed);
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    cf.flush();
    cf.close();
}

RecoveredTake ChunkRecorder::stop_recording() {
    std::lock_guard<std::mutex> lk(ctrl_mu_);
    RecoveredTake out;
    out.take_id = take_id_;
    out.sample_rate = sample_rate_;
    if (!recording_.load()) return out;

    recording_.store(false, std::memory_order_release);
    stop_flag_.store(true, std::memory_order_release);
    if (writer_.joinable()) writer_.join();

    // Finalize raw .chunk -> lossless 32-bit float WAV
    StereoBuffer buf;
    buf.sample_rate = sample_rate_;
    std::ifstream cf(chunk_path_, std::ios::binary);
    if (cf) {
        cf.seekg(0, std::ios::end);
        auto bytes = cf.tellg();
        cf.seekg(0, std::ios::beg);
        int64_t total_frames = static_cast<int64_t>(bytes) / static_cast<int64_t>(2 * sizeof(float));
        int64_t trim = std::clamp<int64_t>(latency_comp_frames_, 0, std::max<int64_t>(0, total_frames - 1));
        if (total_frames > 0) {
            std::vector<float> raw(static_cast<size_t>(total_frames) * 2);
            cf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
            int64_t keep = total_frames - trim;
            buf.resize(keep);
            for (int64_t i = 0; i < keep; ++i) {
                buf.left[static_cast<size_t>(i)] = raw[static_cast<size_t>(i + trim) * 2];
                buf.right[static_cast<size_t>(i)] = raw[static_cast<size_t>(i + trim) * 2 + 1];
            }
            std::string wav_path = (fs::path(session_dir_) / (take_id_ + ".wav")).string();
            save_audio_file(wav_path, buf, AudioExportFormat::Wav32Float, false, true);
            out.wav_path = wav_path;
            out.frames = keep;
        }
    }
    out.clipped_samples = clipped_.load();
    fs::remove(chunk_path_);
    fs::remove(journal_path_);
    return out;
}

std::vector<RecoveredTake> ChunkRecorder::recover_orphaned_takes(const std::string& session_dir, double default_sr) {
    std::vector<RecoveredTake> recovered;
    if (!fs::is_directory(session_dir)) return recovered;
    for (const auto& entry : fs::directory_iterator(session_dir)) {
        if (entry.path().extension() != ".chunk") continue;
        std::string take_id = entry.path().stem().string();
        double sr = default_sr;
        fs::path journal = entry.path();
        journal.replace_extension(".journal");
        if (fs::is_regular_file(journal)) {
            std::ifstream jf(journal);
            std::string line;
            while (std::getline(jf, line)) {
                if (line.rfind("sample_rate=", 0) == 0) {
                    sr = std::stod(line.substr(12));
                }
            }
        }
        std::ifstream cf(entry.path(), std::ios::binary);
        if (!cf) continue;
        cf.seekg(0, std::ios::end);
        int64_t total_frames = static_cast<int64_t>(cf.tellg()) / static_cast<int64_t>(2 * sizeof(float));
        cf.seekg(0, std::ios::beg);
        if (total_frames <= 0) continue;
        std::vector<float> raw(static_cast<size_t>(total_frames) * 2);
        cf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
        StereoBuffer buf;
        buf.sample_rate = sr;
        buf.resize(total_frames);
        for (int64_t i = 0; i < total_frames; ++i) {
            buf.left[static_cast<size_t>(i)] = raw[static_cast<size_t>(i) * 2];
            buf.right[static_cast<size_t>(i)] = raw[static_cast<size_t>(i) * 2 + 1];
        }
        std::string wav_path = (fs::path(session_dir) / (take_id + "_recovered.wav")).string();
        save_audio_file(wav_path, buf, AudioExportFormat::Wav32Float, false, true);
        recovered.push_back({take_id, wav_path, total_frames, sr, 0, true});
    }
    return recovered;
}

} // namespace aether
