#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

enum class AudioExportFormat {
    Wav16,
    Wav24,
    Wav32Float,
    Flac24,
    Aiff24,
};

struct StereoBuffer {
    double sample_rate{48000.0};
    std::vector<float> left;
    std::vector<float> right;

    int64_t frames() const noexcept { return static_cast<int64_t>(left.size()); }
    double duration_sec() const noexcept { return sample_rate > 0.0 ? static_cast<double>(frames()) / sample_rate : 0.0; }
    void resize(int64_t n) {
        left.assign(static_cast<size_t>(n), 0.0f);
        right.assign(static_cast<size_t>(n), 0.0f);
    }
};

struct AudioFileInfo {
    bool ok{false};
    std::string path;
    std::string codec;
    std::string bit_depth;
    double sample_rate{0.0};
    int channels{0};
    int64_t frames{0};
    std::string sha256;
    std::string error;
};

struct MidiNoteEvent {
    int pitch{60};
    int velocity{100};
    int64_t start_tick{0};
    int64_t duration_tick{480};
    int channel{0};
    float probability{1.0f};
    bool muted{false};
};

struct MidiTrackData {
    std::string name;
    int channel{0};
    std::vector<MidiNoteEvent> notes;
};

// Path traversal & dangerous filename check
bool is_safe_path(const std::string& path);

// SHA-256 hex digest using CommonCrypto on macOS (zero external deps)
std::string compute_file_sha256(const std::string& path);

// Read WAV / AIFF / FLAC / OGG via libsndfile; audited ffmpeg fallback for MP3/M4A/AAC.
AudioFileInfo inspect_audio_file(const std::string& path);
bool load_audio_file(const std::string& path, StereoBuffer& out, AudioFileInfo* info_out = nullptr, double target_sr = 0.0);

// Write WAV 16/24 (TPDF dither ONCE on integer reduction), WAV 32f (ZERO dither), FLAC 24, or AIFF 24.
// Refuses NaN/Inf samples and refuses overwriting unless allow_overwrite=true.
bool save_audio_file(
    const std::string& path,
    const StereoBuffer& buf,
    AudioExportFormat fmt,
    bool apply_tpdf_dither = true,
    bool allow_overwrite = false,
    std::string* error_out = nullptr
);

// High-quality windowed-sinc resampler (preserving stereo phase & exact length ratio).
StereoBuffer resample_stereo(const StereoBuffer& src, double dst_sample_rate);

// Standard MIDI File Format 1 (tempo map + track names + explicit note-off events).
bool write_midi_type1(
    const std::string& path,
    const std::vector<MidiTrackData>& tracks,
    double bpm,
    int numerator = 4,
    int denominator = 4,
    int ppq = 960,
    std::string* error_out = nullptr
);

bool read_midi_type1(
    const std::string& path,
    std::vector<MidiTrackData>& tracks_out,
    double* bpm_out = nullptr,
    int* ppq_out = nullptr,
    std::string* error_out = nullptr
);

} // namespace aether
