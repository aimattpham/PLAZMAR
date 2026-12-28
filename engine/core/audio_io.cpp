#include "audio_io.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sndfile.h>
#include <sstream>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace aether {

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

double sinc(double x) {
    if (std::abs(x) < 1e-7) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

std::string lower_ext(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

bool decode_via_ffmpeg(const std::string& src_path, const std::string& tmp_wav, std::string& err) {
    const char* ffmpeg_bin = "/opt/homebrew/bin/ffmpeg";
    if (access(ffmpeg_bin, X_OK) != 0) {
        ffmpeg_bin = "/usr/local/bin/ffmpeg";
        if (access(ffmpeg_bin, X_OK) != 0) {
            err = "ffmpeg not installed for compressed codec fallback.";
            return false;
        }
    }
    pid_t pid = fork();
    if (pid == 0) {
        int devnull = open("/dev/null", 1);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        // Strict argument array — never invokes a shell!
        const char* argv[] = {
            ffmpeg_bin, "-y", "-nostdin", "-v", "error",
            "-i", src_path.c_str(),
            "-f", "wav", "-acodec", "pcm_f32le",
            "-t", "7200", // bound max decode duration to 2 hours
            tmp_wav.c_str(),
            nullptr
        };
        execv(ffmpeg_bin, const_cast<char* const*>(argv));
        _exit(127);
    }
    if (pid < 0) {
        err = "Failed to fork ffmpeg decoder.";
        return false;
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        err = "ffmpeg failed to decode file (corrupt or unsupported codec).";
        return false;
    }
    return true;
}

void write_be16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void write_vlq(std::vector<uint8_t>& out, uint32_t v) {
    uint8_t buf[5];
    int n = 0;
    buf[n++] = static_cast<uint8_t>(v & 0x7F);
    v >>= 7;
    while (v > 0) {
        buf[n++] = static_cast<uint8_t>((v & 0x7F) | 0x80);
        v >>= 7;
    }
    for (int i = n - 1; i >= 0; --i) out.push_back(buf[i]);
}

uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

uint32_t read_vlq(const uint8_t* data, size_t len, size_t& pos) {
    uint32_t v = 0;
    for (int i = 0; i < 4 && pos < len; ++i) {
        uint8_t b = data[pos++];
        v = (v << 7) | (b & 0x7F);
        if ((b & 0x80) == 0) break;
    }
    return v;
}

} // namespace

bool is_safe_path(const std::string& path) {
    if (path.empty() || path.size() > 4096) return false;
    if (path.find('\0') != std::string::npos) return false;
    // Reject explicit parent-dir traversal segments
    if (path.find("/../") != std::string::npos || path.rfind("../", 0) == 0 || path == "..") return false;
    return true;
}

std::string compute_file_sha256(const std::string& path) {
#if defined(__APPLE__)
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    char buf[65536];
    while (ifs.good()) {
        ifs.read(buf, sizeof(buf));
        std::streamsize n = ifs.gcount();
        if (n > 0) CC_SHA256_Update(&ctx, buf, static_cast<CC_LONG>(n));
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned char b : digest) oss << std::setw(2) << static_cast<int>(b);
    return oss.str();
#else
    (void)path;
    return "";
#endif
}

static std::string describe_sndfile_subtype(int format) {
    switch (format & SF_FORMAT_SUBMASK) {
        case SF_FORMAT_PCM_16: return "16-bit PCM";
        case SF_FORMAT_PCM_24: return "24-bit PCM";
        case SF_FORMAT_PCM_32: return "32-bit PCM";
        case SF_FORMAT_FLOAT: return "32-bit float";
        case SF_FORMAT_DOUBLE: return "64-bit float";
        default: return "unknown";
    }
}

static std::string describe_sndfile_major(int format) {
    switch (format & SF_FORMAT_TYPEMASK) {
        case SF_FORMAT_WAV:
        case SF_FORMAT_WAVEX: return "WAV";
        case SF_FORMAT_AIFF: return "AIFF";
        case SF_FORMAT_FLAC: return "FLAC";
        case SF_FORMAT_OGG: return "OGG";
        default: return "AUDIO";
    }
}

AudioFileInfo inspect_audio_file(const std::string& path) {
    AudioFileInfo info;
    info.path = path;
    if (!is_safe_path(path)) {
        info.error = "Invalid or unsafe file path.";
        return info;
    }
    if (!fs::is_regular_file(path)) {
        info.error = "File does not exist.";
        return info;
    }
    SF_INFO sfinfo{};
    SNDFILE* sf = sf_open(path.c_str(), SFM_READ, &sfinfo);
    if (!sf) {
        info.error = sf_strerror(nullptr);
        return info;
    }
    sf_close(sf);
    if (sfinfo.channels <= 0 || sfinfo.channels > 16 || sfinfo.samplerate < 8000 || sfinfo.samplerate > 384000 || sfinfo.frames <= 0) {
        info.error = "Audio header values out of safe bounds.";
        return info;
    }
    info.ok = true;
    info.codec = describe_sndfile_major(sfinfo.format);
    info.bit_depth = describe_sndfile_subtype(sfinfo.format);
    info.sample_rate = static_cast<double>(sfinfo.samplerate);
    info.channels = sfinfo.channels;
    info.frames = sfinfo.frames;
    info.sha256 = compute_file_sha256(path);
    return info;
}

bool load_audio_file(const std::string& path, StereoBuffer& out, AudioFileInfo* info_out, double target_sr) {
    AudioFileInfo info;
    info.path = path;
    if (!is_safe_path(path) || !fs::is_regular_file(path)) {
        info.error = "Invalid or missing audio file.";
        if (info_out) *info_out = info;
        return false;
    }

    std::string read_path = path;
    std::string temp_wav;
    SF_INFO sfinfo{};
    SNDFILE* sf = sf_open(read_path.c_str(), SFM_READ, &sfinfo);
    if (!sf) {
        std::string ext = lower_ext(path);
        if (ext == ".mp3" || ext == ".m4a" || ext == ".aac" || ext == ".opus") {
            temp_wav = "/tmp/aether_dec_" + std::to_string(getpid()) + ".wav";
            std::string ff_err;
            if (!decode_via_ffmpeg(path, temp_wav, ff_err)) {
                info.error = ff_err;
                if (info_out) *info_out = info;
                return false;
            }
            read_path = temp_wav;
            sfinfo = SF_INFO{};
            sf = sf_open(read_path.c_str(), SFM_READ, &sfinfo);
        }
    }
    if (!sf) {
        info.error = "Unsupported or corrupt audio file: " + std::string(sf_strerror(nullptr));
        if (!temp_wav.empty()) fs::remove(temp_wav);
        if (info_out) *info_out = info;
        return false;
    }

    if (sfinfo.channels <= 0 || sfinfo.channels > 16 || sfinfo.samplerate < 8000 || sfinfo.samplerate > 384000 || sfinfo.frames < 0) {
        sf_close(sf);
        if (!temp_wav.empty()) fs::remove(temp_wav);
        info.error = "Audio header values out of safe bounds.";
        if (info_out) *info_out = info;
        return false;
    }

    // Cap single in-memory decode to 1 hour at 96 kHz to prevent OOM DoS
    const int64_t max_frames = 3600LL * 96000LL;
    if (sfinfo.frames > max_frames) {
        sf_close(sf);
        if (!temp_wav.empty()) fs::remove(temp_wav);
        info.error = "Audio file exceeds safe single-load limit.";
        if (info_out) *info_out = info;
        return false;
    }

    info.ok = true;
    info.codec = describe_sndfile_major(sfinfo.format);
    info.bit_depth = describe_sndfile_subtype(sfinfo.format);
    info.sample_rate = static_cast<double>(sfinfo.samplerate);
    info.channels = sfinfo.channels;
    info.frames = sfinfo.frames;
    info.sha256 = compute_file_sha256(path);

    const int64_t n = sfinfo.frames;
    std::vector<float> interleaved(static_cast<size_t>(n) * static_cast<size_t>(sfinfo.channels), 0.0f);
    int64_t got = sf_readf_float(sf, interleaved.data(), n);
    sf_close(sf);
    if (!temp_wav.empty()) fs::remove(temp_wav);

    out.sample_rate = static_cast<double>(sfinfo.samplerate);
    out.left.resize(static_cast<size_t>(got));
    out.right.resize(static_cast<size_t>(got));
    const int ch = sfinfo.channels;
    for (int64_t i = 0; i < got; ++i) {
        float l = interleaved[static_cast<size_t>(i) * ch];
        float r = ch >= 2 ? interleaved[static_cast<size_t>(i) * ch + 1] : l;
        out.left[static_cast<size_t>(i)] = std::isfinite(l) ? l : 0.0f;
        out.right[static_cast<size_t>(i)] = std::isfinite(r) ? r : 0.0f;
    }

    if (target_sr > 0.0 && std::abs(out.sample_rate - target_sr) > 0.5) {
        out = resample_stereo(out, target_sr);
    }
    if (info_out) *info_out = info;
    return true;
}

bool save_audio_file(
    const std::string& path,
    const StereoBuffer& buf,
    AudioExportFormat fmt,
    bool apply_tpdf_dither,
    bool allow_overwrite,
    std::string* error_out
) {
    if (!is_safe_path(path)) {
        if (error_out) *error_out = "Invalid or unsafe output path.";
        return false;
    }
    if (!allow_overwrite && fs::exists(path)) {
        if (error_out) *error_out = "Output file already exists (refusing overwrite without explicit confirmation).";
        return false;
    }
    const int64_t n = buf.frames();
    if (n <= 0 || static_cast<int64_t>(buf.right.size()) != n) {
        if (error_out) *error_out = "Invalid stereo buffer dimensions.";
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(buf.left[static_cast<size_t>(i)]) || !std::isfinite(buf.right[static_cast<size_t>(i)])) {
            if (error_out) *error_out = "Refusing to export buffer containing NaN or Infinite samples.";
            return false;
        }
    }

    SF_INFO sfinfo{};
    sfinfo.samplerate = static_cast<int>(std::llround(buf.sample_rate));
    sfinfo.channels = 2;
    bool is_float = false;
    double lsb = 0.0;

    switch (fmt) {
        case AudioExportFormat::Wav16:
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16;
            lsb = 1.0 / 32768.0;
            break;
        case AudioExportFormat::Wav24:
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_24;
            lsb = 1.0 / 8388608.0;
            break;
        case AudioExportFormat::Wav32Float:
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_FLOAT;
            is_float = true;
            break;
        case AudioExportFormat::Flac24:
            sfinfo.format = SF_FORMAT_FLAC | SF_FORMAT_PCM_24;
            lsb = 1.0 / 8388608.0;
            break;
        case AudioExportFormat::Aiff24:
            sfinfo.format = SF_FORMAT_AIFF | SF_FORMAT_PCM_24;
            lsb = 1.0 / 8388608.0;
            break;
    }

    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    SNDFILE* sf = sf_open(path.c_str(), SFM_WRITE, &sfinfo);
    if (!sf) {
        if (error_out) *error_out = "Failed to open output file: " + std::string(sf_strerror(nullptr));
        return false;
    }

    // Apply TPDF dither ONCE on final integer bit reduction; ZERO dither on float!
    const bool do_dither = (!is_float && apply_tpdf_dither);
    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);

    std::vector<float> interleaved(static_cast<size_t>(n) * 2);
    for (int64_t i = 0; i < n; ++i) {
        double l = buf.left[static_cast<size_t>(i)];
        double r = buf.right[static_cast<size_t>(i)];
        if (do_dither) {
            l += (dist(rng) + dist(rng)) * lsb;
            r += (dist(rng) + dist(rng)) * lsb;
        }
        if (!is_float) {
            l = std::clamp(l, -1.0, 0.99999988);
            r = std::clamp(r, -1.0, 0.99999988);
        }
        interleaved[static_cast<size_t>(i) * 2] = static_cast<float>(l);
        interleaved[static_cast<size_t>(i) * 2 + 1] = static_cast<float>(r);
    }

    int64_t written = sf_writef_float(sf, interleaved.data(), n);
    sf_write_sync(sf);
    sf_close(sf);
    if (written != n) {
        if (error_out) *error_out = "Short write occurred (disk may be full).";
        return false;
    }
    return true;
}

StereoBuffer resample_stereo(const StereoBuffer& src, double dst_sample_rate) {
    if (src.frames() == 0 || dst_sample_rate <= 0.0 || std::abs(src.sample_rate - dst_sample_rate) < 0.5) {
        return src;
    }
    const double ratio = dst_sample_rate / src.sample_rate;
    const int64_t out_n = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(src.frames()) * ratio)));
    StereoBuffer dst;
    dst.sample_rate = dst_sample_rate;
    dst.resize(out_n);

    // 16-tap Blackman-windowed sinc interpolation
    constexpr int kHalfTaps = 8;
    const double cutoff = std::min(1.0, ratio) * 0.96;
    const int64_t in_n = src.frames();

    for (int64_t i = 0; i < out_n; ++i) {
        const double pos = static_cast<double>(i) / ratio;
        const int64_t center = static_cast<int64_t>(std::floor(pos));
        double sum_l = 0.0, sum_r = 0.0, sum_w = 0.0;
        for (int k = -kHalfTaps + 1; k <= kHalfTaps; ++k) {
            const int64_t idx = center + k;
            if (idx < 0 || idx >= in_n) continue;
            const double d = pos - static_cast<double>(idx);
            const double t = (static_cast<double>(k) - (pos - static_cast<double>(center))) / static_cast<double>(kHalfTaps);
            const double win = 0.42 + 0.5 * std::cos(kPi * t) + 0.08 * std::cos(2.0 * kPi * t);
            const double w = sinc(d * cutoff) * cutoff * std::max(0.0, win);
            sum_l += src.left[static_cast<size_t>(idx)] * w;
            sum_r += src.right[static_cast<size_t>(idx)] * w;
            sum_w += w;
        }
        if (std::abs(sum_w) > 1e-9) {
            dst.left[static_cast<size_t>(i)] = static_cast<float>(sum_l / sum_w);
            dst.right[static_cast<size_t>(i)] = static_cast<float>(sum_r / sum_w);
        }
    }
    return dst;
}

bool write_midi_type1(
    const std::string& path,
    const std::vector<MidiTrackData>& tracks,
    double bpm,
    int numerator,
    int denominator,
    int ppq,
    std::string* error_out
) {
    if (!is_safe_path(path)) {
        if (error_out) *error_out = "Unsafe MIDI path.";
        return false;
    }
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::vector<uint8_t> bytes;
    // Header chunk MThd
    bytes.insert(bytes.end(), {'M', 'T', 'h', 'd'});
    write_be32(bytes, 6);
    write_be16(bytes, 1); // Format 1
    write_be16(bytes, static_cast<uint16_t>(tracks.size() + 1));
    write_be16(bytes, static_cast<uint16_t>(ppq));

    // Track 0: tempo & time signature map
    std::vector<uint8_t> t0;
    const uint32_t mpqn = static_cast<uint32_t>(std::llround(60000000.0 / std::clamp(bpm, 20.0, 999.0)));
    write_vlq(t0, 0);
    t0.push_back(0xFF); t0.push_back(0x51); t0.push_back(0x03);
    t0.push_back(static_cast<uint8_t>((mpqn >> 16) & 0xFF));
    t0.push_back(static_cast<uint8_t>((mpqn >> 8) & 0xFF));
    t0.push_back(static_cast<uint8_t>(mpqn & 0xFF));

    int den_pow = 0;
    int d = std::max(1, denominator);
    while ((1 << den_pow) < d && den_pow < 7) den_pow++;
    write_vlq(t0, 0);
    t0.push_back(0xFF); t0.push_back(0x58); t0.push_back(0x04);
    t0.push_back(static_cast<uint8_t>(std::clamp(numerator, 1, 32)));
    t0.push_back(static_cast<uint8_t>(den_pow));
    t0.push_back(24);
    t0.push_back(8);

    write_vlq(t0, 0);
    t0.push_back(0xFF); t0.push_back(0x2F); t0.push_back(0x00);

    bytes.insert(bytes.end(), {'M', 'T', 'r', 'k'});
    write_be32(bytes, static_cast<uint32_t>(t0.size()));
    bytes.insert(bytes.end(), t0.begin(), t0.end());

    // Note tracks with explicit note-on & note-off
    struct RawEv {
        int64_t tick;
        int order; // note-off before note-on on ties
        uint8_t status;
        uint8_t d1;
        uint8_t d2;
    };

    for (const auto& tr : tracks) {
        std::vector<uint8_t> tb;
        // Track name meta event
        write_vlq(tb, 0);
        tb.push_back(0xFF); tb.push_back(0x03);
        const uint32_t nlen = static_cast<uint32_t>(std::min<size_t>(tr.name.size(), 120));
        write_vlq(tb, nlen);
        tb.insert(tb.end(), tr.name.begin(), tr.name.begin() + nlen);

        std::vector<RawEv> evs;
        const uint8_t ch = static_cast<uint8_t>(tr.channel & 0x0F);
        for (const auto& n : tr.notes) {
            if (n.muted) continue;
            const uint8_t pitch = static_cast<uint8_t>(std::clamp(n.pitch, 0, 127));
            const uint8_t vel = static_cast<uint8_t>(std::clamp(n.velocity, 1, 127));
            int64_t s = std::max<int64_t>(0, n.start_tick);
            int64_t e = s + std::max<int64_t>(1, n.duration_tick);
            evs.push_back({s, 1, static_cast<uint8_t>(0x90 | ch), pitch, vel});
            evs.push_back({e, 0, static_cast<uint8_t>(0x80 | ch), pitch, 0});
        }
        std::sort(evs.begin(), evs.end(), [](const RawEv& a, const RawEv& b) {
            if (a.tick != b.tick) return a.tick < b.tick;
            return a.order < b.order;
        });

        int64_t last_tick = 0;
        for (const auto& ev : evs) {
            write_vlq(tb, static_cast<uint32_t>(ev.tick - last_tick));
            last_tick = ev.tick;
            tb.push_back(ev.status);
            tb.push_back(ev.d1);
            tb.push_back(ev.d2);
        }
        write_vlq(tb, 0);
        tb.push_back(0xFF); tb.push_back(0x2F); tb.push_back(0x00);

        bytes.insert(bytes.end(), {'M', 'T', 'r', 'k'});
        write_be32(bytes, static_cast<uint32_t>(tb.size()));
        bytes.insert(bytes.end(), tb.begin(), tb.end());
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (error_out) *error_out = "Failed to open MIDI output file.";
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return ofs.good();
}

bool read_midi_type1(
    const std::string& path,
    std::vector<MidiTrackData>& tracks_out,
    double* bpm_out,
    int* ppq_out,
    std::string* error_out
) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (error_out) *error_out = "Failed to open MIDI file.";
        return false;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (data.size() < 14 || std::memcmp(data.data(), "MThd", 4) != 0) {
        if (error_out) *error_out = "Invalid MIDI header.";
        return false;
    }
    uint16_t num_tracks = read_be16(data.data() + 10);
    uint16_t division = read_be16(data.data() + 12);
    if (ppq_out) *ppq_out = division;
    if (bpm_out) *bpm_out = 128.0;

    tracks_out.clear();
    size_t pos = 14;
    for (uint16_t t = 0; t < num_tracks && pos + 8 <= data.size(); ++t) {
        if (std::memcmp(data.data() + pos, "MTrk", 4) != 0) break;
        uint32_t tlen = read_be32(data.data() + pos + 4);
        pos += 8;
        size_t end = std::min(data.size(), pos + tlen);

        MidiTrackData td;
        td.name = "Track " + std::to_string(t);
        int64_t tick = 0;
        uint8_t running_status = 0;
        struct OpenNote { int64_t start; int vel; int ch; };
        OpenNote open[128]{};
        bool is_open[128]{};

        while (pos < end) {
            tick += read_vlq(data.data(), end, pos);
            if (pos >= end) break;
            uint8_t status = data[pos];
            if (status & 0x80) {
                pos++;
                if (status < 0xF0) running_status = status;
            } else {
                status = running_status;
            }
            if (status == 0xFF) {
                if (pos >= end) break;
                uint8_t mtype = data[pos++];
                uint32_t mlen = read_vlq(data.data(), end, pos);
                if (mtype == 0x51 && mlen == 3 && pos + 3 <= end && bpm_out) {
                    uint32_t mpqn = (uint32_t(data[pos]) << 16) | (uint32_t(data[pos + 1]) << 8) | uint32_t(data[pos + 2]);
                    if (mpqn > 0) *bpm_out = 60000000.0 / static_cast<double>(mpqn);
                } else if (mtype == 0x03 && pos + mlen <= end) {
                    td.name.assign(reinterpret_cast<const char*>(data.data() + pos), mlen);
                }
                pos += mlen;
                continue;
            }
            uint8_t hi = status & 0xF0;
            uint8_t ch = status & 0x0F;
            if (hi == 0x90 || hi == 0x80) {
                if (pos + 2 > end) break;
                uint8_t pitch = data[pos++] & 0x7F;
                uint8_t vel = data[pos++] & 0x7F;
                if (hi == 0x90 && vel > 0) {
                    open[pitch] = {tick, vel, ch};
                    is_open[pitch] = true;
                    td.channel = ch;
                } else if (is_open[pitch]) {
                    td.notes.push_back({pitch, open[pitch].vel, open[pitch].start, std::max<int64_t>(1, tick - open[pitch].start), open[pitch].ch, 1.0f, false});
                    is_open[pitch] = false;
                }
            } else if (hi == 0xC0 || hi == 0xD0) {
                pos += 1;
            } else if (hi == 0xA0 || hi == 0xB0 || hi == 0xE0) {
                pos += 2;
            } else {
                break;
            }
        }
        if (!td.notes.empty()) tracks_out.push_back(std::move(td));
        pos = end;
    }
    return true;
}

} // namespace aether
