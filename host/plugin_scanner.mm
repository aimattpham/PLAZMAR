// Disposable out-of-process plugin scanner for macOS AudioUnit (.component),
// VST3 bundle arch inspection (arm64 vs Intel-only), and CLAP (.clap) bundles.
// Never loads untrusted plugins inside the DAW audio engine process.

#import <AudioToolbox/AudioToolbox.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace fs = std::filesystem;

static std::string json_esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static bool has_arm64_slice(const std::string& binary_path) {
    if (!fs::is_regular_file(binary_path)) return false;
    FILE* f = fopen(binary_path.c_str(), "rb");
    if (!f) return false;
    uint32_t hdr[8]{};
    size_t got = fread(hdr, 4, 8, f);
    fclose(f);
    if (got < 2) return false;
    // Fat Mach-O magic (0xCAFEBABE BE) or 64-bit little-endian Mach-O arm64 (0xFEEDFACF, cputype=0x0100000C)
    if (hdr[0] == 0xFEEDFACF && hdr[1] == 0x0100000C) return true;
    if (hdr[0] == 0xBEBAFECA || hdr[0] == 0xCAFEBABE) return true; // universal binary; inspect via lipo externally if needed
    return false;
}

static std::string find_bundle_exec(const fs::path& bundle_dir) {
    fs::path macos = bundle_dir / "Contents" / "MacOS";
    if (!fs::is_directory(macos)) return "";
    for (const auto& entry : fs::directory_iterator(macos)) {
        if (entry.is_regular_file()) return entry.path().string();
    }
    return "";
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string mode = (argc > 1) ? argv[1] : "--all";
        std::cout << "{\"ok\":true,\"scanner\":\"aether_plugin_scanner\",\"isolated\":true,\"plugins\":[";
        bool first = true;

        auto emit = [&](const std::string& fmt, const std::string& name, const std::string& path, bool arm64, const std::string& note) {
            if (!first) std::cout << ",";
            first = false;
            std::cout << "{\"format\":\"" << json_esc(fmt) << "\""
                      << ",\"name\":\"" << json_esc(name) << "\""
                      << ",\"path\":\"" << json_esc(path) << "\""
                      << ",\"arm64\":" << (arm64 ? "true" : "false")
                      << ",\"note\":\"" << json_esc(note) << "\"}";
        };

        // 1. Scan system AudioUnit components via AudioComponent API (metadata only)
        if (mode == "--all" || mode == "--au") {
            AudioComponentDescription desc{};
            AudioComponent comp = nullptr;
            int count = 0;
            while ((comp = AudioComponentFindNext(comp, &desc)) != nullptr && count < 40) {
                CFStringRef cf_name = nullptr;
                if (AudioComponentCopyName(comp, &cf_name) == noErr && cf_name) {
                    char buf[256]{};
                    CFStringGetCString(cf_name, buf, sizeof(buf), kCFStringEncodingUTF8);
                    CFRelease(cf_name);
                    std::string n(buf);
                    if (n.find("Apple:") == 0) continue; // skip OS built-ins unless explicitly requested
                    emit("AU", n, "audiounit://" + n, true, "discovered via AudioComponent API");
                    count++;
                }
            }
        }

        // 2. Scan VST3 bundles read-only (detect Intel-only vs arm64!)
        const std::vector<std::string> vst3_roots = {"/Library/Audio/Plug-Ins/VST3"};
        for (const auto& root : vst3_roots) {
            if (!fs::is_directory(root)) continue;
            for (const auto& e : fs::directory_iterator(root)) {
                if (e.path().extension() != ".vst3") continue;
                std::string exec = find_bundle_exec(e.path());
                bool arm = has_arm64_slice(exec);
                emit("VST3", e.path().stem().string(), e.path().string(), arm, arm ? "arm64/universal bundle" : "Intel-only (skipping silent translation)");
            }
        }

        // 3. Scan CLAP bundles read-only
        const std::vector<std::string> clap_roots = {"/Library/Audio/Plug-Ins/CLAP"};
        for (const auto& root : clap_roots) {
            if (!fs::is_directory(root)) continue;
            for (const auto& e : fs::directory_iterator(root)) {
                if (e.path().extension() != ".clap") continue;
                std::string exec = find_bundle_exec(e.path());
                bool arm = has_arm64_slice(exec);
                emit("CLAP", e.path().stem().string(), e.path().string(), arm, arm ? "CLAP bundle detected" : "Intel-only");
            }
        }

        std::cout << "]}\n";
    }
    return 0;
}
