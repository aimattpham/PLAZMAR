// Native macOS standalone shell for AETHER DAW 3.
// Launches NSApplication + optional NSWindow (1512x982) + WKWebView + loopback HTTP/SSE sync bridge
// (127.0.0.1:41937) wired directly to the SINGLE in-process C++20 native audio engine
// (CoreAudio HAL + PolySynth + MorphOrb + IntentSchema + CustomDspGraph + ProjectStore).
// ZERO WebAudio playback. Supports standalone native app, --headless daemon, and MvttGPT embedded dual-view!

#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include "app/local_bridge_server.hpp"
#include "domain/intent_schema.hpp"
#include "domain/model_registry.hpp"
#include "domain/project_store.hpp"
#include "engine/core/audio_io.hpp"
#include "engine/core/hal_macos.hpp"
#include "engine/core/meters.hpp"
#include "engine/core/recorder.hpp"
#include "engine/core/transport.hpp"
#include "engine/effects/custom_graph.hpp"
#include "engine/effects/dsp_blocks.hpp"
#include "engine/instruments/drum_pocket.hpp"
#include "engine/instruments/morph_orb.hpp"
#include "engine/instruments/poly_synth.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

std::string json_esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') continue;
        else out += c;
    }
    return out;
}

struct EngineState {
    aether::CoreAudioHal hal;
    aether::PolySynth synth;
    aether::TransportClock transport;
    aether::ChunkRecorder recorder;
    aether::SynthPatch active_patch;
    aether::MorphCorners corners;
    std::mutex mu;
    std::atomic<float> peak_l{0.0f};
    std::atomic<float> peak_r{0.0f};
    std::atomic<bool> stop_ai_flag{false};
    std::atomic<uint64_t> state_revision{1};
    int last_midi_note{53};
    std::string active_recipe_id{"pluck"};
    float morph_x{0.20f};
    float morph_y{0.20f};
    std::string session_dir;
    std::string workspace_root;
    std::string ui_dir;
    int bridge_port{41937};
    std::unique_ptr<aether::LocalBridgeServer> bridge;

    // Lock-free atomic-swapped Vocal Preview player (ZERO locks / allocs / Python on CoreAudio RT!)
    std::shared_ptr<const aether::StereoBuffer> vocal_preview_buf;
    std::atomic<size_t> vocal_playhead{0};
    std::atomic<bool> vocal_playing{false};
    std::atomic<float> vocal_gain{1.0f};

    EngineState() {
        const char* home = std::getenv("HOME");
        const char* port_env = std::getenv("AETHER_BRIDGE_PORT");
        if (port_env && *port_env) {
            int p = std::atoi(port_env);
            if (p > 1024 && p < 65535) bridge_port = p;
        }
        session_dir = std::string(home ? home : "/tmp") + "/Documents/AETHER_DAW_Sessions";
        workspace_root = "/Users/mattpham/Desktop/AI Apps/AetherDAW";
        ui_dir = workspace_root + "/app/ui";
        fs::create_directories(session_dir);
        synth.prepare(48000.0);
        active_patch = aether::find_recipe_by_id("pluck");
        synth.set_patch(active_patch);
        corners.tl = aether::find_recipe_by_id("pluck");
        corners.tr = aether::find_recipe_by_id("glass_bell");
        corners.bl = aether::find_recipe_by_id("reese");
        corners.br = aether::find_recipe_by_id("supersaw");
        transport.set_sample_rate(48000.0);
    }

    void start_audio() {
        hal.start(48000.0, 256, [this](float* out_l, float* out_r, int frames) {
            synth.render_block(out_l, out_r, frames, true);
            if (vocal_playing.load(std::memory_order_acquire)) {
                auto buf = std::atomic_load_explicit(&vocal_preview_buf, std::memory_order_acquire);
                if (buf && buf->frames() > 0) {
                    size_t pos = vocal_playhead.load(std::memory_order_relaxed);
                    const float g = vocal_gain.load(std::memory_order_relaxed);
                    const size_t total = static_cast<size_t>(buf->frames());
                    for (int i = 0; i < frames; ++i) {
                        if (pos >= total) {
                            vocal_playing.store(false, std::memory_order_release);
                            break;
                        }
                        out_l[i] += buf->left[pos] * g;
                        out_r[i] += buf->right[pos] * g;
                        ++pos;
                    }
                    vocal_playhead.store(pos, std::memory_order_relaxed);
                }
            }
            float pl = 0.0f, pr = 0.0f;
            for (int i = 0; i < frames; ++i) {
                pl = std::max(pl, std::abs(out_l[i]));
                pr = std::max(pr, std::abs(out_r[i]));
            }
            peak_l.store(pl, std::memory_order_relaxed);
            peak_r.store(pr, std::memory_order_relaxed);
            transport.advance_block(frames);
            if (recorder.is_recording()) {
                recorder.push_from_rt(out_l, out_r, frames);
            }
        });
    }

    std::string health_json(int port) {
        auto st = hal.get_stats();
        std::ostringstream oss;
        oss << "{\"ok\":true,\"app\":\"AETHER DAW 3\",\"engine\":\"cpp20_coreaudio\""
            << ",\"port\":" << port
            << ",\"sample_rate\":48000"
            << ",\"device\":\"" << json_esc(st.device_name) << "\""
            << ",\"ui_dir\":\"" << json_esc(ui_dir) << "\""
            << ",\"version\":\"3.0\""
            << ",\"revision\":" << state_revision.load(std::memory_order_relaxed)
            << "}";
        return oss.str();
    }

    std::string state_json() {
        std::lock_guard<std::mutex> lk(mu);
        std::ostringstream oss;
        oss << "{\"ok\":true"
            << ",\"revision\":" << state_revision.load(std::memory_order_relaxed)
            << ",\"active_recipe_id\":\"" << json_esc(active_recipe_id) << "\""
            << ",\"playing\":" << (transport.is_playing() ? "true" : "false")
            << ",\"deck_slot\":" << transport.active_deck_slot()
            << ",\"last_midi_note\":" << last_midi_note
            << ",\"session_dir\":\"" << json_esc(session_dir) << "\""
            << ",\"morph_xy\":{\"x\":" << morph_x << ",\"y\":" << morph_y << "}"
            << ",\"locks\":{"
            << "\"envelope\":" << (active_patch.locks.envelope ? "true" : "false")
            << ",\"filter\":" << (active_patch.locks.filter ? "true" : "false")
            << ",\"oscillator\":" << (active_patch.locks.oscillator ? "true" : "false")
            << ",\"sub\":" << (active_patch.locks.sub ? "true" : "false")
            << ",\"effects\":" << (active_patch.locks.effects ? "true" : "false")
            << "}"
            << ",\"patch\":{"
            << "\"name\":\"" << json_esc(active_patch.name) << "\""
            << ",\"cutoff_hz\":" << active_patch.cutoff_hz
            << ",\"fm_index\":" << active_patch.fm_index
            << ",\"amp_release_ms\":" << active_patch.amp_release_ms
            << ",\"width\":" << active_patch.width
            << ",\"macros\":{"
            << "\"energy\":" << active_patch.get_macro("energy")
            << ",\"snap\":" << active_patch.get_macro("snap")
            << ",\"space\":" << active_patch.get_macro("space")
            << ",\"movement\":" << active_patch.get_macro("movement")
            << "}}"
            << "}";
        return oss.str();
    }

    void broadcast_state(WKWebView* wv) {
        std::string sj = state_json();
        if (bridge) bridge->broadcast_sse("stateSync", sj);
        if (wv) {
            NSString* js = [NSString stringWithFormat:@"window.__aetherStateSync && window.__aetherStateSync(%s);", sj.c_str()];
            dispatch_async(dispatch_get_main_queue(), ^{
                [wv evaluateJavaScript:js completionHandler:nil];
            });
        }
    }
};

static std::string dispatch_aether_command(EngineState* eng, NSDictionary* msg, WKWebView* wv) {
    if (!eng || !msg) return "{\"ok\":false,\"error\":\"invalid_command\"}";
    NSString* cmd = msg[@"cmd"] ?: @"";
    bool mutated = false;
    std::string extra_json = "\"ok\":true";

    if ([cmd isEqualToString:@"noteOn"]) {
        int note = [msg[@"note"] intValue];
        float vel = msg[@"vel"] ? [msg[@"vel"] floatValue] : 0.85f;
        eng->last_midi_note = note;
        eng->synth.note_on(note, vel);
    } else if ([cmd isEqualToString:@"noteOff"]) {
        int note = [msg[@"note"] intValue];
        eng->synth.note_off(note);
    } else if ([cmd isEqualToString:@"panic"]) {
        eng->synth.panic();
        eng->vocal_playing.store(false, std::memory_order_release);
        eng->transport.pause();
        mutated = true;
    } else if ([cmd isEqualToString:@"stopAI"]) {
        eng->stop_ai_flag.store(true);
        if (eng->bridge) eng->bridge->broadcast_sse("toast", "{\"message\":\"AI stopped. Playback left untouched.\"}");
    } else if ([cmd isEqualToString:@"play"]) {
        eng->transport.play();
        mutated = true;
    } else if ([cmd isEqualToString:@"stop"]) {
        eng->transport.stop();
        eng->vocal_playing.store(false, std::memory_order_release);
        eng->synth.panic();
        mutated = true;
    } else if ([cmd isEqualToString:@"stopAudition"]) {
        eng->vocal_playing.store(false, std::memory_order_release);
    } else if ([cmd isEqualToString:@"deck"]) {
        int slot = [msg[@"slot"] intValue];
        eng->transport.queue_deck_slot(slot, aether::QuantizeSwitchMode::NextBeat);
        mutated = true;
    } else if ([cmd isEqualToString:@"setMacro"]) {
        NSString* name = msg[@"name"] ?: @"brightness";
        float val = [msg[@"value"] floatValue];
        {
            std::lock_guard<std::mutex> lk(eng->mu);
            eng->active_patch.set_macro([name UTF8String], val);
            eng->synth.set_patch(eng->active_patch);
        }
        mutated = true;
    } else if ([cmd isEqualToString:@"morphXY"]) {
        float x = [msg[@"x"] floatValue];
        float y = [msg[@"y"] floatValue];
        {
            std::lock_guard<std::mutex> lk(eng->mu);
            eng->morph_x = std::max(0.0f, std::min(1.0f, x));
            eng->morph_y = std::max(0.0f, std::min(1.0f, y));
            eng->active_patch = aether::evaluate_morph_orb(eng->corners, eng->morph_x, eng->morph_y, eng->active_patch.locks);
            eng->synth.set_patch(eng->active_patch);
        }
        mutated = true;
    } else if ([cmd isEqualToString:@"lockGroup"]) {
        NSString* group = msg[@"group"] ?: @"envelope";
        BOOL on = [msg[@"locked"] boolValue];
        {
            std::lock_guard<std::mutex> lk(eng->mu);
            if ([group isEqualToString:@"envelope"]) eng->active_patch.locks.envelope = on;
            else if ([group isEqualToString:@"filter"]) eng->active_patch.locks.filter = on;
            else if ([group isEqualToString:@"oscillator"]) eng->active_patch.locks.oscillator = on;
            else if ([group isEqualToString:@"sub"]) eng->active_patch.locks.sub = on;
            else if ([group isEqualToString:@"effects"]) eng->active_patch.locks.effects = on;
            eng->synth.set_patch(eng->active_patch);
        }
        mutated = true;
    } else if ([cmd isEqualToString:@"selectRecipe"]) {
        NSString* rid = msg[@"id"] ?: @"pluck";
        {
            std::lock_guard<std::mutex> lk(eng->mu);
            eng->active_recipe_id = [rid UTF8String];
            eng->active_patch = aether::find_recipe_by_id(eng->active_recipe_id);
            eng->synth.set_patch(eng->active_patch);
        }
        mutated = true;
    } else if ([cmd isEqualToString:@"promptSound"]) {
        NSString* prompt = msg[@"prompt"] ?: @"";
        auto cands = aether::compile_prompt_to_candidates([prompt UTF8String], &eng->active_patch, 48000.0, eng->last_midi_note, 2026u);
        if (!cands.empty()) {
            std::lock_guard<std::mutex> lk(eng->mu);
            eng->active_patch = cands[0].patch;
            eng->synth.set_patch(eng->active_patch);
        }
        std::ostringstream carr;
        carr << "[";
        for (size_t i = 0; i < cands.size(); ++i) {
            if (i) carr << ",";
            carr << "{\"label\":\"" << json_esc(cands[i].label) << "\""
                 << ",\"cutoff\":" << cands[i].patch.cutoff_hz
                 << ",\"fm\":" << cands[i].patch.fm_index
                 << ",\"rel\":" << cands[i].patch.amp_release_ms
                 << ",\"width\":" << cands[i].patch.width
                 << ",\"diff\":\"" << json_esc(cands[i].diff_summary) << "\"}";
        }
        carr << "]";
        std::string arr_str = carr.str();
        if (eng->bridge) eng->bridge->broadcast_sse("candidates", arr_str);
        if (wv) {
            NSString* js = [NSString stringWithFormat:@"window.__aetherCandidates && window.__aetherCandidates(%s);", arr_str.c_str()];
            dispatch_async(dispatch_get_main_queue(), ^{
                [wv evaluateJavaScript:js completionHandler:nil];
            });
        }
        extra_json = "\"ok\":true,\"candidates\":" + arr_str;
        mutated = true;
    } else if ([cmd isEqualToString:@"exportBundle"]) {
        std::string export_dir = eng->session_dir + "/export_latest";
        fs::create_directories(export_dir);
        auto rendered = eng->synth.render_note(eng->last_midi_note, 0.5, 0.4, 0.85f);
        aether::save_audio_file(export_dir + "/sound.wav", rendered, aether::AudioExportFormat::Wav24, true, true);
        aether::MidiTrackData mt;
        mt.name = eng->active_patch.name;
        mt.notes.push_back({eng->last_midi_note, 108, 0, 480, 0, 1.0f, false});
        aether::write_midi_type1(export_dir + "/sound.mid", {mt}, 128.0);
        std::string tmsg = "{\"message\":\"Exported WAV + MIDI to " + json_esc(export_dir) + "\"}";
        if (eng->bridge) eng->bridge->broadcast_sse("toast", tmsg);
        if (wv) {
            NSString* js = [NSString stringWithFormat:@"window.__aetherToast && window.__aetherToast('Exported WAV + MIDI to %s');", json_esc(export_dir).c_str()];
            dispatch_async(dispatch_get_main_queue(), ^{
                [wv evaluateJavaScript:js completionHandler:nil];
            });
        }
    } else if ([cmd isEqualToString:@"models"]) {
        auto entries = aether::ModelRegistry::scan_local_caches_readonly();
        std::string mjson = aether::ModelRegistry::to_json(entries);
        if (eng->bridge) eng->bridge->broadcast_sse("models", mjson);
        if (wv) {
            NSString* js = [NSString stringWithFormat:@"window.__aetherModels && window.__aetherModels(%s);", mjson.c_str()];
            dispatch_async(dispatch_get_main_queue(), ^{
                [wv evaluateJavaScript:js completionHandler:nil];
            });
        }
        extra_json = "\"ok\":true,\"models\":" + mjson;
    } else if ([cmd isEqualToString:@"auditionWav"]) {
        NSString* wavPath = msg[@"path"] ?: @"";
        BOOL keepPos = msg[@"keepPosition"] ? [msg[@"keepPosition"] boolValue] : NO;
        float gainDb = msg[@"gainDb"] ? [msg[@"gainDb"] floatValue] : 0.0f;
        float gainLin = std::pow(10.0f, gainDb / 20.0f);
        if (wavPath.length > 0) {
            std::string pathStr([wavPath UTF8String]);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                auto buf = std::make_shared<aether::StereoBuffer>();
                if (!aether::load_audio_file(pathStr, *buf, nullptr, 48000.0) || buf->frames() <= 0) return;
                eng->vocal_gain.store(gainLin, std::memory_order_relaxed);
                std::atomic_store_explicit(&eng->vocal_preview_buf, std::shared_ptr<const aether::StereoBuffer>(buf), std::memory_order_release);
                const size_t total = static_cast<size_t>(buf->frames());
                if (!keepPos || eng->vocal_playhead.load(std::memory_order_relaxed) >= total) {
                    eng->vocal_playhead.store(0, std::memory_order_relaxed);
                }
                eng->vocal_playing.store(true, std::memory_order_release);
            });
        }
    } else if ([cmd isEqualToString:@"vocalStudio"]) {
        NSString* vsCmd = msg[@"vsCmd"] ?: @"status";
        NSDictionary* payload = [msg[@"payload"] isKindOfClass:[NSDictionary class]] ? msg[@"payload"] : @{};
        NSData* jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        NSString* payloadStr = jsonData ? [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding] : @"{}";
        eng->stop_ai_flag.store(false);
        NSString* pyPath = [NSString stringWithFormat:@"%s/workers/.venv/bin/python", eng->workspace_root.c_str()];
        NSString* cliPath = [NSString stringWithFormat:@"%s/workers/vocal_studio/cli_api.py", eng->workspace_root.c_str()];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            NSTask* task = [[NSTask alloc] init];
            task.executableURL = [NSURL fileURLWithPath:pyPath];
            task.arguments = @[cliPath, @"--cmd", vsCmd, @"--payload-json", payloadStr];
            NSPipe* outPipe = [NSPipe pipe];
            task.standardOutput = outPipe;
            task.standardError = [NSPipe pipe];
            NSError* err = nil;
            if (![task launchAndReturnError:&err]) return;
            NSData* outData = [[outPipe fileHandleForReading] readDataToEndOfFile];
            [task waitUntilExit];
            if (eng->stop_ai_flag.load()) return;
            NSString* outStr = [[NSString alloc] initWithData:outData encoding:NSUTF8StringEncoding] ?: @"{\"ok\":false}";
            if (eng->bridge) {
                std::string vr = std::string("{\"vsCmd\":\"") + json_esc([vsCmd UTF8String]) + "\",\"result\":" + [outStr UTF8String] + "}";
                eng->bridge->broadcast_sse("vocalResult", vr);
            }
            if (wv) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    NSString* js = [NSString stringWithFormat:@"window.__aetherVocalResult && window.__aetherVocalResult('%@', %@);", vsCmd, outStr];
                    [wv evaluateJavaScript:js completionHandler:nil];
                });
            }
        });
    } else {
        return "{\"ok\":false,\"error\":\"unknown_command\"}";
    }

    if (mutated) {
        eng->state_revision.fetch_add(1, std::memory_order_relaxed);
        eng->broadcast_state(wv);
    }
    return "{" + extra_json + ",\"revision\":" + std::to_string(eng->state_revision.load(std::memory_order_relaxed)) + "}";
}

} // namespace

@interface AetherAppDelegate : NSObject <NSApplicationDelegate, WKScriptMessageHandler>
@property (strong) NSWindow* window;
@property (strong) WKWebView* webView;
@property (assign) EngineState* engine;
@property (strong) NSTimer* meterTimer;
@end

@implementation AetherAppDelegate

- (void)ensureWindowVisible {
    if (!self.window) return;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;
    NSArray<NSString*>* args = [[NSProcessInfo processInfo] arguments];
    BOOL smokeMode = [args containsObject:@"--smoke"];
    BOOL headlessMode = [args containsObject:@"--headless"];

    self.engine = new EngineState();
    self.engine->start_audio();

    if (smokeMode) {
        auto cands = aether::compile_prompt_to_candidates("tight dark pluck, short tail, wider above the bass", nullptr, 48000.0, 53, 2026u);
        BOOL ok = (!self.engine->transport.is_playing() && cands.size() == 4 && cands[0].constraints_ok);
        fprintf(stdout, "{\"ok\":%s,\"smoke\":true,\"autoplay\":false,\"candidates\":%zu,\"device\":\"%s\"}\n",
                ok ? "true" : "false", cands.size(), self.engine->hal.get_stats().device_name.c_str());
        self.engine->hal.stop();
        delete self.engine;
        self.engine = nullptr;
        exit(ok ? 0 : 1);
    }

    // Create native window lazily or hidden in headless mode so POST /api/window/focus can pop it out!
    NSRect frame = NSMakeRect(0, 0, 1512, 982);
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                       NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    [self.window setTitle:@"AETHER DAW 3 — MVTT PHVM (Native C++20 Engine)"];
    [self.window setBackgroundColor:[NSColor colorWithRed:0.035 green:0.035 blue:0.043 alpha:1.0]];
    [self.window setMinSize:NSMakeSize(1024, 680)];
    [self.window center];

    WKWebViewConfiguration* config = [[WKWebViewConfiguration alloc] init];
    [config.userContentController addScriptMessageHandler:self name:@"aether"];

    self.webView = [[WKWebView alloc] initWithFrame:[[self.window contentView] bounds] configuration:config];
    [self.webView setAutoresizingMask:(NSViewWidthSizable | NSViewHeightSizable)];
    [self.webView setValue:@NO forKey:@"drawsBackground"];
    [[self.window contentView] addSubview:self.webView];

    // Start loopback HTTP + SSE dual-view live sync bridge (127.0.0.1:41937)
    EngineState* eng = self.engine;
    AetherAppDelegate* weakSelf = self;
    eng->bridge = std::make_unique<aether::LocalBridgeServer>(eng->ui_dir, eng->bridge_port);
    eng->bridge->set_callbacks(
        [eng](int port) { return eng->health_json(port); },
        [eng]() { return eng->state_json(); },
        [eng, weakSelf](const std::string& json_body) -> std::string {
            NSData* data = [NSData dataWithBytes:json_body.data() length:json_body.size()];
            NSError* err = nil;
            id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
            if (err || ![obj isKindOfClass:[NSDictionary class]]) {
                return "{\"ok\":false,\"error\":\"invalid_json\"}";
            }
            return dispatch_aether_command(eng, (NSDictionary*)obj, weakSelf.webView);
        },
        [weakSelf]() {
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf ensureWindowVisible];
            });
        }
    );
    BOOL bridgeOk = eng->bridge->start();

    if (bridgeOk) {
        NSString* urlStr = [NSString stringWithFormat:@"http://127.0.0.1:%d/ui/index.html", eng->bridge_port];
        [self.webView loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:urlStr]]];
    } else {
        NSString* htmlPath = [[NSBundle mainBundle] pathForResource:@"index" ofType:@"html" inDirectory:@"ui"];
        if (htmlPath) {
            NSURL* fileUrl = [NSURL fileURLWithPath:htmlPath];
            [self.webView loadFileURL:fileUrl allowingReadAccessToURL:[fileUrl URLByDeletingLastPathComponent]];
        }
    }

    // Decimated 25 Hz meter push (WKWebView + SSE clients)
    self.meterTimer = [NSTimer scheduledTimerWithTimeInterval:0.04
                                                       target:self
                                                     selector:@selector(pushTelemetry)
                                                     userInfo:nil
                                                      repeats:YES];

    if (!headlessMode) {
        [self ensureWindowVisible];
    } else {
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    }
}

- (void)pushTelemetry {
    if (!self.engine) return;
    auto st = self.engine->hal.get_stats();
    float pl = self.engine->peak_l.load(std::memory_order_relaxed);
    float pr = self.engine->peak_r.load(std::memory_order_relaxed);
    BOOL playing = self.engine->transport.is_playing();
    NSString* jsonPayload = [NSString stringWithFormat:
        @"{\"peakL\":%.4f,\"peakR\":%.4f,\"playing\":%s,\"voices\":%d,\"blockMs\":%.3f,\"avgMs\":%.4f,\"xruns\":%llu,\"deck\":%d,\"device\":\"%s\"}",
        pl, pr, playing ? "true" : "false", self.engine->synth.active_voice_count(),
        st.block_period_ms, st.software_render_avg_ms, (unsigned long long)st.xruns,
        self.engine->transport.active_deck_slot(), json_esc(st.device_name).c_str()];

    if (self.engine->bridge) {
        self.engine->bridge->broadcast_sse("telemetry", [jsonPayload UTF8String]);
    }
    if (self.webView) {
        NSString* js = [NSString stringWithFormat:@"window.__aetherTelemetry && window.__aetherTelemetry(%@);", jsonPayload];
        [self.webView evaluateJavaScript:js completionHandler:nil];
    }
}

- (void)userContentController:(WKUserContentController*)controller didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)controller;
    if (![message.body isKindOfClass:[NSDictionary class]] || !self.engine) return;
    dispatch_aether_command(self.engine, (NSDictionary*)message.body, self.webView);
}

- (void)applicationWillTerminate:(NSNotification*)notification {
    (void)notification;
    if (self.meterTimer) [self.meterTimer invalidate];
    if (self.engine) {
        if (self.engine->bridge) self.engine->bridge->stop();
        self.engine->hal.stop();
        delete self.engine;
        self.engine = nullptr;
    }
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return NO; // Keep headless bridge alive if user closes popped-out window? Only quit on Cmd+Q.
}

@end

int main(int argc, const char* argv[]) {
    (void)argc; (void)argv;
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        AetherAppDelegate* delegate = [[AetherAppDelegate alloc] init];
        [app setDelegate:delegate];
        [app run];
    }
    return 0;
}
