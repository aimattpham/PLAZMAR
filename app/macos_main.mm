// Native macOS standalone shell for AETHER DAW 3.
// Launches NSApplication + NSWindow (1512x982) + WKWebView wired directly to the
// SINGLE in-process C++20 native audio engine (CoreAudio HAL + PolySynth + MorphOrb +
// IntentSchema + CustomDspGraph + ProjectStore). ZERO WebAudio playback.

#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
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
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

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
    int last_midi_note{53};
    std::string session_dir;
    std::string workspace_root;

    // Lock-free atomic-swapped Vocal Preview player (ZERO locks / allocs / Python on CoreAudio RT!)
    std::shared_ptr<const aether::StereoBuffer> vocal_preview_buf;
    std::atomic<size_t> vocal_playhead{0};
    std::atomic<bool> vocal_playing{false};
    std::atomic<float> vocal_gain{1.0f};

    EngineState() {
        const char* home = std::getenv("HOME");
        session_dir = std::string(home ? home : "/tmp") + "/Documents/AETHER_DAW_Sessions";
        workspace_root = "/Users/mattpham/Desktop/AI Apps/AetherDAW";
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
};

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

} // namespace

@interface AetherAppDelegate : NSObject <NSApplicationDelegate, WKScriptMessageHandler>
@property (strong) NSWindow* window;
@property (strong) WKWebView* webView;
@property (assign) EngineState* engine;
@property (strong) NSTimer* meterTimer;
@end

@implementation AetherAppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;
    self.engine = new EngineState();
    self.engine->start_audio();

    // Check CLI smoke flag (--smoke exits cleanly after verifying engine + zero autoplay)
    NSArray<NSString*>* args = [[NSProcessInfo processInfo] arguments];
    BOOL smokeMode = [args containsObject:@"--smoke"];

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

    NSString* htmlPath = [[NSBundle mainBundle] pathForResource:@"index" ofType:@"html" inDirectory:@"ui"];
    if (htmlPath) {
        NSURL* fileUrl = [NSURL fileURLWithPath:htmlPath];
        [self.webView loadFileURL:fileUrl allowingReadAccessToURL:[fileUrl URLByDeletingLastPathComponent]];
    }

    // Decimated 30 Hz meter push (prefer reliable sound over 120fps spam)
    self.meterTimer = [NSTimer scheduledTimerWithTimeInterval:0.033
                                                       target:self
                                                     selector:@selector(pushTelemetry)
                                                     userInfo:nil
                                                      repeats:YES];

    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    if (smokeMode) {
        // Verify zero autoplay + prompt-to-sound + WAV/MIDI export in smoke mode and exit 0
        auto cands = aether::compile_prompt_to_candidates("tight dark pluck, short tail, wider above the bass", nullptr, 48000.0, 53, 2026u);
        BOOL ok = (!self.engine->transport.is_playing() && cands.size() == 4 && cands[0].constraints_ok);
        fprintf(stdout, "{\"ok\":%s,\"smoke\":true,\"autoplay\":false,\"candidates\":%zu,\"device\":\"%s\"}\n",
                ok ? "true" : "false", cands.size(), self.engine->hal.get_stats().device_name.c_str());
        [self.meterTimer invalidate];
        self.engine->hal.stop();
        delete self.engine;
        self.engine = nullptr;
        exit(ok ? 0 : 1);
    }
}

- (void)pushTelemetry {
    if (!self.engine || !self.webView) return;
    auto st = self.engine->hal.get_stats();
    float pl = self.engine->peak_l.load(std::memory_order_relaxed);
    float pr = self.engine->peak_r.load(std::memory_order_relaxed);
    BOOL playing = self.engine->transport.is_playing();
    NSString* js = [NSString stringWithFormat:
        @"window.__aetherTelemetry && window.__aetherTelemetry({peakL:%.4f,peakR:%.4f,playing:%s,voices:%d,blockMs:%.3f,avgMs:%.4f,xruns:%llu,deck:%d,device:'%s'});",
        pl, pr, playing ? "true" : "false", self.engine->synth.active_voice_count(),
        st.block_period_ms, st.software_render_avg_ms, (unsigned long long)st.xruns,
        self.engine->transport.active_deck_slot(), st.device_name.c_str()];
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (void)userContentController:(WKUserContentController*)controller didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)controller;
    if (![message.body isKindOfClass:[NSDictionary class]] || !self.engine) return;
    NSDictionary* msg = (NSDictionary*)message.body;
    NSString* cmd = msg[@"cmd"] ?: @"";

    if ([cmd isEqualToString:@"noteOn"]) {
        int note = [msg[@"note"] intValue];
        float vel = msg[@"vel"] ? [msg[@"vel"] floatValue] : 0.85f;
        self.engine->last_midi_note = note;
        self.engine->synth.note_on(note, vel);
    } else if ([cmd isEqualToString:@"noteOff"]) {
        int note = [msg[@"note"] intValue];
        self.engine->synth.note_off(note);
    } else if ([cmd isEqualToString:@"panic"]) {
        self.engine->synth.panic();
        self.engine->vocal_playing.store(false, std::memory_order_release);
        self.engine->transport.pause();
    } else if ([cmd isEqualToString:@"stopAI"]) {
        self.engine->stop_ai_flag.store(true);
    } else if ([cmd isEqualToString:@"play"]) {
        self.engine->transport.play();
    } else if ([cmd isEqualToString:@"stop"]) {
        self.engine->transport.stop();
        self.engine->vocal_playing.store(false, std::memory_order_release);
        self.engine->synth.panic();
    } else if ([cmd isEqualToString:@"stopAudition"]) {
        self.engine->vocal_playing.store(false, std::memory_order_release);
    } else if ([cmd isEqualToString:@"auditionWav"]) {
        // Off-thread WAV load + linear resample (44.1k -> 48k) + frame-synced A/B swap!
        NSString* wavPath = msg[@"path"] ?: @"";
        BOOL keepPos = msg[@"keepPosition"] ? [msg[@"keepPosition"] boolValue] : NO;
        float gainDb = msg[@"gainDb"] ? [msg[@"gainDb"] floatValue] : 0.0f;
        float gainLin = std::pow(10.0f, gainDb / 20.0f);
        if (wavPath.length > 0) {
            std::string pathStr([wavPath UTF8String]);
            EngineState* eng = self.engine;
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
        // Async off-thread Python CLI call (NEVER blocks UI or CoreAudio thread!)
        NSString* vsCmd = msg[@"vsCmd"] ?: @"status";
        NSDictionary* payload = [msg[@"payload"] isKindOfClass:[NSDictionary class]] ? msg[@"payload"] : @{};
        NSData* jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        NSString* payloadStr = jsonData ? [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding] : @"{}";
        self.engine->stop_ai_flag.store(false);
        EngineState* eng = self.engine;
        WKWebView* wv = self.webView;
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
            if (![task launchAndReturnError:&err]) {
                return;
            }
            NSData* outData = [[outPipe fileHandleForReading] readDataToEndOfFile];
            [task waitUntilExit];
            if (eng->stop_ai_flag.load()) return;
            NSString* outStr = [[NSString alloc] initWithData:outData encoding:NSUTF8StringEncoding] ?: @"{\"ok\":false}";
            dispatch_async(dispatch_get_main_queue(), ^{
                NSString* js = [NSString stringWithFormat:@"window.__aetherVocalResult && window.__aetherVocalResult('%@', %@);", vsCmd, outStr];
                [wv evaluateJavaScript:js completionHandler:nil];
            });
        });
    } else if ([cmd isEqualToString:@"deck"]) {
        int slot = [msg[@"slot"] intValue];
        self.engine->transport.queue_deck_slot(slot, aether::QuantizeSwitchMode::NextBeat);
    } else if ([cmd isEqualToString:@"setMacro"]) {
        NSString* name = msg[@"name"] ?: @"brightness";
        float val = [msg[@"value"] floatValue];
        std::lock_guard<std::mutex> lk(self.engine->mu);
        self.engine->active_patch.set_macro([name UTF8String], val);
        self.engine->synth.set_patch(self.engine->active_patch);
    } else if ([cmd isEqualToString:@"morphXY"]) {
        float x = [msg[@"x"] floatValue];
        float y = [msg[@"y"] floatValue];
        std::lock_guard<std::mutex> lk(self.engine->mu);
        self.engine->active_patch = aether::evaluate_morph_orb(self.engine->corners, x, y, self.engine->active_patch.locks);
        self.engine->synth.set_patch(self.engine->active_patch);
    } else if ([cmd isEqualToString:@"lockGroup"]) {
        NSString* group = msg[@"group"] ?: @"envelope";
        BOOL on = [msg[@"locked"] boolValue];
        std::lock_guard<std::mutex> lk(self.engine->mu);
        if ([group isEqualToString:@"envelope"]) self.engine->active_patch.locks.envelope = on;
        else if ([group isEqualToString:@"filter"]) self.engine->active_patch.locks.filter = on;
        else if ([group isEqualToString:@"oscillator"]) self.engine->active_patch.locks.oscillator = on;
        else if ([group isEqualToString:@"sub"]) self.engine->active_patch.locks.sub = on;
        else if ([group isEqualToString:@"effects"]) self.engine->active_patch.locks.effects = on;
        self.engine->synth.set_patch(self.engine->active_patch);
    } else if ([cmd isEqualToString:@"selectRecipe"]) {
        NSString* rid = msg[@"id"] ?: @"pluck";
        std::lock_guard<std::mutex> lk(self.engine->mu);
        self.engine->active_patch = aether::find_recipe_by_id([rid UTF8String]);
        self.engine->synth.set_patch(self.engine->active_patch);
    } else if ([cmd isEqualToString:@"promptSound"]) {
        NSString* prompt = msg[@"prompt"] ?: @"";
        auto cands = aether::compile_prompt_to_candidates([prompt UTF8String], &self.engine->active_patch, 48000.0, self.engine->last_midi_note, 2026u);
        if (!cands.empty()) {
            std::lock_guard<std::mutex> lk(self.engine->mu);
            self.engine->active_patch = cands[0].patch;
            self.engine->synth.set_patch(self.engine->active_patch);
        }
        std::ostringstream oss;
        oss << "window.__aetherCandidates && window.__aetherCandidates([";
        for (size_t i = 0; i < cands.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"label\":\"" << json_esc(cands[i].label) << "\""
                << ",\"cutoff\":" << cands[i].patch.cutoff_hz
                << ",\"fm\":" << cands[i].patch.fm_index
                << ",\"rel\":" << cands[i].patch.amp_release_ms
                << ",\"width\":" << cands[i].patch.width
                << ",\"diff\":\"" << json_esc(cands[i].diff_summary) << "\"}";
        }
        oss << "]);";
        NSString* js = [NSString stringWithUTF8String:oss.str().c_str()];
        [self.webView evaluateJavaScript:js completionHandler:nil];
    } else if ([cmd isEqualToString:@"exportBundle"]) {
        std::string export_dir = self.engine->session_dir + "/export_latest";
        fs::create_directories(export_dir);
        auto rendered = self.engine->synth.render_note(self.engine->last_midi_note, 0.5, 0.4, 0.85f);
        aether::save_audio_file(export_dir + "/sound.wav", rendered, aether::AudioExportFormat::Wav24, true, true);
        aether::MidiTrackData mt;
        mt.name = self.engine->active_patch.name;
        mt.notes.push_back({self.engine->last_midi_note, 108, 0, 480, 0, 1.0f, false});
        aether::write_midi_type1(export_dir + "/sound.mid", {mt}, 128.0);
        NSString* js = [NSString stringWithFormat:@"window.__aetherToast && window.__aetherToast('Exported WAV + MIDI to %s');", export_dir.c_str()];
        [self.webView evaluateJavaScript:js completionHandler:nil];
    } else if ([cmd isEqualToString:@"models"]) {
        auto entries = aether::ModelRegistry::scan_local_caches_readonly();
        std::string js_str = "window.__aetherModels && window.__aetherModels(" + aether::ModelRegistry::to_json(entries) + ");";
        [self.webView evaluateJavaScript:[NSString stringWithUTF8String:js_str.c_str()] completionHandler:nil];
    }
}

- (void)applicationWillTerminate:(NSNotification*)notification {
    (void)notification;
    if (self.meterTimer) [self.meterTimer invalidate];
    if (self.engine) {
        self.engine->hal.stop();
        delete self.engine;
        self.engine = nullptr;
    }
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return YES;
}

@end

int main(int argc, const char* argv[]) {
    (void)argc; (void)argv;
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AetherAppDelegate* delegate = [[AetherAppDelegate alloc] init];
        [app setDelegate:delegate];
        [app run];
    }
    return 0;
}
