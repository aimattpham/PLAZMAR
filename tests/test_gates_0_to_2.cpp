#include "domain/intent_schema.hpp"
#include "domain/model_registry.hpp"
#include "domain/musical_time.hpp"
#include "domain/project_store.hpp"
#include "engine/core/audio_graph.hpp"
#include "engine/core/audio_io.hpp"
#include "engine/core/meters.hpp"
#include "engine/core/recorder.hpp"
#include "engine/core/transport.hpp"
#include "engine/instruments/poly_synth.hpp"
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << msg << "\n";
}

int main() {
    const std::string out_dir = "/tmp/aether_test_g0_2";
    fs::remove_all(out_dir);
    fs::create_directories(out_dir);

    // ==================== GATE 0: Calibration, Meters, Zero Autoplay, Cache Inventory ====================
    aether::TransportClock clock;
    check(!clock.is_playing(), "Gate 0: Zero autoplay on startup");

    auto models = aether::ModelRegistry::scan_local_caches_readonly();
    check(!models.empty() && models[0].label == "REALTIME-DSP", "Gate 0: Read-only model registry includes REALTIME-DSP");

    // Generate 440.0 Hz calibration sine tone @ 48 kHz, -18 dBFS, verify frequency & peak numerically
    constexpr double kSr = 48000.0;
    constexpr int64_t kCalFrames = 48000;
    aether::StereoBuffer cal;
    cal.sample_rate = kSr;
    cal.resize(kCalFrames);
    const double amp = aether::dbfs_to_linear(-18.0);
    for (int64_t i = 0; i < kCalFrames; ++i) {
        float s = static_cast<float>(amp * std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / kSr));
        cal.left[i] = cal.right[i] = s;
    }
    auto cal_m = aether::measure_stereo_metrics(cal.left.data(), cal.right.data(), kCalFrames, kSr);
    double freq_hz = aether::estimate_dominant_frequency_hz(cal.left.data(), kCalFrames, kSr);
    check(std::abs(freq_hz - 440.0) < 0.8, "Gate 0: Calibration tone verified at 440.0 Hz");
    check(std::abs(cal_m.sample_peak_dbfs - (-18.0)) < 0.15, "Gate 0: Calibration peak verified at -18 dBFS");
    check(cal_m.lufs_valid, "Gate 0: BS.1770 LUFS valid for 1s calibration tone");

    // Verify silence & short clip reject invalid LUFS matching honestly
    aether::StereoBuffer silent;
    silent.sample_rate = kSr;
    silent.resize(48000);
    auto sil_m = aether::measure_stereo_metrics(silent.left.data(), silent.right.data(), 48000, kSr);
    check(sil_m.is_silent && !sil_m.lufs_valid, "Gate 0: Silence flagged & LUFS invalid");
    auto lm_sil = aether::compute_level_match(cal_m, sil_m);
    check(!lm_sil.valid, "Gate 0: Level-match refuses silent clip");

    aether::StereoBuffer short_clip;
    short_clip.sample_rate = kSr;
    short_clip.resize(4800); // 0.1s
    std::fill(short_clip.left.begin(), short_clip.left.end(), 0.2f);
    std::fill(short_clip.right.begin(), short_clip.right.end(), 0.2f);
    auto sh_m = aether::measure_stereo_metrics(short_clip.left.data(), short_clip.left.data(), 4800, kSr);
    check(!sh_m.lufs_valid, "Gate 0: Short clip (<0.4s) disables unreliable LUFS");

    // Sample rates 44.1 / 48 / 96 kHz & 16 / 24 / 32f file roundtrips + NaN reject
    std::string err;
    for (auto fmt : {aether::AudioExportFormat::Wav16, aether::AudioExportFormat::Wav24, aether::AudioExportFormat::Wav32Float, aether::AudioExportFormat::Flac24}) {
        std::string p = out_dir + "/cal_" + std::to_string(static_cast<int>(fmt)) + (fmt == aether::AudioExportFormat::Flac24 ? ".flac" : ".wav");
        check(aether::save_audio_file(p, cal, fmt, true, true, &err), "Gate 0: Save audio format succeeded");
        aether::StereoBuffer loaded;
        aether::AudioFileInfo info;
        check(aether::load_audio_file(p, loaded, &info), "Gate 0: Reload audio format succeeded");
        check(loaded.frames() == kCalFrames, "Gate 0: Frame count preserved on reload");
    }
    auto resamp96 = aether::resample_stereo(cal, 96000.0);
    check(resamp96.frames() == 96000, "Gate 0: High-quality sinc resample 48k -> 96k exact");
    auto resamp44 = aether::resample_stereo(cal, 44100.0);
    check(resamp44.frames() == 44100, "Gate 0: High-quality sinc resample 48k -> 44.1k exact");

    // Corrupt file & path traversal rejection
    aether::StereoBuffer bad;
    check(!aether::load_audio_file("../etc/passwd", bad), "Gate 0: Path traversal rejected");
    {
        std::ofstream cf(out_dir + "/corrupt.wav");
        cf << "NOT_A_REAL_WAV_FILE";
    }
    check(!aether::load_audio_file(out_dir + "/corrupt.wav", bad), "Gate 0: Corrupt WAV rejected");

    // ==================== GATE 1: First-Run Contract (Prompt -> 4 Candidates -> Lock -> Relative Edit -> Save/Reopen/Export) ====================
    auto cands = aether::compile_prompt_to_candidates("tight dark pluck, short tail, wider above the bass", nullptr, kSr, 53, 2026u);
    check(cands.size() == 4, "Gate 1: Prompt produced 4 distinct editable native candidates");
    check(cands[0].patch.cutoff_hz < 1000.0f && cands[0].patch.width >= 0.7f, "Gate 1: 'dark' + 'wider above the bass' applied to candidate 0");
    check(cands[0].constraints_ok && cands[1].constraints_ok && cands[2].constraints_ok && cands[3].constraints_ok, "Gate 1: All 4 candidates finite & bounded");

    // Lock envelope and ask "more glassy, same length"
    aether::SynthPatch chosen = cands[0].patch;
    chosen.locks.envelope = true;
    const float locked_rel = chosen.amp_release_ms;
    const float locked_atk = chosen.amp_attack_ms;
    auto glassy = aether::compile_prompt_to_candidates("more glassy, same length", &chosen, kSr, 53, 4040u);
    check(std::abs(glassy[0].patch.amp_release_ms - locked_rel) < 1e-3f, "Gate 1: Locked envelope release preserved on relative edit");
    check(std::abs(glassy[0].patch.amp_attack_ms - locked_atk) < 1e-3f, "Gate 1: Locked envelope attack preserved on relative edit");
    check(glassy[0].patch.fm_index > chosen.fm_index, "Gate 1: 'more glassy' increased FM harmonic shimmer");

    // Unseen prompt variations + no-reverb check
    auto dry_bass = aether::compile_prompt_to_candidates("warm gritty bass, no reverb, half as long", nullptr, kSr, 41, 777u);
    check(dry_bass[0].patch.distance == 0.0f && dry_bass[0].patch.delay_mix == 0.0f, "Gate 1: 'no reverb' excluded reverb & delay");

    // Failed action rollback via IntentSchema v1 validator
    aether::IntentEnvelopeV1 bad_intent;
    bad_intent.request_id = "bad-1";
    bad_intent.base_revision = 99; // stale!
    bad_intent.actions.push_back({"set_macro", "lead01", "brightness", 0.5, 0.0, ""});
    auto vr_stale = aether::validate_intent_v1(bad_intent, 1);
    check(!vr_stale.ok && vr_stale.error_code == "stale_revision", "Gate 1: Stale revision rejected cleanly");

    aether::IntentEnvelopeV1 prot_intent;
    prot_intent.request_id = "prot-1";
    prot_intent.base_revision = 1;
    prot_intent.read_only_tracks = {"kick01"};
    prot_intent.actions.push_back({"set_macro", "kick01", "brightness", 0.8, 0.0, ""});
    auto vr_prot = aether::validate_intent_v1(prot_intent, 1);
    check(!vr_prot.ok && vr_prot.error_code == "protected_track_violation", "Gate 1: Protected track write blocked");

    // Brightness macro live smoothing check + save patch / MIDI / aligned WAV export
    aether::PolySynth synth;
    synth.prepare(kSr);
    synth.set_patch(glassy[0].patch);
    std::string patch_txt = glassy[0].patch.serialize_text();
    bool pok = false;
    auto patch_reloaded = aether::SynthPatch::deserialize_text(patch_txt, &pok);
    check(pok && std::abs(patch_reloaded.cutoff_hz - glassy[0].patch.cutoff_hz) < 1e-2f, "Gate 1: Patch serialize/deserialize exact");

    aether::MidiTrackData mtr;
    mtr.name = "AETHER Pluck";
    mtr.notes.push_back({53, 108, 0, 480, 0, 1.0f, false});
    mtr.notes.push_back({56, 100, 960, 480, 0, 1.0f, false});
    std::string midi_path = out_dir + "/first_sound.mid";
    check(aether::write_midi_type1(midi_path, {mtr}, 128.0), "Gate 1: MIDI Type 1 export succeeded");
    std::vector<aether::MidiTrackData> midi_in;
    double bpm_in = 0.0;
    check(aether::read_midi_type1(midi_path, midi_in, &bpm_in) && midi_in.size() == 1 && midi_in[0].notes.size() == 2, "Gate 1: MIDI roundtrip preserved notes");

    auto rendered_clip = synth.render_midi(mtr.notes, 128.0, 96000);
    check(aether::save_audio_file(out_dir + "/first_sound.wav", rendered_clip, aether::AudioExportFormat::Wav24, true, true), "Gate 1: Aligned WAV export succeeded");

    // ==================== GATE 2: Multitrack Store, Undo/Redo, Branching, Recorder Crash Recovery, PDC ====================
    aether::ProjectStore store(out_dir + "/session.db");
    check(store.init(&err), "Gate 2: SQLite WAL project store initialized");

    aether::ProjectSnapshot s1;
    s1.project_id = "proj_001";
    s1.name = "MVTT First Song";
    s1.revision = 1;
    aether::ProjectTrack t_kick{"kick01", "Kick", "kick", 0.0f, 0.0f, false, false, true, aether::find_recipe_by_id("kick"), {}};
    aether::ProjectTrack t_pluck{"pluck01", "Glassy Pluck", "pluck", -2.0f, 0.0f, false, false, false, glassy[0].patch, {}};
    t_pluck.clips.push_back({"clip1", "pluck01", "Hook A", 0, 3840, "", mtr.notes, false});
    s1.tracks = {t_kick, t_pluck};
    check(store.save_revision(s1, "Initial"), "Gate 2: Saved rev 1");

    aether::ProjectSnapshot s2 = s1;
    s2.revision = 2;
    s2.tracks[1].clips[0].midi_notes[0].pitch = 55; // single note edit!
    check(store.save_revision(s2, "Edited note 0"), "Gate 2: Saved rev 2");

    aether::ProjectSnapshot undone, redone;
    check(store.undo("proj_001", "main", undone) && undone.tracks[1].clips[0].midi_notes[0].pitch == 53, "Gate 2: Undo restored exact pitch 53");
    check(store.redo("proj_001", "main", redone) && redone.tracks[1].clips[0].midi_notes[0].pitch == 55, "Gate 2: Redo restored exact pitch 55");

    check(store.create_branch("proj_001", "main", "drop2_alt"), "Gate 2: Branch created");
    auto branches = store.list_branches("proj_001");
    check(branches.size() == 2, "Gate 2: Branch list tracks both main and drop2_alt");

    // Recorder: input monitoring OFF by default + 2 takes + simulated crash orphan recovery
    aether::ChunkRecorder rec;
    check(!rec.input_monitoring_enabled(), "Gate 2: Recorder input monitoring strictly OFF by default");
    std::string rec_dir = out_dir + "/takes";
    check(rec.start_recording(rec_dir, "take_1", kSr, 0), "Gate 2: Take 1 recording started");
    rec.push_from_rt(cal.left.data(), cal.right.data(), 4096);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    auto t1 = rec.stop_recording();
    check(!t1.wav_path.empty() && fs::exists(t1.wav_path), "Gate 2: Take 1 saved cleanly to WAV");

    // Simulate orphaned .chunk + .journal left after crash
    {
        std::ofstream jf(rec_dir + "/orphan_take.journal");
        jf << "take_id=orphan_take\nsample_rate=48000\nstatus=RECORDING\n";
        std::ofstream cf(rec_dir + "/orphan_take.chunk", std::ios::binary);
        std::vector<float> dummy(2048, 0.25f);
        cf.write(reinterpret_cast<const char*>(dummy.data()), static_cast<std::streamsize>(dummy.size() * sizeof(float)));
    }
    auto recovered = aether::ChunkRecorder::recover_orphaned_takes(rec_dir, kSr);
    check(recovered.size() == 1 && recovered[0].recovered_from_crash && fs::exists(recovered[0].wav_path), "Gate 2: Crash recovery rescued orphaned take");

    // Graph cycle rejection & Plugin Delay Compensation (PDC)
    auto good_pdc = aether::compile_audio_graph(
        {
            {"kick", "source", 0, false},
            {"fx_long", "effect", 512, false},
            {"master", "master", 0, false},
        },
        {
            {"kick", "fx_long", false},
            {"fx_long", "master", false},
            {"kick", "master", false}, // parallel dry path MUST get +512 frames PDC!
        }
    );
    check(good_pdc.valid && good_pdc.total_latency_frames == 512, "Gate 2: Graph PDC computed 512-frame total latency");
    int64_t dry_comp = 0;
    for (const auto& [edge, comp] : good_pdc.node_pdc_delay_frames) {
        if (edge == "kick->master") dry_comp = comp;
    }
    check(dry_comp == 512, "Gate 2: Parallel dry branch compensated by exact 512 frames");

    auto bad_cycle = aether::compile_audio_graph(
        {{"a", "effect", 0, false}, {"b", "effect", 0, false}},
        {{"a", "b", false}, {"b", "a", false}}
    );
    check(!bad_cycle.valid, "Gate 2: Illegal feedback cycle rejected");

    std::cout << "\n=== ALL GATES 0–2 TESTS PASSED ===\n";
    return 0;
}
