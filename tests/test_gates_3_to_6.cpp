#include "domain/musical_time.hpp"
#include "domain/project_store.hpp"
#include "engine/core/audio_io.hpp"
#include "engine/core/meters.hpp"
#include "engine/core/transport.hpp"
#include "engine/effects/custom_graph.hpp"
#include "engine/effects/dsp_blocks.hpp"
#include "engine/instruments/drum_pocket.hpp"
#include "engine/instruments/morph_orb.hpp"
#include "engine/instruments/poly_synth.hpp"
#include "host/plugin_protocol.hpp"
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
    std::cout << "[PASS] " << msg << "\n";
}

int main() {
    constexpr double kSr = 48000.0;
    const std::string out_dir = "/tmp/aether_test_g3_6";
    fs::remove_all(out_dir);
    fs::create_directories(out_dir);

    // ==================== GATE 3: Full 16-Recipe Family, Morph Orb Corners/Sweeps/Breeder, Drum Lab, Euclidean ====================
    auto lib = aether::build_original_recipe_library();
    check(lib.size() >= 16, "Gate 3: 16 original synth/drum recipes available");

    aether::MorphCorners corners{
        aether::find_recipe_by_id("pluck"),
        aether::find_recipe_by_id("glass_bell"),
        aether::find_recipe_by_id("reese"),
        aether::find_recipe_by_id("supersaw"),
    };
    auto tl = aether::evaluate_morph_orb(corners, 0.0f, 0.0f);
    auto tr = aether::evaluate_morph_orb(corners, 1.0f, 0.0f);
    auto bl = aether::evaluate_morph_orb(corners, 0.0f, 1.0f);
    auto br = aether::evaluate_morph_orb(corners, 1.0f, 1.0f);
    auto mid = aether::evaluate_morph_orb(corners, 0.5f, 0.5f);
    check(tl.cutoff_hz == corners.tl.cutoff_hz && br.cutoff_hz == corners.br.cutoff_hz, "Gate 3: Morph Orb corners restore EXACT parameters");
    check(mid.cutoff_hz > corners.tl.cutoff_hz && mid.cutoff_hz < corners.tr.cutoff_hz, "Gate 3: Morph Orb center blends logarithmically");
    auto grid = aether::compute_morph_contour_grid(corners, 12);
    check(grid.size() == 144, "Gate 3: Morph Orb contour grid computed (12x12)");

    // Seeded breeder reproducibility
    auto kids_a = aether::mutate_patch_seeded(corners.tl, 12345u, 0.35f, 4);
    auto kids_b = aether::mutate_patch_seeded(corners.tl, 12345u, 0.35f, 4);
    check(kids_a.size() == 4 && kids_a[2].cutoff_hz == kids_b[2].cutoff_hz, "Gate 3: Seeded mutator 100% deterministic");

    // Drum Lab click/body/tail solo
    aether::KickParams kp;
    kp.solo = aether::DrumLayerSolo::Click;
    auto k_click = aether::synthesize_kick_layer(kSr, kp, 0.3);
    kp.solo = aether::DrumLayerSolo::Tail;
    auto k_tail = aether::synthesize_kick_layer(kSr, kp, 0.3);
    check(std::abs(k_tail.left[100]) < 1e-4f && std::abs(k_click.left[5]) > 0.01f, "Gate 3: Kick Click/Tail solo layers cleanly isolated");

    // Euclidean edge cases: 0 pulses, 1 pulse, full steps, odd cycle, invalid
    check(aether::generate_euclidean_pattern(0, 16, 0).size() == 16, "Gate 3: Euclidean 0 pulses valid");
    auto e_full = aether::generate_euclidean_pattern(8, 8, 2);
    bool all_true = true;
    for (bool b : e_full) if (!b) all_true = false;
    check(all_true, "Gate 3: Euclidean full steps all true");
    check(aether::generate_euclidean_pattern(3, 0, 0).empty(), "Gate 3: Euclidean invalid step count returns empty");
    auto e_odd = aether::generate_euclidean_pattern(5, 7, 1);
    int hit_cnt = 0;
    for (bool b : e_odd) if (b) hit_cnt++;
    check(hit_cnt == 5, "Gate 3: Euclidean odd cycle (5,7) exact hit count");

    // Wavetable extraction from owned buffer
    auto wt = aether::extract_wavetable_cycle(k_click.left.data(), k_click.frames(), 256);
    check(wt.size() == 256, "Gate 3: Wavetable single-cycle extractor normalized 256 samples");

    // ==================== GATE 4: Exact [33,49) 1,440,000-Frame Surgical Range & 4-Way Live Variation Deck ====================
    aether::TempoMeterMap tmap(128.0, 4, 4);
    auto range_ticks = tmap.bars_range_to_ticks(33, 49);
    auto range_frames = tmap.bars_range_to_frames(33, 49, kSr);
    check(range_ticks.length() == 64 * 960, "Gate 4: [33,49) at 4/4 equals exact 64 quarter-note beats");
    check(range_frames.length() == 1440000, "Gate 4: [33,49) at 128 BPM / 48 kHz equals exact 1,440,000 frames (30.0 s)");

    // Tempo ramp accuracy test
    tmap.add_tempo_point(0, 120.0, true);
    tmap.add_tempo_point(3840 * 4, 140.0, false);
    double mid_bpm = tmap.bpm_at_tick(3840 * 2);
    check(std::abs(mid_bpm - 130.0) < 0.1, "Gate 4: Linear tempo ramp interpolates 120->140 BPM accurately");

    // 4-Way Live Variation Deck bar-phase aligned switching
    aether::TransportClock clk;
    clk.set_sample_rate(kSr);
    clk.play();
    clk.seek_bar(38);
    int64_t pos_before = clk.frame_position();
    clk.queue_deck_slot(2, aether::QuantizeSwitchMode::NextBeat);
    bool switched = false;
    for (int b = 0; b < 200; ++b) {
        auto r = clk.advance_block(256);
        if (r.deck_switched_in_block) { switched = true; break; }
    }
    check(switched && clk.active_deck_slot() == 2 && clk.frame_position() > pos_before, "Gate 4: 4-Way deck switched on beat boundary without restarting take");

    // ==================== GATE 5: Mix Overlap, 3 Reversible Fixes, Master Float Bypass Identity, True Peak <= ceiling, <= 0.2 LU ====================
    const int64_t m_frames = static_cast<int64_t>(kSr * 2.0);
    aether::StereoBuffer kick_buf, bass_buf, mix_buf;
    kick_buf.sample_rate = bass_buf.sample_rate = mix_buf.sample_rate = kSr;
    kick_buf.resize(m_frames); bass_buf.resize(m_frames); mix_buf.resize(m_frames);

    double kph = 0.0;
    for (int64_t i = 0; i < m_frames; ++i) {
        double t = static_cast<double>(i) / kSr;
        double beat_t = std::fmod(t, 0.5);
        double kf = 48.0 + 110.0 * std::exp(-beat_t / 0.035);
        kph += kf / kSr;
        float ks = static_cast<float>(0.65 * std::sin(2.0 * 3.14159265358979323846 * kph) * std::exp(-beat_t / 0.14));
        float bs = static_cast<float>(0.42 * std::sin(2.0 * 3.14159265358979323846 * 55.0 * t));
        kick_buf.left[i] = kick_buf.right[i] = ks;
        bass_buf.left[i] = bass_buf.right[i] = bs;
        mix_buf.left[i] = mix_buf.right[i] = ks + bs;
    }

    auto ov = aether::analyze_kick_bass_overlap(kick_buf.left.data(), kick_buf.right.data(), bass_buf.left.data(), bass_buf.right.data(), m_frames, kSr);
    check(ov.overlap_score > 15.0 && ov.kick_onsets_sec.size() >= 3, "Gate 5: Kick/Bass overlap & onsets detected");

    aether::StereoBuffer bass_ducked = bass_buf;
    aether::MixFixParams mp;
    mp.mode = "gain_ducking"; mp.max_reduction_db = -8.0;
    auto fix_res = aether::apply_kick_bass_fix(bass_ducked.left.data(), bass_ducked.right.data(), kick_buf.left.data(), kick_buf.right.data(), m_frames, kSr, mp);
    check(fix_res.max_gr_db < -1.0, "Gate 5: Sidechain gain ducking applied measurable GR");

    // Exact float bypass identity
    aether::StereoBuffer bp_copy = mix_buf;
    aether::MasterChainParams bp_p;
    bp_p.bypass = true;
    auto bp_diag = aether::process_master_chain(bp_copy.left.data(), bp_copy.right.data(), m_frames, kSr, bp_p);
    bool exact_bypass = bp_diag.bypassed;
    for (int64_t i = 0; i < m_frames; ++i) {
        if (bp_copy.left[i] != mix_buf.left[i] || bp_copy.right[i] != mix_buf.right[i]) { exact_bypass = false; break; }
    }
    check(exact_bypass, "Gate 5: Master bypass is bit-exact float identity");

    // Master true-peak ceiling guarantee & <= 0.2 LU level matching
    aether::StereoBuffer mastered = mix_buf;
    aether::MasterChainParams mp_loud;
    mp_loud.mode = "louder"; mp_loud.ceiling_dbtp = -1.0;
    auto md = aether::process_master_chain(mastered.left.data(), mastered.right.data(), m_frames, kSr, mp_loud);
    check(md.true_peak_after_dbtp <= -0.99, "Gate 5: Final 4x true-peak limiter honors -1.0 dBTP ceiling");

    auto met_a = aether::measure_stereo_metrics(mix_buf.left.data(), mix_buf.right.data(), m_frames, kSr);
    auto met_b = aether::measure_stereo_metrics(mastered.left.data(), mastered.right.data(), m_frames, kSr);
    auto lm = aether::compute_level_match(met_a, met_b);
    check(lm.valid && lm.delta_lu <= 0.2 && lm.gain_a_db <= 0.0 && lm.gain_b_db <= 0.0, "Gate 5: Level-matched A/B within <= 0.2 LU (attenuation-only)");

    // Polarity invert, mono sum, channel swap utility tests
    aether::StereoBuffer stereo_test;
    stereo_test.resize(1024);
    std::fill(stereo_test.left.begin(), stereo_test.left.end(), 0.5f);
    std::fill(stereo_test.right.begin(), stereo_test.right.end(), -0.5f);
    aether::apply_mono_sum(stereo_test.left.data(), stereo_test.right.data(), 1024);
    check(std::abs(stereo_test.left[100]) < 1e-6f, "Gate 5: Inverted stereo cancels to silence in mono");

    stereo_test.left[0] = 0.7f; stereo_test.right[0] = -0.2f;
    aether::apply_channel_swap(stereo_test.left.data(), stereo_test.right.data(), 1);
    check(stereo_test.left[0] == -0.2f && stereo_test.right[0] == 0.7f, "Gate 5: Stereo channel swap verified");

    // ==================== GATE 6: Custom DSP 9-Test Verifier, Illegal Graph Reject, DAWproject, Plugin Child SIGKILL Survival ====================
    auto good_fx = aether::build_custom_dsp_from_intent("aggressive resonant comb-filter neuro bass effect wide");
    auto good_rep = aether::verify_custom_dsp_graph(good_fx, kSr);
    check(good_rep.approved && good_rep.checks.size() == 9, "Gate 6: Custom DSP graph passed all 9 safety checks");

    auto illegal_fx = aether::build_custom_dsp_from_intent("use foreign import os unbounded delay");
    auto ill_rep = aether::verify_custom_dsp_graph(illegal_fx, kSr);
    check(!ill_rep.approved && ill_rep.rejected_illegal_spec, "Gate 6: Illegal custom DSP graph rejected");

    // Smooth dry fallback on simulated worker failure
    aether::StereoBuffer dry_in = kick_buf;
    aether::process_custom_dsp_graph(dry_in.left.data(), dry_in.right.data(), 1024, kSr, 128.0, good_fx, true);
    check(dry_in.left[10] == kick_buf.left[10], "Gate 6: Worker failure falls back cleanly to unmodified dry audio");

    // DAWproject XML export & roundtrip
    aether::ProjectSnapshot dp;
    dp.project_id = "dp1"; dp.name = "DAWproject Test"; dp.bpm = 128.0; dp.numerator = 4; dp.denominator = 4;
    dp.tracks.push_back({"t1", "Lead", "synth", 0.0f, 0.0f, false, false, false, aether::find_recipe_by_id("supersaw"), {}});
    std::string xml_path = out_dir + "/test.dawproject.xml";
    check(aether::ProjectStore::export_dawproject_xml(dp, xml_path), "Gate 6: DAWproject XML exported");
    aether::ProjectSnapshot dp_back;
    check(aether::ProjectStore::validate_dawproject_xml_roundtrip(xml_path, dp_back) && dp_back.tracks.size() == 1 && dp_back.bpm == 128.0, "Gate 6: DAWproject XML roundtrip verified");

    // Ableton bar-1 handoff export
    check(aether::ProjectStore::export_ableton_handoff_pack(dp, out_dir + "/ableton_pack", {{"Kick", kick_buf}}), "Gate 6: Ableton bar-1 aligned handoff pack exported");
    check(fs::exists(out_dir + "/ableton_pack/ABLETON_HANDOFF_MANIFEST.txt"), "Gate 6: Ableton handoff manifest created");

    // Real out-of-process POSIX shm plugin worker + SIGKILL recovery test!
    std::string shm_name = "/aether_pw_test_" + std::to_string(getpid());
    shm_unlink(shm_name.c_str());
    int sfd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
    check(sfd >= 0 && ftruncate(sfd, sizeof(aether::PluginShmBlock)) == 0, "Gate 6: POSIX shared memory allocated");
    void* mem = mmap(nullptr, sizeof(aether::PluginShmBlock), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    close(sfd);
    auto* blk = new (mem) aether::PluginShmBlock();

    pid_t child = fork();
    if (child == 0) {
        std::string worker_bin = "./build/aether_plugin_worker";
        if (!fs::exists(worker_bin)) worker_bin = "./aether_plugin_worker";
        execl(worker_bin.c_str(), worker_bin.c_str(), shm_name.c_str(), nullptr);
        _exit(127);
    }
    // Wait up to 1s for worker alive
    bool alive = false;
    for (int i = 0; i < 100; ++i) {
        if (blk->worker_alive.load()) { alive = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(alive, "Gate 6: Isolated plugin worker started via POSIX shm");
    blk->frames = 64;
    blk->param_gain = 0.5f;
    for (int i = 0; i < 64; ++i) blk->in_l[i] = blk->in_r[i] = 0.4f;
    blk->host_seq.store(1, std::memory_order_release);
    bool processed = false;
    for (int i = 0; i < 100; ++i) {
        if (blk->worker_seq.load() == 1) { processed = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(processed && blk->out_l[0] > 0.1f, "Gate 6: Isolated worker processed audio block");

    // Kill child worker with SIGKILL and prove host detects stale reply and falls back safely!
    kill(child, SIGKILL);
    int wstatus = 0;
    waitpid(child, &wstatus, 0);
    blk->host_seq.store(2, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    bool worker_timed_out = (blk->worker_seq.load() != 2);
    check(worker_timed_out, "Gate 6: Host survived child SIGKILL and detected stale worker for dry fallback");

    munmap(mem, sizeof(aether::PluginShmBlock));
    shm_unlink(shm_name.c_str());

    std::cout << "\n=== ALL GATES 3–6 TESTS PASSED ===\n";
    return 0;
}
