#pragma once
#include "musical_time.hpp"
#include "../engine/core/audio_io.hpp"
#include "../engine/instruments/poly_synth.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

struct ProjectClip {
    std::string id;
    std::string track_id;
    std::string name;
    int64_t start_tick{0};
    int64_t end_tick_exclusive{3840};
    std::string audio_asset_sha256;
    std::vector<MidiNoteEvent> midi_notes;
    bool locked{false};
};

struct ProjectTrack {
    std::string id;
    std::string name;
    std::string role{"synth"}; // synth | kick | bass | vocal | master
    float gain_db{0.0f};
    float pan{0.0f};
    bool mute{false};
    bool solo{false};
    bool protected_lock{false};
    SynthPatch patch;
    std::vector<ProjectClip> clips;
};

struct ProjectSnapshot {
    std::string project_id;
    std::string name{"Untitled AETHER Session"};
    std::string branch_name{"main"};
    uint64_t revision{1};
    double sample_rate{48000.0};
    double bpm{128.0};
    int numerator{4};
    int denominator{4};
    std::string key_signature{"F minor"};
    std::vector<ProjectTrack> tracks;
    std::string serialize() const;
    static ProjectSnapshot deserialize(const std::string& text, bool* ok_out = nullptr);
};

// SQLite WAL versioned project store with branches, undo/redo, conflict detection,
// atomic checkpoints, DAWproject XML export + roundtrip check, and Ableton handoff.
class ProjectStore {
public:
    explicit ProjectStore(const std::string& db_path);
    ~ProjectStore();

    bool init(std::string* error_out = nullptr);
    bool save_revision(const ProjectSnapshot& snap, const std::string& label, std::string* error_out = nullptr);
    bool load_latest(const std::string& project_id, const std::string& branch, ProjectSnapshot& out, std::string* error_out = nullptr);
    bool load_revision(const std::string& project_id, const std::string& branch, uint64_t rev, ProjectSnapshot& out);

    // Undo/redo across revisions on active branch
    bool undo(const std::string& project_id, const std::string& branch, ProjectSnapshot& out);
    bool redo(const std::string& project_id, const std::string& branch, ProjectSnapshot& out);

    // Branching (compare A vs B, fork, never overwrite locked lanes silently)
    bool create_branch(const std::string& project_id, const std::string& from_branch, const std::string& new_branch);
    std::vector<std::string> list_branches(const std::string& project_id);

    // Immutable asset vault registration (read-only SHA-256)
    bool register_asset(const std::string& project_id, const std::string& path, const std::string& sha256, double sr, int64_t frames);

    // DAWproject XML export & roundtrip validator (per Bitwig DAWproject schema v1.0)
    static bool export_dawproject_xml(const ProjectSnapshot& snap, const std::string& xml_path, std::string* error_out = nullptr);
    static bool validate_dawproject_xml_roundtrip(const std::string& xml_path, ProjectSnapshot& parsed_out, std::string* error_out = nullptr);

    // Ableton Live bar-1 aligned handoff pack (stems + Type 1 MIDI + manifest)
    static bool export_ableton_handoff_pack(
        const ProjectSnapshot& snap,
        const std::string& out_dir,
        const std::vector<std::pair<std::string, StereoBuffer>>& track_stems,
        std::string* error_out = nullptr
    );

private:
    std::string db_path_;
    void* db_{nullptr}; // sqlite3*
};

} // namespace aether
