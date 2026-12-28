#include "project_store.hpp"
#include <filesystem>
#include <fstream>
#include <sqlite3.h>
#include <sstream>

namespace aether {

namespace fs = std::filesystem;

std::string ProjectSnapshot::serialize() const {
    std::ostringstream oss;
    oss << "AETHER_PROJECT_V1\n"
        << "project_id=" << project_id << "\n"
        << "name=" << name << "\n"
        << "branch=" << branch_name << "\n"
        << "revision=" << revision << "\n"
        << "sample_rate=" << sample_rate << "\n"
        << "bpm=" << bpm << "\n"
        << "num=" << numerator << "\n"
        << "den=" << denominator << "\n"
        << "key=" << key_signature << "\n"
        << "track_count=" << tracks.size() << "\n";
    for (const auto& t : tracks) {
        oss << "[TRACK]\n"
            << "id=" << t.id << "\n"
            << "name=" << t.name << "\n"
            << "role=" << t.role << "\n"
            << "gain_db=" << t.gain_db << "\n"
            << "pan=" << t.pan << "\n"
            << "mute=" << (t.mute ? 1 : 0) << "\n"
            << "solo=" << (t.solo ? 1 : 0) << "\n"
            << "protected=" << (t.protected_lock ? 1 : 0) << "\n"
            << "clip_count=" << t.clips.size() << "\n"
            << "[PATCH_BEGIN]\n" << t.patch.serialize_text() << "[PATCH_END]\n";
        for (const auto& c : t.clips) {
            oss << "[CLIP]\n"
                << "id=" << c.id << "\n"
                << "name=" << c.name << "\n"
                << "start=" << c.start_tick << "\n"
                << "end=" << c.end_tick_exclusive << "\n"
                << "sha256=" << c.audio_asset_sha256 << "\n"
                << "locked=" << (c.locked ? 1 : 0) << "\n"
                << "notes=" << c.midi_notes.size() << "\n";
            for (const auto& n : c.midi_notes) {
                oss << "N=" << n.pitch << "," << n.velocity << "," << n.start_tick << "," << n.duration_tick << "," << n.channel << "," << (n.muted ? 1 : 0) << "\n";
            }
        }
    }
    return oss.str();
}

ProjectSnapshot ProjectSnapshot::deserialize(const std::string& text, bool* ok_out) {
    ProjectSnapshot snap;
    if (text.rfind("AETHER_PROJECT_V1", 0) != 0) {
        if (ok_out) *ok_out = false;
        return snap;
    }
    std::istringstream iss(text);
    std::string line;
    std::getline(iss, line);
    int mode = 0; // 0=root, 1=track, 2=patch, 3=clip
    std::string patch_buf;

    while (std::getline(iss, line)) {
        if (line == "[TRACK]") {
            snap.tracks.push_back(ProjectTrack{});
            mode = 1;
            continue;
        }
        if (line == "[PATCH_BEGIN]") {
            patch_buf.clear();
            mode = 2;
            continue;
        }
        if (line == "[PATCH_END]") {
            if (!snap.tracks.empty()) {
                bool pok = false;
                auto p = SynthPatch::deserialize_text(patch_buf, &pok);
                if (pok) snap.tracks.back().patch = p;
            }
            mode = 1;
            continue;
        }
        if (line == "[CLIP]") {
            if (!snap.tracks.empty()) {
                ProjectClip c;
                c.track_id = snap.tracks.back().id;
                snap.tracks.back().clips.push_back(c);
            }
            mode = 3;
            continue;
        }
        if (mode == 2) {
            patch_buf += line + "\n";
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        try {
            if (mode == 0) {
                if (k == "project_id") snap.project_id = v;
                else if (k == "name") snap.name = v;
                else if (k == "branch") snap.branch_name = v;
                else if (k == "revision") snap.revision = std::stoull(v);
                else if (k == "sample_rate") snap.sample_rate = std::stod(v);
                else if (k == "bpm") snap.bpm = std::stod(v);
                else if (k == "num") snap.numerator = std::stoi(v);
                else if (k == "den") snap.denominator = std::stoi(v);
                else if (k == "key") snap.key_signature = v;
            } else if (mode == 1 && !snap.tracks.empty()) {
                auto& t = snap.tracks.back();
                if (k == "id") t.id = v;
                else if (k == "name") t.name = v;
                else if (k == "role") t.role = v;
                else if (k == "gain_db") t.gain_db = std::stof(v);
                else if (k == "pan") t.pan = std::stof(v);
                else if (k == "mute") t.mute = (v == "1");
                else if (k == "solo") t.solo = (v == "1");
                else if (k == "protected") t.protected_lock = (v == "1");
            } else if (mode == 3 && !snap.tracks.empty() && !snap.tracks.back().clips.empty()) {
                auto& c = snap.tracks.back().clips.back();
                if (k == "id") c.id = v;
                else if (k == "name") c.name = v;
                else if (k == "start") c.start_tick = std::stoll(v);
                else if (k == "end") c.end_tick_exclusive = std::stoll(v);
                else if (k == "sha256") c.audio_asset_sha256 = v;
                else if (k == "locked") c.locked = (v == "1");
                else if (k == "N") {
                    std::istringstream ns(v);
                    std::string tok;
                    std::vector<std::string> parts;
                    while (std::getline(ns, tok, ',')) parts.push_back(tok);
                    if (parts.size() >= 6) {
                        MidiNoteEvent ev;
                        ev.pitch = std::stoi(parts[0]);
                        ev.velocity = std::stoi(parts[1]);
                        ev.start_tick = std::stoll(parts[2]);
                        ev.duration_tick = std::stoll(parts[3]);
                        ev.channel = std::stoi(parts[4]);
                        ev.muted = (parts[5] == "1");
                        c.midi_notes.push_back(ev);
                    }
                }
            }
        } catch (...) {
            if (ok_out) *ok_out = false;
            return snap;
        }
    }
    if (ok_out) *ok_out = true;
    return snap;
}

ProjectStore::ProjectStore(const std::string& db_path) : db_path_(db_path) {}

ProjectStore::~ProjectStore() {
    if (db_) {
        sqlite3_close(static_cast<sqlite3*>(db_));
        db_ = nullptr;
    }
}

bool ProjectStore::init(std::string* error_out) {
    fs::path p(db_path_);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    sqlite3* sdb = nullptr;
    if (sqlite3_open(db_path_.c_str(), &sdb) != SQLITE_OK) {
        if (error_out) *error_out = sqlite3_errmsg(sdb);
        if (sdb) sqlite3_close(sdb);
        return false;
    }
    db_ = sdb;
    const char* sql =
        "PRAGMA journal_mode=WAL;"
        "PRAGMA foreign_keys=ON;"
        "CREATE TABLE IF NOT EXISTS project_revisions ("
        "  project_id TEXT NOT NULL,"
        "  branch TEXT NOT NULL,"
        "  revision INTEGER NOT NULL,"
        "  label TEXT NOT NULL,"
        "  payload TEXT NOT NULL,"
        "  PRIMARY KEY(project_id, branch, revision)"
        ");"
        "CREATE TABLE IF NOT EXISTS project_cursors ("
        "  project_id TEXT NOT NULL,"
        "  branch TEXT NOT NULL,"
        "  cursor_rev INTEGER NOT NULL,"
        "  PRIMARY KEY(project_id, branch)"
        ");"
        "CREATE TABLE IF NOT EXISTS audio_assets ("
        "  project_id TEXT NOT NULL,"
        "  sha256 TEXT NOT NULL,"
        "  path TEXT NOT NULL,"
        "  sample_rate REAL NOT NULL,"
        "  frames INTEGER NOT NULL,"
        "  PRIMARY KEY(project_id, sha256)"
        ");";
    char* errmsg = nullptr;
    if (sqlite3_exec(sdb, sql, nullptr, nullptr, &errmsg) != SQLITE_OK) {
        if (error_out) *error_out = errmsg ? errmsg : "sqlite exec failed";
        sqlite3_free(errmsg);
        return false;
    }
    return true;
}

bool ProjectStore::save_revision(const ProjectSnapshot& snap, const std::string& label, std::string* error_out) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    std::string payload = snap.serialize();

    const char* ins =
        "INSERT OR REPLACE INTO project_revisions(project_id, branch, revision, label, payload) "
        "VALUES (?, ?, ?, ?, ?);";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(sdb, ins, -1, &stmt, nullptr) != SQLITE_OK) {
        if (error_out) *error_out = sqlite3_errmsg(sdb);
        return false;
    }
    sqlite3_bind_text(stmt, 1, snap.project_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, snap.branch_name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(snap.revision));
    sqlite3_bind_text(stmt, 4, label.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, payload.c_str(), -1, SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (!ok) {
        if (error_out) *error_out = sqlite3_errmsg(sdb);
        return false;
    }

    const char* cur =
        "INSERT OR REPLACE INTO project_cursors(project_id, branch, cursor_rev) VALUES (?, ?, ?);";
    if (sqlite3_prepare_v2(sdb, cur, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, snap.project_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, snap.branch_name.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(snap.revision));
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return true;
}

bool ProjectStore::load_revision(const std::string& project_id, const std::string& branch, uint64_t rev, ProjectSnapshot& out) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    const char* q = "SELECT payload FROM project_revisions WHERE project_id=? AND branch=? AND revision=?;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(sdb, q, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, project_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, branch.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(rev));
    bool ok = false;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const unsigned char* txt = sqlite3_column_text(stmt, 0);
        if (txt) {
            out = ProjectSnapshot::deserialize(reinterpret_cast<const char*>(txt), &ok);
        }
    }
    sqlite3_finalize(stmt);
    return ok;
}

bool ProjectStore::load_latest(const std::string& project_id, const std::string& branch, ProjectSnapshot& out, std::string* error_out) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    uint64_t cursor = 0;
    const char* cq = "SELECT cursor_rev FROM project_cursors WHERE project_id=? AND branch=?;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(sdb, cq, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, project_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, branch.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            cursor = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
        }
        sqlite3_finalize(stmt);
    }
    if (cursor > 0 && load_revision(project_id, branch, cursor, out)) return true;
    if (error_out) *error_out = "Project revision not found or corrupted.";
    return false;
}

bool ProjectStore::undo(const std::string& project_id, const std::string& branch, ProjectSnapshot& out) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    uint64_t cur = 0;
    ProjectSnapshot tmp;
    if (!load_latest(project_id, branch, tmp)) return false;
    cur = tmp.revision;
    if (cur <= 1) return false;
    if (!load_revision(project_id, branch, cur - 1, out)) return false;
    sqlite3_stmt* stmt = nullptr;
    const char* uq = "UPDATE project_cursors SET cursor_rev=? WHERE project_id=? AND branch=?;";
    if (sqlite3_prepare_v2(sdb, uq, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(cur - 1));
        sqlite3_bind_text(stmt, 2, project_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, branch.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return true;
}

bool ProjectStore::redo(const std::string& project_id, const std::string& branch, ProjectSnapshot& out) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    ProjectSnapshot tmp;
    if (!load_latest(project_id, branch, tmp)) return false;
    uint64_t next = tmp.revision + 1;
    if (!load_revision(project_id, branch, next, out)) return false;
    sqlite3_stmt* stmt = nullptr;
    const char* uq = "UPDATE project_cursors SET cursor_rev=? WHERE project_id=? AND branch=?;";
    if (sqlite3_prepare_v2(sdb, uq, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int64(stmt, 1, static_cast<sqlite3_int64>(next));
        sqlite3_bind_text(stmt, 2, project_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, branch.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return true;
}

bool ProjectStore::create_branch(const std::string& project_id, const std::string& from_branch, const std::string& new_branch) {
    ProjectSnapshot snap;
    if (!load_latest(project_id, from_branch, snap)) return false;
    snap.branch_name = new_branch;
    snap.revision = 1;
    return save_revision(snap, "Forked from " + from_branch);
}

std::vector<std::string> ProjectStore::list_branches(const std::string& project_id) {
    std::vector<std::string> out;
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return out;
    const char* q = "SELECT branch FROM project_cursors WHERE project_id=? ORDER BY branch;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(sdb, q, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, project_id.c_str(), -1, SQLITE_TRANSIENT);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const unsigned char* t = sqlite3_column_text(stmt, 0);
            if (t) out.push_back(reinterpret_cast<const char*>(t));
        }
        sqlite3_finalize(stmt);
    }
    return out;
}

bool ProjectStore::register_asset(const std::string& project_id, const std::string& path, const std::string& sha256, double sr, int64_t frames) {
    auto* sdb = static_cast<sqlite3*>(db_);
    if (!sdb) return false;
    const char* q = "INSERT OR IGNORE INTO audio_assets(project_id, sha256, path, sample_rate, frames) VALUES (?, ?, ?, ?, ?);";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(sdb, q, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, project_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, sha256.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 4, sr);
    sqlite3_bind_int64(stmt, 5, frames);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

static std::string xml_esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '&') out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '"') out += "&quot;";
        else out += c;
    }
    return out;
}

bool ProjectStore::export_dawproject_xml(const ProjectSnapshot& snap, const std::string& xml_path, std::string* error_out) {
    if (!is_safe_path(xml_path)) {
        if (error_out) *error_out = "Unsafe DAWproject path.";
        return false;
    }
    fs::path p(xml_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream ofs(xml_path, std::ios::trunc);
    if (!ofs) {
        if (error_out) *error_out = "Failed to open DAWproject XML path.";
        return false;
    }
    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<Project version=\"1.0\">\n"
        << "  <Application name=\"AETHER DAW 3\" version=\"1.0.0\"/>\n"
        << "  <Transport>\n"
        << "    <Tempo value=\"" << snap.bpm << "\" unit=\"bpm\"/>\n"
        << "    <TimeSignature numerator=\"" << snap.numerator << "\" denominator=\"" << snap.denominator << "\"/>\n"
        << "  </Transport>\n"
        << "  <Structure>\n";
    for (const auto& t : snap.tracks) {
        ofs << "    <Track id=\"" << xml_esc(t.id) << "\" name=\"" << xml_esc(t.name) << "\" contentType=\"notes\" role=\"" << xml_esc(t.role) << "\"/>\n";
    }
    ofs << "  </Structure>\n"
        << "  <Arrangement id=\"arr_main\">\n"
        << "    <Lanes>\n";
    for (const auto& t : snap.tracks) {
        ofs << "      <Lanes track=\"" << xml_esc(t.id) << "\">\n"
            << "        <Clips>\n";
        for (const auto& c : t.clips) {
            ofs << "          <Clip name=\"" << xml_esc(c.name) << "\" time=\"" << (c.start_tick / 960.0) << "\" duration=\"" << ((c.end_tick_exclusive - c.start_tick) / 960.0) << "\"/>\n";
        }
        ofs << "        </Clips>\n"
            << "      </Lanes>\n";
    }
    ofs << "    </Lanes>\n"
        << "  </Arrangement>\n"
        << "</Project>\n";
    return ofs.good();
}

bool ProjectStore::validate_dawproject_xml_roundtrip(const std::string& xml_path, ProjectSnapshot& parsed_out, std::string* error_out) {
    std::ifstream ifs(xml_path);
    if (!ifs) {
        if (error_out) *error_out = "Cannot open DAWproject XML.";
        return false;
    }
    std::string xml((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (xml.find("<Project version=\"1.0\">") == std::string::npos || xml.find("</Project>") == std::string::npos) {
        if (error_out) *error_out = "Missing root <Project> element.";
        return false;
    }
    auto extract_attr = [](const std::string& line, const std::string& attr) -> std::string {
        std::string key = attr + "=\"";
        auto p = line.find(key);
        if (p == std::string::npos) return "";
        p += key.size();
        auto e = line.find('"', p);
        return e == std::string::npos ? "" : line.substr(p, e - p);
    };
    parsed_out = ProjectSnapshot{};
    std::istringstream iss(xml);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.find("<Tempo ") != std::string::npos) {
            std::string tv = extract_attr(line, "value");
            if (!tv.empty()) parsed_out.bpm = std::stod(tv);
        } else if (line.find("<TimeSignature ") != std::string::npos) {
            std::string n = extract_attr(line, "numerator");
            std::string d = extract_attr(line, "denominator");
            if (!n.empty()) parsed_out.numerator = std::stoi(n);
            if (!d.empty()) parsed_out.denominator = std::stoi(d);
        } else if (line.find("<Track ") != std::string::npos) {
            ProjectTrack t;
            t.id = extract_attr(line, "id");
            t.name = extract_attr(line, "name");
            t.role = extract_attr(line, "role");
            parsed_out.tracks.push_back(std::move(t));
        }
    }
    if (parsed_out.tracks.empty()) {
        if (error_out) *error_out = "No tracks recovered from DAWproject XML.";
        return false;
    }
    return true;
}

bool ProjectStore::export_ableton_handoff_pack(
    const ProjectSnapshot& snap,
    const std::string& out_dir,
    const std::vector<std::pair<std::string, StereoBuffer>>& track_stems,
    std::string* error_out
) {
    fs::create_directories(out_dir);
    std::vector<MidiTrackData> midi_tracks;
    for (const auto& t : snap.tracks) {
        MidiTrackData mt;
        mt.name = t.name;
        for (const auto& c : t.clips) {
            for (auto n : c.midi_notes) {
                n.start_tick += c.start_tick;
                mt.notes.push_back(n);
            }
        }
        if (!mt.notes.empty()) midi_tracks.push_back(std::move(mt));
    }
    if (!midi_tracks.empty()) {
        std::string midi_path = (fs::path(out_dir) / "00_aether_arrangement.mid").string();
        if (!write_midi_type1(midi_path, midi_tracks, snap.bpm, snap.numerator, snap.denominator, 960, error_out)) {
            return false;
        }
    }
    for (size_t i = 0; i < track_stems.size(); ++i) {
        std::string wav_path = (fs::path(out_dir) / (std::to_string(i + 1) + "_" + track_stems[i].first + ".wav")).string();
        if (!save_audio_file(wav_path, track_stems[i].second, AudioExportFormat::Wav24, true, true, error_out)) {
            return false;
        }
    }
    std::ofstream mf(fs::path(out_dir) / "ABLETON_HANDOFF_MANIFEST.txt");
    mf << "AETHER DAW 3 -> Ableton Live Bar-1 Aligned Handoff\n"
       << "Project: " << snap.name << "\n"
       << "Tempo: " << snap.bpm << " BPM | Meter: " << snap.numerator << "/" << snap.denominator << "\n"
       << "Sample Rate: " << snap.sample_rate << " Hz\n"
       << "Import: Set Live BPM first, then drag all WAV stems and 00_aether_arrangement.mid to Bar 1.\n"
       << "Avoid double-processing: stems are pre-master and dry of master limiting.\n";
    return true;
}

} // namespace aether
