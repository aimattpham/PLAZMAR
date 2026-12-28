# AETHER DAW 3 — Third-Party Licenses & Provenance

| Component | Version | License | Linkage | Commercial / Distribution Note |
|---|---|---|---|---|
| AETHER DAW 3 Core | 1.0.0 | Private (Matt Pham) | First-party source | Full ownership |
| macOS CoreAudio / AudioUnit / CoreMIDI / Accelerate / AppKit / WebKit | macOS 27.3 SDK | Apple System SDK | Dynamic OS frameworks | Standard macOS runtime |
| SQLite3 | System SDK | Public Domain | Dynamic (`-lsqlite3`) | Permissive |
| libsndfile | 1.2.2_1 | LGPL-2.1 | Dynamic (`-lsndfile`) | Must remain dynamically linked / replaceable on distribution |
| libsamplerate | 0.2.2 | BSD-2-Clause | Dynamic (via libsndfile) | Permissive |
| Rubber Band Library | 4.0.0 | GPL-2.0 (or paid commercial) | Optional / Dynamic | **Note**: Re-evaluate GPL-2.0 vs commercial license before distributing AetherDAW binaries externally; safe for private local use |
| FFmpeg (CLI fallback) | Homebrew installed | LGPL/GPL depending on build | External subprocess (arg array only) | Never linked statically |
| NumPy / SciPy / Pydantic / pytest | Offline uv cache | BSD-3-Clause / MIT | Isolated Python worker `.venv` | Permissive |
| PyTorch | Offline uv cache | BSD-3-Clause | Isolated Python worker `.venv` | Permissive |
| librosa / soundfile | Offline uv cache | ISC / BSD-3-Clause | Isolated Python worker `.venv` | Permissive |
| CLAP Plugin ABI | Optional descriptor scan | MIT | Dynamic plugin load (isolated worker) | Permissive |
| JUCE 8 | **NOT USED** | AGPLv3 / Commercial | Not linked | Avoided to prevent AGPLv3 mislabeling & fee obligations |
| Cached HuggingFace weights | Read-only external | Per-model | Never bundled or redistributed | Verified per manifest entry before enabling |
