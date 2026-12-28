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
| Seed-VC (`Plachta/Seed-VC` 200M F0 44.1k) | commit `51383efd` | GPL-3.0 | **Isolated out-of-process subprocess** (`seed_vc_subprocess.py`) | Never linked into AETHER C++ binary; verify GPLv3 obligations before any distribution |
| BigVGAN v2 44.1kHz 128-band | HF snapshot `95a9d1dc` | MIT | Loaded by isolated Seed-VC subprocess | Permissive (external local cache, read-only) |
| OpenAI Whisper-Small | HF snapshot `973afd24` | MIT | Loaded by isolated Seed-VC subprocess | Permissive (external local cache, read-only) |
| RMVPE (`rmvpe.pt`) | HF snapshot `e6d0c1a1` | MIT (verify upstream checkpoint provenance) | Loaded by isolated Seed-VC subprocess (CPU float32) | External local cache, read-only |
| CAMPPlus (`campplus_cn_common.bin`) | Seed-VC local repo | Apache-2.0 | Loaded by isolated Seed-VC subprocess | Permissive (external local cache, read-only) |
| Applio / RVC v2 wrapper | Local `/Users/mattpham/applio` | MIT (wrapper) | Probed read-only (`applio_adapter.py`) | Currently `BLOCKED_MISSING_PRETRAINED_WEIGHTS`; check RVC base weights if added |
