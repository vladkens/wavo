# MOSS Cross-Scene Speaker Clustering

Collapse duplicate speaker IDs across scenes on long episodes transcribed with MOSS-Transcribe-Diarize: first with a zero-model episode-level merge over `SpeakerTracker`'s accumulated mel profiles, then with an opt-in pure-Rust `ReDimNet2+` speaker-embedding relinking pass (`Soothsayer-CK/redimnet2-plus`, `redimnet2-plus-F32.gguf`, 54.3 MB, Apache-2.0, pinned commit `387b035792d573e32a44a0666f059bdf888d6b0c`, sha256 `15dcb02da6290b17fdaad51551cd4dfe843ac2659637960d232cf034bbc75331`).

- [x] Make `diarized_json` speaker tags consistent past 26 speakers (`S1`, `S2`, ... instead of switching from `A`–`Z` to `S27`+).
- [x] Add an episode-level conservative agglomerative merge pass in `src/moss/long.rs` over `SpeakerTracker`'s accumulated mel profiles (duration-weighted, keeping single-window MOSS fixtures exact).
- [x] Add pure-Rust `src/redimnet/` speaker-embedding encoder reading `redimnet2-plus-F32.gguf` (mel frontend from bundled `mel.dft`/`mel.bank`, stem, 6 ReDimNet stages, ASTP pooling, L2-normalized 192-d embedding).
- [x] Add episode-level cosine agglomerative clustering over per-track `ReDimNet2+` embeddings to relabel MOSS global speaker IDs across scenes without merging distinct voices.
- [x] Verify exactness of the `ReDimNet2+` port against the reference PyTorch model and multi-speaker real audio (`same = 0.634–0.788`, `diff = -0.094–0.104`, `relink: 4 -> 2`, load `99.9 ms`, 4 s embed `872.3 ms`).
- [x] Add `redimnet2-plus` to `hub::MODELS` and wire an opt-in `--cluster-speakers` flag in `wavo run` and `wavo serve`.
- [ ] Measure speaker count reduction, false merges/splits, and latency on 2–3 full 45-minute episodes.
