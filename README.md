# lekhani-engine

Pure Rust engine crates powering **Lekhani (লেখনী)** — a product by **Syntenium** — across Android, Linux, Windows, and WebAssembly.

## Crates

| Crate | Description |
| --- | --- |
| [`lekhani-parser`](lekhani-parser/) | Fast, zero-allocation Avro Phonetic grammar parser and transliterator (11 ns/char) |
| [`lekhani-core`](lekhani-core/) | Headless IME state machine — fixed layouts, Trie dictionary, Bijoy converter, morphemes, autocorrect |
| [`lekhani-ai`](lekhani-ai/) | On-device quantized N-gram language model, beam search arena, contextual candidate ranking |
| [`lekhani-neural`](lekhani-neural/) | Compact INT8 GRU recurrent language model and bilingual subword predictor |

## Usage

### From crates.io

```toml
lekhani-parser = "1.2.4"
lekhani-core   = "1.2.4"
lekhani-ai     = "1.2.4"
lekhani-neural = "1.2.4"
```

### From git

```toml
lekhani-parser = { git = "https://github.com/sintaulsiam/lekhani-engine", branch = "main" }
lekhani-core   = { git = "https://github.com/sintaulsiam/lekhani-engine", branch = "main" }
lekhani-ai     = { git = "https://github.com/sintaulsiam/lekhani-engine", branch = "main" }
lekhani-neural = { git = "https://github.com/sintaulsiam/lekhani-engine", branch = "main" }
```

## Platform apps

- **Website**: [sintaulsiam.github.io/lekhani-web](https://sintaulsiam.github.io/lekhani-web/)
- **Android IME**: [sintaulsiam/lekhani-android](https://github.com/sintaulsiam/lekhani-android)
- **Linux & Windows**: [sintaulsiam/lekhani](https://github.com/sintaulsiam/lekhani)

## Engine architecture (Bodh)

1. **Anvaya (`lekhani-ai::anvaya`)**: Honorific and register agreement lattice evaluating formal (`আপনি`), familiar (`তুমি`), and intimate (`তুই`) context in under 50 ns with zero heap allocations (`[আপনি, কেমন] + aso` → `আছেন`).
2. **Rupmul (`lekhani-core::morpheme`)**: Agglutinative Bengali morphology synthesizer and DAG validator (Root → Classifier → Plural → Case → Particle) with Sandhi joins (e.g. `মানুষগুলোরও`).
3. **Dhvani-Setu (`lekhani-core::phonetic::fuzzy`)**: Phonological family clustering (sibilants, palatals, aspirates) and vowel-drop matching unifying casual Romanized spellings (`shundor`, `sundor`, `shndr`).
4. **Retro-Correction (`lekhani-core::session::RetroCorrection`)**: Clause-level one-tap fix suggestions for honorific mismatches and homophones (`পরা বই` → `পড়া`, `আপনি আছো` → `আছেন`).

## License

GPL-3.0-or-later. © 2026 Syntenium / Sintaul Mahdi Siam ([@sintaulsiam](https://github.com/sintaulsiam)).
