//! Deterministic, bounded-time fuzz/property tests for `lekhani-core` and `lekhani-parser`.
//! Runs on stable Rust inside `cargo test` without unbounded memory or CPU usage.

use hashbrown::HashMap;
use lekhani_core::keycodes::KeycodeMapper;
use lekhani_core::phonetic::PhoneticSuggestion;
use lekhani_core::session::InputSession;
use lekhani_core::trie::PrefixTrie;
use lekhani_parser::{get_default_avro_layout, LekhaniParser};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn idx(&mut self, len: usize) -> usize {
        (self.next() as usize) % len
    }
}

#[test]
fn fuzz_avro_parser_random_ascii_and_utf8() {
    let parser = LekhaniParser::new(get_default_avro_layout());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let corpus = [
        'a', 'b', 'c', 'd', 'e', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't',
        'u', 'y', 'z', 'O', 'T', 'D', 'N', 'R', 'S', 'Z', '`', '^', ':', ',', '.', '0', '9',
    ];
    let mut buf = String::with_capacity(64);
    let mut out = String::with_capacity(128);

    for _ in 0..5_000 {
        buf.clear();
        out.clear();
        let len = 1 + rng.idx(32);
        for _ in 0..len {
            buf.push(corpus[rng.idx(corpus.len())]);
        }
        parser.convert_into(&buf, &mut out);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
    }
}

#[test]
fn fuzz_ime_session_state_machine() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mapper = KeycodeMapper::new();
    let mut session = InputSession::new();

    let keys: Vec<u16> = ('a'..='z')
        .chain('A'..='Z')
        .chain('0'..='9')
        .chain(['`', '\'', ':', '^', ',', '.', '!', '?'])
        .map(|c| mapper.map_keyval(c as u32))
        .collect();

    for step in 0..4_000 {
        match rng.idx(20) {
            0..=13 => {
                let kc = keys[rng.idx(keys.len())];
                let mask = if rng.idx(5) == 0 { 1 } else { 0 };
                let _ = session.process_key(kc, mask);
            }
            14..=15 => {
                let _ = session.process_backspace();
            }
            16 => {
                let idx = rng.idx(10);
                let _ = session.commit(idx);
            }
            _ => {
                if step % 200 == 0 {
                    session.clear_context();
                } else {
                    session.select_next();
                }
            }
        }
        let _ = session.get_preedit_text();
        let _ = session.get_candidates();
    }
}

#[test]
fn fuzz_malformed_binary_trie_deserialization() {
    let mut rng = Rng(0x94D0_49BB_1331_11EB);
    let mut bytes = Vec::with_capacity(256);
    for _ in 0..1_000 {
        bytes.clear();
        let len = rng.idx(256);
        for _ in 0..len {
            bytes.push((rng.next() & 0xFF) as u8);
        }
        let _ = PrefixTrie::from_binary(&bytes);
    }
}

#[test]
fn fuzz_phonetic_suggestion_mixed_unicode() {
    let mut sugg = PhoneticSuggestion::new();
    let empty_memory = HashMap::new();
    let tokens = [
        "s", "i", "n", "t", "a", "u", "l", "o", "k", "h", "⇧", "ক", "া", "্", "😊", "`", "^", ".",
    ];
    let mut rng = Rng(0xCAFE_BABE_1234_5678);
    let mut buf = String::with_capacity(64);

    for _ in 0..1_000 {
        buf.clear();
        let len = 1 + rng.idx(18);
        for _ in 0..len {
            buf.push_str(tokens[rng.idx(tokens.len())]);
        }
        let (cands, _) = sugg.suggest(&buf, true, true, &empty_memory);
        for c in cands {
            assert!(std::str::from_utf8(c.as_bytes()).is_ok());
        }
    }
}
