//! LPS v1.0 Stage 2: Orthography & Licit Clusters
//!
//! Realizes pronunciation units into canonical NFC Unicode.
//! Enforces the licit-cluster table (Section 4), Reph, Phalas, ZWJ/ZWNJ shaping,
//! and variant sets for mobile chips and desktop Alt-navigation.

use super::stage1::{PronunciationUnit, Stage1Path};

/// A realized candidate word with its rule cost and letter-level variant chips.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LpsCandidate {
    pub text: String,
    pub rule_cost: u32,
    pub chips: Vec<LpsLetterChip>,
}

/// Letter-level ambiguous chip group for UI presentation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LpsLetterChip {
    pub char_index: usize,
    pub active: String,
    pub siblings: Vec<String>,
}

/// Checks if a 2-consonant or 3-consonant cluster is in the licit cluster table.
pub fn is_licit_cluster(c1: &str, c2: &str) -> bool {
    if c2 == "র"
        && matches!(
            c1,
            "ক" | "খ"
                | "গ"
                | "ঘ"
                | "চ"
                | "জ"
                | "ট"
                | "ড"
                | "ত"
                | "থ"
                | "দ"
                | "ধ"
                | "ন"
                | "প"
                | "ফ"
                | "ব"
                | "ভ"
                | "ম"
                | "শ"
                | "ষ"
                | "স"
                | "হ"
        )
    {
        return true;
    }
    if c2 == "ল"
        && matches!(
            c1,
            "ক" | "গ" | "প" | "ফ" | "ব" | "ভ" | "ম" | "শ" | "স" | "হ" | "ল"
        )
    {
        return true;
    }
    matches!(
        (c1, c2),
        ("ক", "ত") // ক্ত
            | ("ক", "ক") // ক্ক
            | ("চ", "চ") // চ্চ (উচ্চ, বাচ্চা)
            | ("প", "প") // প্প (গপ্পো, টিপ্পনী, থাপ্পড়)
            | ("ণ", "ণ") // ণ্ণ (বিষণ্ণ, ক্ষুণ্ণ)
            | ("ত", "ত") // ত্ত
            | ("ত", "ন") // ত্ন
            | ("প", "ত") // প্ত
            | ("ব", "দ") // ব্দ
            | ("ন", "ত") // ন্ত
            | ("ন", "দ") // ন্দ
            | ("ন", "ধ") // ন্ধ
            | ("ন", "ন") // ন্ন
            | ("ণ", "ট") // ণ্ট
            | ("ণ", "ঠ") // ণ্ঠ
            | ("ণ", "ড") // ণ্ড
            | ("ঙ", "ক") // ঙ্ক
            | ("ঙ", "খ") // ঙ্খ
            | ("ঙ", "গ") // ঙ্গ
            | ("ঙ", "ঘ") // ঙ্ঘ
            | ("ঞ", "চ") // ঞ্চ
            | ("ঞ", "ছ") // ঞ্ছ
            | ("ঞ", "জ") // ঞ্জ
            | ("ঞ", "ঝ") // ঞ্ঝ
            | ("ম", "প") // ম্প
            | ("ম", "ফ") // ম্ফ
            | ("ম", "ব") // ম্ব
            | ("ম", "ভ") // ম্ভ
            | ("ম", "ম") // ম্ম
            | ("স", "ত") // স্ত
            | ("স", "থ") // স্থ
            | ("স", "ক") // স্ক
            | ("স", "প") // স্প
            | ("স", "ফ") // স্ফ
            | ("স", "ম") // স্ম
            | ("ষ", "ট") // ষ্ট
            | ("ষ", "ঠ") // ষ্ঠ
            | ("ষ", "ণ") // ষ্ণ
            | ("ষ", "প") // ষ্প
            | ("ষ", "ফ") // ষ্ফ
            | ("ষ", "ম") // ষ্ম
            | ("শ", "চ") // শ্চ
            | ("শ", "ছ") // শ্ছ
            | ("শ", "ব") // শ্ব
            | ("শ", "ম") // শ্ম
            | ("হ", "ম") // হ্ম
            | ("হ", "ন") // হ্ন
            | ("হ", "ণ") // হ্ণ
            | ("হ", "ল") // হ্ল
            | ("ল", "প") // ল্প
            | ("ল", "ল") // ল্ল
            | ("ল", "ক") // ল্ক
            | ("ল", "গ") // ল্গ
            | ("গ", "গ") // গ্গ
            | ("জ", "ঞ") // জ্ঞ
            | ("ব", "ধ") // ব্ধ
            | ("ব", "ব") // ব্ব
            | ("দ", "দ") // দ্দ
            | ("দ", "ধ") // দ্ধ
            | ("দ", "ব") // দ্ব
            | ("ট", "ট") // ট্ট
            | ("ড", "ড") // ড্ড
            | ("স", "ট") // স্ট (স্টেশন, পোস্ট)
            | ("ন", "ট") // ন্ট (সেন্টার, কন্টেন্ট)
            | ("ন", "ড") // ন্ড (ফ্রেন্ড, ব্যান্ড)
            | ("র", "ট") // র্ট
            | ("র", "ড") // র্ড
            | ("ত", "ম") // ত্ম (আত্মত্যাগ)
            | ("দ", "ম") // দ্ম (পদ্ম)
            | ("ন", "ম") // ন্ম (জন্ম)
            | ("শ", "ন") // শ্ন (প্রশ্ন)
            | ("চ", "ছ") // চ্ছ (চ্ছেদ, ইচ্ছা)
            | ("ত", "থ") // ত্থ (উত্থান)
            | ("জ", "জ") // জ্জ (লজ্জা)
            | ("ল", "ট") // ল্ট (উল্টো)
            | ("ল", "ড") // ল্ড (গোল্ড)
            | ("ত", "ব") // ত্ব (অস্তিত্ব, কর্তৃত্ব)
            | ("ক", "ব") // ক্ব (পক্ব)
            | ("ন", "ব") // ন্ব (অন্বয়)
            | ("স", "ব") // স্ব (স্বাধীন, স্বর)
            | ("জ", "ব") // জ্ব (জ্বর, জ্বালা)
            | ("ধ", "ব") // ধ্ব (ধ্বনি, ধ্বংস)
            | ("ক", "স") // ক্স (অক্সিজেন, বক্স)
            | ("গ", "ন") // গ্ন (অগ্নি, ভগ্ন, মগ্ন)
            | ("ঘ", "ন") // ঘ্ন (বিঘ্ন)
            | ("প", "ন") // প্ন (স্বপ্ন)
            | ("স", "ন") // স্ন (স্নান, স্নেহ)
            | ("ম", "ন") // ম্ন (নিম্ন)
            | ("গ", "ধ") // গ্ধ (দগ্ধ, মুগ্ধ)
            | ("হ", "ব") // হ্ব (জিহ্বা, আহ্বান)
            | ("ন", "থ") // ন্থ (পন্থী, গ্রন্থ)
            | ("দ", "ভ") // দ্ভ (অদ্ভুত, উদ্ভব, অঙ্কুরোদ্ভেদ)
            | ("দ", "গ") // দ্গ (উদ্গম, অঙ্কুরোদ্গম)
            | ("ক", "ট") // ক্ট (ডক্টর, অ্যাক্ট, প্রজেক্ট)
            | ("প", "ট") // প্ট (ল্যাপটপ, ক্যাপ্টেন)
            | ("ফ", "ট") // ফ্ট (সফট, লিফ্ট)
            | ("ম", "ট") // ম্ট (টেম্পট)
            | ("ষ", "ক") // ষ্ক (পরিষ্কার, আবিষ্কার)
            | ("স", "খ") // স্খ (স্খলন)
    )
}

/// Realizes a Stage 1 pronunciation path into canonical NFC Bengali text.
pub fn realize_path(path: &Stage1Path) -> LpsCandidate {
    let mut out = String::with_capacity(path.units.len() * 3);
    let mut chips = Vec::new();

    let n = path.units.len();
    let mut i = 0;
    let mut pending_chandra = false;

    while i < n {
        let has_chandra = path.has_chandrabindu.get(i).copied().unwrap_or(false);
        if has_chandra {
            pending_chandra = true;
        }

        match &path.units[i] {
            PronunciationUnit::ZWJ => {
                out.push('\u{200D}');
                i += 1;
            }
            PronunciationUnit::ZWNJ => {
                out.push('\u{200C}');
                i += 1;
            }
            PronunciationUnit::Literal(lit) => {
                if pending_chandra {
                    out.push('ঁ');
                    pending_chandra = false;
                }
                out.push_str(lit);
                i += 1;
            }
            PronunciationUnit::EnglishRun(eng) => {
                if pending_chandra {
                    out.push('ঁ');
                    pending_chandra = false;
                }
                out.push_str(eng);
                i += 1;
            }
            PronunciationUnit::INH | PronunciationUnit::SPLIT => {
                // Syllable boundary / split marker; flush any pending chandrabindu before boundary
                if pending_chandra {
                    out.push('ঁ');
                    pending_chandra = false;
                }
                i += 1;
            }
            PronunciationUnit::HAL => {
                // Explicit hasanta
                out.push('্');
                i += 1;
            }
            PronunciationUnit::Vowel {
                independent,
                dependent,
                active_independent,
            } => {
                let v_glyph = if *active_independent {
                    *independent
                } else {
                    *dependent
                };
                out.push_str(v_glyph);
                if pending_chandra {
                    out.push('ঁ');
                    pending_chandra = false;
                }
                i += 1;
            }
            PronunciationUnit::Consonant {
                active, variants, ..
            } => {
                let c_start_idx = out.chars().count();

                // Check Reph: r + hasanta + Consonant (when r is followed by consonant without split)
                if active == "র" && i + 1 < n {
                    if let PronunciationUnit::Consonant {
                        active: ref next_c, ..
                    } = path.units[i + 1]
                    {
                        if next_c != "র"
                            && next_c != "ড়"
                            && next_c != "ঢ়"
                            && next_c != "\u{09DC}"
                            && next_c != "\u{09DD}"
                            && next_c != "্য"
                        {
                            // Render reph: র + ্ + C (preserve pending_chandra for the syllable nucleus)
                            out.push('র');
                            out.push('্');
                            i += 1;
                            continue;
                        }
                    }
                }

                // Check forced hasanta (HAL) directly following
                let forced_hasanta =
                    i + 1 < n && matches!(path.units[i + 1], PronunciationUnit::HAL);

                // Check licit cluster with next consonant
                let mut form_cluster = false;
                if !forced_hasanta && i + 1 < n {
                    if let PronunciationUnit::Consonant {
                        active: ref next_c, ..
                    } = path.units[i + 1]
                    {
                        if is_licit_cluster(active, next_c) {
                            form_cluster = true;
                        }
                    }
                }

                out.push_str(active);

                if variants.len() > 1 {
                    chips.push(LpsLetterChip {
                        char_index: c_start_idx,
                        active: active.clone(),
                        siblings: variants.iter().map(|s| s.to_string()).collect(),
                    });
                }

                let next_is_dep_vowel = i + 1 < n
                    && matches!(
                        path.units[i + 1],
                        PronunciationUnit::Vowel {
                            active_independent: false,
                            ..
                        }
                    );

                if form_cluster {
                    // Defer chandrabindu until after the cluster / vowel nucleus
                    out.push('্');
                } else if pending_chandra && !forced_hasanta && !next_is_dep_vowel {
                    out.push('ঁ');
                    pending_chandra = false;
                }

                i += 1;
            }
        }
    }

    if pending_chandra {
        out.push('ঁ');
    }

    LpsCandidate {
        text: out,
        rule_cost: path.rule_cost,
        chips,
    }
}

/// Converts a set of Stage 1 paths into sorted, deduplicated Stage 2 candidates.
pub fn realize_candidates(paths: &[Stage1Path]) -> Vec<LpsCandidate> {
    let mut candidates = Vec::with_capacity(paths.len());
    let mut seen = std::collections::HashSet::new();

    for path in paths {
        let mut cand = realize_path(path);
        // Penalize spurious 'ো' insertion inside identical adjacent consonants (e.g. লোল for ল্ল)
        let chars: Vec<char> = cand.text.chars().collect();
        if chars.windows(3).any(|w| w[1] == 'ো' && w[0] == w[2]) {
            cand.rule_cost += 2;
        }
        if !cand.text.is_empty() && seen.insert(cand.text.clone()) {
            candidates.push(cand);
        }
    }

    candidates.sort_by_key(|c| c.rule_cost);
    candidates
}
