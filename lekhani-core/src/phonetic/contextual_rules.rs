//! Contextual homophone, reading-context, and colloquial disambiguation rules.

/// Explicit precedence authority for Slot-0 promotion decisions across suggestion stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionAuthority {
    None,
    ExplicitInflection,
    ReadingContext,
    ContextualOverride,
}

impl PromotionAuthority {
    #[inline]
    pub fn is_protected(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Common Romanized initialisms/acronyms that produce unusable consonant conjuncts under
/// literal Avro rules, paired with `(roman, bengali_base, ends_in_vowel)`.
const ROMANIZED_ACRONYMS: &[(&str, &str, bool)] = &[
    ("vc", "ভিসি", true),
    ("dc", "ডিসি", true),
    ("oc", "ওসি", true),
    ("sp", "এসপি", true),
    ("mp", "এমপি", true),
    ("cm", "সিএম", true),
    ("pm", "পিএম", true),
    ("md", "এমডি", true),
    ("dg", "ডিজি", true),
    ("pc", "পিসি", true),
    ("tv", "টিভি", true),
    ("ac", "এসি", true),
    ("cv", "সিভি", true),
    ("fb", "এফবি", true),
    ("otp", "ওটিপি", true),
    ("icu", "আইসিইউ", true),
    ("ngo", "এনজিও", true),
    ("cctv", "সিসিটিভি", true),
    ("bsc", "বিএসসি", true),
    ("msc", "এমএসসি", true),
    ("ssc", "এসএসসি", true),
    ("hsc", "এইচএসসি", true),
    ("bba", "বিবিএ", true),
    ("mba", "এমবিএ", true),
    ("cse", "সিএসই", true),
    ("vip", "ভিআইপি", true),
    ("dna", "ডিএনএ", true),
    ("cpu", "সিপিইউ", true),
    ("gpu", "জিপিইউ", true),
    ("usb", "ইউএসবি", true),
    ("bgb", "বিজিবি", true),
    ("dmp", "ডিএমপি", true),
    ("uno", "ইউএনও", true),
    ("atm", "এটিএম", false),
    ("pdf", "পিডিএফ", false),
    ("hr", "এইচআর", false),
    ("gf", "জিএফ", false),
];

/// Resolves a Romanized acronym with an optional Bengali case/plural suffix
/// (e.g., `vcr` -> `ভিসির`, `tvte` -> `টিভিতে`, `atmer` -> `এটিএমের`).
pub fn resolve_acronym_with_suffix(middle: &str) -> Option<String> {
    if middle.len() < 2 || middle.len() > 10 || !middle.is_ascii() {
        return None;
    }
    let lower = middle.to_ascii_lowercase();
    for &(abbr, base, ends_in_vowel) in ROMANIZED_ACRONYMS {
        if let Some(rest) = lower.strip_prefix(abbr) {
            let suffix = match rest {
                "" => "",
                "r" if ends_in_vowel => "র",
                "er" if !ends_in_vowel => "ের",
                "e" if !ends_in_vowel => "ে",
                "ke" => "কে",
                "te" => "তে",
                "der" => "দের",
                "ta" => "টা",
                "ti" => "টি",
                "gulo" => "গুলো",
                "gulor" => "গুলোর",
                _ => continue,
            };
            let mut out = String::with_capacity(base.len() + suffix.len());
            out.push_str(base);
            out.push_str(suffix);
            return Some(out);
        }
    }
    None
}

/// Zero-allocation contextual homophone and colloquial disambiguation applied to final candidates.
#[inline(always)]
pub fn apply_contextual_homophone_rules(
    middle: &str,
    context: &[&str],
    pre: &str,
    post: &str,
    strict_avro_mode: bool,
    has_explicit_intent: bool,
    final_candidates: &mut Vec<String>,
) {
    apply_contextual_homophone_rules_with_right(
        middle,
        context,
        None,
        pre,
        post,
        strict_avro_mode,
        has_explicit_intent,
        final_candidates,
    );
}

/// Bidirectional contextual homophone and colloquial disambiguation supporting both left
/// context words and the immediate following word (`right_word`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn apply_contextual_homophone_rules_with_right(
    middle: &str,
    context: &[&str],
    right_word: Option<&str>,
    pre: &str,
    post: &str,
    strict_avro_mode: bool,
    has_explicit_intent: bool,
    final_candidates: &mut Vec<String>,
) {
    if strict_avro_mode || has_explicit_intent || !pre.is_empty() || !post.is_empty() {
        return;
    }

    if let Some(acronym) = resolve_acronym_with_suffix(middle) {
        final_candidates.retain(|c| c != &acronym);
        final_candidates.insert(0, acronym);
        return;
    }

    let lower = middle.to_ascii_lowercase();
    let banglish_match: Option<&'static str> = match lower.as_str() {
        "chere" => Some("ছেড়ে"),
        "keo" => Some("কেউ"),
        "bepar" => Some("ব্যাপার"),
        "je" => Some("যে"),
        "tore" => Some("তোরে"),
        "mogo" => Some("মোগো"),
        "togo" => Some("তোগো"),
        "hera" => Some("হেরা"),
        "ogo" => Some("অগো"),
        "thika" => Some("থিকা"),
        "kamda" => Some("কামটা"),
        "danraya" => Some("দাঁড়ায়া"),
        "shunsi" => Some("শুনেছি"),
        "dekhsi" => Some("দেখেছি"),
        "bolteci" => Some("বলছি"),
        _ => None,
    };
    if let Some(target) = banglish_match {
        final_candidates.retain(|c| c != target);
        final_candidates.insert(0, target.to_string());
        return;
    }

    if middle.len() > 14 {
        return;
    }

    let is_clause_boundary = |w: &str| -> bool {
        matches!(
            w,
            "," | ";"
                | "।"
                | "!"
                | "?"
                | ":"
                | "—"
                | "–"
                | "কিন্তু"
                | "তবে"
                | "যদি"
                | "অথবা"
                | "কিংবা"
                | "নাকি"
        ) || w.ends_with([',', ';', '।', '!', '?'])
    };
    let matches_trigger = |raw: &str, words: &[&str]| -> bool {
        if words.contains(&raw) {
            return true;
        }
        // Strip hyphenated tail (e.g. "বই-টা" -> "বই")
        let base = raw.split('-').next().unwrap_or(raw);
        if words.contains(&base) {
            return true;
        }
        // Strip common Bengali inflectional / classifier suffixes (zero-alloc)
        const SUFFIXES: &[&str] = &[
            "গুলোর",
            "গুলো",
            "গুলা",
            "দেরকে",
            "দের",
            "য়ের",
            "য\u{09bc}ের",
            "টার",
            "টির",
            "টা",
            "টি",
            "খানা",
            "খানি",
            "ের",
            "তে",
            "কে",
            "য়",
            "য\u{09bc}",
            "ে",
        ];
        for suf in SUFFIXES {
            if let Some(stem) = base.strip_suffix(suf) {
                if !stem.is_empty() && words.contains(&stem) {
                    return true;
                }
            }
        }
        false
    };
    let closest_ctx_dist = |words: &[&str]| -> Option<usize> {
        let mut dist = 0usize;
        for chunk in context.iter().rev() {
            for w in chunk.split_whitespace().rev() {
                if matches_trigger(w, words) {
                    return Some(dist);
                }
                if is_clause_boundary(w) {
                    return None;
                }
                dist += 1;
            }
        }
        None
    };
    let has_ctx = |words: &[&str]| -> bool { closest_ctx_dist(words).is_some() };
    let has_right = |words: &[&str]| -> bool {
        right_word.is_some_and(|rw| {
            let trimmed = rw.trim_matches(|c: char| {
                !c.is_alphanumeric() && !('\u{0980}'..='\u{09FF}').contains(&c)
            });
            matches_trigger(trimmed, words)
        })
    };

    const WEAR_TRIGGERS: &[&str] = &[
        "জামা",
        "শার্ট",
        "টিশার্ট",
        "কোট",
        "গেঞ্জি",
        "হুডি",
        "টুপি",
        "প্যান্ট",
        "কাপড়",
        "শাড়ি",
        "জুতো",
        "জুতা",
        "পাঞ্জাবি",
        "পাঞ্জাবী",
        "পোশাক",
        "স্যান্ডেল",
    ];
    const READ_TRIGGERS: &[&str] = &[
        "বই",
        "বইটি",
        "পরীক্ষা",
        "লেখা",
        "পাঠ",
        "পত্রিকা",
        "গল্প",
        "উপন্যাস",
        "কবিতা",
        "ম্যাগাজিন",
        "খবর",
        "কোরআন",
        "কুরআন",
        "হাদিস",
    ];

    let ctx_match: Option<&'static str> = if context.is_empty() && right_word.is_none() {
        if middle.eq_ignore_ascii_case("aib") {
            Some("আইব")
        } else if middle.eq_ignore_ascii_case("bolsi") {
            Some("বলছি")
        } else if middle.eq_ignore_ascii_case("janina") {
            Some("জানি না")
        } else if middle.eq_ignore_ascii_case("shroif") {
            Some("শরীফ")
        } else if middle.eq_ignore_ascii_case("ashitee") {
            Some("আসতে")
        } else if middle.eq_ignore_ascii_case("tini") {
            Some("তিনি")
        } else {
            None
        }
    } else if middle.eq_ignore_ascii_case("khata") && has_ctx(&["কাজে", "কাজ"]) {
        Some("খাটা")
    } else if middle.eq_ignore_ascii_case("kene") && has_ctx(&["বই", "জামা", "কাপড়", "ফোন"])
    {
        Some("কেনা")
    } else if middle.eq_ignore_ascii_case("tini")
        && !context.last().is_some_and(|c| {
            c.chars()
                .all(|ch| ch.is_ascii_digit() || ('০'..='৯').contains(&ch))
        })
    {
        Some("তিনি")
    } else if middle.eq_ignore_ascii_case("shona") && has_ctx(&["খাঁটি"]) {
        Some("সোনা")
    } else if matches!(lower.as_str(), "pori" | "pore" | "poro" | "pora" | "porbo")
        && (has_ctx(WEAR_TRIGGERS)
            || has_ctx(READ_TRIGGERS)
            || has_right(&["বই", "লেখা", "শেষ", "শুরু", "হয়নি", "হয়েছে", "বাকি"]))
    {
        let wear_dist = closest_ctx_dist(WEAR_TRIGGERS);
        let read_dist = closest_ctx_dist(READ_TRIGGERS).or_else(|| {
            if has_right(&["বই", "লেখা", "শেষ", "শুরু", "হয়নি", "হয়েছে", "বাকি"])
            {
                Some(0)
            } else {
                None
            }
        });
        let prefer_wear = match (wear_dist, read_dist) {
            (Some(w), Some(r)) => w < r,
            (Some(_), None) => true,
            _ => false,
        };
        if prefer_wear {
            match lower.as_str() {
                "pori" => Some("পরি"),
                "pore" => Some("পরে"),
                "poro" => Some("পরো"),
                "pora" => Some("পরা"),
                "porbo" => Some("পরব"),
                _ => None,
            }
        } else {
            match lower.as_str() {
                "pori" => Some("পড়ি"),
                "pore" => Some("পড়ে"),
                "poro" => Some("পড়ো"),
                "pora" => Some("পড়া"),
                "porbo" => Some("পড়ব"),
                _ => None,
            }
        }
    } else if lower == "aka" && has_ctx(&["ছবি"]) {
        Some("আঁকা")
    } else if lower == "alo" && has_ctx(&["চাঁদের"]) {
        Some("আলো")
    } else if lower == "dhowa" && has_ctx(&["আগুন", "ও"]) {
        Some("ধোঁয়া")
    } else if lower == "kanda" && has_ctx(&["বাচ্চা"]) {
        Some("কাঁদা")
    } else if lower == "ashbi" && has_ctx(&["তুই", "কখন"]) {
        Some("আসবি")
    } else if (lower == "jash" || lower == "jas")
        && has_ctx(&["তুই", "তোরা", "কখন", "কোথায়", "কোথায়", "কেন"])
    {
        Some("যাস")
    } else if lower == "ase" && has_ctx(&["খবর", "সমস্যা", "টাকা", "কাজ", "সময়", "কথা"])
    {
        Some("আছে")
    } else if matches!(lower.as_str(), "lokkho" | "lokhyo" | "lokkhyo")
        && (has_ctx(&[
            "এক",
            "দুই",
            "তিন",
            "চার",
            "পাঁচ",
            "ছয়",
            "সাত",
            "আট",
            "নয়",
            "দশ",
            "বিশ",
            "পঞ্চাশ",
            "কয়েক",
            "কত",
            "মোট",
            "প্রায়",
        ]) || has_right(&["টাকা", "মানুষ", "লোক", "জন", "পরিবার", "শিশু", "ভোট", "হাজার"]))
    {
        Some("লক্ষ")
    } else if matches!(lower.as_str(), "lokkho" | "lokhyo" | "lokkhyo")
        && (has_ctx(&[
            "আমার",
            "আমাদের",
            "তোমার",
            "তোমাদের",
            "তার",
            "তাদের",
            "জীবনের",
            "মূল",
            "প্রধান",
            "একমাত্র",
            "আসল",
            "ভবিষ্যৎ",
            "বড়",
            "উচ্চ",
            "নিজের",
        ]) || has_right(&["অর্জন", "পূরণ", "নির্ধারণ", "স্থির", "ভ্রষ্ট", "মাত্রা", "করে"]))
    {
        Some("লক্ষ্য")
    } else if lower == "kul"
        && (has_ctx(&["নদীর", "সাগরের", "সমুদ্রের", "পুকুরের", "নদী", "ওপারে", "তীর"])
            || has_right(&["কিনারা", "ভেঙে"]))
    {
        Some("কূল")
    } else if lower == "din"
        && (has_ctx(&["অসহায়", "গরিব", "দরিদ্র", "দুঃখী", "ধর্ম"])
            || has_right(&["দরিদ্র", "হীন", "দুনিয়া", "ইসলাম"]))
    {
        Some("দীন")
    } else if lower == "ak"
        && has_right(&[
            "লক্ষ",
            "হাজার",
            "শত",
            "কোটি",
            "দিন",
            "মাস",
            "বছর",
            "জন",
            "টা",
            "টি",
            "কাপ",
            "গ্লাস",
            "মিনিট",
            "ঘণ্টা",
            "সপ্তাহ",
            "বার",
            "সাথে",
        ])
    {
        Some("এক")
    } else if lower == "onno"
        && (has_ctx(&["একমুঠো", "মুষ্টি", "দুবেলা", "অভাবের"])
            || has_right(&["বস্ত্র", "সংস্থান", "দান", "বাসস্থান", "জুটছে", "জোগাতে"]))
    {
        Some("অন্ন")
    } else if lower == "dhoni"
        && (has_ctx(&["বর্ণ", "ভাষার", "শব্দ", "কণ্ঠ", "মধুর", "বিজয়", "স্লোগান", "শ্লোগান"])
            || has_right(&["উচ্চারণ", "পরিবর্তন", "বিজ্ঞান", "সৃষ্টি", "শোনা", "বিন্যাস"]))
    {
        Some("ধ্বনি")
    } else if lower == "badha"
        && (has_ctx(&["দড়ি", "চুল", "রশি", "হাত", "পা", "বই", "খাতা"])
            || has_right(&["বেঁধে", "আছে", "হয়েছে", "পোস্ট", "বই", "খাতা"]))
        && !has_ctx(&["চলার", "কাজের", "পথে", "জীবনে"])
    {
        Some("বাঁধা")
    } else if lower == "par"
        && (has_ctx(&["নদীর", "পুকুরের", "শাড়ির", "খালের", "বিলে", "বিলের", "নদী"])
            || has_right(&["শাড়ি", "ভাঙন", "ঘাট"]))
        && !has_right(&["হওয়া", "হতে", "করে", "হবে", "হয়ে"])
    {
        Some("পাড়")
    } else if lower == "tara"
        && (has_ctx(&["খুব", "কিসের", "আমাকে", "সময়ের", "পুলিশের", "বাড়ি"])
            || has_right(&["আছে", "দিচ্ছে", "খেয়ে", "লাগছে"]))
    {
        Some("তাড়া")
    } else if matches!(lower.as_str(), "shob" | "sob")
        && (has_ctx(&["মৃত", "অজ্ঞাত"]) || has_right(&["দেহ", "দাহ", "যাত্রা", "মঞ্চ", "শোক"]))
    {
        Some("শব")
    } else if lower == "ban"
        && (has_ctx(&["তীর", "রামের", "কামদেবের", "ফুলের", "অগ্নি", "ব্রহ্ম"])
            || has_right(&["নিক্ষেপ", "ছোড়া", "বিদ্ধ"]))
    {
        Some("বাণ")
    } else if lower == "ashar"
        && (has_ctx(&["শ্রাবণ", "জ্যৈষ্ঠ", "বর্ষার", "ভরা"])
            || has_right(&["মাস", "মাসে", "মাসের", "শ্রাবণ", "বৃষ্টি", "বর্ষা"]))
    {
        Some("আষাঢ়")
    } else if lower == "dhor"
        && (has_ctx(&["মাথা", "মস্তক", "বিচ্ছিন্ন"]) || has_right(&["থেকে", "আলাদা"]))
    {
        Some("ধড়")
    } else if lower == "kon"
        && (has_ctx(&["ত্রিভুজ", "ত্রিভুজের", "সমকোণ", "সূক্ষ্ম", "স্থূল", "বৃত্তের", "রেখার"])
            || has_right(&["ডিগ্রি", "তৈরি", "মাপ"]))
    {
        Some("কোণ")
    } else if lower == "mon"
        && (has_ctx(&["এক", "দুই", "তিন", "চার", "পাঁচ", "কয়", "কত", "দশ"])
            && has_right(&["চাল", "ধান", "আলু", "পাট", "গম", "ওজন"]))
    {
        Some("মণ")
    } else if lower == "shor" && has_ctx(&["দুধের", "দুধ", "দইয়ের"]) {
        Some("সর")
    } else if lower == "shor" && has_ctx(&["গলার", "কণ্ঠ", "উচ্চ", "নিম্ন", "সুর", "মধুর"])
    {
        Some("স্বর")
    } else if lower == "bani"
        && has_ctx(&[
            "মহান",
            "ঈশ্বরের",
            "নবীর",
            "কোরআনের",
            "রবীন্দ্রনাথের",
            "গুরু",
            "উপদেশ",
        ])
    {
        Some("বাণী")
    } else if matches!(lower.as_str(), "dip" | "dwip")
        && (has_ctx(&["সমুদ্রের", "সাগরের", "নদীর", "ছোট", "সুন্দর"])
            || has_right(&["রাষ্ট্র", "অঞ্চল", "ভ্রমণ"]))
        && !has_ctx(&["জ্বালাও", "প্রদীপ"])
    {
        Some("দ্বীপ")
    } else if matches!(lower.as_str(), "dip" | "deep")
        && (has_ctx(&["জ্বালাও", "মাটির", "আলো"]) || has_right(&["জ্বালাও", "জ্বলছে", "নিভে"]))
    {
        Some("দীপ")
    } else if matches!(lower.as_str(), "kal" | "kalo")
        && (has_ctx(&["রঙের", "রং", "ঘন", "কুচকুচে", "চুলের", "রাতের"])
            || has_right(&["রঙের", "রং", "চুল", "মেঘ", "বিড়াল", "বেড়াল", "দাগ", "কাপড়", "টাকা"]))
    {
        Some("কালো")
    } else if matches!(lower.as_str(), "bhasha" | "bhasa")
        && (has_ctx(&["বাংলা", "ইংরেজি", "মাতৃ", "নিজের", "দেশের", "শুদ্ধ", "কথ্য"])
            || has_right(&["আন্দোলন", "দিবস", "শহীদ", "শিক্ষা", "সাহিত্য", "ব্যবহার"]))
    {
        Some("ভাষা")
    } else if lower == "chara"
        && (has_ctx(&["গাছের", "ধানের", "আমের", "ফলের", "সবজির", "ছোট"])
            || has_right(&["গাছ", "রোপণ", "লাগানো", "লাগাতে"]))
    {
        Some("চারা")
    } else if lower == "kora"
        && (has_right(&[
            "চা",
            "শাসন",
            "আইন",
            "নজর",
            "হুঁশিয়ারি",
            "নির্দেশ",
            "পদক্ষেপ",
            "ভাষায়",
        ]) || has_ctx(&["খুব", "এত"]))
        && has_right(&["চা", "শাসন", "নজর", "আইন", "ভাষায়"])
    {
        Some("কড়া")
    } else if lower == "bish"
        && (has_ctx(&["সাপের", "বিষাক্ত", "ক্ষতিকর"]) || has_right(&["পান", "খেয়ে", "ক্রিয়া"]))
    {
        Some("বিষ")
    } else if lower == "bish" && has_right(&["টাকা", "জন", "বছর", "দিন", "মিনিট", "ঘণ্টা", "হাজার", "লাখ"])
    {
        Some("বিশ")
    } else if lower == "gor"
        && (has_ctx(&[
            "হিসাব",
            "বয়স",
            "তাপমাত্রা",
            "নম্বর",
            "রানের",
            "দৈনিক",
            "মাসিক",
            "বার্ষিক",
        ]) || has_right(&["বয়স", "হিসাব", "মান", "নম্বর", "তাপমাত্রা", "রান", "স্কোর", "আয়"]))
    {
        Some("গড়")
    } else {
        None
    };

    if let Some(target) = ctx_match {
        final_candidates.retain(|c| c != target);
        final_candidates.insert(0, target.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_acronym_with_suffix() {
        assert_eq!(resolve_acronym_with_suffix("vc").as_deref(), Some("ভিসি"));
        assert_eq!(resolve_acronym_with_suffix("vcr").as_deref(), Some("ভিসির"));
        assert_eq!(
            resolve_acronym_with_suffix("vcke").as_deref(),
            Some("ভিসিকে")
        );
        assert_eq!(resolve_acronym_with_suffix("dcr").as_deref(), Some("ডিসির"));
        assert_eq!(
            resolve_acronym_with_suffix("tvte").as_deref(),
            Some("টিভিতে")
        );
        assert_eq!(
            resolve_acronym_with_suffix("tvgulo").as_deref(),
            Some("টিভিগুলো")
        );
        assert_eq!(
            resolve_acronym_with_suffix("mpder").as_deref(),
            Some("এমপিদের")
        );
        assert_eq!(
            resolve_acronym_with_suffix("atmer").as_deref(),
            Some("এটিএমের")
        );
        assert_eq!(
            resolve_acronym_with_suffix("pdfte").as_deref(),
            Some("পিডিএফে".replace("ে", "তে").as_str())
        );
        assert_eq!(
            resolve_acronym_with_suffix("pdfe").as_deref(),
            Some("পিডিএফে")
        );
        assert_eq!(
            resolve_acronym_with_suffix("cctvr").as_deref(),
            Some("সিসিটিভির")
        );
        assert_eq!(resolve_acronym_with_suffix("kotha"), None);
    }

    #[test]
    fn test_bidirectional_contextual_homophones() {
        let mut cands = vec!["ভাসা".to_string(), "ভাষা".to_string()];
        apply_contextual_homophone_rules_with_right(
            "bhasha",
            &["বাংলা"],
            None,
            "",
            "",
            false,
            false,
            &mut cands,
        );
        assert_eq!(cands[0], "ভাষা");

        let mut cands_r = vec!["ভাসা".to_string(), "ভাষা".to_string()];
        apply_contextual_homophone_rules_with_right(
            "bhasa",
            &[],
            Some("আন্দোলন"),
            "",
            "",
            false,
            false,
            &mut cands_r,
        );
        assert_eq!(cands_r[0], "ভাষা");

        let mut cands_neg = vec!["পরা".to_string(), "পড়া".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pora",
            &["নতুন", "জামা"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_neg,
        );
        assert_eq!(cands_neg[0], "পরা");

        let mut cands_kora = vec!["করা".to_string(), "কড়া".to_string()];
        apply_contextual_homophone_rules_with_right(
            "kora",
            &[],
            Some("চা"),
            "",
            "",
            false,
            false,
            &mut cands_kora,
        );
        assert_eq!(cands_kora[0], "কড়া");

        let mut cands_bish = vec!["বিশ".to_string(), "বিষ".to_string()];
        apply_contextual_homophone_rules_with_right(
            "bish",
            &[],
            Some("টাকা"),
            "",
            "",
            false,
            false,
            &mut cands_bish,
        );
        assert_eq!(cands_bish[0], "বিশ");

        let mut cands_bish2 = vec!["বিশ".to_string(), "বিষ".to_string()];
        apply_contextual_homophone_rules_with_right(
            "bish",
            &["সাপের"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_bish2,
        );
        assert_eq!(cands_bish2[0], "বিষ");

        // ak lokkho -> এক লক্ষ, amar lokkho -> আমার লক্ষ্য
        let mut cands_lokkho_num = vec!["লক্ষ্য".to_string(), "লক্ষ".to_string()];
        apply_contextual_homophone_rules_with_right(
            "lokkho",
            &["এক"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_lokkho_num,
        );
        assert_eq!(cands_lokkho_num[0], "লক্ষ");

        let mut cands_lokkho_aim = vec!["লক্ষ".to_string(), "লক্ষ্য".to_string()];
        apply_contextual_homophone_rules_with_right(
            "lokkho",
            &["আমার"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_lokkho_aim,
        );
        assert_eq!(cands_lokkho_aim[0], "লক্ষ্য");

        let mut cands_ak = vec!["আক".to_string(), "এক".to_string()];
        apply_contextual_homophone_rules_with_right(
            "ak",
            &[],
            Some("লক্ষ"),
            "",
            "",
            false,
            false,
            &mut cands_ak,
        );
        assert_eq!(cands_ak[0], "এক");

        let mut cands_kul = vec!["কুল".to_string(), "কূল".to_string()];
        apply_contextual_homophone_rules_with_right(
            "kul",
            &["নদীর"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_kul,
        );
        assert_eq!(cands_kul[0], "কূল");

        let mut cands_din = vec!["দিন".to_string(), "দীন".to_string()];
        apply_contextual_homophone_rules_with_right(
            "din",
            &["গরিব"],
            None,
            "",
            "",
            false,
            false,
            &mut cands_din,
        );
        assert_eq!(cands_din[0], "দীন");

        type HomophoneCase<'a> = (
            &'a str,
            &'a [&'a str],
            Option<&'a str>,
            &'a [&'a str],
            &'a str,
        );
        let cases: &[HomophoneCase<'_>] = &[
            ("onno", &[], Some("বস্ত্র"), &["অন্য", "অন্ন"], "অন্ন"),
            ("dhoni", &["ভাষার"], None, &["ধনী", "ধ্বনি"], "ধ্বনি"),
            ("badha", &["চুল"], None, &["বাধা", "বাঁধা"], "বাঁধা"),
            ("par", &["নদীর"], None, &["পার", "পাড়"], "পাড়"),
            ("tara", &["খুব"], None, &["তারা", "তাড়া"], "তাড়া"),
            ("shob", &[], Some("যাত্রা"), &["সব", "শব"], "শব"),
            ("ban", &["রামের"], None, &["বান", "বাণ"], "বাণ"),
            ("ashar", &[], Some("মাসে"), &["আসার", "আষাঢ়"], "আষাঢ়"),
            ("dhor", &["মাথা"], None, &["ধর", "ধড়"], "ধড়"),
        ];
        for &(word, left, right, initial, expected) in cases {
            let mut c: Vec<String> = initial.iter().map(|s| s.to_string()).collect();
            apply_contextual_homophone_rules_with_right(
                word, left, right, "", "", false, false, &mut c,
            );
            assert_eq!(c[0], expected, "failed for {word}");
        }
    }

    #[test]
    fn test_recency_and_clause_boundary_disambiguation() {
        // Multi-clause: comma stops clothing trigger from overriding closer reading context
        let mut c1 = vec!["পরি".to_string(), "পড়ি".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pori",
            &["শার্ট", "কিনেছি,", "এখন", "বই"],
            None,
            "",
            "",
            false,
            false,
            &mut c1,
        );
        assert_eq!(c1[0], "পড়ি");

        // Reverse multi-clause: closer clothing trigger wins
        let mut c2 = vec!["পড়ি".to_string(), "পরি".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pori",
            &["বই", "পড়েছি", "কিন্তু", "শার্ট"],
            None,
            "",
            "",
            false,
            false,
            &mut c2,
        );
        assert_eq!(c2[0], "পরি");

        // Same clause: closest trigger wins regardless of fixed rule order
        let mut c3 = vec!["পরি".to_string(), "পড়ি".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pori",
            &["শার্ট", "আর", "বই"],
            None,
            "",
            "",
            false,
            false,
            &mut c3,
        );
        assert_eq!(c3[0], "পড়ি");

        // New synonym trigger: টিশার্ট
        let mut c4 = vec!["পরা".to_string(), "পড়া".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pora",
            &["নতুন", "টিশার্ট"],
            None,
            "",
            "",
            false,
            false,
            &mut c4,
        );
        assert_eq!(c4[0], "পরা");

        // Hyphenated and inflected triggers + right_word for pori
        let mut c5 = vec!["পরি".to_string(), "পড়ি".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pori",
            &["শার্ট", "কিনেছি", "এখন", "বই-টা"],
            None,
            "",
            "",
            false,
            false,
            &mut c5,
        );
        assert_eq!(c5[0], "পড়ি");

        let mut c6 = vec!["পড়া".to_string(), "পরা".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pora",
            &["নতুন", "শার্টের"],
            None,
            "",
            "",
            false,
            false,
            &mut c6,
        );
        assert_eq!(c6[0], "পরা");

        let mut c7 = vec!["পরা".to_string(), "পড়া".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pora",
            &["আমার", "বইয়ের"],
            None,
            "",
            "",
            false,
            false,
            &mut c7,
        );
        assert_eq!(c7[0], "পড়া");

        let mut c8 = vec!["পরি".to_string(), "পড়ি".to_string()];
        apply_contextual_homophone_rules_with_right(
            "pori",
            &["শার্ট", "কিনেছি,"],
            Some("বই"),
            "",
            "",
            false,
            false,
            &mut c8,
        );
        assert_eq!(c8[0], "পড়ি");
    }
}
