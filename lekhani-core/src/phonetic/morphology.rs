//! Bengali Morphological Stemmer, Affix Engine & Sandhi Analyzer
//!
//! Provides modular 4-layer affix composition, Sandhi transformation rules,
//! and recursive stem peeling for inflected Bengali words.

use crate::chars::BengaliCharExt;

/// Layer 1: Nominal & Pronominal Classifiers (নির্দিষ্টতাবাচক প্রত্যয়)
pub const CLASSIFIERS: &[&str] = &["টা", "টি", "খানা", "খানি", "টুকু", "টুকুন", "গাছা", "গাছি", "জন"];

/// Layer 2: Plural & Collective Markers (বহুবচন প্রত্যয়)
pub const PLURALS: &[&str] = &[
    "গুলো",
    "গুলি",
    "গুলা",
    "দের",
    "বৃন্দ",
    "গণ",
    "বর্গ",
    "রা",
    "েরা",
    "সমূহ",
];

/// Layer 3: Inflectional Case Markers (কারক ও বিভক্তি)
pub const CASE_MARKERS: &[&str] = &[
    "কে",
    "রে",
    "তে",
    "েতে",
    "ের",
    "র",
    "য়ে",
    "ায়",
    "ে",
    "য়",
    "দ্বারা",
    "দিয়ে",
    "থেকে",
    "হতে",
    "ভাবে",
    "পূর্বক",
    "শীল",
    "হীন",
    "সহ",
];

/// Layer 4: Emphasis & Particle Clitics (বলবাচক প্রত্যয় ও সংযোজক)
pub const EMPHASIS_PARTICLES: &[&str] = &["ই", "ও", "তো"];

/// Colloquial & Spoken continuous verb suffix patterns (Latin suffix -> [Standard Cholit, Spoken/Sadhu])
pub const COLLOQUIAL_VERBAL_PATTERNS: &[(&str, &[&str])] = &[
    ("tesilam", &["ছিলাম", "তেছিলাম"]),
    ("tesilen", &["ছিলেন", "তেছিলেন"]),
    ("tesila", &["ছিলা", "তেছিলা"]),
    ("tesilo", &["ছিল", "তেছিল"]),
    ("techhilam", &["তেছিলাম", "ছিলাম"]),
    ("techhilen", &["তেছিলেন", "ছিলেন"]),
    ("techhilo", &["তেছিল", "ছিল"]),
    ("chchilam", &["চ্ছিলাম", "তেছিলাম"]),
    ("cchilam", &["চ্ছিলাম", "তেছিলাম"]),
    ("chchilo", &["চ্ছিল", "তেছিল"]),
    ("cchilo", &["চ্ছিল", "তেছিল"]),
    ("chchila", &["চ্ছিলা", "তেছিলা"]),
    ("cchila", &["চ্ছিলা", "তেছিলা"]),
    ("chchile", &["চ্ছিলে", "তেছিলে"]),
    ("cchile", &["চ্ছিলে", "তেছিলে"]),
    ("chchilen", &["চ্ছিলেন", "তেচ্ছিলেন"]),
    ("cchilen", &["চ্ছিলেন", "তেচ্ছিলেন"]),
    ("chchi", &["চ্ছি", "তেছি"]),
    ("cchi", &["চ্ছি", "তেছি"]),
    ("chche", &["চ্ছে", "তেছে"]),
    ("cche", &["চ্ছে", "তেছে"]),
    ("chchen", &["চ্ছেন", "তেছেন"]),
    ("cchen", &["চ্ছেন", "তেছেন"]),
    ("chcho", &["চ্ছো", "তেছো"]),
    ("ccho", &["চ্ছো", "তেছো"]),
    ("chhilam", &["ছিলাম", "তেছিলাম"]),
    ("chhilen", &["ছিলেন", "তেছিলেন"]),
    ("chhilo", &["ছিল", "তেছিল"]),
    ("chhile", &["ছিলে", "তেছিলে"]),
    ("tesi", &["ছি", "তেছি"]),
    ("tese", &["ছে", "তেছে"]),
    ("teso", &["ছো", "তেছো"]),
    ("tesen", &["ছেন", "তেছেন"]),
    ("tasi", &["ছি", "তেছি"]),
    ("taso", &["ছো", "তেছো"]),
    ("tasa", &["ছো", "তেছো"]),
    ("tase", &["ছে", "তেছে"]),
    ("tasen", &["ছেন", "তেছেন"]),
    ("tasilam", &["ছিলাম", "তেছিলাম"]),
    ("tasila", &["ছিলা", "তেছিলা"]),
    ("tasilo", &["ছিল", "তেছিল"]),
    ("tasilen", &["ছিলেন", "তেছিলেন"]),
    ("chen", &["ছেন", "তেছেন"]),
    ("cheni", &["ছেনi", "তেছেন"]),
    // Spoken Continuous / Double-S (-ssi, -sse, -sso, -ssen, -ssilam, -ssilo)
    ("ssilam", &["চ্ছিলাম", "ছিলাম", "েছিলাম"]),
    ("ssilen", &["চ্ছিলেন", "ছিলেন", "েছিলেন"]),
    ("ssilo", &["চ্ছিল", "ছিল", "েছিল"]),
    ("ssila", &["চ্ছিলা", "ছিলা", "েছিলা"]),
    ("ssen", &["চ্ছেন", "ছেন", "েছেন"]),
    ("sso", &["চ্ছো", "ছো", "েছো"]),
    ("sse", &["চ্ছে", "ছে", "েছে"]),
    ("ssi", &["চ্ছি", "ছি", "েছি"]),
    // Spoken Past (-silam, -silo, -sila, -si, -se, -so, -sen)
    ("silam", &["ছিলাম", "েছিলাম"]),
    ("silen", &["ছিলেন", "েছিলেন"]),
    ("silo", &["ছিল", "েছিল"]),
    ("sila", &["ছিলা", "েছিলা"]),
    ("sen", &["ছেন", "েছেন"]),
    ("so", &["ছো", "েছো"]),
    ("se", &["ছে", "েছে"]),
    ("si", &["ছি", "েছি"]),
    // Spoken Future & Dialectal (-mu, -ba, -bone)
    ("bone", &["বোনে", "ব"]),
    ("mu", &["ব"]),
    ("ba", &["বা"]),
];

pub const BENGALI_VERB_ROOTS: &[(&str, &str)] = &[
    ("thak", "থাক"),
    ("dekh", "দেখ"),
    ("bol", "বল"),
    ("ash", "আস"),
    ("as", "আস"),
    ("esh", "এস"),
    ("es", "এস"),
    ("chol", "চল"),
    ("kor", "কর"),
    ("par", "পার"),
    ("shun", "শুন"),
    ("sun", "শুন"),
    ("jan", "জান"),
    ("rakh", "রাখ"),
    ("likh", "লিখ"),
    ("uth", "উঠ"),
    ("bhab", "ভাব"),
    ("vab", "ভাব"),
    ("bujh", "বুঝ"),
    ("bosh", "বস"),
    ("bos", "বস"),
    ("ja", "যা"),
    ("ge", "গে"),
    ("kha", "খা"),
    ("khe", "খে"),
    ("de", "দে"),
    ("di", "দি"),
    ("fel", "ফেল"),
    ("ne", "নে"),
    ("ho", "হ"),
    ("dak", "ডাক"),
    ("dhar", "ধর"),
    ("mar", "মার"),
    ("por", "পড়"),
    ("patha", "পাঠা"),
];

pub const BENGALI_VERBAL_CONJUGATIONS: &[(&str, &str)] = &[
    ("tesilam", "তেছিলাম"),
    ("tesilen", "তেছিলেন"),
    ("tesilo", "তেছিল"),
    ("tesila", "তেছিলা"),
    ("tasilam", "তেছিলাম"),
    ("tasilen", "তেছিলেন"),
    ("tasilo", "তেছিল"),
    ("tasila", "তেছিলা"),
    ("techhilam", "তেছিলাম"),
    ("techhilen", "তেছিলেন"),
    ("techhilo", "তেছিল"),
    ("silam", "ছিলাম"),
    ("silen", "ছিলেন"),
    ("silo", "ছিল"),
    ("sila", "ছিলা"),
    ("echilam", "েছিলাম"),
    ("echilen", "েছিলেন"),
    ("echilo", "েছিল"),
    ("echhile", "েছিলে"),
    ("chhilam", "ছিলাম"),
    ("chhilen", "ছিলেন"),
    ("chhilo", "ছিল"),
    ("chhile", "ছিলে"),
    ("chilam", "ছিলাম"),
    ("chilen", "ছিলেন"),
    ("chilo", "ছিল"),
    ("chile", "ছিলে"),
    ("yechi", "য়েছি"),
    ("yecho", "য়েছো"),
    ("yeche", "য়েছে"),
    ("yechen", "য়েছেন"),
    ("echi", "েছি"),
    ("echo", "েছো"),
    ("eche", "েছে"),
    ("echen", "েছেন"),
    ("tesi", "তেছি"),
    ("tese", "তেছে"),
    ("tesen", "তেছেন"),
    ("teso", "তেছো"),
    ("tasi", "তেছি"),
    ("tase", "তেছে"),
    ("tasen", "তেছেন"),
    ("taso", "তেছো"),
    ("ssilam", "চ্ছিলাম"),
    ("ssilen", "চ্ছিলেন"),
    ("ssilo", "চ্ছিল"),
    ("ssila", "চ্ছিলা"),
    ("cchi", "চ্ছি"),
    ("cche", "চ্ছে"),
    ("cchen", "চ্ছেন"),
    ("ccho", "চ্ছো"),
    ("cci", "চ্ছি"),
    ("cce", "চ্ছে"),
    ("ccen", "চ্ছেন"),
    ("ssi", "চ্ছি"),
    ("sse", "চ্ছে"),
    ("sso", "চ্ছো"),
    ("ssen", "চ্ছেন"),
    ("si", "ছি"),
    ("se", "ছে"),
    ("so", "ছো"),
    ("sen", "ছেন"),
    ("tei", "তেই"),
    ("teo", "তেও"),
    ("lei", "লেই"),
    ("leo", "লেও"),
    ("mu", "ব"),
    ("ba", "বা"),
    ("lam", "লাম"),
    ("len", "লেন"),
    ("lo", "ল"),
    ("le", "লে"),
    ("ben", "বেন"),
    ("be", "বে"),
    ("bo", "ব"),
    ("bi", "বি"),
    ("tam", "তাম"),
    ("ten", "তেন"),
    ("to", "তো"),
    ("ta", "তা"),
    ("ish", "ইশ"),
    ("is", "িস"),
    ("un", "ুন"),
    ("en", "েন"),
    ("chhi", "চ্ছি"),
    ("chhe", "চ্ছে"),
    ("chhen", "চ্ছেন"),
    ("chho", "চ্ছো"),
    ("chi", "ছি"),
    ("che", "ছে"),
    ("chen", "ছেন"),
    ("cho", "ছো"),
    ("ei", "েই"),
    ("eo", "েও"),
    ("i", "ি"),
    ("o", "ো"),
    ("e", "ে"),
];

/// Non-finite conjunctive participles (অসমাপিকা ক্রিয়া) commonly compounded in Bengali texting
pub const BENGALI_ASPECTUAL_PARTICIPLES: &[(&str, &str)] = &[
    ("kore", "করে"),
    ("eshe", "এসে"),
    ("ese", "এসে"),
    ("chole", "চলে"),
    ("bole", "বলে"),
    ("dekhe", "দেখে"),
    ("niye", "নিয়ে"),
    ("nie", "নিয়ে"),
    ("diye", "দিয়ে"),
    ("die", "দিয়ে"),
    ("boshe", "বসে"),
    ("bose", "বসে"),
    ("fele", "ফেলে"),
    ("rekhe", "রেখে"),
    ("shune", "শুনে"),
    ("sune", "শুনে"),
    ("pathiye", "পাঠিয়ে"),
    ("pathie", "পাঠিয়ে"),
    ("dhore", "ধরে"),
    ("uthhe", "উঠে"),
    ("uthe", "উঠে"),
];

/// Decompose a compound verbal form into root stem and conjugation to prevent false Juktoborno.
/// Supports both single inflections (korsilam -> করছিলাম, koresilam -> করেছিলাম) and
/// aspectual compounds (koredesi -> করে দিয়েছি, eshegesi -> এসে গেছি, cholejabo -> চলে যাব).
pub fn decompose_verbal_form(input: &str) -> Option<String> {
    let lower = input.to_ascii_lowercase();

    // 1. Aspectual Compound Verbal Deconstruction (e.g. koredesi -> করে দিয়েছি, eshegesi -> এসে গেছি)
    for &(part_en, part_bn) in BENGALI_ASPECTUAL_PARTICIPLES {
        if lower.starts_with(part_en) && lower.len() > part_en.len() + 1 {
            let aux_part = &lower[part_en.len()..];
            if let Some(aux_decomp) = decompose_verbal_form_simple(aux_part) {
                let mut compound = String::with_capacity(part_bn.len() + 1 + aux_decomp.len());
                compound.push_str(part_bn);
                compound.push(' ');
                compound.push_str(&aux_decomp);
                return Some(compound);
            }
        }
    }

    decompose_verbal_form_simple(&lower)
}

fn decompose_verbal_form_simple(lower: &str) -> Option<String> {
    for &(conj_en, conj_bn) in BENGALI_VERBAL_CONJUGATIONS {
        if lower.len() > conj_en.len() && lower.ends_with(conj_en) {
            let root_part = &lower[..lower.len() - conj_en.len()];

            // Direct root match (e.g. kor + lam -> করলাম)
            for &(root_en, root_bn) in BENGALI_VERB_ROOTS {
                if root_part == root_en {
                    let mut result = root_bn.to_string();
                    // Auxiliary root overrides for casual texting variants
                    if root_en == "de" && matches!(conj_en, "si" | "se" | "so" | "sen") {
                        let ending = match conj_en {
                            "si" => "দিয়েছি",
                            "se" => "দিয়েছে",
                            "so" => "দিয়েছো",
                            "sen" => "দিয়েছেন",
                            _ => "দিয়েছি",
                        };
                        return Some(ending.to_string());
                    }
                    if root_en == "fel" && matches!(conj_en, "si" | "se" | "so" | "sen") {
                        let ending = match conj_en {
                            "si" => "ফেলেছি",
                            "se" => "ফেলেছে",
                            "so" => "ফেলেছো",
                            "sen" => "ফেলেছেন",
                            _ => "ফেলেছি",
                        };
                        return Some(ending.to_string());
                    }
                    result.push_str(conj_bn);
                    return Some(result);
                }
            }

            // Connective vowel '-e-' match (e.g. kore + silam -> করেছিলাম, dekhe + silam -> দেখেছিলাম)
            if root_part.ends_with('e') && root_part.len() > 1 {
                let base_root = &root_part[..root_part.len() - 1];
                for &(root_en, root_bn) in BENGALI_VERB_ROOTS {
                    if base_root == root_en {
                        let mut result = root_bn.to_string();
                        result.push('ে');
                        result.push_str(conj_bn);
                        return Some(result);
                    }
                }
            }
        }
    }
    None
}

/// Comprehensive list of inflectional suffixes ordered by descending length for greedy stemming
pub const BENGALI_INFLECTIONAL_SUFFIXES: &[&str] = &[
    "গুলোতেই",
    "গুলোতেও",
    "গুলিতেই",
    "গুলিতেও",
    "গুলাতেও",
    "গুলাতেই",
    "দেরকেই",
    "দেরকেও",
    "সমূহতেই",
    "সমূহতেও",
    "সমূহকেই",
    "সমূহকেও",
    "সমূহেই",
    "সমূহেরই",
    "বর্গেরাই",
    "বর্গেরাও",
    "বৃন্দরাই",
    "বৃন্দরাও",
    "গুলোরই",
    "গুলিরই",
    "গুলোরও",
    "গুলিরও",
    "দেরকে",
    "দেরই",
    "দেরও",
    "গুলোকে",
    "গুলিকে",
    "গুলোর",
    "গুলির",
    "গুলাতে",
    "গুলোতে",
    "গুলিতে",
    "গুলোতেই",
    "গুলোতেও",
    "গুলোও",
    "গুলিও",
    "গুলাও",
    "গুলো",
    "গুলি",
    "গুলা",
    "েদেরও",
    "েদেরই",
    "েদের",
    "দের",
    "খানা",
    "খানি",
    "টিকে",
    "টাকে",
    "টিরও",
    "টারও",
    "টির",
    "টার",
    "টিতে",
    "টাতে",
    "টিতেই",
    "টাতেই",
    "টিতেও",
    "টাতেও",
    "টায়",
    "টায়",
    "টিই",
    "টাই",
    "টিও",
    "টাও",
    "টি",
    "টা",
    "টুকু",
    "টুকুন",
    "গাছা",
    "গাছি",
    "ভাবে",
    "মতো",
    "মত",
    "পূর্বক",
    "শীল",
    "মুখী",
    "ময়",
    "তম",
    "তর",
    "সমূহ",
    "বৃন্দ",
    "গণ",
    "বর্গ",
    "তেছিলাম",
    "তেছিলেন",
    "তেছিল",
    "তেছিলা",
    "তেছেন",
    "তেছে",
    "তেছো",
    "তেছি",
    "ছেন",
    "ছেনি",
    "ছিলাম",
    "ছিলেন",
    "ছিলা",
    "ছিল",
    "বেন",
    "বা",
    "বে",
    "ছি",
    "ছে",
    "ছিস",
    "লাম",
    "লেই",
    "লেও",
    "লে",
    "লেন",
    "তাম",
    "তেন",
    "তেই",
    "তেও",
    "তো",
    "দ্বারা",
    "দিয়ে",
    "থেকে",
    "হতে",
    "েতে",
    "ের",
    "তে",
    "কে",
    "রে",
    "ায়",
    "য়ে",
    "েই",
    "েও",
    "ে",
    "র",
    "য়",
    "এ",
];

/// Apply orthographic Sandhi rules when joining a base word and a suffix
pub fn apply_sandhi_join(base: &str, suffix: &str) -> String {
    let base = base.trim();
    let suffix = suffix.trim();
    if base.is_empty() {
        return suffix.to_string();
    }
    if suffix.is_empty() {
        return base.to_string();
    }

    let mut result = base.to_string();
    let base_last = base.chars().last();
    let suffix_first = suffix.chars().next();

    if let (Some(b_last), Some(s_first)) = (base_last, suffix_first) {
        // 1. Khanda-Ta (ৎ) transforms to Ta (ত) before vowel/kar or vowel-based suffixes
        if b_last == 'ৎ' && (s_first.is_kar() || s_first.is_vowel() || s_first == 'ে') {
            result.pop();
            result.push('ত');
        }
        // 2. Anusvara (ং) transforms to Nga (ঙ) for native roots (রং -> রঙের), or inserts Ya glide (মিটিং -> মিটিংয়ে)
        else if b_last == 'ং' && (s_first.is_kar() || s_first.is_vowel() || s_first == 'ে') {
            if base == "রং" || base == "ঢং" || base == "স্বাং" || base == "অং"
            {
                result.pop();
                result.push('ঙ');
            } else {
                result.push('য়');
            }
        }
        // 3. Vowel Hiatus / Glide Insertion:
        // When base ends with a vowel/kar and suffix begins with E-kar (ে), insert Ya (য়) or preserve glide
        else if (b_last.is_kar() || b_last.is_vowel()) && s_first == 'ে' {
            result.push('য়');
        }
        // 4. Swarasandhi for initial অ (e.g., নিয়ম + অনুযায়ী -> নিয়মানুযায়ী, কথা + অনুযায়ী -> কথানুযায়ী)
        else if s_first == 'অ' && b_last != '্' {
            if b_last != 'া' && !b_last.is_kar() && !b_last.is_vowel() {
                result.push('া');
                return format!("{}{}", result, &suffix[s_first.len_utf8()..]);
            } else if b_last == 'া' {
                return format!("{}{}", result, &suffix[s_first.len_utf8()..]);
            }
        }
    }

    result.push_str(suffix);
    result
}

/// Productive compound and derivational suffixes for Bengali compound word synthesis
pub const PRODUCTIVE_COMPOUND_SUFFIXES: &[(&str, &str)] = &[
    ("shongkranto", "সংক্রান্ত"),
    ("porichalona", "পরিচালনা"),
    ("shilotar", "শীলতার"),
    ("shilota", "শীলতা"),
    ("sheelota", "শীলতা"),
    ("hinbhabe", "হীনভাবে"),
    ("heenbhabe", "হীনভাবে"),
    ("mulokbhabe", "মূলকভাবে"),
    ("onushare", "অনুসারে"),
    ("onujayi", "অনুযায়ী"),
    ("boshoto", "বশত"),
    ("shomuho", "সমূহ"),
    ("shomuh", "সমূহ"),
    ("dorshider", "দর্শীদের"),
    ("babosthar", "ব্যবস্থার"),
    ("babostha", "ব্যবস্থা"),
    ("shongsthan", "সংস্থান"),
    ("shonghar", "সংহার"),
    ("shleshon", "শ্লেষণ"),
    ("bekkhan", "বেক্ষণ"),
    ("gulotei", "গুলোতেই"),
    ("guloteo", "গুলোতেও"),
    ("derkei", "দেরকেই"),
    ("derkeo", "দেরকেও"),
    ("guloke", "গুলোকে"),
    ("gulote", "গুলোতে"),
    ("gulor", "গুলোর"),
    ("gulake", "গুলাকে"),
    ("gulate", "গুলাতে"),
    ("gular", "গুলার"),
    ("gulike", "গুলিকে"),
    ("gulite", "গুলিতে"),
    ("gulir", "গুলির"),
    ("karider", "কারীদের"),
    ("karike", "কারীকে"),
    ("karir", "কারীর"),
    ("kari", "কারী"),
    ("badider", "বাদীদের"),
    ("badi", "বাদী"),
    ("kormider", "কর্মীদের"),
    ("kormi", "কর্মী"),
    ("jonok", "জনক"),
    ("purno", "পূর্ণ"),
    ("moy", "ময়"),
    ("hinta", "হীনতা"),
    ("heenta", "হীনতা"),
    ("derke", "দেরকে"),
    ("tattiker", "তাত্ত্বিকের"),
    ("tattik", "তাত্ত্বিক"),
    ("banjoner", "ব্যঞ্জনের"),
    ("banjon", "ব্যঞ্জন"),
    ("bhabe", "ভাবে"),
    ("vabe", "ভাবে"),
    ("sheel", "শীল"),
    ("shil", "শীল"),
    ("bihin", "বিহীন"),
    ("heen", "হীন"),
    ("hin", "হীন"),
    ("jukto", "যুক্ত"),
    ("dayok", "দায়ক"),
    ("dhari", "ধারী"),
    ("mulok", "মূলক"),
    ("jonit", "জনিত"),
    ("bhittik", "ভিত্তিক"),
    ("prapto", "প্রাপ্ত"),
    ("dorshi", "দর্শী"),
    ("khana", "খানা"),
    ("khani", "খানি"),
    ("gulo", "গুলো"),
    ("gula", "গুলা"),
    ("guli", "গুলি"),
    ("der", "দের"),
    ("take", "টাকে"),
    ("tate", "টাতে"),
    ("tar", "টার"),
    ("tay", "টায়"),
    ("ta", "টা"),
    ("purwok", "পূর্বক"),
    ("purbok", "পূর্বক"),
    ("shishto", "বিশিষ্ট"),
    ("biddaloy", "বিদ্যালয়"),
    ("rayon", "রায়ণ"),
    ("ayon", "ায়ন"),
    ("koron", "করণ"),
    ("arshon", "র্শন"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompoundHypothesis {
    pub unified: String,
    pub hyphenated: Option<String>,
    pub stem: String,
    pub suffix: String,
}

/// Decompose a compound token (either hyphenated like "bishwobiddaloy-gulote" or
/// unhyphenated agglutinative compounds like "antorjatikbhabe") using the morphological
/// compound lattice and a stem resolution function.
/// Productive Bengali prefixes (উপসর্গ) ordered longest-first for prefix + root(+suffix) decomposition.
pub const PRODUCTIVE_BENGALI_PREFIXES: &[(&str, &str)] = &[
    ("proti", "প্রতি"),
    ("shoho", "সহ"),
    ("ontor", "অন্তর্"),
    ("bohir", "বহির্"),
    ("punor", "পুনর্"),
    ("shong", "সং"),
    ("pori", "পরি"),
    ("obhi", "অভি"),
    ("odhi", "অধি"),
    ("oti", "অতি"),
    ("upo", "উপ"),
    ("ona", "অনা"),
    ("ono", "অন"),
    ("pro", "প্র"),
    ("sho", "স"),
    ("nir", "নির্"),
    ("dur", "দুর্"),
    ("gor", "গর"),
    ("su", "সু"),
    ("ku", "কু"),
    ("bi", "বি"),
    ("be", "বে"),
    ("o", "অ"),
    ("a", "আ"),
];

fn strip_productive_suffix<F>(lower: &str, resolve_stem: &mut F) -> Option<CompoundHypothesis>
where
    F: FnMut(&str) -> Option<String>,
{
    if lower.len() < 5 {
        return None;
    }
    for &(suf, b_suf) in PRODUCTIVE_COMPOUND_SUFFIXES {
        if suf == "tar" && lower.ends_with("antar") {
            continue;
        }
        if suf == "ta"
            && (lower.ends_with("ota")
                || lower.ends_with("ita")
                || lower.ends_with("nta")
                || lower.ends_with("sta"))
        {
            continue;
        }
        if lower.ends_with(suf) && lower.len() >= suf.len() + 3 {
            let stem = &lower[..lower.len() - suf.len()];
            if let Some(stem_bn) = resolve_stem(stem) {
                if !stem_bn.is_empty() && stem_bn.chars().count() >= 2 {
                    let unified = apply_sandhi_join(&stem_bn, b_suf);
                    let hyphenated = format!("{}-{}", stem_bn, b_suf);
                    return Some(CompoundHypothesis {
                        unified: unified.clone(),
                        hyphenated: if hyphenated != unified {
                            Some(hyphenated)
                        } else {
                            None
                        },
                        stem: stem_bn,
                        suffix: b_suf.to_string(),
                    });
                }
            }
        }
    }
    None
}

/// Decompose unhyphenated or soft-hyphenated compound tokens into root + suffix and/or prefix + root(+suffix).
pub fn decompose_compound_token<F>(input: &str, mut resolve_stem: F) -> Option<CompoundHypothesis>
where
    F: FnMut(&str) -> Option<String>,
{
    if input.is_empty() || !input.is_ascii() {
        return None;
    }
    let lower = input.to_ascii_lowercase();

    // 1. Soft-hyphen compound resolution (e.g. bishwobiddaloy-gulote -> বিশ্ববিদ্যালয়গুলোতে)
    if input.contains('-') && !input.starts_with('-') && !input.ends_with('-') {
        let parts: Vec<&str> = input.split('-').collect();
        if parts.len() >= 2
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        {
            let mut bn_parts = Vec::with_capacity(parts.len());
            for p in &parts {
                if let Some(bn) = resolve_stem(p) {
                    if !bn.is_empty() {
                        bn_parts.push(bn);
                        continue;
                    }
                }
                return None;
            }
            if bn_parts.len() == parts.len() {
                let unified = bn_parts.join("");
                let hyphenated = bn_parts.join("-");
                return Some(CompoundHypothesis {
                    unified: unified.clone(),
                    hyphenated: if hyphenated != unified {
                        Some(hyphenated)
                    } else {
                        None
                    },
                    stem: bn_parts[..bn_parts.len() - 1].join(""),
                    suffix: bn_parts.last().cloned().unwrap_or_default(),
                });
            }
        }
    }

    // 2. Unhyphenated suffix snapping (root + suffix)
    if let Some(hyp) = strip_productive_suffix(&lower, &mut resolve_stem) {
        return Some(hyp);
    }

    // 3. Productive prefix snapping: prefix + root or prefix + root + suffix (len >= 6)
    let has_chat_elongation = lower
        .as_bytes()
        .windows(3)
        .any(|w| w[0].is_ascii_alphabetic() && w[0] == w[1] && w[1] == w[2]);
    if lower.len() >= 6 {
        for &(pref, b_pref) in PRODUCTIVE_BENGALI_PREFIXES {
            if pref.len() == 1 && has_chat_elongation {
                continue;
            }
            if let Some(rest) = lower.strip_prefix(pref) {
                if rest.len() < 3 {
                    continue;
                }
                if let Some(root_bn) = resolve_stem(rest) {
                    if !root_bn.is_empty() && root_bn.chars().count() >= 2 {
                        let unified = format!("{}{}", b_pref, root_bn);
                        let hyphenated = format!("{}-{}", b_pref, root_bn);
                        return Some(CompoundHypothesis {
                            unified,
                            hyphenated: Some(hyphenated),
                            stem: root_bn,
                            suffix: String::new(),
                        });
                    }
                }
                if let Some(rest_hyp) = strip_productive_suffix(rest, &mut resolve_stem) {
                    let unified = format!("{}{}", b_pref, rest_hyp.unified);
                    let hyphenated = format!("{}-{}", b_pref, rest_hyp.unified);
                    return Some(CompoundHypothesis {
                        unified,
                        hyphenated: Some(hyphenated),
                        stem: rest_hyp.stem,
                        suffix: rest_hyp.suffix,
                    });
                }
            }
        }
    }

    None
}

/// Regional dialect verbal inflections (suffix, dialect_form, standard_form)
pub const BENGALI_DIALECT_CONJUGATIONS: &[(&str, &str, &str)] = &[
    ("tasilam", "তাছিলাম", "ছিলাম"),
    ("tasilo", "তাছিল", "ছিল"),
    ("tasila", "তাছিলা", "ছিলা"),
    ("tachi", "তাছি", "ছি"),
    ("tasen", "তাছেন", "ছেন"),
    ("tasi", "তাসি", "ছি"),
    ("taso", "তাছো", "ছো"),
    ("tase", "তাছে", "ছে"),
    ("bone", "বোনে", "বো"),
    ("eika", "েইকা", "ে"),
    ("oiya", "ইয়া", "ে"),
    ("iyum", "ইয়ুম", "ব"),
    ("ram", "রাম", "ছি"),
    ("jka", "জকা", "কা"),
    ("ibo", "ইব", "ব"),
    ("um", "ুম", "ব"),
    ("mu", "মু", "ব"),
    ("os", "স", "িস"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectMorphHypothesis {
    pub dialect: String,
    pub standard: String,
}

/// Decompose a regional dialect verbal form (e.g. kortachi -> করতাছি/করছি, jamu -> যামু/যাব, dhoros -> ধরস/ধরিস)
pub fn decompose_dialect_verbal_token<F>(
    input: &str,
    mut resolve_stem: F,
) -> Option<DialectMorphHypothesis>
where
    F: FnMut(&str) -> Option<String>,
{
    if input.is_empty() || !input.is_ascii() {
        return None;
    }
    let lower = input.to_ascii_lowercase();

    for &(suf, d_form, s_form) in BENGALI_DIALECT_CONJUGATIONS {
        if lower.ends_with(suf) && lower.len() > suf.len() {
            let stem = &lower[..lower.len() - suf.len()];
            if !stem.is_empty() {
                // Suffix "mu" (first-person future dialect) only attaches to authentic verbal roots (dhātus).
                // Prevents non-verbs like "ammu" (stem "am" = আম) from being decomposed into "আমমু" / "আমব".
                if suf == "mu" {
                    const VALID_MU_VERB_STEMS: &[&str] = &[
                        "kor", "za", "ja", "kha", "dekh", "dhor", "bol", "shun", "likh", "por",
                        "chol", "ho", "pa", "de", "ne", "uth", "thak", "as", "ash", "jan", "bujh",
                        "an", "mar", "par", "bos", "jiga",
                    ];
                    if !VALID_MU_VERB_STEMS.contains(&stem) {
                        continue;
                    }
                }

                // If stem starts with 'j' in dialect (e.g. jaitachi, jamu), allow mapping to 'z' (যা)
                let stem_effective = if stem.starts_with('j') && !stem.starts_with("jj") {
                    format!("z{}", &stem[1..])
                } else {
                    stem.to_string()
                };

                if let Some(stem_bn) = resolve_stem(&stem_effective).or_else(|| resolve_stem(stem))
                {
                    if !stem_bn.is_empty() {
                        let dialect = format!("{}{}", stem_bn, d_form);
                        let standard = format!("{}{}", stem_bn, s_form);
                        return Some(DialectMorphHypothesis { dialect, standard });
                    }
                }
            }
        }
    }
    None
}

/// Attempt to extract the underlying base root of an inflected Bengali word recursively
pub fn extract_root_stem(word: &str) -> Option<String> {
    let word = word.trim();
    if word.chars().count() <= 2 {
        return None;
    }

    for &suffix in BENGALI_INFLECTIONAL_SUFFIXES {
        if word.ends_with(suffix) && word.len() > suffix.len() {
            let base = &word[..word.len() - suffix.len()];
            if base.chars().count() >= 2 {
                // In Bengali phonotactics, the genitive marker -র and glide -য় strictly attach to vowel/kar-ending stems
                if suffix == "র" || suffix == "য়" {
                    if let Some(last) = base.chars().last() {
                        if !last.is_kar() && !last.is_vowel() {
                            continue;
                        }
                    }
                }
                let mut clean_base = base.to_string();
                // Handle Sandhi reversals:
                // Strip inserted glide 'য়' when suffix was a vowel inflection
                if clean_base.ends_with('য়') && clean_base.chars().count() >= 3 {
                    clean_base.pop();
                }
                // Reverse ত -> ৎ for words like জগতের -> জগৎ, ভবিষ্যতের -> ভবিষ্যৎ
                return Some(clean_base);
            }
        }
    }

    None
}

/// Extract all candidate stems by checking every applicable suffix rule
pub fn extract_all_candidate_stems(word: &str) -> Vec<String> {
    let word = word.trim();
    if word.chars().count() <= 2 {
        return Vec::new();
    }

    let mut stems = Vec::new();
    for &suffix in BENGALI_INFLECTIONAL_SUFFIXES {
        if word.ends_with(suffix) && word.len() > suffix.len() {
            let base = &word[..word.len() - suffix.len()];
            if base.chars().count() >= 2 {
                // In Bengali phonotactics, the genitive marker -র and glide -য় strictly attach to vowel/kar-ending stems
                if suffix == "র" || suffix == "য়" {
                    if let Some(last) = base.chars().last() {
                        if !last.is_kar() && !last.is_vowel() {
                            continue;
                        }
                    }
                }
                let mut clean_base = base.to_string();
                if clean_base.ends_with('য়') && clean_base.chars().count() >= 3 {
                    clean_base.pop();
                }
                if !stems.contains(&clean_base) {
                    stems.push(clean_base.clone());
                }
                if clean_base.ends_with('ত') {
                    let mut kt_base = clean_base;
                    kt_base.pop();
                    kt_base.push('ৎ');
                    if !stems.contains(&kt_base) {
                        stems.push(kt_base);
                    }
                }
            }
        }
    }

    stems
}

/// Recursively peel multiple layers of affixes to uncover the innermost root lemma
pub fn peel_all_stems(word: &str) -> Vec<String> {
    let mut stems = Vec::new();
    let mut current = word.trim().to_string();

    while let Some(stem) = extract_root_stem(&current) {
        if stem == current || stems.contains(&stem) {
            break;
        }
        stems.push(stem.clone());
        current = stem;
    }

    stems
}

/// Analyze a word and return the full word, candidate extracted stem, and peeled lemmas
pub fn analyze_morphemes(word: &str) -> Vec<String> {
    let mut candidates = Vec::new();
    let word_trimmed = word.trim().to_string();
    if !word_trimmed.is_empty() {
        candidates.push(word_trimmed.clone());
        for stem in peel_all_stems(&word_trimmed) {
            if !candidates.contains(&stem) {
                candidates.push(stem);
            }
        }
    }
    candidates
}

/// Generalized morphological affixes & compounding engine shared across Android, Linux, and Windows.
///
/// Dynamically resolves Tatshama academic prefixes (`oi-`, `shwor-`), bilingual loanword velar
/// onsets (`co`/`ca` -> `k`), compound lattices, dialectal verb conjugations, and dual-stem
/// hyphenated compounds without global singletons.
pub fn resolve_generative_morphology<FConvert, FNoMorph, FTranslit>(
    input: &str,
    db: &crate::phonetic::PhoneticDatabase,
    has_explicit_intent: bool,
    convert: FConvert,
    transliterate_no_morphology: FNoMorph,
    transliterate: FTranslit,
) -> Option<(String, Vec<String>)>
where
    FConvert: Fn(&str) -> String,
    FNoMorph: Fn(&str) -> (String, Vec<String>),
    FTranslit: Fn(&str) -> (String, Vec<String>),
{
    if input.is_empty() || !input.is_ascii() || has_explicit_intent {
        return None;
    }
    let lower = input.to_lowercase();
    if db.lookup_override(input).is_some()
        || db.lookup_override(&lower).is_some()
        || db.lookup_override_inflected(input).is_some()
        || db.lookup_override_inflected(&lower).is_some()
    {
        return None;
    }

    // ── 0. Morphological Compound Lattice (Soft-Hyphen & Unhyphenated Morpheme Snapping) ──
    let def_conv = convert(input);
    let (no_morph_primary, no_morph_cands) =
        if !def_conv.is_empty() && db.is_exact_dictionary_word(&def_conv) {
            (def_conv.clone(), Vec::new())
        } else {
            transliterate_no_morphology(input)
        };
    let is_whole_dict_word = (!def_conv.is_empty() && db.is_exact_dictionary_word(&def_conv))
        || (!no_morph_primary.is_empty()
            && no_morph_primary != input
            && (db.is_exact_dictionary_word(&no_morph_primary)
                || db.trie.contains_exact(&no_morph_primary)))
        || no_morph_cands.iter().any(|c| {
            !c.is_empty()
                && c != input
                && !c.ends_with("টা")
                && (db.is_exact_dictionary_word(c) || db.trie.contains_exact(c))
        });

    if !is_whole_dict_word {
        let resolve_stem = |stem: &str| -> Option<String> {
            if stem.len() >= 3 {
                if let Some((bn_loan, _)) =
                    crate::phonetic::PhoneticDatabase::get_bilingual_loanword(stem)
                {
                    return Some(bn_loan.to_string());
                }
            }
            let (stem_bn, _) = transliterate_no_morphology(stem);
            let effective = if !stem_bn.is_empty() && stem_bn != stem {
                stem_bn
            } else {
                convert(stem)
            };
            if !effective.is_empty()
                && (db.is_exact_dictionary_word(&effective)
                    || db.trie.contains_exact(&effective)
                    || db.lookup_override(stem).is_some()
                    || db.get_frequency(&effective) > 0)
            {
                Some(effective)
            } else {
                None
            }
        };

        if let Some(compound) = decompose_compound_token(input, resolve_stem) {
            let mut cands = vec![compound.unified.clone()];
            if let Some(hyphenated) = compound.hyphenated {
                if hyphenated != compound.unified {
                    cands.push(hyphenated);
                }
            }
            cands.push(input.to_string());
            return Some((compound.unified, cands));
        }
    }

    // ── 1. Academic Tatshama Suffixes & Prefixes ──
    if lower.starts_with("oi") && lower.len() >= 4 {
        let remainder = &lower[2..];
        let (rem_bn, _) = transliterate(remainder);
        let word = format!("ঐ{}", rem_bn);
        return Some((word.clone(), vec![word]));
    }
    if let Some(rest) = lower.strip_prefix("shwor") {
        let (rest_bn, _) = transliterate(rest);
        let word = format!("স্বর{}", rest_bn);
        return Some((word.clone(), vec![word]));
    }
    if lower.starts_with("co") || lower.starts_with("ca") {
        let mut k_form = lower.clone();
        k_form.replace_range(..1, "k");
        if let Some((bn_loan, _)) =
            crate::phonetic::PhoneticDatabase::get_bilingual_loanword(&lower)
                .or_else(|| crate::phonetic::PhoneticDatabase::get_bilingual_loanword(&k_form))
        {
            return Some((bn_loan.to_string(), vec![bn_loan.to_string()]));
        }
    }

    // ── 2. Colloquial & Regional Dialect Verb Morphology ─────────────────────
    let resolve_stem = |stem: &str| -> Option<String> {
        let (stem_bn, _) = transliterate_no_morphology(stem);
        if !stem_bn.is_empty() && stem_bn != stem {
            Some(stem_bn)
        } else {
            let conv = convert(stem);
            if !conv.is_empty() {
                Some(conv)
            } else {
                None
            }
        }
    };
    if let Some(dialect_hyp) = decompose_dialect_verbal_token(&lower, resolve_stem) {
        let mut cands = vec![dialect_hyp.dialect.clone()];
        if dialect_hyp.standard != dialect_hyp.dialect {
            cands.push(dialect_hyp.standard);
        }
        return Some((dialect_hyp.dialect, cands));
    }

    // ── 3. Bengali Dual-Stem Hyphen Compounds ────────────────────────────────
    if lower.contains('-') {
        let parts: Vec<&str> = lower.split('-').collect();
        if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            let p1_str = if parts[0].starts_with("hrisswo") {
                format!("হ্রস্ব{}", &parts[0]["hrisswo".len()..])
            } else {
                let (p, _) = transliterate(parts[0]);
                p
            };
            let p2_str = if parts[1].starts_with("dirgho") {
                format!("দীর্ঘ{}", &parts[1]["dirgho".len()..])
            } else {
                let (p, _) = transliterate(parts[1]);
                p
            };
            if !p1_str.is_empty() && !p2_str.is_empty() {
                let word = format!("{}-{}", p1_str, p2_str);
                return Some((word.clone(), vec![word]));
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_root_stem() {
        assert_eq!(extract_root_stem("কুয়েটে"), Some("কুয়েট".to_string()));
        assert_eq!(extract_root_stem("ঢাবিতে"), Some("ঢাবি".to_string()));
        assert_eq!(extract_root_stem("কম্পিউটারগুলো"), Some("কম্পিউটার".to_string()));
        assert_eq!(extract_root_stem("শিক্ষার্থীদের"), Some("শিক্ষার্থী".to_string()));
        assert_eq!(extract_root_stem("বইটির"), Some("বই".to_string()));
    }

    #[test]
    fn test_sandhi_joins() {
        assert_eq!(apply_sandhi_join("কলম", "টা"), "কলমটা");
        assert_eq!(apply_sandhi_join("বইগুলো", "তে"), "বইগুলোতে");
        assert_eq!(apply_sandhi_join("ভবিষ্যৎ", "ের"), "ভবিষ্যতের");
        assert_eq!(apply_sandhi_join("রং", "ের"), "রঙের");
        assert_eq!(apply_sandhi_join("পা", "ে"), "পায়ে");
    }

    #[test]
    fn test_recursive_peel_stems() {
        let peeled = peel_all_stems("বইগুলোতেই");
        assert!(peeled.contains(&"বইগুলো".to_string()) || peeled.contains(&"বই".to_string()));
    }

    #[test]
    fn test_aspectual_compound_verbal_decomposition() {
        assert_eq!(
            decompose_verbal_form("koredesi"),
            Some("করে দিয়েছি".to_string())
        );
        assert_eq!(
            decompose_verbal_form("koredilam"),
            Some("করে দিলাম".to_string())
        );
        assert_eq!(
            decompose_verbal_form("eshegesi"),
            Some("এসে গেছি".to_string())
        );
        assert_eq!(
            decompose_verbal_form("cholejabo"),
            Some("চলে যাব".to_string())
        );
        assert_eq!(
            decompose_verbal_form("bolefelse"),
            Some("বলে ফেলেছে".to_string())
        );
    }

    #[test]
    fn test_connective_inflected_verbal_decomposition() {
        assert_eq!(
            decompose_verbal_form("koresilam"),
            Some("করেছিলাম".to_string())
        );
        assert_eq!(
            decompose_verbal_form("dekhesilam"),
            Some("দেখেছিলাম".to_string())
        );
    }

    #[test]
    fn test_decompose_compound_token() {
        let resolve = |stem: &str| match stem {
            "antorjatik" => Some("আন্তর্জাতিক".to_string()),
            "bishwobiddaloy" => Some("বিশ্ববিদ্যালয়".to_string()),
            "gulote" => Some("গুলোতে".to_string()),
            "dayitto" => Some("দায়িত্ব".to_string()),
            _ => None,
        };

        // 1. Soft-hyphen compound
        let hyp = decompose_compound_token("bishwobiddaloy-gulote", resolve)
            .expect("Should resolve bishwobiddaloy-gulote");
        assert_eq!(hyp.unified, "বিশ্ববিদ্যালয়গুলোতে");
        assert_eq!(hyp.hyphenated, Some("বিশ্ববিদ্যালয়-গুলোতে".to_string()));

        // 2. Unhyphenated morpheme snapping
        let snap1 = decompose_compound_token("antorjatikbhabe", resolve)
            .expect("Should resolve antorjatikbhabe");
        assert_eq!(snap1.unified, "আন্তর্জাতিকভাবে");

        let snap2 = decompose_compound_token("dayittoshilota", resolve)
            .expect("Should resolve dayittoshilota");
        assert_eq!(snap2.unified, "দায়িত্বশীলতা");
    }

    #[test]
    fn test_decompose_dialect_verbal_token() {
        let resolve = |stem: &str| match stem {
            "kor" => Some("কর".to_string()),
            "za" => Some("যা".to_string()),
            "dhor" => Some("ধর".to_string()),
            _ => None,
        };

        let tachi =
            decompose_dialect_verbal_token("kortachi", resolve).expect("Should resolve kortachi");
        assert_eq!(tachi.dialect, "করতাছি");
        assert_eq!(tachi.standard, "করছি");

        let jamu = decompose_dialect_verbal_token("jamu", resolve).expect("Should resolve jamu");
        assert_eq!(jamu.dialect, "যামু");
        assert_eq!(jamu.standard, "যাব");

        let dhoros =
            decompose_dialect_verbal_token("dhoros", resolve).expect("Should resolve dhoros");
        assert_eq!(dhoros.dialect, "ধরস");
        assert_eq!(dhoros.standard, "ধরিস");
    }
}
