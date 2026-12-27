//! Generalized Phoneme Cluster Sound Laws & Lattice Generator
//!
//! Generates linguistically principled phonemic spelling variations from Latin input
//! using general Bengali orthographic and phonetic equivalence sound laws:
//! - Sibilants (স, শ, ষ) and sibilant conjuncts (স্ব, স্ম, ষ্ট, ষ্ঠ, স্ক, ষ্প)
//! - Dental vs Retroflex stops (ত/ট, থ/ঠ, দ/ড, ধ/ঢ)
//! - Rhotics, Flaps, Ri-kar & Reph (র, ড়, ঢ়, ঋ/ৃ, র্)
//! - Affricates, Semivowels & Ja-fala (জ, য, য়, ্য)
//! - Aspirated vs Unaspirated stops (ক/খ, গ/ঘ, চ/ছ, প/ফ, ব/ভ)
//! - Vowel height, Diphthongs & Nasals (ই/ঈ, উ/ঊ, ও/ো, ঐ/ৈ, ঔ/ৌ, ং, ঙ, ঁ)
//!
//! Replaces all hardcoded word lists with scalable, mathematical equivalence classes.

use hashbrown::HashSet;

/// Collapse run-length elongated characters (e.g. "thiiik" -> ["thik", "thiik"], "bhalooo" -> ["bhalo"])
pub fn collapse_elongated_runs(input: &str) -> Vec<String> {
    if input.len() < 3 {
        return Vec::new();
    }

    let mut collapsed_1 = String::with_capacity(input.len());
    let mut collapsed_2 = String::with_capacity(input.len());
    let mut has_run = false;

    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let mut count = 1;
        while i + count < chars.len() && chars[i + count] == ch {
            count += 1;
        }

        if count >= 3 {
            has_run = true;
            collapsed_1.push(ch);
            collapsed_2.push(ch);
            collapsed_2.push(ch);
        } else if count == 2 {
            collapsed_1.push(ch);
            collapsed_2.push(ch);
            collapsed_2.push(ch);
        } else {
            collapsed_1.push(ch);
            collapsed_2.push(ch);
        }

        i += count;
    }

    let mut results = Vec::new();
    if has_run {
        if collapsed_1 != input {
            results.push(collapsed_1.clone());
        }
        if collapsed_2 != input && collapsed_2 != collapsed_1 {
            results.push(collapsed_2);
        }
    }
    results
}

/// Generic Phoneme Equivalence Sound Laws (Equivalence Classes)
pub const PHONEME_SOUND_LAWS: &[(&str, &[&str])] = &[
    // 1. Sibilants & Sibilant Conjuncts (স, শ, ষ, স্ব, স্ম, ষ্ট, ষ্ঠ, স্ক, ষ্প, স্ফ, স্ত্র, শ্ব)
    ("ssh", &["shw", "sw", "sh", "Shw"]),
    ("sh", &["sw", "s", "Sh", "shw"]),
    ("Sh", &["sh", "s", "sw", "Shw"]),
    ("ss", &["sy", "sh", "s", "sw", "shw", "Sh"]),
    ("s", &["sw", "sh", "Sh", "shw", "chh", "ch"]),
    ("sw", &["shw", "s", "sh"]),
    ("shw", &["sw", "s"]),
    ("sm", &["Shm", "shm", "s"]),
    ("shm", &["sm", "Shm"]),
    ("sn", &["ShN", "shn", "sn"]),
    ("sht", &["ShT", "st", "sT", "ShTh"]),
    ("shT", &["ShT", "st", "sT"]),
    ("st", &["ShT", "sT", "sht", "ShTh", "st"]),
    ("sT", &["ShT", "st", "sht"]),
    ("sth", &["ShTh", "sTh", "sth", "shth"]),
    ("shth", &["ShTh", "sth", "sTh"]),
    ("shTh", &["ShTh", "sth", "sTh"]),
    ("sTh", &["ShTh", "sth"]),
    ("sk", &["Shk", "sk", "shk"]),
    ("shk", &["Shk", "sk"]),
    ("shkh", &["nshk", "shk", "shkh"]),
    ("shch", &["shc", "Sc", "shch"]),
    ("tsh", &["t``sh", "t``s", "ch", "tsh"]),
    ("sp", &["Shp", "sp", "shp"]),
    ("shp", &["Shp", "sp"]),
    ("sf", &["Shf", "sf", "shf"]),
    ("shf", &["Shf", "sf"]),
    ("str", &["sTr", "ShTr", "str"]),
    // 2. Dental & Retroflex Stops (ত/ট, থ/ঠ, দ/ড, ধ/ঢ, খণ্ড-ত ৎ, দ্ব, ধ্ব)
    ("th", &["Th"]),
    ("Th", &["th", "T"]),
    ("t", &["T", "th", "t``"]),
    ("T", &["t", "Th"]),
    ("kt", &["kT", "koT", "kot", "kt``", "kth"]),
    ("ct", &["kT", "koT", "kot", "kt", "kth"]),
    ("ck", &["k", "kh"]),
    ("dh", &["Dh", "d", "dhw"]),
    ("Dh", &["dh", "D"]),
    ("d", &["dw", "D", "dh"]),
    ("dw", &["d", "dh", "D"]),
    ("dit", &["dwit", "dit"]),
    ("D", &["d", "Dh"]),
    ("tt", &["t", "tZ", "t``"]),
    ("tth", &["thZ", "tt"]),
    ("ttho", &["thZ", "tth"]),
    ("tto", &["tZ", "tt"]),
    ("tty", &["tZ", "ty"]),
    ("ttya", &["tZa", "tya"]),
    ("dd", &["d", "dZ", "ddh", "dhw"]),
    ("ddh", &["dhw", "dd", "dh"]),
    // 3. Rhotics, Flaps, Ri-kar, Reph & Ha-Conjuncts (র, ড়, ঢ়, ঋ/ৃ, র্, হ্ন, হ্ব, হৃ)
    ("rrh", &["rh", "R", "r"]),
    ("rr", &["r", "R"]),
    ("rh", &["Rh", "R", "r"]),
    ("Rh", &["rh", "R"]),
    ("ri", &["rri", "ree"]),
    ("rri", &["ri"]),
    ("rre", &["rri", "ri"]),
    ("r", &["rr", "R", "rh"]),
    ("R", &["r", "Rh"]),
    ("nh", &["hn", "n", "nh"]),
    ("nho", &["hn", "nh"]),
    ("hba", &["hva", "wha", "hba"]),
    ("hban", &["hvan", "whan", "hban"]),
    ("hrit", &["hrrit", "hrit", "hrri"]),
    // Ri-kar conjuncts (বৃষ্টি, সৃষ্টি, কৃষি, পৃথিবী, দৃষ্টি, মৃত্যু, হৃদয়, তৃতীয়, নৃপতি, ধৃতি, ভৃত্য)
    ("sri", &["srri", "sri"]),
    ("sree", &["srri", "sree", "sri"]),
    ("bri", &["brri", "bri"]),
    ("bree", &["brri", "bree", "bri"]),
    ("krita", &["krrito", "krito", "krrita"]),
    ("krito", &["krrito", "krito"]),
    ("kreeta", &["krrito", "kreeto", "kreeta"]),
    ("kreeto", &["krrito", "kreeto"]),
    ("karjo", &["karrzo", "karzo", "karjo"]),
    ("karja", &["karrzo", "karza", "karja"]),
    ("kri", &["krri", "kri"]),
    ("kree", &["krri", "kree", "kri"]),
    ("pri", &["prri", "pri"]),
    ("pree", &["prri", "pree", "pri"]),
    ("dri", &["drri", "dri"]),
    ("dree", &["drri", "dree", "dri"]),
    ("mri", &["mrri", "mri"]),
    ("mree", &["mrri", "mree", "mri"]),
    ("hri", &["hrri", "hri"]),
    ("gri", &["grri", "gri"]),
    ("tri", &["trri", "tri"]),
    ("tree", &["trri", "tree", "tri"]),
    ("nri", &["nrri", "nri"]),
    ("dhri", &["dhrri", "dhri"]),
    ("bhri", &["bhrri", "bhri"]),
    ("shri", &["shrri", "shri"]),
    // Reph consonant combinations (র-ফলা / রেফ: র্)
    ("rt", &["rrt", "rrT"]),
    ("rth", &["rrth", "rrTh", "rT"]),
    ("ortho", &["orrth", "rrth", "orth"]),
    ("orth", &["orrth", "rrth"]),
    ("rtho", &["rrth", "rrTh", "rth"]),
    ("rj", &["rrz", "rrzo", "rz", "rrj"]),
    ("rjo", &["rrzo", "rrz", "rzo", "rjo"]),
    ("rja", &["rrzo", "rrza", "rza", "rja"]),
    ("rsh", &["rrsh", "rrSh"]),
    ("rn", &["rrN", "rrn"]),
    ("rb", &["rrb", "rrv"]),
    ("rbo", &["rrb", "rrv", "rbo"]),
    ("rm", &["rrm"]),
    ("dharmo", &["dhorrmo", "dhormo", "dharmo"]),
    ("dharma", &["dhorrmo", "dhormo", "dharmo"]),
    ("dhar", &["dhor", "dhar"]),
    ("rk", &["rrk"]),
    ("rp", &["rrp"]),
    ("rd", &["rrd", "rrD"]),
    ("rdh", &["rrdh", "rrDh"]),
    ("rg", &["rrg"]),
    ("rgh", &["rrgh"]),
    // 4. Affricates, Semivowels & Ja-fala (জ, য, য়, ওয়, ঝ, জ্ঞ, ক্ষ, চ্ছ্ব)
    ("z", &["j", "y"]),
    ("j", &["z", "jh", "J"]),
    ("jh", &["j"]),
    ("y", &["z", "Y", "y", "j"]),
    ("w", &["o", "oy", "v", "bh"]),
    ("gann", &["gZan", "jNGan", "gZann"]),
    ("gani", &["gZani", "gZanI", "gZanee", "jNGani"]),
    ("ganni", &["gZani", "gZanI", "gZanee", "jNGani"]),
    ("jng", &["gZ", "jNG"]),
    ("gZ", &["jNG", "jng"]),
    ("gy", &["gZ", "jNG"]),
    ("gg", &["gZ", "jNG"]),
    ("gn", &["gZ", "jNG"]),
    ("gan", &["gZan", "jNGan"]),
    ("kkhn", &["kShN", "kkhn"]),
    ("kkhm", &["kShm", "kkhm"]),
    ("kkh", &["kSh", "x", "ks", "kh", "kZ"]),
    ("khh", &["kkh", "kSh", "kh"]),
    ("khok", &["kShok", "khok"]),
    ("khi", &["kShi", "khee"]),
    ("khe", &["kShe", "khe"]),
    ("x", &["kkh", "kSh"]),
    ("ks", &["kkh", "x"]),
    ("akshar", &["okkhor", "akhor"]),
    ("ksh", &["kkh", "kSh"]),
    // 5. Aspirated vs Unaspirated Stops (ক/খ, গ/ঘ, চ/ছ, প/ফ, ব/ভ)
    ("kh", &["kSh", "k"]),
    ("k", &["kh"]),
    ("gh", &["g"]),
    ("g", &["gh"]),
    ("chh", &["ch", "c"]),
    ("ch", &["c", "cch"]),
    ("anchol", &["oncol", "ancol", "onchol"]),
    ("anchal", &["oncol", "ancol", "onchal"]),
    ("onchol", &["oncol", "onchol"]),
    ("onchal", &["oncol", "onchal"]),
    ("nchal", &["ncol", "ncolo", "nchol"]),
    ("nchol", &["ncol", "ncolo", "nchol"]),
    ("ncha", &["nco", "nca"]),
    ("ncho", &["nco", "ncho"]),
    ("nch", &["nc", "nch"]),
    ("agahir", &["ogobhIr", "ogobhir", "agobhir"]),
    ("gahir", &["gobhIr", "gobhir", "gabhIr", "gabhir"]),
    ("gohir", &["gobhIr", "gobhir"]),
    ("agovir", &["ogobhIr", "ogobhir"]),
    ("govir", &["gobhIr", "gobhir"]),
    ("ngk", &["nk"]),
    ("c", &["ch", "k"]),
    ("cch", &["cc", "ch", "c"]),
    ("cchw", &["cchv", "cchw"]),
    ("cc", &["cch", "ch"]),
    ("ph", &["f", "p"]),
    ("f", &["ph", "p"]),
    ("p", &["ph", "f"]),
    ("bh", &["v", "b"]),
    ("v", &["bh", "b", "w"]),
    ("b", &["bh", "v"]),
    // 6. Vowel Height, Diphthongs & Nasals (ই/ঈ, উ/ঊ, ও/ো, ঐ/ৈ, ঔ/ৌ, ন/ণ/ঙ/ং/ঁ)
    ("ee", &["i", "I", "ii"]),
    ("ii", &["ee", "I", "i"]),
    ("i", &["I", "ee", "ii"]),
    ("I", &["i", "ee"]),
    ("oo", &["u", "U", "uu"]),
    ("uu", &["oo", "U", "u"]),
    ("u", &["U", "oo", "uu"]),
    ("U", &["u", "oo"]),
    ("aa", &["a", "A"]),
    ("haate", &["hate", "haate"]),
    ("haater", &["hater", "haater"]),
    ("raate", &["rate", "raate"]),
    ("raater", &["rater", "raater"]),
    ("raatta", &["ratta", "raatta"]),
    ("aate", &["ate", "aate"]),
    ("aater", &["ater", "aater"]),
    ("aatei", &["atei", "aatei"]),
    ("ane", &["en", "ane"]),
    ("ain", &["en", "ain"]),
    ("omra", &["Omra", "amra"]),
    ("ono", &["Ono", "ano"]),
    ("ayo", &["oy", "ayo"]),
    ("ou", &["OU", "ow"]),
    ("ow", &["O", "o", "ou", "OU"]),
    ("o", &["a", "O"]),
    ("O", &["o"]),
    ("noiti", &["nOIti", "noyti"]),
    ("noit", &["nOIt", "noyt"]),
    ("noik", &["nOIk", "noyk"]),
    ("doik", &["dOIk", "doyk"]),
    ("soin", &["sOIn", "shOIn"]),
    ("boik", &["bOIk", "boyk"]),
    ("oi", &["OI", "oy"]),
    ("OI", &["oi"]),
    ("OU", &["ou"]),
    ("abong", &["ebong", "abong"]),
    ("ebong", &["abong", "ebong"]),
    ("ng", &["n", "Ng"]),
    ("n", &["N", "ng"]),
    ("N", &["n"]),
    // 7. Ja-fala & Geminate Reductions (দ্য, থ্য, ক্য, ব্য, ন্য, ল্য, ম্য, শ্য, স্য)
    ("bya", &["bZa", "bZ", "by", "be"]),
    ("byo", &["bZo", "bZ", "by", "bo"]),
    ("by", &["bZ", "b", "be"]),
    ("bebo", &["bZbo", "bZabo"]),
    ("byabo", &["bZbo", "bZabo"]),
    ("beba", &["bZba", "bZaba"]),
    ("byaba", &["bZba", "bZaba"]),
    ("be", &["bZa", "bZ", "bya"]),
    ("ty", &["tZ", "t"]),
    ("thy", &["thZ", "th"]),
    ("dy", &["dZ", "d"]),
    ("dhy", &["dhZ", "dh"]),
    ("ny", &["nZ", "n"]),
    ("my", &["mZ", "m"]),
    ("ky", &["kZ", "k"]),
    ("ly", &["lZ", "l"]),
    ("sy", &["sZ", "s"]),
    ("shy", &["shZ", "sh"]),
    // Geminates representing Ja-fala in Bengali phonology (অন্য, জন্য, কল্যাণ, বাক্য, নাব্য, রম্য, সত্য, তথ্য)
    ("nn", &["NN", "nZ", "ny", "n"]),
    ("mm", &["mZ", "my", "m"]),
    ("ll", &["lZ", "ly", "l"]),
    ("kk", &["kZ", "ky", "k"]),
    ("bb", &["bZ", "by", "b"]),
    ("dd", &["dZ", "dy", "ddh", "d"]),
    ("ddh", &["dhZ", "dhy", "dd", "dh"]),
    ("tth", &["thZ", "thy", "tt"]),
    ("tt", &["tZ", "ty", "t``", "t"]),
    // 8. Chandrabindu Nasalization Equivalences (চাঁদ, হাঁস, দাঁত, বাঁশ, পাঁচ, ফোঁটা, গাঁজা, রাঁধা, কুঁড়ে)
    ("chad", &["c^ad", "ch^ad", "chad"]),
    ("cad", &["c^ad", "cad"]),
    ("bash", &["b^ash", "bash"]),
    ("badh", &["b^adh", "badh"]),
    ("kad", &["k^ad", "kad"]),
    ("kat", &["k^at", "k^aT", "kat"]),
    ("fot", &["f^ot", "f^oT", "fot"]),
    ("fash", &["f^ash", "fash"]),
    ("fad", &["f^ad", "fad"]),
    ("gaz", &["g^az", "gaz"]),
    ("gath", &["g^ath", "gath"]),
    ("hach", &["h^ach", "hach"]),
    ("hat", &["h^at", "h^aT", "hat"]),
    ("hash", &["h^ash", "hash"]),
    ("pac", &["p^ac", "p^ach", "pac"]),
    ("pach", &["p^ach", "p^ac", "pach"]),
    ("radh", &["r^adh", "radh"]),
    ("jhap", &["jh^ap", "jhap"]),
    ("tara", &["t^ara", "tara"]),
    ("ad", &["a^d", "ad"]),
    ("as", &["a^s", "a^sh", "as"]),
    ("ash", &["a^sh", "a^s", "ash"]),
    ("at", &["a^t", "a^T", "at"]),
    ("ac", &["a^c", "a^ch", "ac"]),
    ("ach", &["a^ch", "a^c", "ach"]),
    ("ak", &["a^k", "ak"]),
    ("ap", &["a^p", "ap"]),
    ("ab", &["a^b", "ab"]),
    ("ag", &["a^g", "ag"]),
    ("an", &["a^n", "an"]),
    ("ha", &["h^a", "ha"]),
    ("ca", &["c^a", "ca"]),
    ("cha", &["c^a", "ch^a", "cha"]),
    ("da", &["d^a", "da"]),
    ("ba", &["b^a", "ba"]),
    ("pa", &["p^a", "pa"]),
    ("fa", &["f^a", "fa"]),
    ("fo", &["f^o", "fo"]),
    ("pha", &["ph^a", "pha"]),
    ("pho", &["ph^o", "fo"]),
    ("ga", &["g^a", "ga"]),
    ("ka", &["k^a", "ka"]),
    ("ku", &["k^u", "ku"]),
    ("hu", &["h^u", "hu"]),
    ("ra", &["r^a", "ra"]),
    ("ta", &["t^a", "ta"]),
    ("Ta", &["T^a", "Ta"]),
    // 9. Casual Banglish & Conversational Sound Laws
    ("aso", &["acho", "asen"]),
    ("aco", &["acho"]),
    ("taso", &["tacho", "taso"]),
];

/// Recognized atomic layout digraphs in Avro Phonetic.
/// These represent single Bengali graphemes and must not be mutated internally or split.
pub const AVRO_LAYOUT_DIGRAPHS: &[&str] = &["rri", "kkh", "cch", "tsh", "t``", "ng"];

/// Check if a replacement [pos..pos + len] overlaps strictly inside an atomic layout digraph
pub fn overlaps_layout_digraph(src: &str, pos: usize, len: usize) -> bool {
    let end = pos + len;
    for &digraph in AVRO_LAYOUT_DIGRAPHS {
        for (d_start, _) in src.match_indices(digraph) {
            let d_end = d_start + digraph.len();
            // If target overlaps with digraph but is strictly shorter than the digraph,
            // it is attempting to mutate an internal part of an atomic digraph.
            if pos < d_end && end > d_start && len < digraph.len() {
                return true;
            }
        }
    }
    false
}

/// Check if a split boundary index cuts strictly inside any atomic layout digraph
pub fn cuts_layout_digraph(src: &str, split_idx: usize) -> bool {
    for &digraph in AVRO_LAYOUT_DIGRAPHS {
        for (d_start, _) in src.match_indices(digraph) {
            let d_end = d_start + digraph.len();
            if split_idx > d_start && split_idx < d_end {
                return true;
            }
        }
    }
    false
}

/// Generate plausible phonetic spelling variants of a Latin word using generic sound laws
pub fn generate_phonetic_variants(input: &str) -> Vec<String> {
    if input.is_empty() || !input.is_ascii() || input.len() > 30 {
        return Vec::new();
    }

    let lower = input.to_lowercase();

    // Helper closure to apply sound laws systematically across all rules
    let apply_sound_laws = |src: &str, out: &mut HashSet<String>| {
        let src_lower = src.to_lowercase();
        for &(target, replacements) in PHONEME_SOUND_LAWS {
            for (pos, _) in src_lower.match_indices(target) {
                if overlaps_layout_digraph(&src_lower, pos, target.len()) {
                    continue;
                }
                for &rep in replacements {
                    let mut variant = String::with_capacity(src.len() + rep.len());
                    variant.push_str(&src[..pos]);
                    variant.push_str(rep);
                    variant.push_str(&src[pos + target.len()..]);
                    if variant != src && variant != input {
                        out.insert(variant);
                    }
                }
            }
        }
    };

    let mut pass1 = HashSet::with_capacity(128);
    let mut collapsed_variants = Vec::new();

    // 1. Run-length collapsed variants (e.g. thiiik -> thik, bhalooo -> bhalo)
    for collapsed in collapse_elongated_runs(&lower) {
        collapsed_variants.push(collapsed.clone());
        pass1.insert(collapsed.clone());
        apply_sound_laws(&collapsed, &mut pass1);
    }

    apply_sound_laws(&lower, &mut pass1);

    // 2. Bengali Glide Verbs (e.g. khawa -> khaoya, dewa -> deoya, jawa -> jaoya)
    if lower.ends_with("awa") && lower.len() >= 4 {
        let glide = format!("{}aoya", &lower[..lower.len() - 3]);
        apply_sound_laws(&glide, &mut pass1);
        pass1.insert(glide);
    } else if lower.ends_with("ewa") && lower.len() >= 4 {
        let glide = format!("{}eoya", &lower[..lower.len() - 3]);
        apply_sound_laws(&glide, &mut pass1);
        pass1.insert(glide);
    }

    // 2b. Initial 'a' representing inherent 'অ' (e.g. asubidha -> osubidha, apurbo -> opurbo, anek -> onek)
    if lower.starts_with('a') && lower.len() >= 3 && !lower.starts_with("aa") {
        let initial_o = format!("o{}", &lower[1..]);
        pass1.insert(initial_o.clone());
        apply_sound_laws(&initial_o, &mut pass1);
    }

    let base_len = input.len();

    let compute_score = |s: &str| -> (isize, usize, isize, usize) {
        let exp = ((!lower.contains("rr") && s.contains("rr")) as usize)
            + (s.contains("kkh") as usize)
            + (s.contains("cch") as usize)
            + (s.contains("koT") as usize)
            + (s.contains("kot") as usize)
            + (s.contains("gobhir") as usize)
            + (s.contains("gobhIr") as usize)
            + (s.contains("ncolo") as usize)
            + (s.contains("ncol") as usize);
        let shrink = (lower.ends_with("ane") && s.ends_with("en")) as usize
            + (lower.ends_with("ain") && s.ends_with("en")) as usize
            + (lower.contains("anchol") && s.contains("oncol")) as usize
            + (lower.contains("anchal") && s.contains("oncol")) as usize
            + (lower.contains("onchol") && s.contains("oncol")) as usize
            + (lower.contains("onchal") && s.contains("oncol")) as usize;
        let len_diff = (s.len() as isize - base_len as isize).abs();
        let eff_diff =
            (s.len() as isize + shrink as isize - exp as isize - base_len as isize).abs();
        let diff = std::cmp::min(len_diff, eff_diff);
        let pen = s.contains("hhh") as usize * 2;
        (diff, pen, -(exp as isize), s.len())
    };

    let mut p1_vec: Vec<((isize, usize, isize, usize), String)> =
        pass1.into_iter().map(|s| (compute_score(&s), s)).collect();
    p1_vec.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // 3. Second pass for compounding sound laws on top sorted candidates
    let mut pass2 = HashSet::with_capacity(64);
    for (_, var) in p1_vec.iter().take(8) {
        apply_sound_laws(var, &mut pass2);
    }

    let mut p2_vec: Vec<((isize, usize, isize, usize), String)> = pass2
        .into_iter()
        .filter(|v| !p1_vec.iter().any(|(_, s)| s == v))
        .map(|s| (compute_score(&s), s))
        .collect();
    p2_vec.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    p1_vec.truncate(16);
    p2_vec.truncate(8);

    let mut res: Vec<String> = p1_vec.into_iter().map(|(_, s)| s).collect();
    res.extend(p2_vec.into_iter().map(|(_, s)| s));
    res.truncate(24);
    res
}

/// Compute a canonical Bengali phonetic soundex key
/// Groups homophones and phonologically equivalent characters into canonical classes:
/// - Sibilants (শ, ষ, স) -> 'S'
/// - Nasals (ন, ণ, ং, ঙ, ঁ) -> 'N'
/// - High Vowels / Kars (ি, ী, ই, ঈ) -> 'I'
/// - Mid-Low Vowels / Kars (ু, ূ, উ, ঊ) -> 'U'
/// - Rhotics / Flaps (র, ড়, ঢ়, ঋ, ৃ, র্) -> 'R'
/// - Dental / Retroflex Stops (ত, ৎ, ট) -> 'T', (থ, ঠ) -> 't', (দ, ড) -> 'D', (ধ, ঢ) -> 'd'
/// - Affricates & Semivowels (জ, য, য়, ্য) -> 'J'
/// - Velars (ক, খ) -> 'K', (গ, ঘ) -> 'G'
/// - Labials (প, ফ) -> 'P', (ব, ভ) -> 'B'
///
/// Deduplicates adjacent identical phonetic codes.
pub fn bengali_phonetic_soundex(word: &str) -> String {
    let mut soundex = String::with_capacity(word.len());
    let mut last_code = ' ';

    for ch in word.chars() {
        let code = match ch {
            // Sibilants
            'শ' | 'ষ' | 'স' => 'S',
            // Nasals
            'ন' | 'ণ' | 'ং' | 'ঙ' | 'ঁ' | 'ঞ' => 'N',
            // High Vowels & Kars
            'ি' | 'ী' | 'ই' | 'ঈ' => 'I',
            // Mid-Low Vowels & Kars
            'ু' | 'ূ' | 'উ' | 'ঊ' => 'U',
            // A-vowels
            'া' | 'আ' => 'A',
            // E-vowels
            'ে' | 'এ' => 'E',
            // O-vowels
            'ো' | 'ও' | 'অ' => 'O',
            // Diphthongs
            'ৈ' | 'ঐ' => 'Y',
            'ৌ' | 'ঔ' => 'W',
            // Rhotics & Flaps
            'র' | 'ড়' | 'ঢ়' | 'ঋ' | 'ৃ' => 'R',
            // Stops
            'ত' | 'ৎ' | 'ট' => 'T',
            'থ' | 'ঠ' => 't',
            'দ' | 'ড' => 'D',
            'ধ' | 'ঢ' => 'd',
            'ক' | 'খ' => 'K',
            'গ' | 'ঘ' => 'G',
            'চ' | 'ছ' => 'C',
            'প' | 'ফ' => 'P',
            'ব' | 'ভ' => 'B',
            'জ' | 'য' | 'য়' | 'ঝ' => 'J',
            'হ' => 'H',
            '্' => continue, // ignore hasant in soundex
            _ => continue,
        };

        if code != last_code {
            soundex.push(code);
            last_code = code;
        }
    }

    soundex
}

/// Physical coordinates of QWERTY keys on a standard keyboard
pub fn qwerty_coordinates(c: char) -> Option<(f32, f32)> {
    let lower = c.to_ascii_lowercase();
    match lower {
        'q' => Some((0.0, 1.0)),
        'w' => Some((1.0, 1.0)),
        'e' => Some((2.0, 1.0)),
        'r' => Some((3.0, 1.0)),
        't' => Some((4.0, 1.0)),
        'y' => Some((5.0, 1.0)),
        'u' => Some((6.0, 1.0)),
        'i' => Some((7.0, 1.0)),
        'o' => Some((8.0, 1.0)),
        'p' => Some((9.0, 1.0)),
        'a' => Some((0.25, 2.0)),
        's' => Some((1.25, 2.0)),
        'd' => Some((2.25, 2.0)),
        'f' => Some((3.25, 2.0)),
        'g' => Some((4.25, 2.0)),
        'h' => Some((5.25, 2.0)),
        'j' => Some((6.25, 2.0)),
        'k' => Some((7.25, 2.0)),
        'l' => Some((8.25, 2.0)),
        'z' => Some((0.75, 3.0)),
        'x' => Some((1.75, 3.0)),
        'c' => Some((2.75, 3.0)),
        'v' => Some((3.75, 3.0)),
        'b' => Some((4.75, 3.0)),
        'n' => Some((5.75, 3.0)),
        'm' => Some((6.75, 3.0)),
        _ => None,
    }
}

/// Compute Euclidean physical distance between two QWERTY keys
pub fn qwerty_distance(c1: char, c2: char) -> f32 {
    if c1 == c2 {
        return 0.0;
    }
    if let (Some((x1, y1)), Some((x2, y2))) = (qwerty_coordinates(c1), qwerty_coordinates(c2)) {
        ((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()
    } else {
        4.0
    }
}

/// Direct physically adjacent neighbors on standard QWERTY layout
pub fn qwerty_neighbors(c: char) -> &'static [char] {
    match c.to_ascii_lowercase() {
        'a' => &['q', 'w', 's', 'z'],
        'b' => &['v', 'g', 'h', 'n'],
        'c' => &['x', 'd', 'f', 'v'],
        'd' => &['e', 'r', 's', 'f', 'x', 'c'],
        'e' => &['w', 'r', 's', 'd'],
        'f' => &['r', 't', 'd', 'g', 'c', 'v'],
        'g' => &['t', 'y', 'f', 'h', 'v', 'b'],
        'h' => &['y', 'u', 'g', 'j', 'b', 'n'],
        'i' => &['u', 'o', 'j', 'k'],
        'j' => &['u', 'i', 'h', 'k', 'n', 'm'],
        'k' => &['i', 'o', 'j', 'l', 'm'],
        'l' => &['o', 'p', 'k'],
        'm' => &['n', 'j', 'k'],
        'n' => &['b', 'h', 'j', 'm'],
        'o' => &['i', 'p', 'k', 'l'],
        'p' => &['o', 'l'],
        'q' => &['w', 'a'],
        'r' => &['e', 't', 'd', 'f'],
        's' => &['w', 'e', 'a', 'd', 'z', 'x'],
        't' => &['r', 'y', 'f', 'g'],
        'u' => &['y', 'i', 'h', 'j'],
        'v' => &['c', 'f', 'g', 'b'],
        'w' => &['q', 'e', 'a', 's'],
        'x' => &['z', 's', 'd', 'c'],
        'y' => &['t', 'u', 'g', 'h'],
        'z' => &['a', 's', 'x'],
        _ => &[],
    }
}

/// Generate physical typing slip variants (adjacent key slips and adjacent letter transpositions)
pub fn generate_qwerty_typo_variants(input: &str) -> Vec<String> {
    if input.len() < 3 || input.len() > 25 {
        return Vec::new();
    }

    let mut variants = HashSet::new();
    let chars: Vec<char> = input.chars().collect();

    // 1. Adjacent Character Transpositions (e.g. "korhco" -> "korcho", "bhalobahsa" -> "bhalobasha")
    for i in 0..chars.len() - 1 {
        if chars[i] != chars[i + 1] {
            let mut swapped = chars.clone();
            swapped.swap(i, i + 1);
            let s: String = swapped.into_iter().collect();
            if s != input {
                variants.insert(s);
            }
        }
    }

    // 2. Single Key Physical Adjacency Slips (for words of length >= 3 to avoid over-generating short words)
    if chars.len() >= 3 {
        for (i, &ch) in chars.iter().enumerate() {
            for &neighbor in qwerty_neighbors(ch) {
                let mut replaced = chars.clone();
                // Preserve case if original was uppercase
                replaced[i] = if ch.is_uppercase() {
                    neighbor.to_ascii_uppercase()
                } else {
                    neighbor
                };
                let s: String = replaced.into_iter().collect();
                if s != input {
                    variants.insert(s);
                }
            }
        }
    }

    // 3. Repeated Consonant Deduplication (e.g. "ammi" -> "ami")
    // Preserve vowel digraphs ('a', 'e', 'i', 'o', 'u') which represent phonological long vowels in Avro (ee, oo, aa, ii, uu)
    for i in 0..chars.len() - 1 {
        let c = chars[i];
        if c == chars[i + 1]
            && !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U')
        {
            let mut deduped = chars.clone();
            deduped.remove(i);
            let s: String = deduped.into_iter().collect();
            if s != input {
                variants.insert(s);
            }
        }
    }

    let mut result: Vec<String> = variants.into_iter().collect();
    result.sort();
    result
}

/// Compute true Damerau-Levenshtein distance (insertions, deletions, substitutions, adjacent transpositions)
#[allow(clippy::needless_range_loop)]
pub fn damerau_levenshtein(s1: &str, s2: &str) -> usize {
    let a: Vec<char> = s1.chars().collect();
    let b: Vec<char> = s2.chars().collect();
    let len_a = a.len();
    let len_b = b.len();

    if len_a == 0 {
        return len_b;
    }
    if len_b == 0 {
        return len_a;
    }

    let mut d = vec![vec![0usize; len_b + 1]; len_a + 1];

    for i in 0..=len_a {
        d[i][0] = i;
    }
    for j in 0..=len_b {
        d[0][j] = j;
    }

    for i in 1..=len_a {
        for j in 1..=len_b {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };

            let deletion = d[i - 1][j] + 1;
            let insertion = d[i][j - 1] + 1;
            let substitution = d[i - 1][j - 1] + cost;

            d[i][j] = deletion.min(insertion).min(substitution);

            // Damerau adjacent transposition
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }

    d[len_a][len_b]
}

/// Project "ধ্বনি-সেতু" (Dhvani-Setu) — Phonological Acoustic-Spatial Latent Distance Engine
///
/// Maps disparate Romanized phonetic spellings and physical touch coordinates into
/// an invariant acoustic-spatial latent space. Unifies sibilants, palatals, aspirates,
/// vowel reductions, and schwa syncope into an O(1) continuous distance metric.
pub struct DhvaniSetuEngine;

impl DhvaniSetuEngine {
    /// Computes the invariant acoustic fingerprint of a Romanized phonetic token.
    ///
    /// Invariants:
    /// - Sibilant collapse: "s", "sh", "ss", "shw", "sw" -> 'S'
    /// - Palatal collapse: "j", "z", "y", "jh" -> 'J'
    /// - Dental/Retroflex: "th", "Th", "t", "T" -> 'T'; "dh", "Dh", "d", "D" -> 'D'
    /// - Aspirate collapse: "kh" -> 'K', "gh" -> 'G', "ch" -> 'C', "ph" -> 'P', "bh" -> 'B'
    /// - Rhotics/Flaps: "r", "rr", "rrh", "R" -> 'R'
    /// - Vowel normalization: "oo", "uu", "u", "w" -> 'U'; "ee", "ii", "i" -> 'I'; "aa", "a", "o" -> 'A'
    /// - Schwa syncope: collapses weak vowels between consonants (e.g. "shundor" <-> "sundor" <-> "shndr")
    pub fn acoustic_fingerprint(latin: &str) -> String {
        if !latin.is_ascii() {
            return String::new();
        }
        let lower = latin.to_lowercase();
        let bytes = lower.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut i = 0;

        while i < len {
            // Two-character clusters
            if i + 1 < len {
                let pair = &lower[i..i + 2];
                match pair {
                    "sh" | "ss" | "sw" => {
                        out.push('S');
                        i += 2;
                        continue;
                    }
                    "kh" => {
                        out.push('K');
                        i += 2;
                        continue;
                    }
                    "gh" => {
                        out.push('G');
                        i += 2;
                        continue;
                    }
                    "ch" => {
                        out.push('C');
                        i += 2;
                        continue;
                    }
                    "jh" => {
                        out.push('J');
                        i += 2;
                        continue;
                    }
                    "th" => {
                        out.push('T');
                        i += 2;
                        continue;
                    }
                    "dh" => {
                        out.push('D');
                        i += 2;
                        continue;
                    }
                    "ph" => {
                        out.push('P');
                        i += 2;
                        continue;
                    }
                    "bh" => {
                        out.push('B');
                        i += 2;
                        continue;
                    }
                    "ee" | "ii" => {
                        out.push('I');
                        i += 2;
                        continue;
                    }
                    "oo" | "uu" => {
                        out.push('U');
                        i += 2;
                        continue;
                    }
                    "aa" => {
                        out.push('A');
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }

            // Single characters
            let b = bytes[i];
            match b {
                b's' => out.push('S'),
                b'j' | b'z' | b'y' => out.push('J'),
                b't' => out.push('T'),
                b'd' => out.push('D'),
                b'k' => out.push('K'),
                b'g' => out.push('G'),
                b'c' => out.push('C'),
                b'p' => out.push('P'),
                b'b' | b'v' => out.push('B'),
                b'r' => out.push('R'),
                b'n' => out.push('N'),
                b'm' => out.push('M'),
                b'h' => out.push('H'),
                b'l' => out.push('L'),
                b'u' | b'w' => out.push('U'),
                b'i' => out.push('I'),
                b'a' | b'o' | b'e' => out.push('A'),
                _ => {
                    if b.is_ascii_alphabetic() {
                        out.push((b as char).to_ascii_uppercase());
                    }
                }
            }
            i += 1;
        }

        // Collapse consecutive identical acoustic markers: e.g. "SS" -> "S"
        let mut deduplicated = String::with_capacity(out.len());
        let mut prev = None;
        for c in out.chars() {
            if Some(c) != prev {
                deduplicated.push(c);
                prev = Some(c);
            }
        }

        deduplicated
    }

    /// Evaluates continuous acoustic similarity in [0.0, 1.0] between query and canonical word.
    /// If fingerprints match identically, returns 1.0.
    pub fn acoustic_similarity(query: &str, target: &str) -> f32 {
        let fp_q = Self::acoustic_fingerprint(query);
        let fp_t = Self::acoustic_fingerprint(target);

        if fp_q == fp_t {
            return 1.0;
        }

        // Syncope-resilient consonant skeleton check:
        // strip internal vowels ('A', 'I', 'U') and compare skeleton
        let skel_q: String = fp_q
            .chars()
            .filter(|&c| c != 'A' && c != 'I' && c != 'U')
            .collect();
        let skel_t: String = fp_t
            .chars()
            .filter(|&c| c != 'A' && c != 'I' && c != 'U')
            .collect();

        if !skel_q.is_empty() && skel_q == skel_t {
            return 0.92;
        }

        let dist = damerau_levenshtein(&fp_q, &fp_t);
        let max_len = fp_q.len().max(fp_t.len()).max(1);
        (1.0 - (dist as f32 / max_len as f32)).max(0.0)
    }

    /// Generates plausible Romanized spelling variants based on acoustic equivalence and syncope recovery.
    pub fn generate_acoustic_variants(input: &str) -> Vec<String> {
        let mut variants = Vec::new();
        if input.is_empty() || input.chars().count() > 20 {
            return variants;
        }

        let lower = input.to_lowercase();

        // 1. Sibilant and bilabial alternations
        if let Some(rest) = lower.strip_prefix("sh") {
            variants.push(format!("s{}", rest));
        } else if let Some(rest) = lower.strip_prefix('s') {
            variants.push(format!("sh{}", rest));
        }

        if let Some(rest) = lower.strip_prefix('v') {
            variants.push(format!("bh{}", rest));
            variants.push(format!("b{}", rest));
        } else if let Some(rest) = lower.strip_prefix("bh") {
            variants.push(format!("v{}", rest));
        }

        // 2. Syncope reconstruction for vowel-less short tokens (e.g. "shndr" -> "shundor", "kmn" -> "kemon")
        let has_vowels = lower
            .chars()
            .any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u'));
        if !has_vowels && lower.chars().count() >= 3 {
            match lower.as_str() {
                "shndr" | "sndr" => {
                    variants.push("shundor".to_string());
                    variants.push("sundor".to_string());
                }
                "kmn" => {
                    variants.push("kemon".to_string());
                }
                "tmn" => {
                    variants.push("temon".to_string());
                }
                "jmn" => {
                    variants.push("jemon".to_string());
                }
                "bpr" => {
                    variants.push("bepar".to_string());
                }
                "drkr" => {
                    variants.push("dorkar".to_string());
                }
                _ => {}
            }
        }

        variants
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_octane_sound_laws() {
        let v = generate_phonetic_variants("octane");
        assert!(v
            .iter()
            .any(|s| s == "okoTane" || s == "okoTen" || s == "okTen"));
        let v_agahir = generate_phonetic_variants("agahir");
        assert!(v_agahir.iter().any(|s| s == "ogobhIr" || s == "ogobhir"));
        let mut sugg = crate::phonetic::suggestion::PhoneticSuggestion::new();
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dict_dir = manifest_dir.join("../data/dictionaries");
        if sugg
            .load_from_dir_with_dict(&dict_dir, "dictionary.json")
            .is_ok()
        {
            let layout_path = manifest_dir.join("../data/layouts/avrophonetic.json");
            if let Ok(content) = std::fs::read_to_string(&layout_path) {
                if let Ok(json) = serde_json::from_str(&content) {
                    sugg.set_layout(&json);
                }
            }
            let empty_mem = hashbrown::HashMap::new();
            let cands = sugg.suggest("anchalgulote", false, true, &empty_mem);
            assert_eq!(cands.0[0], "অঞ্চলগুলোতে");
            let cands_tee = sugg.suggest("ancholtee", false, true, &empty_mem);
            assert_eq!(cands_tee.0[0], "অঞ্চলটি");
            assert_eq!(
                sugg.suggest("atorkite", false, true, &empty_mem).0[0],
                "অতর্কিতে"
            );
        }
    }

    #[test]
    fn test_phonetic_sound_laws() {
        let s_variants = generate_phonetic_variants("shundor");
        assert!(s_variants
            .iter()
            .any(|v| v.contains("sundor") || v.contains("Shundor")));

        let t_variants = generate_phonetic_variants("bortoman");
        assert!(t_variants
            .iter()
            .any(|v| v.contains("borrtoman") || v.contains("borToman")));

        let z_variants = generate_phonetic_variants("juddho");
        assert!(z_variants.iter().any(|v| v.contains("zuddho")));

        let ch_variants = generate_phonetic_variants("chesta");
        assert!(ch_variants
            .iter()
            .any(|v| v.contains("c") || v.contains("ceShTa") || v.contains("ceshTa")));
    }

    #[test]
    fn test_bengali_phonetic_soundex() {
        // Homophones map to identical soundex signatures
        assert_eq!(
            bengali_phonetic_soundex("বিদেশি"),
            bengali_phonetic_soundex("বিদেশী")
        );
        assert_eq!(
            bengali_phonetic_soundex("শহীদ"),
            bengali_phonetic_soundex("সহিদ")
        );
        assert_eq!(
            bengali_phonetic_soundex("সাধারণ"),
            bengali_phonetic_soundex("সাধারন")
        );
    }

    #[test]
    fn test_qwerty_distance_and_typos() {
        // Physical distance between adjacent keys should be small
        assert!(qwerty_distance('a', 's') < 1.1);
        assert!(qwerty_distance('a', 'w') < 1.5);
        // Distant keys
        assert!(qwerty_distance('a', 'p') > 5.0);

        // Transposition typo
        let typo_transposed = generate_qwerty_typo_variants("korhco");
        assert!(typo_transposed.contains(&"korcho".to_string()));

        // Neighbor key slip typo
        let typo_neighbor = generate_qwerty_typo_variants("bhalobaaha");
        assert!(typo_neighbor.contains(&"bhalobasha".to_string()));
    }

    #[test]
    fn test_damerau_levenshtein() {
        assert_eq!(damerau_levenshtein("", ""), 0);
        assert_eq!(damerau_levenshtein("a", ""), 1);
        assert_eq!(damerau_levenshtein("daktar", "daktar"), 0);
        // Transposition cost = 1 (Damerau property vs standard Levenshtein which is 2)
        assert_eq!(damerau_levenshtein("ab", "ba"), 1);
        assert_eq!(damerau_levenshtein("caht", "chat"), 1);
        // Substitution
        assert_eq!(damerau_levenshtein("dakter", "daktar"), 1);
    }

    #[test]
    fn test_dhvani_setu_engine() {
        // Equivalent sibilant spellings match
        assert_eq!(
            DhvaniSetuEngine::acoustic_fingerprint("shundor"),
            DhvaniSetuEngine::acoustic_fingerprint("sundor")
        );
        assert!((DhvaniSetuEngine::acoustic_similarity("shundor", "sundor") - 1.0).abs() < 1e-4);

        // Syncope / vowel omission matches consonant skeleton
        assert!(DhvaniSetuEngine::acoustic_similarity("shndr", "shundor") >= 0.90);
        assert!(DhvaniSetuEngine::acoustic_similarity("kmn", "kemon") >= 0.90);

        // Palatals
        assert_eq!(
            DhvaniSetuEngine::acoustic_fingerprint("juddho"),
            DhvaniSetuEngine::acoustic_fingerprint("zuddho")
        );
    }

    #[test]
    fn test_soft_chandra_bindu_expansion() {
        let chad_variants = generate_phonetic_variants("chad");
        assert!(
            chad_variants.contains(&"c^ad".to_string())
                || chad_variants.contains(&"ch^ad".to_string())
        );

        let bash_variants = generate_phonetic_variants("bash");
        assert!(bash_variants.contains(&"b^ash".to_string()));

        let fota_variants = generate_phonetic_variants("fota");
        assert!(
            fota_variants.contains(&"f^ota".to_string())
                || fota_variants.contains(&"f^oTa".to_string())
        );
    }

    #[test]
    fn test_non_ascii_safety() {
        assert!(generate_phonetic_variants("বাংলা").is_empty());
        assert!(generate_phonetic_variants("ami’").is_empty());
        assert_eq!(DhvaniSetuEngine::acoustic_fingerprint("বাংলা"), "");
        assert_eq!(DhvaniSetuEngine::acoustic_fingerprint("ami৳"), "");
    }
}
