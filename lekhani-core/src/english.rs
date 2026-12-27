//! Pure-Rust English typing tables and helper utilities.
//!
//! Shared across Android, Linux, and Windows frontends for short-word
//! recognition, QWERTY adjacency lookup, casing preservation, contraction/typo
//! lookup, predictive pairs, and glide subsequence matching.

pub const STATIC_SHORT_ENGLISH_WORDS: &[&str] = &[
    "a", "i", "ok", "hi", "to", "no", "go", "in", "on", "at", "is", "am", "he", "me", "we", "fb",
    "id", "ai", "pc", "tv", "so", "my", "by", "up", "it", "as", "or", "if", "do", "an", "us", "ex",
    "vs", "app", "web", "api", "otp", "dev", "doc", "ui", "ux", "os", "ip",
];

/// Adjacent keys on standard QWERTY layout for fast proximity distance calculation.
pub fn get_qwerty_adjacent_keys(c: char) -> &'static [char] {
    match c.to_ascii_lowercase() {
        'q' => &['w', 'a', 's'],
        'w' => &['q', 'e', 'a', 's', 'd'],
        'e' => &['w', 'r', 's', 'd', 'f'],
        'r' => &['e', 't', 'd', 'f', 'g'],
        't' => &['r', 'y', 'f', 'g', 'h'],
        'y' => &['t', 'u', 'g', 'h', 'j'],
        'u' => &['y', 'i', 'h', 'j', 'k'],
        'i' => &['u', 'o', 'j', 'k', 'l'],
        'o' => &['i', 'p', 'k', 'l'],
        'p' => &['o', 'l'],
        'a' => &['q', 'w', 's', 'z'],
        's' => &['w', 'e', 'a', 'd', 'z', 'x'],
        'd' => &['e', 'r', 's', 'f', 'x', 'c'],
        'f' => &['r', 't', 'd', 'g', 'c', 'v'],
        'g' => &['t', 'y', 'f', 'h', 'v', 'b'],
        'h' => &['y', 'u', 'g', 'j', 'b', 'n'],
        'j' => &['u', 'i', 'h', 'k', 'n', 'm'],
        'k' => &['i', 'o', 'j', 'l', 'm'],
        'l' => &['o', 'p', 'k'],
        'z' => &['a', 's', 'x'],
        'x' => &['z', 's', 'd', 'c'],
        'c' => &['x', 'd', 'f', 'v'],
        'v' => &['c', 'f', 'g', 'b'],
        'b' => &['v', 'g', 'h', 'n'],
        'n' => &['b', 'h', 'j', 'm'],
        'm' => &['n', 'j', 'k'],
        _ => &[],
    }
}

/// Matches the casing pattern of `source` and applies it to `target`.
pub fn match_casing(source: &str, target: &str) -> String {
    if source.is_empty() || target.is_empty() {
        return target.to_string();
    }
    let is_all_upper = source
        .chars()
        .all(|c| !c.is_alphabetic() || c.is_uppercase());
    if is_all_upper && source.len() > 1 {
        return target.to_uppercase();
    }
    if target == "I" || target.starts_with("I'") {
        return target.to_string();
    }
    let starts_upper = source.chars().next().is_some_and(|c| c.is_uppercase());
    if starts_upper {
        let mut chars = target.chars();
        match chars.next() {
            None => String::new(),
            Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        }
    } else {
        target.to_lowercase()
    }
}

pub const FALLBACK_ENGLISH_WORDS: &[&str] = &[
    "the",
    "be",
    "to",
    "of",
    "and",
    "a",
    "in",
    "that",
    "have",
    "i",
    "it",
    "for",
    "not",
    "on",
    "with",
    "he",
    "as",
    "you",
    "do",
    "at",
    "this",
    "but",
    "his",
    "by",
    "from",
    "they",
    "we",
    "say",
    "her",
    "she",
    "or",
    "an",
    "will",
    "my",
    "one",
    "all",
    "would",
    "there",
    "their",
    "what",
    "so",
    "up",
    "out",
    "if",
    "about",
    "who",
    "get",
    "which",
    "go",
    "me",
    "when",
    "make",
    "can",
    "like",
    "time",
    "no",
    "just",
    "him",
    "know",
    "take",
    "people",
    "into",
    "year",
    "your",
    "good",
    "some",
    "could",
    "them",
    "see",
    "other",
    "than",
    "then",
    "now",
    "look",
    "only",
    "come",
    "its",
    "over",
    "think",
    "also",
    "back",
    "after",
    "use",
    "two",
    "how",
    "our",
    "work",
    "first",
    "well",
    "way",
    "even",
    "new",
    "want",
    "because",
    "any",
    "these",
    "give",
    "day",
    "most",
    "us",
    "hello",
    "help",
    "here",
    "home",
    "house",
    "hand",
    "high",
    "hold",
    "hope",
    "hard",
    "head",
    "hear",
    "heart",
    "happy",
    "great",
    "world",
    "where",
    "while",
    "water",
    "word",
    "write",
    "without",
    "before",
    "right",
    "still",
    "small",
    "should",
    "number",
    "system",
    "tell",
    "same",
    "place",
    "point",
    "program",
    "play",
    "please",
    "part",
    "problem",
    "question",
    "power",
    "person",
    "phone",
    "post",
    "page",
    "put",
    "public",
    "present",
    "read",
    "really",
    "reason",
    "run",
    "remember",
    "result",
    "school",
    "state",
    "study",
    "student",
    "something",
    "start",
    "set",
    "show",
    "side",
    "seem",
    "service",
    "stand",
    "story",
    "sure",
    "talk",
    "today",
    "together",
    "try",
    "thing",
    "think",
    "turn",
    "under",
    "understand",
    "until",
    "value",
    "very",
    "view",
    "voice",
    "wait",
    "walk",
    "watch",
    "week",
    "woman",
    "work",
    "yes",
    "young",
];

pub const ENGLISH_CONTRACTIONS: &[(&str, &str)] = &[
    ("dont", "don't"),
    ("cant", "can't"),
    ("wont", "won't"),
    ("i", "I"),
    ("i'm", "I'm"),
    ("im", "I'm"),
    ("ive", "I've"),
    ("id", "I'd"),
    ("ill", "I'll"),
    ("youre", "you're"),
    ("theyre", "they're"),
    ("weve", "we've"),
    ("didnt", "didn't"),
    ("isnt", "isn't"),
    ("arent", "aren't"),
    ("wasnt", "wasn't"),
    ("werent", "weren't"),
    ("hasnt", "hasn't"),
    ("havent", "haven't"),
    ("hadnt", "hadn't"),
    ("couldnt", "couldn't"),
    ("shouldnt", "shouldn't"),
    ("wouldnt", "wouldn't"),
    ("thats", "that's"),
    ("whats", "what's"),
    ("lets", "let's"),
    ("heres", "here's"),
    ("theres", "there's"),
    ("youll", "you'll"),
    ("hell", "he'll"),
    ("shell", "she'll"),
    ("itll", "it'll"),
    ("theyd", "they'd"),
    ("youd", "you'd"),
    ("hed", "he'd"),
    ("shed", "she'd"),
    ("wed", "we'd"),
    ("teh", "the"),
    ("hte", "the"),
    ("yuo", "you"),
    ("fom", "from"),
    ("cna", "can"),
    ("nad", "and"),
    ("adn", "and"),
    ("waht", "what"),
    ("wnat", "want"),
    ("recieve", "receive"),
    ("seperate", "separate"),
    ("definately", "definitely"),
];

/// Returns the formatted contraction or typo replacement for `lower_word`, if known.
pub fn lookup_english_contraction(lower_word: &str) -> Option<&'static str> {
    for &(input, target) in ENGLISH_CONTRACTIONS {
        if input == lower_word {
            return Some(target);
        }
    }
    None
}

/// Returns true if the ASCII string contains 3 or more identical consecutive characters.
#[inline]
pub fn has_triple_repeat(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.windows(3).any(|w| w[0] == w[1] && w[1] == w[2])
}

pub const ENGLISH_PREDICTIVE_PAIRS: &[(&[&str], &[&str])] = &[
    (&["how"], &["are", "is", "about", "can", "do"]),
    (&["how", "are"], &["you", "things", "you doing"]),
    (&["thank"], &["you", "you so much"]),
    (&["thanks"], &["for", "a lot", "everyone"]),
    (&["what"], &["is", "are", "do", "about", "happened"]),
    (&["what", "is"], &["your", "the", "that", "this"]),
    (
        &["i"],
        &["am", "will", "have", "would", "think", "can", "want"],
    ),
    (
        &["i", "am"],
        &["fine", "doing", "working", "happy", "sorry"],
    ),
    (&["i", "have"], &["been", "a", "no", "to", "done"]),
    (&["you"], &["are", "can", "have", "will", "know", "need"]),
    (&["let"], &["me", "us", "it", "them"]),
    (&["nice"], &["to", "meeting", "day", "work"]),
    (
        &["good"],
        &["morning", "afternoon", "evening", "night", "luck", "job"],
    ),
    (&["see"], &["you", "later", "soon"]),
    (&["take"], &["care", "time", "your time"]),
    (&["looking"], &["forward", "for", "at"]),
    (
        &["please"],
        &["let", "find", "check", "help", "let me know"],
    ),
    (&["have"], &["a", "been", "to", "you"]),
    (&["do"], &["not", "you", "it"]),
    (&["it"], &["is", "was", "will", "would"]),
    (&["there"], &["is", "are", "was", "were"]),
    (&["where"], &["are", "is", "were"]),
    (&["who"], &["is", "are", "was"]),
    (&["why"], &["is", "are", "did", "not"]),
    (&["can"], &["you", "i", "we", "be"]),
    (&["could"], &["you", "we", "be", "not"]),
    (&["would"], &["you", "be", "like", "not"]),
    (&["will"], &["be", "you", "not", "do"]),
    (&["want"], &["to", "a", "some", "you"]),
    (&["need"], &["to", "a", "some", "help"]),
    (&["going"], &["to", "be", "on", "out"]),
    (&["i", "will"], &["be", "let", "check", "send"]),
    (&["i", "want"], &["to", "it", "you", "a"]),
    (&["i", "need"], &["to", "help", "some", "a"]),
    (&["let", "me"], &["know", "check", "see", "help"]),
    (&["thank", "you"], &["so much", "very much", "for"]),
    (&["happy"], &["birthday", "new year", "to"]),
    (&["on", "my"], &["way", "phone", "side"]),
    (&["in", "the"], &["morning", "evening", "same", "next"]),
    (&["for", "the"], &["first", "next", "help", "update"]),
];

/// Checks whether `word` can be traced as an in-order subsequence along `path_chars`,
/// accommodating consecutive repeated characters (e.g., `'ll'` in `"hello"`).
pub fn matches_glide_subsequence(word: &str, path_chars: &[char]) -> bool {
    let mut path_idx = 0;
    let mut prev_char = '\0';
    for ch in word.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower == prev_char {
            continue;
        }
        prev_char = lower;
        let mut matched = false;
        while path_idx < path_chars.len() {
            if path_chars[path_idx] == lower {
                path_idx += 1;
                matched = true;
                break;
            }
            path_idx += 1;
        }
        if !matched {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_english_helpers() {
        assert_eq!(lookup_english_contraction("dont"), Some("don't"));
        assert_eq!(lookup_english_contraction("teh"), Some("the"));
        assert_eq!(match_casing("Hello", "world"), "World");
        assert_eq!(match_casing("HELLO", "world"), "WORLD");
        assert_eq!(match_casing("im", "I'm"), "I'm");
        assert!(has_triple_repeat("hiiii"));
        assert!(!has_triple_repeat("hi"));
        assert!(get_qwerty_adjacent_keys('f').contains(&'g'));
        let path: Vec<char> = "helo".chars().collect();
        assert!(matches_glide_subsequence("hello", &path));
        assert!(!matches_glide_subsequence("world", &path));
    }
}
