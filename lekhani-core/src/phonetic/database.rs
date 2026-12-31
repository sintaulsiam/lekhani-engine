use crate::emojis::EmojiMap;
use crate::phonetic::overrides::{OverrideEntry, ZeroCopyOverrides};
use crate::phonetic::AutonomousLearner;
use crate::snippets::SnippetManager;
use crate::trie::PrefixTrie;
use hashbrown::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

pub type PhoneticOverrideMap = HashMap<String, Vec<(String, f32)>>;

/// Compact, flat-arena phonetic skeleton reverse index.
/// Supports both in-memory `Vec`s (when rebuilt dynamically) and zero-copy
/// `memmap2::Mmap` backing (`LKSK` v1) for ~0 MB Private Dirty RAM and instant boot.
#[derive(Debug, Clone)]
pub enum CompactSkeletonIndex {
    Heap {
        hashes: Vec<u64>,
        ranges: Vec<(u32, u8)>,
        indices: Vec<u32>,
    },
    Mmap(Arc<MmapSkeletonBacking>),
}

#[derive(Debug)]
pub struct MmapSkeletonBacking {
    mmap: memmap2::Mmap,
    hash_count: usize,
    index_count: usize,
    dict_hash: u64,
}

impl MmapSkeletonBacking {
    const MAGIC: &'static [u8; 4] = b"LKSK";
    // v2: indices match MmapTrieBacking order (base[0..base_len] followed by overlay[base_len..]).
    const VERSION: u32 = 2;
    const HEADER_LEN: usize = 24;

    #[inline]
    fn hashes_offset() -> usize {
        Self::HEADER_LEN
    }

    #[inline]
    fn ranges_offset(&self) -> usize {
        Self::HEADER_LEN + self.hash_count * 8
    }

    #[inline]
    fn indices_offset(&self) -> usize {
        Self::HEADER_LEN + self.hash_count * 16
    }

    #[inline]
    fn hash_at(&self, i: usize) -> u64 {
        let off = Self::hashes_offset() + i * 8;
        let bytes = &self.mmap[off..off + 8];
        u64::from_le_bytes(bytes.try_into().unwrap())
    }

    #[inline]
    fn range_at(&self, i: usize) -> (u32, u8) {
        let off = self.ranges_offset() + i * 8;
        let start = u32::from_le_bytes(self.mmap[off..off + 4].try_into().unwrap());
        let len = self.mmap[off + 4];
        (start, len)
    }

    #[inline]
    fn index_slice(&self, start: usize, len: usize) -> &[u32] {
        let Some(off) = start
            .checked_mul(4)
            .and_then(|o| self.indices_offset().checked_add(o))
        else {
            return &[];
        };
        let Some(byte_len) = len.checked_mul(4) else {
            return &[];
        };
        let Some(end) = off.checked_add(byte_len) else {
            return &[];
        };
        if end > self.mmap.len() {
            return &[];
        }
        // indices_offset is 8-byte aligned (HEADER_LEN=24, hash_count*16), so u32 alignment is guaranteed.
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(off) as *const u32, len) }
    }
}

impl Default for CompactSkeletonIndex {
    fn default() -> Self {
        Self::Heap {
            hashes: Vec::new(),
            ranges: Vec::new(),
            indices: Vec::new(),
        }
    }
}

impl CompactSkeletonIndex {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Heap { hashes, .. } => hashes.len(),
            Self::Mmap(m) => m.hash_count,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn total_values(&self) -> usize {
        match self {
            Self::Heap { indices, .. } => indices.len(),
            Self::Mmap(m) => m.index_count,
        }
    }

    #[inline]
    pub fn memory_usage(&self) -> usize {
        match self {
            Self::Heap {
                hashes,
                ranges,
                indices,
            } => {
                hashes.capacity() * std::mem::size_of::<u64>()
                    + ranges.capacity() * std::mem::size_of::<(u32, u8)>()
                    + indices.capacity() * std::mem::size_of::<u32>()
            }
            Self::Mmap(_) => 0, // Backed by clean OS mmap pages, 0 heap bytes
        }
    }

    #[inline]
    pub fn get_indices(&self, skeleton: &str) -> &[u32] {
        let h = skeleton_hash(skeleton);
        match self {
            Self::Heap {
                hashes,
                ranges,
                indices,
            } => match hashes.binary_search(&h) {
                Ok(pos) => {
                    let (start, len) = ranges[pos];
                    let s = start as usize;
                    let e = s + len as usize;
                    indices.get(s..e).unwrap_or(&[])
                }
                Err(_) => &[],
            },
            Self::Mmap(m) => {
                let mut lo = 0usize;
                let mut hi = m.hash_count;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let mh = m.hash_at(mid);
                    if mh < h {
                        lo = mid + 1;
                    } else if mh > h {
                        hi = mid;
                    } else {
                        let (start, len) = m.range_at(mid);
                        return m.index_slice(start as usize, len as usize);
                    }
                }
                &[]
            }
        }
    }

    /// Serializes a heap `CompactSkeletonIndex` into the zero-copy `LKSK` v1 binary format.
    pub fn save_binary<P: AsRef<Path>>(&self, path: P, dict_hash: u64) -> std::io::Result<()> {
        use std::io::Write;
        let (hashes, ranges, indices) = match self {
            Self::Heap {
                hashes,
                ranges,
                indices,
            } => (hashes.as_slice(), ranges.as_slice(), indices.as_slice()),
            Self::Mmap(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Cannot re-serialize an mmap-backed skeleton index",
                ))
            }
        };
        let path_ref = path.as_ref();
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("skeleton_index");
        let tmp_path =
            path_ref.with_file_name(format!(".{}.tmp.{}.{}", file_name, std::process::id(), seq));

        let write_res = (|| {
            let mut f = std::fs::File::create(&tmp_path)?;
            f.write_all(MmapSkeletonBacking::MAGIC)?;
            f.write_all(&MmapSkeletonBacking::VERSION.to_le_bytes())?;
            f.write_all(&(hashes.len() as u32).to_le_bytes())?;
            f.write_all(&(indices.len() as u32).to_le_bytes())?;
            f.write_all(&dict_hash.to_le_bytes())?;
            for &h in hashes {
                f.write_all(&h.to_le_bytes())?;
            }
            for &(start, len) in ranges {
                let mut rec = [0u8; 8];
                rec[0..4].copy_from_slice(&start.to_le_bytes());
                rec[4] = len;
                f.write_all(&rec)?;
            }
            for &idx in indices {
                f.write_all(&idx.to_le_bytes())?;
            }
            f.sync_all()?;
            Ok::<(), std::io::Error>(())
        })();

        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }

        if let Err(e) = std::fs::rename(&tmp_path, path_ref) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e);
        }
        Ok(())
    }

    /// Memory-maps a precompiled `LKSK` v1 skeleton index file with zero heap allocations.
    pub fn load_mmap<P: AsRef<Path>>(
        path: P,
        expected_dict_hash: Option<u64>,
    ) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        if mmap.len() < MmapSkeletonBacking::HEADER_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "LKSK file too short",
            ));
        }
        if &mmap[0..4] != MmapSkeletonBacking::MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid LKSK magic",
            ));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != MmapSkeletonBacking::VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported LKSK version",
            ));
        }
        let hash_count = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let index_count = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let dict_hash = u64::from_le_bytes(mmap[16..24].try_into().unwrap());
        if let Some(exp) = expected_dict_hash {
            if dict_hash != exp {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LKSK dict hash mismatch",
                ));
            }
        }
        let expected_len = hash_count
            .checked_mul(16)
            .and_then(|h| MmapSkeletonBacking::HEADER_LEN.checked_add(h))
            .and_then(|s| index_count.checked_mul(4).and_then(|i| s.checked_add(i)))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "LKSK size overflow")
            })?;
        if mmap.len() < expected_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "LKSK file truncated",
            ));
        }
        Ok(Self::Mmap(Arc::new(MmapSkeletonBacking {
            mmap,
            hash_count,
            index_count,
            dict_hash,
        })))
    }

    pub fn dict_hash(&self) -> Option<u64> {
        match self {
            Self::Mmap(m) => Some(m.dict_hash),
            Self::Heap { .. } => None,
        }
    }
}

/// Deterministic FNV-1a 64-bit hash for short phonetic skeleton keys.
#[inline]
fn skeleton_hash(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Cross-platform dictionary loading profile shared across Android, Linux, and Windows.
/// Allows fixed Bengali layouts to skip phonetic override tables and skeleton recovery indexes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadProfile {
    /// Fixed Bengali layouts (National, Probhat, Gboard, Probaho):
    /// loads `dictionary.bin`, `suffix.json`, and `autocorrect.json` only.
    FixedBengali,
    /// Phonetic Bengali layouts (Avro, LPS):
    /// also loads `phonetic_overrides.bin` and maps/builds `skeleton_index.bin`.
    #[default]
    PhoneticBengali,
}

#[derive(Debug, Clone)]
pub struct PhoneticDatabase {
    pub trie: Arc<PrefixTrie>,
    pub skeleton_index: Arc<CompactSkeletonIndex>,
    pub root_next_chars: Arc<Vec<char>>,
    pub suffix: Arc<HashMap<String, String>>,
    pub autocorrect: Arc<HashMap<String, String>>,
    pub shorthand: Arc<HashMap<String, String>>,
    pub overrides: ZeroCopyOverrides,
    pub spellfix: super::spellfix::ZeroCopySpellfix,
    pub user_autocorrect: Arc<RwLock<HashMap<String, String>>>,
    emojis: Arc<EmojiMap>,
    snippets: Arc<SnippetManager>,
    pub learner: Arc<RwLock<AutonomousLearner>>,
    /// Path to the loaded dictionary file (e.g. "dictionary.json")
    pub dictionary_path: Option<std::path::PathBuf>,
    /// SHA-256 hash of the loaded dictionary file
    pub dictionary_hash: Option<String>,
    /// Monotonically increasing generation counter.
    /// Bumped on any mutation that can change candidate output
    /// (dictionary load, autocorrect reload). Lets per-session suggestion
    /// caches detect staleness with a single atomic read — zero lock contention.
    pub generation: Arc<AtomicU64>,
}

impl Default for PhoneticDatabase {
    fn default() -> Self {
        Self::new()
    }
}

pub const CORE_SUFFIXES: &[(&str, &str)] = &[
    ("ta", "টা"),
    ("Ta", "টা"),
    ("ti", "টি"),
    ("Ti", "টি"),
    ("tee", "টি"),
    ("Tee", "টি"),
    ("teei", "টিই"),
    ("teeo", "টিও"),
    ("tai", "টাই"),
    ("Tai", "টাই"),
    ("tao", "টাও"),
    ("tio", "টিও"),
    ("gulo", "গুলো"),
    ("gula", "গুলা"),
    ("guli", "গুলি"),
    ("gulote", "গুলোতে"),
    ("gulate", "গুলাতে"),
    ("gulor", "গুলোর"),
    ("gular", "গুলার"),
    ("gulotei", "গুলোতেই"),
    ("guloteo", "গুলোতেও"),
    ("gulateo", "গুলাতেও"),
    ("gulatei", "গুলাতেই"),
    ("der", "দের"),
    ("derke", "দেরকে"),
    ("derkeo", "দেরকেও"),
    ("derkei", "দেরকেই"),
    ("deri", "দেরই"),
    ("dero", "দেরও"),
    ("tiro", "টিরও"),
    ("taro", "টারও"),
    ("titeo", "টিতেও"),
    ("tateo", "টাতেও"),
    ("titei", "টিতেই"),
    ("tatei", "টাতেই"),
    ("tii", "টিই"),
    ("tay", "টায়"),
    ("ke", "কে"),
    ("re", "রে"),
    ("rei", "রেই"),
    ("te", "তে"),
    ("tei", "তেই"),
    ("ete", "েতে"),
    ("e", "ে"),
    ("eo", "েও"),
    ("ei", "েই"),
    ("ey", "ে"),
    ("er", "ের"),
    ("ero", "েরও"),
    ("eri", "েরই"),
    ("r", "র"),
    ("y", "য়"),
    ("ye", "য়ে"),
    ("ay", "ায়"),
    ("ra", "রা"),
    ("rao", "রাও"),
    ("bhabe", "ভাবে"),
    ("khana", "খানা"),
    ("khani", "খানি"),
    ("shomuh", "সমূহ"),
    ("shil", "শীল"),
    ("hin", "হীন"),
    ("jon", "জন"),
    ("to", "তো"),
    ("i", "ই"),
];

pub const CORE_AUTOCORRECT: &[(&str, &str)] = &[
    ("dur", "দূর"),
    ("dUr", "দূর"),
    ("dure", "দূরে"),
    ("dUre", "দূরে"),
    ("durer", "দূরের"),
    ("dUrer", "দূরের"),
    ("dureo", "দূরেও"),
    ("durei", "দূরেই"),
    ("durotto", "দূরত্ব"),
    ("durutto", "দূরত্ব"),
    ("feel", "ফিল"),
    ("feelings", "ফিলিংস"),
    ("github", "গিটহাব"),
    ("gitohab", "গিটহাব"),
    ("dosh", "দোষ"),
    ("bacao", "বাঁচাও"),
    ("bachao", "বাঁচাও"),
    ("barota", "বারটা"),
    ("bhalobasha", "ভালোবাসা"),
    ("bhalobashi", "ভালোবাসি"),
    ("valobasha", "ভালোবাসা"),
    ("valobashi", "ভালোবাসি"),
    ("somoymoto", "সময়মতো"),
    ("shomoymoto", "সময়মতো"),
    ("mrittyu", "মৃত্যু"),
    ("mrittu", "মৃত্যু"),
    ("mrritZu", "মৃত্যু"),
    ("ekhon", "এখন"),
    ("mathe", "মাঠে"),
    ("mather", "মাঠের"),
    ("mathay", "মাথায়"),
    ("haate", "হাতে"),
    ("haater", "হাতের"),
    ("holo", "হলো"),
    ("srosta", "স্রষ্টা"),
    ("apnader", "আপনাদের"),
    ("apnake", "আপনাকে"),
    ("bhaiya", "ভাইয়া"),
    ("chacha", "চাচা"),
    ("dost", "দোস্ত"),
    ("bondhura", "বন্ধুরা"),
    ("hoyto", "হয়তো"),
    ("bodhoy", "বোধহয়"),
    ("jokhon", "যখন"),
    ("jekhane", "যেখানে"),
    ("deshti", "দেশটি"),
    ("desheo", "দেশেও"),
    ("deshei", "দেশেই"),
    ("dupure", "দুপুরে"),
    ("rastay", "রাস্তায়"),
    ("chobiti", "ছবিটি"),
    ("chobigulo", "ছবিগুলো"),
    ("choto", "ছোট"),
    ("boro", "বড়"),
    ("kormo", "কর্ম"),
    ("dhormo", "ধর্ম"),
    ("ghorta", "ঘরটা"),
    ("bhabishshot", "ভবিষ্যৎ"),
    ("bhabisshot", "ভবিষ্যৎ"),
    ("shobthike", "সবথেকে"),
    ("shobcheye", "সবচেয়ে"),
    ("shobkisu", "সবকিছু"),
    ("shobkichu", "সবকিছু"),
    ("shobshomoy", "সবসময়"),
    ("sobshomoy", "সবসময়"),
    ("shobsomoy", "সবসময়"),
    ("sobsomoy", "সবসময়"),
    ("somossa", "সমস্যা"),
    ("shomossa", "সমস্যা"),
    ("asubidha", "অসুবিধা"),
    ("ashubidha", "অসুবিধা"),
    ("asuvidha", "অসুবিধা"),
    ("shokol", "সকল"),
    ("shomosto", "সমস্ত"),
    ("shondhay", "সন্ধ্যায়"),
    ("shondha", "সন্ধ্যা"),
    ("shondheho", "সন্দেহ"),
    ("shomossya", "সমস্যা"),
    ("shongshod", "সংসদ"),
    ("nomoshkar", "নমস্কার"),
    ("porishkar", "পরিষ্কার"),
    ("puroshkar", "পুরস্কার"),
    ("abishkar", "আবিষ্কার"),
    ("boshonto", "বসন্ত"),
    ("shorbochcho", "সর্বোচ্চ"),
    ("porjaye", "পর্যায়ে"),
    ("shuryo", "সূর্য"),
    ("dhurjo", "ধৈর্য"),
    ("porboto", "পর্বত"),
    ("shukkho", "সূক্ষ্ম"),
    ("tikkhno", "তীক্ষ্ণ"),
    ("bakkho", "বাক্য"),
    ("ottonto", "অত্যন্ত"),
    ("drishtibhongi", "দৃষ্টিভঙ্গি"),
    ("utkrishto", "উৎকৃষ্ট"),
    ("somorthon", "সমর্থন"),
    ("upalobdhi", "উপলব্ধি"),
    ("lokkhi", "লক্ষ্মী"),
    ("lokhyo", "লক্ষ্য"),
    ("rokkha", "রক্ষা"),
    ("tesra", "তেসরা"),
    ("kheyeche", "খেয়েছে"),
    ("kheyechen", "খেয়েছেন"),
    ("eshechi", "এসেছি"),
    ("esheche", "এসেছে"),
    ("eshechen", "এসেছেন"),
    ("ashun", "আসুন"),
    ("hoto", "হতো"),
    ("moto", "মতো"),
    ("ami", "আমি"),
    ("amio", "আমিও"),
    ("tumi", "তুমি"),
    ("tumio", "তুমিও"),
    ("apni", "আপনি"),
    ("amra", "আমরা"),
    ("tomra", "তোমরা"),
    ("apnara", "আপনারা"),
    ("tara", "তারা"),
    ("tini", "তিনি"),
    ("ashbo", "আসব"),
    ("asbo", "আসব"),
    ("haa", "হ্যাঁ"),
    ("shunbo", "শুনব"),
    ("sunbo", "শুনব"),
    ("bolbo", "বলব"),
    ("korbo", "করব"),
    ("kono", "কোনো"),
    ("ektu", "একটু"),
    ("shob", "সব"),
    ("gari", "গাড়ি"),
    ("jabo", "যাব"),
    ("shartho", "স্বার্থ"),
    ("shikhok", "শিক্ষক"),
    ("bisshash", "বিশ্বাস"),
    ("bissho", "বিশ্ব"),
    ("ditiyo", "দ্বিতীয়"),
    ("tritiyo", "তৃতীয়"),
    ("raate", "রাতে"),
    ("deshe", "দেশে"),
    ("desher", "দেশের"),
    ("boita", "বইটা"),
    ("boiti", "বইটি"),
    ("boigulo", "বইগুলো"),
    ("tomake", "তোমাকে"),
    ("tOmake", "তোমাকে"),
    ("tomar", "তোমার"),
    ("tOmar", "তোমার"),
    ("tomader", "তোমাদের"),
    ("tOmader", "তোমাদের"),
    ("hete", "হেঁটে"),
    ("garite", "গাড়িতে"),
    ("garir", "গাড়ির"),
    ("garita", "গাড়িটা"),
    ("gariti", "গাড়িটি"),
    ("barite", "বাড়িতে"),
    ("barir", "বাড়ির"),
    ("barita", "বাড়িটা"),
    ("bariti", "বাড়িটি"),
    ("raatta", "রাতটা"),
    ("nodi", "নদী"),
    ("nodite", "নদীতে"),
    ("nodir", "নদীর"),
    ("dine", "দিনে"),
    ("diner", "দিনের"),
    ("ekhane", "এখানে"),
    ("shekhane", "সেখানে"),
    ("kothao", "কোথাও"),
    ("bhabe", "ভাবে"),
    ("shokale", "সকালে"),
    ("kothay", "কোথায়"),
    ("kichutei", "কিছুতেই"),
    ("manusher", "মানুষের"),
    ("manushke", "মানুষকে"),
    ("manushera", "মানুষেরা"),
    ("porikkhay", "পরীক্ষায়"),
    ("porikkhar", "পরীক্ষার"),
    ("parikkha", "পরীক্ষা"),
    ("kkh", "ক্ষ"),
    ("acho", "আছো"),
    ("korcho", "করছো"),
    ("esho", "এসো"),
    ("dekho", "দেখো"),
    ("cholo", "চলো"),
    ("paro", "পারো"),
    ("asho", "আসো"),
    ("tomay", "তোমায়"),
    ("tor", "তোর"),
    ("mor", "মোর"),
    ("jai", "যাই"),
    ("hya", "হ্যাঁ"),
    ("mori", "মরি"),
    ("boli", "বলি"),
    ("pari", "পারি"),
    ("hashi", "হাসি"),
    ("bolo", "বলো"),
    ("jano", "জানো"),
    ("abasthantar", "অবস্থান্তর"),
    ("pori", "পড়ি"),
    ("chari", "ছাড়ি"),
    ("charao", "ছাড়াও"),
    ("kandi", "কাঁদি"),
    ("jash", "যাস"),
    ("dish", "দিস"),
    ("thakish", "থাকিস"),
    ("ashish", "আসিস"),
    ("parish", "পারিস"),
    ("bosho", "বসো"),
    ("maro", "মারো"),
    ("khelo", "খেলো"),
    ("lekho", "লেখো"),
    ("tolo", "তোলো"),
    ("jeto", "যেত"),
    ("ashto", "আসত"),
    ("jacchilam", "যাচ্ছিলাম"),
    ("tora", "তোরা"),
    ("oke", "ওকে"),
    ("kara", "কারা"),
    ("chilo", "ছিল"),
    ("poisha", "পয়সা"),
    ("bazar", "বাজার"),
    ("haan", "হ্যাঁ"),
    ("hyan", "হ্যাঁ"),
    ("chinina", "চিনিনা"),
    ("akhoni", "এখনি"),
    ("jore", "জোরে"),
    // Lexical consonant (ch/t/d/r/sh), chandrabindu, and short-vowel overrides
    ("bechi", "বেচি"),
    ("becho", "বেচো"),
    ("randhi", "রাঁধি"),
    ("kati", "কাটি"),
    ("kato", "কাটো"),
    ("pathai", "পাঠাই"),
    ("pathao", "পাঠাও"),
    ("daki", "ডাকি"),
    ("bachi", "বাঁচি"),
    ("bacho", "বাঁচো"),
    ("chintai", "চিন্তাই"),
    ("uthish", "উঠিস"),
    ("cholish", "চলিস"),
    ("marish", "মারিস"),
    ("porish", "পড়িস"),
    ("charish", "ছাড়িস"),
    ("dakish", "ডাকিস"),
    ("pash", "পাস"),
    ("hasho", "হাসো"),
    ("khojo", "খোঁজো"),
    ("charo", "ছাড়ো"),
    ("tano", "টানো"),
    ("tane", "টানে"),
    ("cheno", "চেনো"),
    ("hou", "হও"),
    ("nou", "নও"),
    ("kande", "কাঁদে"),
    ("kandchi", "কাঁদছি"),
    ("name", "নামে"),
    ("bache", "বাঁচে"),
    ("tulalam", "তুললাম"),
    ("porlam", "পড়লাম"),
    ("porchi", "পড়ছি"),
    ("or", "ওর"),
    ("oi", "ওই"),
    ("bhulo", "ভুলো"),
    ("alo", "আলো"),
    ("bhanggo", "ভাঙ্গো"),
    ("firo", "ফিরো"),
    ("shotero", "সতেরো"),
    ("chara", "ছাড়া"),
    ("charai", "ছাড়াই"),
    ("niche", "নিচে"),
    ("oboshsho", "অবশ্য"),
    ("bisheshto", "বিশেষত"),
    ("ajke", "আজকে"),
    ("mash", "মাস"),
    ("pet", "পেট"),
    ("rog", "রোগ"),
    ("nani", "নানি"),
    ("rod", "রোদ"),
    ("mati", "মাটি"),
    ("char", "চার"),
    ("pach", "পাঁচ"),
    ("shat", "সাত"),
    ("chouddo", "চৌদ্দ"),
    ("sholo", "ষোলো"),
    ("unish", "উনিশ"),
    ("bish", "বিশ"),
    ("ashi", "আশি"),
    ("koti", "কোটি"),
    ("jainai", "যাইনাই"),
    ("jaini", "যাইনি"),
    ("ashini", "আসিনি"),
    ("shongothon", "সংগঠন"),
    // Additional curated lexical overrides from audit_new
    ("bhasho", "ভাসো"),
    ("kando", "কাঁদো"),
    ("randho", "রাঁধো"),
    ("shada", "সাদা"),
    ("kalo", "কালো"),
    ("loha", "লোহা"),
    ("jhor", "ঝড়"),
    ("thanda", "ঠাণ্ডা"),
    ("shokto", "শক্ত"),
    ("tok", "টক"),
    ("nonta", "নোনতা"),
    ("bash", "বাঁশ"),
    ("bashi", "বাসি"),
    ("kacha", "কাঁচা"),
    ("chhera", "ছেঁড়া"),
    ("boka", "বোকা"),
    ("chalak", "চালাক"),
    ("shosta", "সস্তা"),
    ("moron", "মরণ"),
    ("punno", "পুণ্য"),
    ("lobh", "লোভ"),
    ("cheshta", "চেষ্টা"),
    ("joishtho", "জ্যৈষ্ঠ"),
    ("asharh", "আষাঢ়"),
    ("borsha", "বর্ষা"),
    // Phase 3 lexical overrides from audit_more2
    ("joggota", "যোগ্যতা"),
    ("shomota", "সমতা"),
    ("shuta", "সুতা"),
    ("choshma", "চশমা"),
    ("kachi", "কাঁচি"),
    ("jele", "জেলে"),
    ("kormochari", "কর্মচারী"),
    ("krishok", "কৃষক"),
    ("byabshayi", "ব্যবসায়ী"),
    ("khelowar", "খেলোয়াড়"),
    ("nach", "নাচ"),
    ("uponnash", "উপন্যাস"),
    // High-frequency fixes from CORE_BENGALI_FREQUENCIES sweep
    ("seta", "সেটা"),
    ("hoya", "হওয়া"),
    ("to", "তো"),
    ("gulo", "গুলো"),
    ("machh", "মাছ"),
    ("gachh", "গাছ"),
    ("achho", "আছো"),
    ("chao", "চাও"),
    ("chaoya", "চাওয়া"),
    ("jurano", "জুড়ানো"),
    ("deshobasi", "দেশবাসী"),
    ("bhalobasi", "ভালোবাসি"),
    ("bhalobhabe", "ভালোভাবে"),
    ("koro", "করো"),
    ("koren", "করেন"),
    ("odurobortita", "অদূরবর্তিতা"),
    ("onubortita", "অনুবর্তিতা"),
    ("ochirota", "অচিরতা"),
    ("odhirota", "অধীরতা"),
    ("onomoniyota", "অনমনীয়তা"),
    ("onipunota", "অনিপুণতা"),
    ("onupojuktota", "অনুপযুক্ততা"),
    ("jawa", "যাওয়া"),
    ("pera", "প্যারা"),
    ("shala", "শালা"),
    ("bro", "ব্রো"),
    ("khapang", "খাপ্যাং"),
    ("dondho", "দ্বন্দ্ব"),
    ("kka", "ক্কা"),
    ("dda", "দ্দা"),
    ("jja", "জ্জা"),
    ("bhalo", "ভালো"),
    ("valo", "ভালো"),
    ("bhebe", "ভেবে"),
    ("kheyecho", "খেয়েছো"),
    ("ghumacchi", "ঘুমাচ্ছি"),
    ("thik", "ঠিক"),
    ("bari", "বাড়ি"),
    ("chole", "চলে"),
    ("shorashori", "সরাসরি"),
    ("shastho", "স্বাস্থ্য"),
    ("chikitshok", "চিকিৎসক"),
    ("chikitshabiggan", "চিকিৎসাবিজ্ঞান"),
    ("shongshodhoni", "সংশোধনী"),
    ("kkhama", "ক্ষমা"),
    ("shikkharthider", "শিক্ষার্থীদের"),
    ("shorgo", "স্বর্গ"),
    ("shonkhar", "সংস্কার"),
    ("atmohattya", "আত্মহত্যা"),
    ("shristi", "সৃষ্টি"),
    ("mama", "মামা"),
    ("kaka", "কাকা"),
    ("tobu", "তবু"),
    ("tobuo", "তবুও"),
    ("mone", "মনে"),
    ("moner", "মনের"),
    ("shrosta", "স্রষ্টা"),
    ("totto", "তত্ত্ব"),
    ("shatto", "স্বত্ব"),
    ("mahityo", "মাহাত্ম্য"),
    ("daridro", "দারিদ্র্য"),
    ("ahban", "আহ্বান"),
    ("jihba", "জিহ্বা"),
    ("chinho", "চিহ্ন"),
    ("apranho", "অপরাহ্ন"),
    ("madhyanho", "মধ্যাহ্ন"),
    ("shayanho", "সায়াহ্ন"),
    ("hritpindo", "হৃৎপিণ্ড"),
    ("ucchash", "উচ্ছ্বাস"),
    ("ucchshinkhol", "উচ্ছৃঙ্খল"),
    ("protiddhoni", "প্রতিধ্বনি"),
    ("oshtomashchorjo", "অষ্টমাশ্চর্য"),
    ("durjogpurno", "দুর্যোগপূর্ণ"),
    ("poribortonshilota", "পরিবর্তনশীলতা"),
    ("shottadhikari", "স্বত্বাধিকারী"),
    ("shadhincheta", "স্বাধীনচেতা"),
    ("onishchitotay", "অনিশ্চয়তায়"),
    ("onishchitota", "অনিশ্চয়তা"),
    ("chhatrochhatriderkeo", "ছাত্রছাত্রীদেরকেও"),
    ("shomajkormidero", "সমাজকর্মীদেরও"),
    ("trayodash", "ত্রয়োদশ"),
    ("doshra", "দোসরা"),
    ("choutha", "চৌঠা"),
    ("dhai", "আড়াই"),
    ("shoa", "সোয়া"),
    ("shadhe", "সাড়ে"),
    ("somoymoto", "সময়মতো"),
    ("chobita", "ছবিটা"),
    ("updatee", "আপডেটেই"),
    ("accountti", "অ্যাকাউন্টটি"),
    ("applicationta", "অ্যাপ্লিকেশনটা"),
    ("smartphonete", "স্মার্টফোনে"),
    ("jaitesilen", "যাইতেছিলেন"),
    ("dekhtesilam", "দেখতেছিলাম"),
    ("chikitshokderke", "চিকিৎসকদেরকে"),
];

/// Ubiquitous Casual Banglish & Chat Abbreviations
pub const BANGLISH_SHORTHAND: &[(&str, &str)] = &[
    ("amr", "আমার"),
    ("tmr", "তোমার"),
    ("apnr", "আপনার"),
    ("ekhn", "এখন"),
    ("ekhon", "এখন"),
    ("kno", "কেন"),
    ("kn", "কেন"),
    ("shob", "সব"),
    ("sb", "সব"),
    ("kisu", "কিছু"),
    ("thk", "ঠিক"),
    ("valo", "ভালো"),
    ("vhalo", "ভালো"),
    ("kothay", "কোথায়"),
    ("kothai", "কোথায়"),
    ("ashbo", "আসব"),
    ("asbo", "আসব"),
    ("dorkar", "দরকার"),
    ("drkr", "দরকার"),
    ("plz", "প্লিজ"),
    ("pls", "প্লিজ"),
    ("bujhsi", "বুঝেছি"),
    ("bujhlam", "বুঝলাম"),
    ("shathe", "সাথে"),
    ("sathe", "সাথে"),
    ("dekha", "দেখা"),
    ("kotha", "কথা"),
    ("hobe", "হবে"),
    ("hbe", "হবে"),
    ("accha", "আচ্ছা"),
    ("acha", "আচ্ছা"),
    ("laglo", "লাগল"),
    ("thikase", "ঠিক আছে"),
    ("thikache", "ঠিক আছে"),
    ("shotti", "সত্যি"),
    ("sotti", "সত্যি"),
    ("dhonnobad", "ধন্যবাদ"),
    ("dhnbaad", "ধন্যবাদ"),
    ("khobor", "খবর"),
    ("khbr", "খবর"),
    ("shundor", "সুন্দর"),
    ("sundor", "সুন্দর"),
    ("shomoy", "সময়"),
    ("somoy", "সময়"),
    ("shokal", "সকাল"),
    ("sokal", "সকাল"),
    ("raat", "রাত"),
    ("rat", "রাত"),
    ("bondhu", "বন্ধু"),
    ("bndhu", "বন্ধু"),
    ("kichu", "কিছু"),
    ("dekhi", "দেখি"),
    ("jani", "জানি"),
    ("shuni", "শুনি"),
    ("suni", "শুনি"),
    ("ashi", "আসি"),
    ("asi", "আসি"),
    ("achi", "আছি"),
    ("aso", "আছো"),
    ("asen", "আছেন"),
    ("achen", "আছেন"),
    ("korsi", "করছি"),
    ("kortesi", "করছি"),
    ("kormu", "করব"),
    ("gesilam", "গেছিলাম"),
    ("jamu", "যাব"),
    ("khamu", "খাব"),
    ("khaiba", "খাবা"),
    ("korba", "করবা"),
];

const EMBEDDED_AUTOCORRECT_JSON: &[u8] = include_bytes!("../../data/dictionaries/autocorrect.json");
const EMBEDDED_SUFFIX_JSON: &[u8] = include_bytes!("../../data/dictionaries/suffix.json");
const EMBEDDED_OVERRIDES_BIN: &[u8] =
    include_bytes!("../../data/dictionaries/phonetic_overrides.bin");

pub fn parse_binary_overrides(bytes: &[u8]) -> Option<PhoneticOverrideMap> {
    if bytes.len() < 12 || &bytes[0..4] != b"POVR" {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != 1 {
        return None;
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    let mut cursor = 12;
    let mut map = HashMap::with_capacity(count);

    for _ in 0..count {
        if cursor + 2 > bytes.len() {
            break;
        }
        let latin_len = u16::from_le_bytes(bytes[cursor..cursor + 2].try_into().ok()?) as usize;
        cursor += 2;
        if cursor + latin_len > bytes.len() {
            break;
        }
        let latin = std::str::from_utf8(&bytes[cursor..cursor + latin_len])
            .ok()?
            .to_string();
        cursor += latin_len;

        if cursor + 2 > bytes.len() {
            break;
        }
        let cand_count = u16::from_le_bytes(bytes[cursor..cursor + 2].try_into().ok()?) as usize;
        cursor += 2;

        let mut cands = Vec::with_capacity(cand_count);
        for _ in 0..cand_count {
            if cursor + 2 > bytes.len() {
                break;
            }
            let bengali_len =
                u16::from_le_bytes(bytes[cursor..cursor + 2].try_into().ok()?) as usize;
            cursor += 2;
            if cursor + bengali_len > bytes.len() {
                break;
            }
            let bengali = std::str::from_utf8(&bytes[cursor..cursor + bengali_len])
                .ok()?
                .to_string();
            cursor += bengali_len;

            if cursor + 4 > bytes.len() {
                break;
            }
            let conf = f32::from_le_bytes(bytes[cursor..cursor + 4].try_into().ok()?);
            cursor += 4;
            cands.push((bengali, conf));
        }
        map.insert(latin, cands);
    }
    Some(map)
}

fn get_static_suffix() -> Arc<HashMap<String, String>> {
    static STATIC_SUFFIX: OnceLock<Arc<HashMap<String, String>>> = OnceLock::new();
    STATIC_SUFFIX
        .get_or_init(|| {
            let mut suffix = HashMap::new();
            for &(k, v) in CORE_SUFFIXES {
                suffix.insert(k.to_string(), v.to_string());
            }
            if let Ok(map) = serde_json::from_slice::<HashMap<String, String>>(EMBEDDED_SUFFIX_JSON)
            {
                suffix.extend(map);
            }
            Arc::new(suffix)
        })
        .clone()
}

fn get_curated_autocorrect_map() -> &'static HashMap<&'static str, &'static str> {
    static CURATED_MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    CURATED_MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(CORE_AUTOCORRECT.len());
        for &(k, v) in CORE_AUTOCORRECT {
            map.entry(k).or_insert(v);
        }
        map
    })
}

fn get_static_autocorrect() -> Arc<HashMap<String, String>> {
    static STATIC_AUTOCORRECT: OnceLock<Arc<HashMap<String, String>>> = OnceLock::new();
    STATIC_AUTOCORRECT
        .get_or_init(|| {
            let mut autocorrect = HashMap::new();
            for &(k, v) in CORE_AUTOCORRECT {
                autocorrect.insert(k.to_string(), v.to_string());
            }
            if let Ok(map) =
                serde_json::from_slice::<HashMap<String, String>>(EMBEDDED_AUTOCORRECT_JSON)
            {
                autocorrect.extend(map.into_iter().filter(|(k, v)| k != v));
            }
            Arc::new(autocorrect)
        })
        .clone()
}

fn get_static_shorthand() -> Arc<HashMap<String, String>> {
    static STATIC_SHORTHAND: OnceLock<Arc<HashMap<String, String>>> = OnceLock::new();
    STATIC_SHORTHAND
        .get_or_init(|| {
            let mut shorthand = HashMap::new();
            for &(k, v) in BANGLISH_SHORTHAND {
                shorthand.insert(k.to_string(), v.to_string());
            }
            Arc::new(shorthand)
        })
        .clone()
}

fn get_static_overrides() -> ZeroCopyOverrides {
    static STATIC_OVERRIDES: OnceLock<ZeroCopyOverrides> = OnceLock::new();
    STATIC_OVERRIDES
        .get_or_init(|| ZeroCopyOverrides::from_static(EMBEDDED_OVERRIDES_BIN).unwrap_or_default())
        .clone()
}

/// Computes a canonical consonant + non-a/o vowel phonetic skeleton for a Bengali word.
pub fn bengali_phonetic_skeleton(word: &str) -> String {
    let mut out = String::with_capacity(word.len() / 2);
    let mut last: Option<char> = None;
    let mut push_ch = |ch: char| {
        if last != Some(ch) {
            out.push(ch);
            last = Some(ch);
        }
    };
    let mut prev_ch = '\0';
    for ch in word.chars() {
        match ch {
            '\u{200C}' | '\u{200D}' | 'ঁ' | 'ঃ' | '্' | 'অ' | 'আ' | 'া' | 'ও' | 'ো' | 'য়' =>
                {}
            'ি' | 'ী' | 'ই' | 'ঈ' => push_ch('i'),
            'ু' | 'ূ' | 'উ' | 'ঊ' => push_ch('u'),
            'ে' | 'এ' | 'ৈ' | 'ঐ' => push_ch('e'),
            'ক' | 'খ' => push_ch('k'),
            'গ' | 'ঘ' => push_ch('g'),
            'ঙ' | 'ং' | 'ণ' | 'ন' | 'ঞ' => push_ch('n'),
            'চ' | 'ছ' => push_ch('c'),
            'জ' | 'ঝ' => push_ch('j'),
            'য' => {
                if prev_ch != '্' {
                    push_ch('j');
                }
            }
            'ট' | 'ঠ' | 'ত' | 'থ' | 'ৎ' => push_ch('t'),
            'ড' | 'ঢ' | 'দ' | 'ধ' | 'ড়' | 'ঢ়' => push_ch('d'),
            'প' | 'ফ' => push_ch('p'),
            'ব' | 'ভ' => push_ch('b'),
            'ম' => push_ch('m'),
            'র' | 'ঋ' | 'ৃ' => push_ch('r'),
            'ল' => push_ch('l'),
            'শ' | 'ষ' | 'স' => push_ch('s'),
            'হ' => push_ch('h'),
            _ => {}
        }
        prev_ch = ch;
    }
    out
}

/// Computes a matching canonical phonetic skeleton for a Latin transliteration input.
pub fn latin_phonetic_skeleton(latin: &str) -> String {
    let lower = latin.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut last: Option<char> = None;
    let mut push_ch = |ch: char| {
        if last != Some(ch) {
            out.push(ch);
            last = Some(ch);
        }
    };
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() {
            let pair = &bytes[i..i + 2];
            let mapped = match pair {
                b"kh" | b"ck" => Some('k'),
                b"gh" => Some('g'),
                b"ng" => Some('n'),
                b"ch" => Some('c'),
                b"jh" => Some('j'),
                b"th" => Some('t'),
                b"dh" => Some('d'),
                b"ph" => Some('p'),
                b"bh" => Some('b'),
                b"sh" => Some('s'),
                _ => None,
            };
            if let Some(m) = mapped {
                push_ch(m);
                i += 2;
                continue;
            }
        }
        match bytes[i] {
            b'a' | b'o' | b'y' => {}
            b'i' => push_ch('i'),
            b'u' => push_ch('u'),
            b'e' => push_ch('e'),
            b'k' | b'q' => push_ch('k'),
            b'c' => {
                if i + 1 < bytes.len() && matches!(bytes[i + 1], b'e' | b'i' | b'y') {
                    push_ch('s');
                } else {
                    push_ch('c');
                }
            }
            b'g' => push_ch('g'),
            b'n' => push_ch('n'),
            b'j' | b'z' => push_ch('j'),
            b't' => push_ch('t'),
            b'd' => push_ch('d'),
            b'p' | b'f' => push_ch('p'),
            b'b' | b'v' | b'w' => push_ch('b'),
            b'm' => push_ch('m'),
            b'r' => push_ch('r'),
            b'l' => push_ch('l'),
            b's' => push_ch('s'),
            b'h' => push_ch('h'),
            b'x' => {
                push_ch('k');
                push_ch('s');
            }
            _ => {}
        }
        i += 1;
    }
    out
}

impl PhoneticDatabase {
    pub fn new() -> Self {
        let mut trie = PrefixTrie::new();
        for &(word, freq) in CORE_BENGALI_FREQUENCIES {
            trie.insert_weighted(word.to_string(), freq);
        }
        trie.ensure_sorted();
        trie.shrink_to_fit();

        Self {
            trie: Arc::new(trie),
            skeleton_index: Arc::new(CompactSkeletonIndex::default()),
            root_next_chars: Arc::new(Vec::new()),
            suffix: get_static_suffix(),
            autocorrect: get_static_autocorrect(),
            shorthand: get_static_shorthand(),
            overrides: get_static_overrides(),
            spellfix: super::spellfix::ZeroCopySpellfix::empty(),
            user_autocorrect: Arc::new(RwLock::new(HashMap::new())),
            emojis: Arc::new(EmojiMap::new()),
            snippets: Arc::new(SnippetManager::new()),
            learner: Arc::new(RwLock::new(AutonomousLearner::new())),
            dictionary_path: None,
            dictionary_hash: None,
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Common peelable suffixes for supervised phonetic overrides
    pub const OVERRIDE_SUFFIXES: &'static [(&'static str, &'static str)] = &[
        ("gulote", "গুলোতে"),
        ("gulor", "গুলোর"),
        ("gulate", "গুলাতে"),
        ("gular", "গুলার"),
        ("derke", "দেরকে"),
        ("gulo", "গুলো"),
        ("gula", "গুলা"),
        ("der", "দের"),
        ("khana", "খানা"),
        ("khani", "খানি"),
        ("ey", "েই"),
        ("er", "ের"),
        ("ke", "কে"),
        ("te", "তে"),
        ("ra", "রা"),
        ("ta", "টা"),
        ("ti", "টি"),
        ("to", "তো"),
        ("ni", "নি"),
        ("i", "ই"),
        ("o", "ও"),
    ];

    /// Fast zero-copy lookup for supervised phonetic overrides (colloquialisms, texting slang, proper nouns)
    #[inline]
    pub fn lookup_override(&self, input: &str) -> Option<OverrideEntry<'_>> {
        self.overrides.lookup(input)
    }

    /// Canonical texting skeleton shorthands shared across Avro and LPS engines
    /// (e.g. `"kmn"` -> `["কেমন"]`, `"tmi"` -> `["তুমি"]`).
    #[inline]
    pub fn lookup_skeleton_shorthand(lower: &str) -> Option<&'static [&'static str]> {
        match lower {
            "kmn" => Some(&["কেমন"]),
            "tmi" => Some(&["তুমি"]),
            "tmr" => Some(&["তোমার"]),
            "tmk" => Some(&["তোমাকে"]),
            "tmdr" => Some(&["তোমাদের"]),
            "amr" => Some(&["আমার"]),
            "amk" => Some(&["আমাকে"]),
            "amdr" => Some(&["আমাদের"]),
            "apn" => Some(&["আপনি", "আপনার"]),
            "bgl" | "bngl" => Some(&["বাংলা", "বাংলাদেশ"]),
            "bngldesh" => Some(&["বাংলাদেশ"]),
            "ekhno" | "ekhono" => Some(&["এখনো"]),
            "aro" => Some(&["আরও", "আরো"]),
            "kn" => Some(&["কেন"]),
            "akhon" => Some(&["এখন"]),
            "dhk" => Some(&["ঢাকা"]),
            "smoy" | "smy" => Some(&["সময়"]),
            "ktha" | "kth" => Some(&["কথা"]),
            "bhl" | "bhlo" => Some(&["ভালো"]),
            "thk" => Some(&["ঠিক", "থাকা"]),
            "kchu" => Some(&["কিছু"]),
            "kno" => Some(&["কেন", "কোনো"]),
            "jdi" => Some(&["যদি"]),
            "jkhn" => Some(&["যখন"]),
            "tkhn" => Some(&["তখন"]),
            "ekhn" => Some(&["এখন"]),
            "kthay" | "ktay" => Some(&["কোথায়"]),
            "shb" | "sb" => Some(&["সব"]),
            "bndhu" => Some(&["বন্ধু"]),
            "mnush" => Some(&["মানুষ"]),
            "ajk" => Some(&["আজকে"]),
            "klk" => Some(&["কালকে"]),
            "prsn" => Some(&["প্রশ্ন"]),
            "utr" => Some(&["উত্তর"]),
            "parchhi" => Some(&["পারছি"]),
            _ => None,
        }
    }

    /// Curated high-frequency phonetic overrides shared across Avro and LPS engines.
    /// First entry is promoted to Slot 0; subsequent entries stay reachable as alternates
    /// (e.g. `"obosho"` -> `["অবশ্য", "অবশ"]`).
    #[inline]
    pub fn lookup_common_phonetic_override(lower: &str) -> Option<&'static [&'static str]> {
        match lower {
            "chinho" => Some(&["চিহ্ন"]),
            "attotag" | "attotyag" | "atmotag" | "atmotyag" => Some(&["আত্মত্যাগ"]),
            "boishishto" | "boishishtyo" => Some(&["বৈশিষ্ট্য"]),
            "shwadhinota" | "swadhinota" => Some(&["স্বাধীনতা"]),
            "obosho" => Some(&["অবশ্য", "অবশ"]),
            "obosso" | "oboshsho" | "oboshyo" => Some(&["অবশ্য"]),
            "oboshoi" | "obossoi" | "oboshshoi" | "oboshyoi" => Some(&["অবশ্যই"]),
            "otohpor" => Some(&["অতঃপর"]),
            "shotti" => Some(&["সত্যি"]),
            "sotto" => Some(&["সত্য"]),
            "bnagla" => Some(&["বাংলা"]),
            "shongram" => Some(&["সংগ্রাম"]),
            "mainshe" => Some(&["মাইনশে"]),
            _ => None,
        }
    }

    /// Look up dictionary words matching the Latin phonetic skeleton in O(log N) with zero allocations.
    #[inline]
    pub fn lookup_skeleton(&self, latin: &str) -> impl Iterator<Item = &str> + '_ {
        let skel = latin_phonetic_skeleton(latin);
        let indices: &[u32] = if skel.len() < 3 {
            &[]
        } else {
            self.skeleton_index.get_indices(skel.as_str())
        };
        indices
            .iter()
            .map(|&idx| self.trie.word_at_index(idx as usize))
    }

    /// Fault-tolerant skeleton lookup for English loanwords and vowel-shifted Banglish
    /// (e.g. "konsert" -> "knsert" -> "knsrt" -> "কনসার্ট", "concert" -> "cnsert" -> "knsrt").
    /// Strictly zero-rebuild against existing `skeleton_index.bin`.
    pub fn lookup_skeleton_relaxed(&self, latin: &str) -> Vec<&str> {
        let skel = latin_phonetic_skeleton(latin);
        if skel.len() < 3 {
            return Vec::new();
        }
        let mut out: Vec<&str> = self
            .skeleton_index
            .get_indices(skel.as_str())
            .iter()
            .map(|&idx| self.trie.word_at_index(idx as usize))
            .collect();
        if !out.is_empty() {
            return out;
        }

        // Normalize hard 'c' -> 'k' (English loanwords like "concert", "college", "computer").
        let c_as_k = if skel.contains('c') {
            Some(skel.replace('c', "k"))
        } else {
            None
        };
        if let Some(ref ck) = c_as_k {
            if ck.len() >= 3 {
                for &idx in self.skeleton_index.get_indices(ck.as_str()) {
                    let w = self.trie.word_at_index(idx as usize);
                    if !out.contains(&w) {
                        out.push(w);
                    }
                }
            }
        }
        if !out.is_empty() {
            return out;
        }

        // Drop a single 'e' before 'r' / 'l' / 'n' / 't' / 'd' (e.g. "konsert" -> "knsrt" -> "কনসার্ট",
        // "senter" -> "sntr" -> "সেন্টার", "daktar"/"dokter" -> "dktr" -> "ডাক্তার").
        let base = c_as_k.as_deref().unwrap_or(skel.as_str());
        if base.len() >= 5 && base.contains('e') {
            let dropped_e: String = base.chars().filter(|&c| c != 'e').collect();
            if dropped_e.len() >= 4 {
                for &idx in self.skeleton_index.get_indices(dropped_e.as_str()) {
                    let w = self.trie.word_at_index(idx as usize);
                    if !out.contains(&w) {
                        out.push(w);
                    }
                }
            }
        }
        // Also try dropping 'i'/'u' when a long English loanword still misses.
        if out.is_empty() && base.len() >= 6 && base.contains(['e', 'i', 'u']) {
            let stripped: String = base
                .chars()
                .filter(|&c| !matches!(c, 'e' | 'i' | 'u'))
                .collect();
            if stripped.len() >= 4 {
                for &idx in self.skeleton_index.get_indices(stripped.as_str()) {
                    let w = self.trie.word_at_index(idx as usize);
                    if !out.contains(&w) {
                        out.push(w);
                    }
                }
            }
        }
        out
    }

    /// Rebuild the phonetic skeleton reverse index from the current `trie` (top 4 per skeleton).
    /// Produces 3 contiguous `Vec`s (`CompactSkeletonIndex`, ~1.7 MB) with zero per-word `String` copies.
    pub fn rebuild_skeleton_index(&mut self) {
        const MAX_PER_SKELETON: usize = 4;
        let mut flat: Vec<(u64, u32, u32)> = Vec::with_capacity(self.trie.len());
        for (idx, (word, freq)) in self.trie.iter_entries().enumerate() {
            let Ok(idx_u32) = u32::try_from(idx) else {
                break;
            };
            let skel = bengali_phonetic_skeleton(word);
            if skel.len() < 3 {
                continue;
            }
            flat.push((skeleton_hash(&skel), freq, idx_u32));
        }
        // Sort by hash ascending, then frequency descending within each hash bucket.
        flat.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

        let mut hashes = Vec::with_capacity(flat.len() / 2);
        let mut ranges = Vec::with_capacity(flat.len() / 2);
        let mut indices = Vec::with_capacity(flat.len().min(self.trie.len()));

        let mut i = 0;
        while i < flat.len() {
            let h = flat[i].0;
            let start = indices.len() as u32;
            let mut count = 0usize;
            while i < flat.len() && flat[i].0 == h {
                if count < MAX_PER_SKELETON {
                    let cand_idx = flat[i].2;
                    let cand_word = self.trie.word_at_index(cand_idx as usize);
                    let dup = indices[start as usize..]
                        .iter()
                        .any(|&prev| self.trie.word_at_index(prev as usize) == cand_word);
                    if !dup {
                        indices.push(cand_idx);
                        count += 1;
                    }
                }
                i += 1;
            }
            hashes.push(h);
            ranges.push((start, count as u8));
        }
        drop(flat);
        hashes.shrink_to_fit();
        ranges.shrink_to_fit();
        indices.shrink_to_fit();

        self.skeleton_index = Arc::new(CompactSkeletonIndex::Heap {
            hashes,
            ranges,
            indices,
        });
        self.root_next_chars = Arc::new(self.trie.get_next_chars(""));
    }

    /// Look up supervised overrides, falling back to agglutinative suffix peeling with Sandhi joining
    /// if uninflected match fails. Bounded pre-allocated Vec (Tier 2 memory policy).
    pub fn lookup_override_inflected(&self, input: &str) -> Option<Vec<(String, f32)>> {
        let curated = get_curated_autocorrect_map().get(input).copied();

        let is_trailing_o_candidate = input.len() >= 3
            && input.ends_with('o')
            && !input.ends_with("bo")
            && !input.ends_with("lo")
            && !input.ends_with("to")
            && !input.ends_with("eo")
            && !input.ends_with("io")
            && !input.ends_with("ao")
            && !input.ends_with("uo");

        if let Some(entry) = self.lookup_override(input) {
            let mut list = Vec::with_capacity(entry.len() + usize::from(curated.is_some()) + 1);
            if let Some(v) = curated {
                list.push((v.to_string(), 1.0));
                for (word, conf) in entry {
                    if word != v {
                        list.push((word.to_string(), conf * 0.95));
                    }
                }
                return Some(list);
            }

            let mut promoted_o: Option<String> = None;
            if is_trailing_o_candidate {
                let first_word = entry.iter().next().map(|(w, _)| *w);
                let first_ends_o = first_word.is_some_and(|w| w.ends_with('ো'));
                if !first_ends_o {
                    let direct = lekhani_parser::default_avro_parser().convert(input);
                    let ends_in_conjunct = direct.chars().rev().nth(1).is_some_and(|c| c == '্');
                    if !ends_in_conjunct {
                        let with_o = if direct.ends_with('ো') {
                            direct
                        } else {
                            format!("{}ো", direct)
                        };
                        if self.is_exact_dictionary_word(&with_o)
                            || self.trie.contains_exact(&with_o)
                        {
                            promoted_o = Some(with_o);
                        }
                    }
                }
            }

            if let Some(ref o_word) = promoted_o {
                list.push((o_word.clone(), 1.0));
                for (word, conf) in entry {
                    if word != o_word {
                        list.push((word.to_string(), conf * 0.95));
                    }
                }
            } else {
                for (word, conf) in entry {
                    list.push((word.to_string(), conf));
                }
            }
            return Some(list);
        }

        // Exact curated override in CORE_AUTOCORRECT takes precedence over suffix peeling
        // (e.g. "mori" -> "মরি" must not be hijacked by "mor" + "i" -> "মরই").
        if let Some(v) = curated {
            return Some(vec![(v.to_string(), 0.99)]);
        }

        // Systemic "chh" -> "ch" fallback: users typing standard Avro "chh" for ছ
        // (e.g. korchho, jacchhi, chhoto, chhara) should inherit curated/override ছ words
        // instead of producing trailing-হ ("করছহ", "জাচ্ছহি").
        if input.contains("chh") {
            let single_ch = input.replace("chh", "ch");
            if let Some(&v) = get_curated_autocorrect_map().get(single_ch.as_str()) {
                if v.contains('ছ') {
                    return Some(vec![(v.to_string(), 0.99)]);
                }
            }
            if let Some(entry) = self.lookup_override(&single_ch) {
                if let Some((w, conf)) = entry.iter().find(|(w, _)| w.contains('ছ')) {
                    return Some(vec![(w.to_string(), *conf * 0.98)]);
                }
            }
        }

        // Systemic trailing-'o' (-ো) preservation when no phonetic_overrides.bin entry exists:
        // prevents suffix peeling ("man" + "o" -> "মানও") or bare-stem demotion ("মান")
        // when the direct Avro output ending in 'ো' is already an exact dictionary word.
        if is_trailing_o_candidate {
            let direct = lekhani_parser::default_avro_parser().convert(input);
            let ends_in_conjunct = direct.chars().rev().nth(1).is_some_and(|c| c == '্');
            if !ends_in_conjunct {
                let with_o = if direct.ends_with('ো') {
                    direct
                } else {
                    format!("{}ো", direct)
                };
                if self.is_exact_dictionary_word(&with_o) || self.trie.contains_exact(&with_o) {
                    return Some(vec![(with_o, 0.99)]);
                }
            }
        }

        // Suffix peeling on input (minimum stem length: 3 characters)
        if input.chars().count() <= 3 {
            return None;
        }

        for &(latin_suf, bengali_suf) in Self::OVERRIDE_SUFFIXES {
            if input.ends_with(latin_suf) && input.len() > latin_suf.len() {
                if matches!(latin_suf, "i" | "o" | "ta" | "tar" | "ti") {
                    let direct = lekhani_parser::default_avro_parser().convert(input);
                    if self.is_exact_dictionary_word(&direct)
                        || self.trie.contains_exact(&direct)
                        || !self
                            .suggest_phonetic_equivalences(
                                input,
                                |k| lekhani_parser::default_avro_parser().convert(k),
                                1,
                            )
                            .is_empty()
                    {
                        return None;
                    }
                }
                let stem = &input[..input.len() - latin_suf.len()];
                if stem.chars().count() >= 3 {
                    if let Some(entry) = self.lookup_override(stem) {
                        if latin_suf == "i" || latin_suf == "o" {
                            let vowel_kar = if latin_suf == "i" { 'ি' } else { 'ো' };
                            for (stem_word, conf) in entry {
                                let kar_word = format!("{}{}", stem_word, vowel_kar);
                                if self.is_exact_dictionary_word(&kar_word)
                                    || self.trie.contains_exact(&kar_word)
                                {
                                    return Some(vec![(kar_word, conf * 0.99)]);
                                }
                            }
                        }
                        let mut list = Vec::with_capacity(entry.len());
                        for (stem_word, conf) in entry {
                            let synthesized =
                                super::morphology::apply_sandhi_join(stem_word, bengali_suf);
                            list.push((synthesized, conf * 0.98));
                        }
                        if !list.is_empty() {
                            return Some(list);
                        }
                    }
                }
            }
        }

        None
    }

    /// Fast zero-copy prefix search on supervised phonetic overrides
    #[inline]
    pub fn lookup_override_prefix(
        &self,
        prefix: &str,
        max_key_len: usize,
        limit: usize,
    ) -> Vec<(&str, OverrideEntry<'_>)> {
        self.overrides.lookup_prefix(prefix, max_key_len, limit)
    }

    /// Load database from a directory containing the specified dictionary (e.g. dictionary.json or dictionary.bin)
    pub fn load_from_dir_with_dict<P: AsRef<Path>>(
        &mut self,
        dir: P,
        dict_filename: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.load_from_dir_with_profile(dir, dict_filename, LoadProfile::PhoneticBengali)
    }

    /// Loads database from `dir` using the requested cross-platform [`LoadProfile`].
    pub fn load_from_dir_with_profile<P: AsRef<Path>>(
        &mut self,
        dir: P,
        dict_filename: &str,
        profile: LoadProfile,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let dir = dir.as_ref();
        let dict_path = dir.join(dict_filename);

        if dict_filename.ends_with(".bin") {
            if dict_path.exists() {
                if let Ok(mmap_trie) = crate::trie::PrefixTrie::load_mmap(&dict_path) {
                    if let Some(raw) = mmap_trie.mmap_raw_bytes() {
                        self.dictionary_hash = Some(crate::fs::compute_sha256_hex(raw));
                    }
                    self.dictionary_path = Some(dict_path.clone());
                    *Arc::make_mut(&mut self.trie) = mmap_trie;
                } else {
                    let bytes = std::fs::read(&dict_path)?;
                    let hash = crate::fs::compute_sha256_hex(&bytes);
                    self.dictionary_path = Some(dict_path.clone());
                    self.dictionary_hash = Some(hash);

                    let bin_trie = crate::trie::PrefixTrie::from_binary(&bytes)?;
                    drop(bytes);
                    *Arc::make_mut(&mut self.trie) = bin_trie;
                }
            } else {
                return Err(format!("Dictionary binary not found: {}", dict_path.display()).into());
            }
        } else {
            if dict_path.exists() {
                let content = std::fs::read_to_string(&dict_path)?;
                let hash = crate::fs::compute_sha256_hex(content.as_bytes());
                self.dictionary_path = Some(dict_path.clone());
                self.dictionary_hash = Some(hash);

                if let Ok(raw_map) =
                    serde_json::from_str::<HashMap<String, serde_json::Value>>(&content)
                {
                    let mut words = Vec::with_capacity(160000);
                    for val in raw_map.values() {
                        if let Some(list) = val.as_array() {
                            for item in list {
                                if let Some(s) = item.as_str() {
                                    words.push(crate::chars::canonicalize(s));
                                } else if let Some(arr) = item.as_array() {
                                    if let Some(s) = arr.first().and_then(|v| v.as_str()) {
                                        words.push(crate::chars::canonicalize(s));
                                    }
                                }
                            }
                        }
                    }
                    let mut trie = crate::trie::PrefixTrie::new();
                    trie.insert_bulk(words);
                    *Arc::make_mut(&mut self.trie) = trie;
                }
            } else {
                return Err(format!("Dictionary file not found: {}", dict_path.display()).into());
            }
        }

        let suffix_path = dir.join("suffix.json");
        if suffix_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&suffix_path) {
                if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&content) {
                    Arc::make_mut(&mut self.suffix).extend(map);
                }
            }
        }

        let ac_path = dir.join("autocorrect.json");
        if ac_path.exists() {
            if let Ok(content) = std::fs::read_to_string(&ac_path) {
                if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&content) {
                    Arc::make_mut(&mut self.autocorrect)
                        .extend(map.into_iter().filter(|(k, v)| k != v));
                }
            }
        }

        // Load Bengali spelling suggestion table (both FixedBengali and PhoneticBengali).
        // Prefers zero-copy `bengali_spellfix.bin` (LKSF v1), falling back to JSON.
        let sf_bin_path = dir.join("bengali_spellfix.bin");
        if sf_bin_path.exists() {
            if let Ok(bytes) = std::fs::read(&sf_bin_path) {
                if let Ok(sf) = super::spellfix::ZeroCopySpellfix::from_bytes(bytes.into()) {
                    self.spellfix = sf;
                }
            }
        } else {
            let sf_json_path = dir.join("bengali_spellfix.json");
            if sf_json_path.exists() {
                if let Ok(content) = std::fs::read_to_string(&sf_json_path) {
                    if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&content) {
                        self.spellfix = super::spellfix::ZeroCopySpellfix::from_map(&map);
                    }
                }
            }
        }

        if profile == LoadProfile::PhoneticBengali {
            let pov_bin_path = dir.join("phonetic_overrides.bin");
            if pov_bin_path.exists() {
                if let Ok(bytes) = std::fs::read(&pov_bin_path) {
                    if let Ok(zc) = ZeroCopyOverrides::from_bytes(bytes.into()) {
                        self.overrides = zc;
                    }
                }
            } else {
                let pov_json_path = dir.join("phonetic_overrides.json");
                if pov_json_path.exists() {
                    if let Ok(content) = std::fs::read_to_string(&pov_json_path) {
                        if let Ok(map) =
                            serde_json::from_str::<HashMap<String, Vec<(String, f32)>>>(&content)
                        {
                            self.overrides = ZeroCopyOverrides::from_hashbrown_map(&map);
                        }
                    }
                }
            }
        }

        // Inject core high-frequency weights into trie
        let trie = Arc::make_mut(&mut self.trie);
        for &(word, freq) in CORE_BENGALI_FREQUENCIES {
            trie.insert_weighted(word.to_string(), freq);
        }
        trie.ensure_sorted();
        trie.shrink_to_fit();

        if profile == LoadProfile::PhoneticBengali {
            // Load precompiled zero-copy mmap skeleton index if present & fresh,
            // otherwise rebuild once and cache to disk for instant future cold boots.
            let skel_path = dir.join("skeleton_index.bin");
            let dict_hash_u64 = self.dictionary_hash.as_deref().map(skeleton_hash);
            if let Ok(mmap_skel) = CompactSkeletonIndex::load_mmap(&skel_path, dict_hash_u64) {
                self.skeleton_index = Arc::new(mmap_skel);
                self.root_next_chars = Arc::new(self.trie.get_next_chars(""));
            } else {
                self.rebuild_skeleton_index();
                if let Some(dh) = dict_hash_u64 {
                    if self.skeleton_index.save_binary(&skel_path, dh).is_ok() {
                        if let Ok(mmap_skel) = CompactSkeletonIndex::load_mmap(&skel_path, Some(dh))
                        {
                            self.skeleton_index = Arc::new(mmap_skel);
                        }
                    }
                }
            }
        } else {
            self.skeleton_index = Arc::new(CompactSkeletonIndex::default());
            self.root_next_chars = Arc::new(self.trie.get_next_chars(""));
        }

        // Warm-start ranking perceptron weights if pre-trained weights exist in dictionary directory
        let rank_weights_path = dir.join("rank_weights_v2.json");
        if rank_weights_path.exists() {
            if let Ok(mut l) = self.learner.write() {
                l.load_pretrained_rank_weights(&rank_weights_path);
            }
        }

        // Signal any cached suggestion engines to invalidate
        self.generation.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Load database from a directory (defaults strictly to "dictionary.json")
    pub fn load_from_dir<P: AsRef<Path>>(
        &mut self,
        dir: P,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.load_from_dir_with_dict(dir, "dictionary.json")
    }

    /// Load user-specific autocorrect file
    pub fn load_user_autocorrect<P: AsRef<Path>>(&self, path: P) {
        let path = path.as_ref();
        if path.exists() {
            if let Ok(content) = std::fs::read_to_string(path) {
                if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&content) {
                    if let Ok(mut uac) = self.user_autocorrect.write() {
                        *uac = map;
                        self.generation.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// Save user-specific autocorrect file
    pub fn save_user_autocorrect<P: AsRef<Path>>(&self, path: P) -> Result<(), std::io::Error> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let uac = self
            .user_autocorrect
            .read()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let json = serde_json::to_string_pretty(&*uac)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, json)
    }

    /// Load user-learned vocabulary
    pub fn load_user_learned<P: AsRef<Path>>(&mut self, path: P) {
        if let Ok(mut l) = self.learner.write() {
            *l = AutonomousLearner::load_from_path(path);
        }
    }

    /// Save user-learned vocabulary
    pub fn save_user_learned<P: AsRef<Path>>(&self, path: P) -> Result<(), std::io::Error> {
        if let Ok(mut l) = self.learner.write() {
            l.save_to_path(path)
        } else {
            Ok(())
        }
    }

    /// Observe committed word and auto-learn new vocabulary / root stems
    pub fn observe_committed_word(&mut self, word: &str) -> Vec<String> {
        if let Ok(mut l) = self.learner.write() {
            l.observe_and_learn(word, &self.trie)
        } else {
            Vec::new()
        }
    }

    /// Explicitly learn a new word into the autonomous learner
    pub fn learn_word(&self, word: &str) {
        if let Ok(mut l) = self.learner.write() {
            l.learned_words.insert(word.to_string());
            l.dirty = true;
        }
    }

    /// Add custom user autocorrect entry
    pub fn insert_user_autocorrect(&self, trigger: String, replacement: String) {
        if let Ok(mut uac) = self.user_autocorrect.write() {
            uac.insert(trigger, replacement);
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Remove custom user autocorrect entry
    pub fn remove_user_autocorrect(&self, trigger: &str) -> Option<String> {
        if let Ok(mut uac) = self.user_autocorrect.write() {
            let v = uac.remove(trigger);
            if v.is_some() {
                self.generation.fetch_add(1, Ordering::Relaxed);
            }
            v
        } else {
            None
        }
    }

    /// Clear all custom user autocorrect entries
    pub fn clear_user_autocorrect(&self) {
        if let Ok(mut uac) = self.user_autocorrect.write() {
            uac.clear();
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn get_user_autocorrect_map(&self) -> HashMap<String, String> {
        self.user_autocorrect
            .read()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    /// Backwards-compatible alias for `get_user_autocorrect_map`
    pub fn get_user_autocorrect(&self) -> HashMap<String, String> {
        self.get_user_autocorrect_map()
    }

    pub fn get_system_autocorrect(&self) -> &HashMap<String, String> {
        &self.autocorrect
    }

    /// Search dictionary using fast prefix trie and learned vocabulary
    pub fn search_dictionary(&self, prefix: &str, limit: usize) -> Vec<String> {
        let mut res = self.trie.find_prefix_matches(prefix, limit);
        if let Ok(l) = self.learner.try_read() {
            for lw in &l.learned_words {
                if lw.starts_with(prefix) && !res.contains(lw) {
                    res.push(lw.clone());
                    if res.len() >= limit {
                        break;
                    }
                }
            }
        }
        res
    }

    /// Search dictionary with zero-allocation borrowed string slices
    pub fn search_dictionary_ref<'a>(&'a self, prefix: &str, limit: usize) -> Vec<&'a str> {
        self.trie.find_prefix_matches_ref(prefix, limit)
    }

    /// Search dictionary returning word slice and frequency weight
    pub fn search_dictionary_entries<'a>(
        &'a self,
        prefix: &str,
        limit: usize,
    ) -> Vec<(&'a str, u32)> {
        self.trie.find_prefix_entries(prefix, limit)
    }

    /// Get corpus frequency of a word
    pub fn get_frequency(&self, word: &str) -> u32 {
        let freq = self.trie.get_frequency(word);
        if freq > 0 {
            return freq;
        }
        if let Ok(l) = self.learner.try_read() {
            if l.learned_words.contains(word) {
                return 9500;
            }
        }
        // Morphology-aware frequency inheritance: inflected form inherits base stem frequency
        for stem in crate::phonetic::morphology::extract_all_candidate_stems(word) {
            let stem_freq = self.trie.get_frequency(&stem);
            if stem_freq > 0 {
                return (stem_freq * 9) / 10;
            }
        }
        0
    }

    /// Check if word is an exact valid dictionary word or a valid morphological inflection
    pub fn is_exact_dictionary_word(&self, word: &str) -> bool {
        if self.trie.contains_exact(word) {
            return true;
        }
        if let Ok(l) = self.learner.try_read() {
            if l.learned_words.contains(word) {
                return true;
            }
        }
        // Morphology-aware check: verify if any candidate base stem of an inflected word is in the dictionary
        for stem in crate::phonetic::morphology::extract_all_candidate_stems(word) {
            if self.trie.contains_exact(&stem) {
                return true;
            }
        }
        for stem in crate::phonetic::morphology::peel_all_stems(word) {
            if self.trie.contains_exact(&stem) {
                return true;
            }
        }
        false
    }

    /// Suggests high-confidence phonetic equivalence candidates for unshifted/casual typing.
    /// Generates phoneme cluster sound laws, retroflex alternations (t <-> T, d <-> D), flap r, reph,
    /// and inherent vowel elisions, validated against the dictionary Trie and sorted by frequency.
    pub fn suggest_phonetic_equivalences<F>(
        &self,
        input: &str,
        mut convert_fn: F,
        limit: usize,
    ) -> Vec<String>
    where
        F: FnMut(&str) -> String,
    {
        if input.is_empty() || !input.is_ascii() || input.len() > 30 {
            return Vec::new();
        }
        let lower = input.to_ascii_lowercase();

        let mut variant_keys: Vec<String> = Vec::with_capacity(16);

        // 1. Ja-phola geminate contraction: 'kky' -> 'ky' / 'kyo', 'tty' -> 'ty' / 'tyo', etc.
        // e.g. 'bakkya' -> 'bakyo' -> বাক্য
        if lower.contains("kky")
            || lower.contains("tty")
            || lower.contains("bby")
            || lower.contains("ppy")
            || lower.contains("mmy")
            || lower.contains("lly")
            || lower.contains("ddy")
            || lower.contains("zzy")
            || lower.contains("jgy")
        {
            let contracted = lower
                .replace("kky", "ky")
                .replace("tty", "ty")
                .replace("bby", "by")
                .replace("ppy", "py")
                .replace("mmy", "my")
                .replace("lly", "ly")
                .replace("ddy", "dy")
                .replace("zzy", "zy")
                .replace("jgy", "gy");
            if contracted.ends_with('a') {
                variant_keys.push(format!("{}o", &contracted[..contracted.len() - 1]));
            }
            variant_keys.push(contracted);
        }

        // 2. S-class sibilant swap (words >= 3 chars to preserve basic syllables):
        // Initial: 'shomporko' -> 'somporko', 'shomossa' -> 'somossa'
        // Murdhonya-Sha 'ষ' (capital 'S'): 'manush' -> 'manuS' -> মানুষ, 'shesh' -> 'sheS' -> শেষ
        // Ba-phola onset 'স্ব': 'shagotom' / 'sagotom' -> 'swagotom' -> স্বাগতম, 'shadhin' -> 'swadhin' -> স্বাধীন
        if lower.len() >= 3 {
            if lower.contains("sh") {
                variant_keys.push(lower.replace("sh", "S"));
                variant_keys.push(lower.replacen("sh", "sw", 1));
                variant_keys.push(lower.replacen("sh", "shw", 1));
            }
            if lower.starts_with("sh") {
                variant_keys.push(lower.replacen("sh", "s", 1));
            } else if lower.starts_with('s') {
                variant_keys.push(lower.replacen('s', "sh", 1));
                variant_keys.push(lower.replacen('s', "S", 1));
                variant_keys.push(lower.replacen('s', "sw", 1));
                variant_keys.push(lower.replacen('s', "shw", 1));
            }
            let vowels = "aeiouy";
            if let Some(idx) = lower.find("sh") {
                if idx + 2 < lower.len() && vowels.contains(lower.as_bytes()[idx + 2] as char) {
                    let mut v = lower.clone();
                    v.replace_range(idx..idx + 2, "s");
                    variant_keys.push(v);
                }
            }
        }

        // 3. Dharma / Karma / Antor / Ontor phonetic vowel harmony
        if lower.starts_with("dhar") {
            variant_keys.push(lower.replacen("dhar", "dhor", 1));
        } else if lower.starts_with("kar") {
            variant_keys.push(lower.replacen("kar", "kor", 1));
        }
        if lower.starts_with("ontor") {
            variant_keys.push(lower.replacen("ontor", "antor", 1));
        }

        // 4. Reph doubling (single 'r' before consonant -> 'rr')
        // In Avro grammar, Reph requires 'rr' before a consonant (e.g. 'antorrjatik' -> আন্তর্জাতিক,
        // 'ontorrbhukto' -> অন্তর্ভুক্ত, 'dhorrmo' -> ধর্ম, 'somporrko' -> সম্পর্ক).
        let mut reph_keys = Vec::new();
        let consonants = "bcdgjkmnpstvz";
        let base_keys: Vec<String> = std::iter::once(lower.clone())
            .chain(variant_keys.iter().cloned())
            .collect();
        for base in &base_keys {
            let bytes = base.as_bytes();
            for i in 0..bytes.len().saturating_sub(1) {
                if bytes[i] == b'r'
                    && (i == 0 || bytes[i - 1] != b'r')
                    && (i + 1 < bytes.len() && bytes[i + 1] != b'r')
                {
                    let next = bytes[i + 1] as char;
                    if consonants.contains(next) {
                        let mut with_reph = String::with_capacity(base.len() + 1);
                        with_reph.push_str(&base[..=i]);
                        with_reph.push('r');
                        with_reph.push_str(&base[i + 1..]);
                        reph_keys.push(with_reph);
                    }
                }
            }
        }
        variant_keys.extend(reph_keys);

        // 5. Initial 'j' -> 'z' for Ontostho-Ja (য)
        if !lower.starts_with("jj") {
            if let Some(stripped) = lower.strip_prefix('j') {
                variant_keys.push(format!("z{}", stripped));
            }
        }

        // 6. Flap Rhotic 'r' -> 'R' (ড়)
        let is_explicit_common_base =
            self.lookup_override(input).is_some() || self.lookup_override(&lower).is_some();
        let parser_base = convert_fn(&lower);
        let is_exact_dict_base = !parser_base.is_empty()
            && (self.is_exact_dictionary_word(&parser_base) || is_explicit_common_base);
        if lower.contains('r') {
            let r_indices: Vec<usize> = lower
                .char_indices()
                .filter_map(|(idx, ch)| if ch == 'r' { Some(idx) } else { None })
                .collect();
            for &idx in &r_indices {
                let mut with_cap_r = lower.clone();
                with_cap_r.replace_range(idx..idx + 1, "R");
                variant_keys.push(with_cap_r.clone());
                if with_cap_r.contains("oR") {
                    variant_keys.push(with_cap_r.replace("oR", "O^R"));
                }
                if with_cap_r.contains("uR") {
                    variant_keys.push(with_cap_r.replace("uR", "O^R"));
                    variant_keys.push(with_cap_r.replace("uR", "u^R"));
                }
            }
        }

        // 7. Diphthong 'oi' -> 'OI' (ঐ / ৈ)
        if lower.contains("oi") {
            variant_keys.push(lower.replace("oi", "OI"));
            if lower.contains("sh") {
                variant_keys.push(lower.replace("oi", "OI").replace("sh", "s"));
            }
        }

        // 8. Sanskrit ya-phola on retroflex sibilant cluster: '-shto' -> '-shtyo' / '-sHtyo' (e.g. boishishto -> বৈশিষ্ট্য)
        if let Some(base_shto) = lower.strip_suffix("shto") {
            variant_keys.push(format!("{}sHtyo", base_shto));
            variant_keys.push(format!("{}shtyo", base_shto));
            if base_shto.contains("oi") {
                variant_keys.push(format!("{}sHtyo", base_shto.replace("oi", "OI")));
            }
        }

        // 9. Ri-kar vocalic onset (consonant + 'ri' -> 'rri', e.g. 'kri' -> 'krri' -> কৃ, 'krittrim' -> 'krritrim' -> কৃত্রিম)
        if lower.contains("ri") {
            let with_rri = lower.replace("ri", "rri");
            variant_keys.push(with_rri.clone());
            if lower.contains("ttri") {
                variant_keys.push(lower.replace("ttri", "tri"));
                variant_keys.push(with_rri.replace("ttri", "tri"));
            }
        }

        // 10. Va-phola on dental aspirate: 'dhoni' -> 'dhwoni' (ধ্বনি)
        if lower.contains("dhoni") {
            variant_keys.push(lower.replace("dhoni", "dhwoni"));
        }

        // 11. Retroflex Stop auto-disambiguation (t <-> T, d <-> D)
        if lower.len() >= 3 {
            if let Some(stripped) = lower.strip_prefix('t') {
                if !["tha", "tho", "the", "thi", "thu"].contains(&lower.as_str()) {
                    variant_keys.push(format!("T{}", stripped));
                }
                if let Some(stripped_th) = lower.strip_prefix("th") {
                    if lower.len() >= 4 {
                        variant_keys.push(format!("Th{}", stripped_th));
                    }
                }
            }
            if let Some(stripped) = lower.strip_prefix('d') {
                if !["dha", "dho", "dhe", "dhi", "dhu"].contains(&lower.as_str()) {
                    variant_keys.push(format!("D{}", stripped));
                }
                if let Some(stripped_dh) = lower.strip_prefix("dh") {
                    if lower.len() >= 4 {
                        variant_keys.push(format!("Dh{}", stripped_dh));
                    }
                }
            }
        }
        if lower.len() >= 3
            && (lower.ends_with("da")
                || lower.ends_with("to")
                || lower.ends_with("ta")
                || lower.ends_with("ti"))
        {
            if lower.ends_with("da") {
                let len = lower.len();
                let mut with_d = lower.clone();
                with_d.replace_range(len - 2..len - 1, "D");
                variant_keys.push(with_d);
            }
            if lower.ends_with("to") {
                let len = lower.len();
                let mut with_t = lower.clone();
                with_t.replace_range(len - 2..len - 1, "T");
                variant_keys.push(with_t);
            }
        }
        if lower.len() >= 3 && !is_exact_dict_base {
            if lower.contains('t') {
                for (idx, ch) in lower.char_indices() {
                    if ch == 't' {
                        let mut with_cap_t = lower.clone();
                        with_cap_t.replace_range(idx..idx + 1, "T");
                        variant_keys.push(with_cap_t);
                    }
                }
            }
            if lower.contains('d') {
                for (idx, ch) in lower.char_indices() {
                    if ch == 'd' {
                        let mut with_cap_d = lower.clone();
                        with_cap_d.replace_range(idx..idx + 1, "D");
                        variant_keys.push(with_cap_d);
                    }
                }
            }
        }

        // 12. Missing Inherent Vowel Elision for Casual Banglish (e.g. bndhu -> bondhu -> বন্ধু)
        if !is_exact_dict_base && lower.len() >= 3 && !lower.contains('o') {
            let consonants = "bcdgjklmnpqstvxz";
            let bytes = lower.as_bytes();
            for i in 0..bytes.len().saturating_sub(1) {
                let c1 = bytes[i] as char;
                let c2 = bytes[i + 1] as char;
                if c1 != c2 && consonants.contains(c1) && consonants.contains(c2) {
                    let mut with_o = String::with_capacity(lower.len() + 1);
                    with_o.push_str(&lower[..=i]);
                    with_o.push('o');
                    with_o.push_str(&lower[i + 1..]);
                    variant_keys.push(with_o);
                }
            }
        }

        // 13. Colloquial dialect verb inflection: 'nch' -> 'n`ch' (e.g. 'hunchos' -> 'hun`chos')
        if lower.contains("nch") {
            variant_keys.push(lower.replace("nch", "n`ch"));
        }

        // 14. Rri-kar ('ri' -> 'rri'), Murdhonya 'shn' -> 'ShN', and 'cura'/'chura' -> 'cURa'
        // e.g. 'krishnocura' / 'krishnochura' / 'krishnachura' -> 'krriShNocURa' -> 'কৃষ্ণচূড়া'
        if lower.contains("ri")
            || lower.contains("shn")
            || lower.contains("cura")
            || lower.contains("chura")
        {
            let mut base = lower.clone();
            if base.contains("ri") && !base.contains("rri") {
                base = base.replacen("ri", "rri", 1);
                variant_keys.push(base.clone());
            }
            if base.contains("shn") {
                base = base.replace("shn", "ShN");
                variant_keys.push(base.clone());
            }
            if base.contains("cura") {
                variant_keys.push(base.replace("cura", "cURa"));
                variant_keys.push(base.replace("ShNacura", "ShNocURa"));
            }
            if base.contains("chura") {
                variant_keys.push(base.replace("chura", "cURa"));
                variant_keys.push(base.replace("ShNachura", "ShNocURa"));
            }
        }

        // 15. General Banglish sound laws: 'ssh' -> 'sy'/'Shy', 'aua'/'awa' -> 'aoya', 'ere' -> 'eRe', 'shamn' -> 'samn'
        if lower.contains("ssh") {
            variant_keys.push(lower.replace("ssh", "sy"));
            variant_keys.push(lower.replace("ssh", "Shy"));
        }
        if lower.contains("aua") {
            variant_keys.push(lower.replace("aua", "aoya"));
        }
        if lower.contains("awa") {
            variant_keys.push(lower.replace("awa", "aoya"));
        }
        if lower.contains("ere") && !lower.contains("eRe") {
            let ere_fixed = lower.replace("ere", "eRe");
            if ere_fixed.starts_with("ch") && !ere_fixed.starts_with("chh") {
                variant_keys.push(format!("chh{}", &ere_fixed[2..]));
            }
            variant_keys.push(ere_fixed);
        }
        if lower.contains("shamn") {
            variant_keys.push(lower.replace("shamn", "samon"));
        }

        // 3. Resolve candidates and score by frequency
        let mut scored_cands: Vec<(String, u32)> = Vec::with_capacity(variant_keys.len());
        let mut seen = hashbrown::HashSet::new();

        for k in variant_keys {
            if let Some(ac) = self.autocorrect.get(&k) {
                if seen.insert(ac.clone()) {
                    let freq = self.get_frequency(ac);
                    scored_cands.push((ac.clone(), freq.max(500)));
                }
            }
            if let Some(ov) = self.lookup_override(&k) {
                for (w, _) in ov {
                    let w_str = w.to_string();
                    if seen.insert(w_str.clone()) {
                        let freq = self.get_frequency(&w_str);
                        scored_cands.push((w_str, freq.max(500)));
                    }
                }
            }
            let parsed = convert_fn(&k);
            if !parsed.is_empty()
                && (self.trie.contains_exact(&parsed)
                    || self.is_exact_dictionary_word(&parsed)
                    || self.get_frequency(&parsed) > 0)
                && seen.insert(parsed.clone())
            {
                let freq = self.get_frequency(&parsed);
                scored_cands.push((parsed, freq));
            }
        }

        // Sort by frequency descending
        scored_cands.sort_by_key(|a| std::cmp::Reverse(a.1));

        scored_cands
            .into_iter()
            .take(limit)
            .map(|(w, _)| w)
            .collect()
    }

    /// Bilingual loanwords for natural code-mixing (English -> Transliteration, English Word)
    pub fn get_bilingual_loanword(term: &str) -> Option<(&'static str, &'static str)> {
        match term {
            // Technology, Digital & Communication
            "meeting" => Some(("মিটিং", "meeting")),
            "laptop" => Some(("ল্যাপটপ", "laptop")),
            "password" | "pass" => Some(("পাসওয়ার্ড", "password")),
            "office" => Some(("অফিস", "office")),
            "message" | "msg" => Some(("মেসেজ", "message")),
            "link" => Some(("লিংক", "link")),
            "call" => Some(("কল", "call")),
            "phone" => Some(("ফোন", "phone")),
            "mobile" => Some(("মোবাইল", "mobile")),
            "group" => Some(("গ্রুপ", "group")),
            "code" => Some(("কোড", "code")),
            "api" => Some(("এপিআই", "api")),
            "bug" => Some(("বাগ", "bug")),
            "git" => Some(("গিট", "git")),
            "push" => Some(("পুশ", "push")),
            "pull" => Some(("পুল", "pull")),
            "review" => Some(("রিভিউ", "review")),
            "request" => Some(("রিকোয়েস্ট", "request")),
            "restart" => Some(("রিস্টার্ট", "restart")),
            "task" => Some(("টাস্ক", "task")),
            "complete" => Some(("কমপ্লিট", "complete")),
            "search" => Some(("সার্চ", "search")),
            "edit" => Some(("এডিট", "edit")),
            "click" => Some(("ক্লিক", "click")),
            "fix" => Some(("ফিক্স", "fix")),
            "clas" => Some(("ক্লাস", "class")),
            "on" => Some(("অন", "on")),
            "off" => Some(("অফ", "off")),
            "video" => Some(("ভিডিও", "video")),
            "audio" => Some(("অডিও", "audio")),
            "photo" => Some(("ছবি", "photo")),
            "online" => Some(("অনলাইন", "online")),
            "offline" => Some(("অফলাইন", "offline")),
            "network" => Some(("নেটওয়ার্ক", "network")),
            "system" => Some(("সিস্টেম", "system")),
            "file" => Some(("ফাইল", "file")),
            "copy" => Some(("কপি", "copy")),
            "typing" => Some(("টাইপিং", "typing")),
            "computer" | "pc" => Some(("কম্পিউটার", "computer")),
            "notification" | "notifications" => Some(("নোটিফিকেশন", "notification")),
            "screenshot" | "screenshots" => Some(("স্ক্রিনশট", "screenshot")),
            "developer" | "developers" => Some(("ডেভেলপার", "developer")),
            "account" | "acc" => Some(("অ্যাকাউন্ট", "account")),
            "application" | "app" | "apps" => Some(("অ্যাপ্লিকেশন", "application")),
            "smartphone" => Some(("স্মার্টফোন", "smartphone")),
            "software" => Some(("সফটওয়্যার", "software")),
            "download" | "downloading" => Some(("ডাউনলোড", "download")),
            "program" | "programmer" => Some(("প্রোগ্রাম", "program")),
            "update" => Some(("আপডেট", "update")),
            "install" => Some(("ইনস্টল", "install")),
            "internet" | "net" => Some(("ইন্টারনেট", "internet")),
            "browser" => Some(("ব্রাউজার", "browser")),
            "server" => Some(("সার্ভার", "server")),
            "profile" => Some(("প্রোফাইল", "profile")),
            "settings" | "setting" => Some(("সেটিংস", "settings")),
            "button" => Some(("বাটন", "button")),
            "display" | "screen" => Some(("ডিসপ্লে", "display")),
            "keyboard" => Some(("কিবোর্ড", "keyboard")),
            "mouse" => Some(("মাউস", "mouse")),
            "camera" => Some(("ক্যামেরা", "camera")),
            "email" | "mail" => Some(("ইমেইল", "email")),
            "facebook" | "fb" => Some(("ফেসবুক", "facebook")),
            "youtube" | "yt" => Some(("ইউটিউব", "youtube")),
            "google" => Some(("গুগল", "google")),
            "whatsapp" | "wa" => Some(("হোয়াটসঅ্যাপ", "whatsapp")),
            "page" => Some(("পেজ", "page")),
            "like" => Some(("লাইক", "like")),
            "chat" => Some(("চ্যাট", "chat")),
            "inbox" => Some(("ইনবক্স", "inbox")),
            "status" => Some(("স্ট্যাটাস", "status")),
            "story" => Some(("স্টোরি", "story")),
            "reels" => Some(("রিলস", "reels")),
            "block" => Some(("ব্লক", "block")),
            "unblock" => Some(("আনব্লক", "unblock")),
            "follow" => Some(("ফলো", "follow")),
            "unfollow" => Some(("আনফলো", "unfollow")),
            "battery" => Some(("ব্যাটারি", "battery")),
            "charger" | "charge" => Some(("চার্জার", "charger")),
            "sim" => Some(("সিম", "sim")),
            "wifi" => Some(("ওয়াইফাই", "wifi")),
            "bluetooth" => Some(("ব্লুটুথ", "bluetooth")),
            "hotspot" => Some(("হটস্পট", "hotspot")),
            "mic" | "microphone" => Some(("মাইক", "microphone")),
            "speaker" => Some(("স্পিকার", "speaker")),
            "headphone" | "headphones" => Some(("হেডফোন", "headphone")),
            "earphone" | "earphones" => Some(("ইয়ারফোন", "earphone")),
            "cable" => Some(("ক্যাবল", "cable")),
            "memory" => Some(("মেমরি", "memory")),
            "drive" => Some(("ড্রাইভ", "drive")),
            "data" => Some(("ডাটা", "data")),
            "speed" => Some(("স্পিড", "speed")),
            "signal" => Some(("সিগন্যাল", "signal")),

            // Education, Academia & Routine
            "school" => Some(("স্কুল", "school")),
            "college" => Some(("কলেজ", "college")),
            "university" | "varsity" => Some(("ভার্সিটি", "university")),
            "class" => Some(("ক্লাস", "class")),
            "result" => Some(("রেজাল্ট", "result")),
            "exam" => Some(("পরীক্ষা", "exam")),
            "subject" => Some(("সাবজেক্ট", "subject")),
            "lecture" => Some(("লেকচার", "lecture")),
            "admission" => Some(("অ্যাডমিশন", "admission")),
            "routine" => Some(("রুটিন", "routine")),
            "notice" => Some(("নোটিশ", "notice")),
            "certificate" => Some(("সার্টিফিকেট", "certificate")),
            "student" => Some(("স্টুডেন্ট", "student")),
            "teacher" => Some(("টিচার", "teacher")),

            // Furniture, Household & Daily Items
            "table" => Some(("টেবিল", "table")),
            "chair" => Some(("চেয়ার", "chair")),
            "fan" => Some(("ফ্যান", "fan")),
            "light" => Some(("লাইট", "light")),
            "pen" => Some(("কলম", "pen")),
            "pencil" => Some(("পেন্সিল", "pencil")),
            "paper" => Some(("পেপার", "paper")),
            "bottle" => Some(("বোতল", "bottle")),
            "glass" => Some(("গ্লাস", "glass")),
            "cup" => Some(("কাপ", "cup")),
            "plate" => Some(("প্লেট", "plate")),
            "box" => Some(("বক্স", "box")),
            "bag" => Some(("ব্যাগ", "bag")),
            "switch" => Some(("সুইচ", "switch")),
            "plug" => Some(("প্লাগ", "plug")),
            "remote" => Some(("রিমোট", "remote")),

            // Medical, Healthcare & Emergency
            "doctor" => Some(("ডাক্তার", "doctor")),
            "hospital" => Some(("হাসপাতাল", "hospital")),
            "clinic" => Some(("ক্লিনিক", "clinic")),
            "medicine" => Some(("মেডিসিন", "medicine")),
            "patient" => Some(("পেশেন্ট", "patient")),
            "nurse" => Some(("নার্স", "nurse")),
            "ambulance" => Some(("অ্যাম্বুলেন্স", "ambulance")),
            "report" => Some(("রিপোর্ট", "report")),
            "operation" => Some(("অপারেশন", "operation")),
            "prescription" => Some(("প্রেসক্রিপশন", "prescription")),
            "tablet" => Some(("ট্যাবলেট", "tablet")),
            "syrup" => Some(("সিরাপ", "syrup")),
            "injection" => Some(("ইনজেকশন", "injection")),

            // Commercial, Banking & Office
            "bank" => Some(("ব্যাংক", "bank")),
            "money" => Some(("টাকা", "money")),
            "cash" => Some(("ক্যাশ", "cash")),
            "card" => Some(("কার্ড", "card")),
            "credit" => Some(("ক্রেডিট", "credit")),
            "debit" => Some(("ডেবিট", "debit")),
            "balance" => Some(("ব্যালেন্স", "balance")),
            "bill" => Some(("বিল", "bill")),
            "recharge" => Some(("রিচার্জ", "recharge")),
            "offer" => Some(("অফার", "offer")),
            "discount" => Some(("ডিসকাউন্ট", "discount")),
            "price" => Some(("প্রাইস", "price")),
            "market" => Some(("মার্কেট", "market")),
            "shop" => Some(("শপ", "shop")),
            "mall" => Some(("মল", "mall")),
            "order" => Some(("অর্ডার", "order")),
            "delivery" => Some(("ডেলিভারি", "delivery")),
            "parcel" => Some(("পার্সেল", "parcel")),
            "salary" => Some(("স্যালারি", "salary")),
            "job" => Some(("জব", "job")),
            "boss" => Some(("বস", "boss")),
            "sir" => Some(("স্যার", "sir")),
            "madam" => Some(("ম্যাডাম", "madam")),
            "client" => Some(("ক্লায়েন্ট", "client")),
            "company" => Some(("কোম্পানি", "company")),
            "factory" => Some(("ফ্যাক্টরি", "factory")),

            // Transport, Travel & Police
            "car" => Some(("কার", "car")),
            "bus" => Some(("বাস", "bus")),
            "train" => Some(("ট্রেন", "train")),
            "bike" => Some(("বাইক", "bike")),
            "motorcycle" => Some(("মোটরসাইকেল", "motorcycle")),
            "cycle" => Some(("সাইকেল", "cycle")),
            "road" => Some(("রোড", "road")),
            "street" => Some(("স্ট্রিট", "street")),
            "station" => Some(("স্টেশন", "station")),
            "ticket" => Some(("টিকিট", "ticket")),
            "airport" => Some(("এয়ারপোর্ট", "airport")),
            "flight" => Some(("ফ্লাইট", "flight")),
            "plane" => Some(("প্লেন", "plane")),
            "driver" => Some(("ড্রাইভার", "driver")),
            "hotel" => Some(("হোটেল", "hotel")),
            "restaurant" => Some(("রেস্টুরেন্ট", "restaurant")),
            "tour" => Some(("ট্যুর", "tour")),
            "trip" => Some(("ট্রিপ", "trip")),
            "travel" => Some(("ট্রাভেল", "travel")),
            "police" => Some(("পুলিশ", "police")),
            "traffic" => Some(("ট্রাফিক", "traffic")),
            "bridge" => Some(("ব্রিজ", "bridge")),

            // Clothing & Apparel
            "shirt" => Some(("শার্ট", "shirt")),
            "t-shirt" | "tshirt" => Some(("টি-শার্ট", "t-shirt")),
            "pant" | "pants" => Some(("প্যান্ট", "pant")),
            "shoe" | "shoes" => Some(("জুতো", "shoes")),

            // Food & Dining
            "coffee" => Some(("কফি", "coffee")),
            "tea" => Some(("চা", "tea")),
            "juice" => Some(("জুস", "juice")),
            "cake" => Some(("কেক", "cake")),
            "chocolate" => Some(("চকলেট", "chocolate")),
            "biscuit" => Some(("বিস্কুট", "biscuit")),
            "icecream" | "ice-cream" => Some(("আইসক্রিম", "ice cream")),
            "burger" => Some(("বার্গার", "burger")),
            "pizza" => Some(("পিৎজা", "pizza")),
            "sandwich" => Some(("স্যান্ডউইচ", "sandwich")),
            "roll" => Some(("রোল", "roll")),
            "noodles" | "noodle" => Some(("নুডলস", "noodles")),
            "soup" => Some(("সুপ", "soup")),
            "breakfast" => Some(("ব্রেকফাস্ট", "breakfast")),
            "lunch" => Some(("লাঞ্চ", "lunch")),
            "dinner" => Some(("ডিনার", "dinner")),

            // Sports & Entertainment
            "game" => Some(("গেম", "game")),
            "match" => Some(("ম্যাচ", "match")),
            "cricket" => Some(("ক্রিকেট", "cricket")),
            "football" => Some(("ফুটবল", "football")),
            "goal" => Some(("গোল", "goal")),
            "team" => Some(("টিম", "team")),
            "player" => Some(("প্লেয়ার", "player")),
            "movie" | "cinema" => Some(("মুভি", "movie")),
            "drama" => Some(("ড্রামা", "drama")),
            "series" => Some(("সিরিজ", "series")),
            "song" => Some(("গান", "song")),
            "music" => Some(("মিউজিক", "music")),
            "party" => Some(("পার্টি", "party")),
            "picnic" => Some(("পিকনিক", "picnic")),

            // Conversational & Social English in Bengali
            "problem" => Some(("প্রবলেম", "problem")),
            "time" => Some(("টাইম", "time")),
            "post" => Some(("পোস্ট", "post")),
            "share" => Some(("শেয়ার", "share")),
            "comment" => Some(("কমেন্ট", "comment")),
            "sorry" => Some(("সরি", "sorry")),
            "thanks" | "thank" => Some(("থ্যাংকস", "thanks")),
            "welcome" => Some(("ওয়েলকাম", "welcome")),
            "please" | "plz" | "pls" => Some(("প্লিজ", "please")),
            "ok" | "okay" => Some(("ওকে", "ok")),
            "yes" => Some(("ইয়েস", "yes")),
            "no" => Some(("নো", "no")),
            "ready" => Some(("রেডি", "ready")),
            "busy" => Some(("ব্যস্ত", "busy")),
            "free" => Some(("ফ্রি", "free")),
            "easy" => Some(("ইজি", "easy")),
            "hard" => Some(("হার্ড", "hard")),
            "simple" => Some(("সিম্পল", "simple")),
            "smart" => Some(("স্মার্ট", "smart")),
            "cute" => Some(("কিউট", "cute")),
            "sweet" => Some(("সুইট", "sweet")),
            "cool" => Some(("কুল", "cool")),
            "nice" => Some(("নাইস", "nice")),
            "fine" => Some(("ফাইন", "fine")),
            "tension" => Some(("টেনশন", "tension")),
            "relax" => Some(("রিল্যাক্স", "relax")),
            "happy" => Some(("হ্যাপি", "happy")),
            "sad" => Some(("স্যাড", "sad")),
            "love" => Some(("ভালোবাসা", "love")),
            "care" => Some(("কেয়ার", "care")),
            "miss" => Some(("মিস", "miss")),
            "gift" => Some(("উপহার", "gift")),
            "surprise" => Some(("সারপ্রাইজ", "surprise")),
            "date" => Some(("ডেট", "date")),
            "style" => Some(("স্টাইল", "style")),
            "fashion" => Some(("ফ্যাশন", "fashion")),
            "family" => Some(("ফ্যামিলি", "family")),
            "friend" => Some(("ফ্রেন্ড", "friend")),
            "baby" => Some(("বেবি", "baby")),
            "uncle" => Some(("আঙ্কেল", "uncle")),
            "aunt" => Some(("আন্টি", "aunt")),
            "brother" => Some(("ব্রাদার", "brother")),
            "sister" => Some(("সিস্টার", "sister")),
            "note" => Some(("নোট", "note")),
            _ => None,
        }
    }

    /// Lookup contextual emojis by keyword
    pub fn lookup_emoji_keywords(&self, keyword: &str) -> Vec<String> {
        self.emojis.lookup_by_keyword(keyword)
    }

    /// Find matching suffix
    pub fn find_suffix(&self, suffix_str: &str) -> Option<&str> {
        self.suffix.get(suffix_str).map(String::as_str)
    }

    /// Get natural grammatical inflections and associations for common root words
    pub fn get_common_inflections(term: &str) -> Option<&'static [&'static str]> {
        match term {
            "ami" | "aami" => Some(&["আমাকে", "আমার", "আমায়", "আমাদের", "আমিই"]),
            "tumi" => Some(&["তোমাকে", "তোমার", "তোমায়", "তোমরা", "তোমাদের", "তুমিই"]),
            "apni" => Some(&["আপনাকে", "আপনার", "আপনারা", "আপনাদের", "আপনিই"]),
            "amra" => Some(&["আমাদের", "আমাদেরকে", "আমরাই"]),
            "tomra" => Some(&["তোমাদের", "তোমাদেরকে", "তোমরাই"]),
            "tara" => Some(&["তাদের", "তাদেরকে", "তারাই"]),
            "she" | "se" => Some(&["তাকে", "তার", "সেটাই", "সেই"]),
            "tini" => Some(&["তাঁকে", "তাঁর", "তাঁরা", "তিনিই"]),
            "amar" => Some(&["আমাদের", "আমারই"]),
            "tomar" => Some(&["তোমাদের", "তোমারই"]),
            "apnar" => Some(&["আপনাদের", "আপনারই"]),
            "kemon" => Some(&["কেমনে", "কেমন আছো", "কেমন আছেন"]),
            "valo" | "bhalo" => Some(&["ভালোই", "ভালোভাবে", "ভালোবাসা", "ভালোমন্দ"]),
            "bhalobasha" | "valobasha" => Some(&["ভালোবাসি", "ভালোবাসব", "ভালোবাসবে", "ভালোবাসতাম"]),
            "bhalobashi" | "valobashi" => Some(&["ভালোবাসি", "ভালোবাসো", "ভালোবাসে"]),
            "gari" | "garii" => Some(&["গাড়ি", "গাড়িতে", "গাড়ির", "গাড়িটি", "গাড়িগুলো", "গাড়িটা"]),
            "bari" | "barii" => Some(&["বাড়ি", "বাড়িতে", "বাড়ির", "বাড়িটি", "বাড়িগুলো", "বাড়িটা"]),
            "taka" => Some(&["টাকা", "টাকায়", "টাকার", "টাকাটা", "টাকাগুলো"]),
            "shob" => Some(&["সব", "সবাই", "সবাইকে", "সবার", "সবকিছু"]),
            "cha" => Some(&["চাই", "চাও", "চায়", "চাচ্ছি"]),
            "gaan" => Some(&["গান", "গানে", "গানের", "গানটি", "গানগুলো"]),
            "kothay" => Some(&["কোথায়", "কোথাও", "কোথাকার"]),
            "kichu" => Some(&["কিছু", "কিছুই", "কিছুটা", "কিছুতেই"]),
            "kotha" => Some(&["কথা", "কথায়", "কথার", "কথাটি", "কথাবার্তা"]),
            "kaaj" | "kaj" => Some(&["কাজ", "কাজে", "কাজের", "কাজটি", "কাজকর্ম"]),
            "manush" => Some(&["মানুষ", "মানুষের", "মানুষকে", "মানুষজন", "মানুষটি", "মানুষেরা"]),
            "desh" => Some(&["দেশ", "দেশে", "দেশের", "দেশবাসী", "দেশকে"]),
            "din" => Some(&["দিন", "দিনে", "দিনের", "দিনকাল", "দিনরাত"]),
            "shomoy" => Some(&["সময়", "সময়ে", "সময়ের", "সময়মতো"]),
            "bochor" => Some(&["বছর", "বছরে", "বছরের", "বছরব্যাপী"]),
            "shondha" | "shondhya" => Some(&["সন্ধ্যা", "সন্ধ্যায়", "সন্ধ্যাবেলা"]),
            "shokal" => Some(&["সকাল", "সকালে", "সকালবেলা"]),
            "raat" | "rat" => Some(&["রাত", "রাতে", "রাতের", "রাতভর"]),
            "boi" => Some(&["বই", "বইটা", "বইটি", "বইগুলো", "বইয়ের", "বইয়ে"]),
            _ => None,
        }
    }

    /// Get raw autocorrect replacement (user autocorrect -> system autocorrect -> built-in core autocorrect)
    /// Zero-allocation lookup for a standard Bengali spelling suggestion.
    #[inline]
    pub fn lookup_spellfix(&self, word: &str) -> Option<&str> {
        self.spellfix.get(word)
    }

    pub fn get_autocorrect_raw(&self, term: &str) -> Option<String> {
        self.get_autocorrect_raw_filtered(term, true)
    }

    pub fn get_autocorrect_raw_filtered(
        &self,
        term: &str,
        include_shorthand: bool,
    ) -> Option<String> {
        let lower = term.to_lowercase();
        if let Ok(uac) = self.user_autocorrect.read() {
            if let Some(correct) = uac.get(term) {
                return Some(correct.clone());
            }
            if let Some(lower_match) = uac.get(&lower) {
                return Some(lower_match.clone());
            }
        }
        if let Some(correct) = self.autocorrect.get(term) {
            return Some(correct.clone());
        }
        if let Some(lower_match) = self.autocorrect.get(&lower) {
            return Some(lower_match.clone());
        }
        for &(k, v) in CORE_AUTOCORRECT {
            if k == lower || k == term {
                return Some(v.to_string());
            }
        }
        if include_shorthand {
            if let Some(correct) = self.shorthand.get(term) {
                return Some(correct.clone());
            }
            if let Some(lower_match) = self.shorthand.get(&lower) {
                return Some(lower_match.clone());
            }
        }
        None
    }

    /// Search for non-transliterated specials (snippets, math, currency, exact emoji/symbols)
    pub fn search_special_literals(&self, term: &str) -> Vec<String> {
        let mut results = Vec::new();

        // 1. Math / Unit / Dynamic Snippets
        let snips = self.snippets.expand_all(term);
        results.extend(snips);

        // 2. Exact Emoji / Symbol Shortcode / Emoticons
        if let Some(emoji) = self.emojis.lookup(term) {
            if !results.contains(emoji) {
                results.push(emoji.clone());
            }
        }

        results
    }

    /// Search for autocorrect, snippet, math, currency, or emoji matches returning all candidates
    pub fn search_special_all(&self, term: &str) -> Vec<String> {
        let mut results = self.search_special_literals(term);

        // User / System Autocorrect
        if let Ok(uac) = self.user_autocorrect.read() {
            if let Some(correct) = uac.get(term) {
                if !results.contains(correct) {
                    results.push(correct.clone());
                }
            }
        }
        if let Some(correct) = self.autocorrect.get(term) {
            if !results.contains(correct) {
                results.push(correct.clone());
            }
        }

        results
    }

    /// Search for live emoji and symbol autocomplete
    pub fn search_emojis_prefix(&self, query: &str, limit: usize) -> Vec<String> {
        self.emojis.search_prefix(query, limit)
    }

    /// Search for live snippet autocomplete
    pub fn search_snippets_prefix(&self, query: &str, limit: usize) -> Vec<String> {
        self.snippets.search_prefix(query, limit)
    }
}

/// Core high-frequency Bengali unigrams with ranking weights
pub const CORE_BENGALI_FREQUENCIES: &[(&str, u32)] = &[
    // Pronouns & Demonstratives
    ("আমি", 10000),
    ("তুমি", 9500),
    ("আপনি", 9200),
    ("সে", 9400),
    ("তিনি", 8800),
    ("আমরা", 9100),
    ("তোমরা", 9600),
    ("আপনারা", 8600),
    ("তারা", 8900),
    ("তাঁরা", 8400),
    ("এটা", 9300),
    ("এটাই", 9200),
    ("সেটা", 9100),
    ("সেটাই", 9000),
    ("ওটা", 8500),
    ("ওটাই", 8800),
    ("এই", 9400),
    ("সেই", 8900),
    ("যা", 8600),
    ("তা", 8700),
    ("কে", 9000),
    ("কি", 9200),
    ("কী", 9000),
    ("কেন", 9100),
    ("কেমন", 8900),
    ("কোথায়", 8800),
    ("কোথাও", 9300),
    ("এখানে", 9600),
    ("সেখানে", 9500),
    ("দূর", 9200),
    ("দূরে", 9500),
    ("দূরের", 8800),
    ("দূরত্ব", 8900),
    ("দোষ", 8600),
    ("বাঁচাও", 8200),
    ("কাণ্ড", 7900),
    ("ফিল", 7800),
    ("ফিলিংস", 7600),
    ("গিটহাব", 7600),
    ("বারটা", 7400),
    ("কখন", 8700),
    ("না", 10000),
    ("হ্যাঁ", 9600),
    ("তো", 9500),
    ("যে", 9600),
    ("আচ্ছা", 9400),
    ("হাই", 9000),
    ("ওকে", 9100),
    ("কিভাবে", 8600),
    ("কবে", 8500),
    ("সব", 9800),
    ("সবাই", 9600),
    ("সবার", 9400),
    ("সবকিছু", 9300),
    ("কোনো", 9600),
    ("কোন", 9400),
    ("একটু", 9600),
    // Pronoun Inflections
    ("আমাকে", 9300),
    ("আমার", 9500),
    ("আমাদের", 9400),
    ("তোমাকে", 9200),
    ("তোমার", 9400),
    ("তোমাদের", 9500),
    ("আপনাকে", 9100),
    ("আপনার", 9300),
    ("আপনাদের", 9000),
    ("তাকে", 9200),
    ("তার", 9400),
    ("তাদের", 9200),
    ("কাউকে", 8700),
    ("কারো", 8700),
    ("সবার", 8900),
    ("সবাইকে", 8900),
    // Common Verbs & Conjugations
    ("পড়া", 9000),
    ("পরা", 8800),
    ("পড়ছি", 8900),
    ("পড়ব", 8800),
    ("পড়াশোনা", 8900),
    ("করা", 9500),
    ("করব", 9200),
    ("করবো", 9400),
    ("করছি", 9100),
    ("করছে", 9100),
    ("করেছি", 9100),
    ("করেছে", 9200),
    ("করবেন", 9100),
    ("করলাম", 8900),
    ("বলা", 9200),
    ("বলব", 9500),
    ("বলবো", 9300),
    ("বলি", 8900),
    ("বলছি", 9000),
    ("বলেছি", 9000),
    ("বলবেন", 8900),
    ("হওয়া", 9400),
    ("হলো", 9200),
    ("হবে", 9300),
    ("হচ্ছে", 9100),
    ("হয়েছে", 9200),
    ("যাওয়া", 9300),
    ("যাব", 9100),
    ("যাবো", 9300),
    ("যাচ্ছি", 9000),
    ("যাবেন", 9000),
    ("গেছে", 9100),
    ("গেল", 9000),
    ("আসা", 9200),
    ("আসব", 9500),
    ("আসবো", 9300),
    ("আসছি", 9000),
    ("আসবে", 9000),
    ("আসবেন", 8900),
    ("এসেছে", 9000),
    ("খাওয়া", 9100),
    ("খাব", 9500),
    ("খাবো", 9300),
    ("খাচ্ছি", 8900),
    ("খেয়েছি", 8900),
    ("খাইসি", 8500),
    ("খাইছি", 8600),
    ("গেসি", 8400),
    ("গেসিলাম", 8200),
    ("গেছি", 8500),
    ("গেছিলাম", 8400),
    ("করসি", 8600),
    ("করসিলাম", 8300),
    ("করছি", 8800),
    ("করছিলাম", 8500),
    ("হইসে", 8700),
    ("হইছে", 8800),
    ("করমু", 8000),
    ("যামু", 8000),
    ("খামু", 8000),
    ("দেখসি", 8200),
    ("বলসি", 8400),
    ("বলছি", 8600),
    ("আসতেসি", 8300),
    ("আসতেছি", 8500),
    ("নেওয়া", 9000),
    ("নেব", 8800),
    ("নিচ্ছি", 8800),
    ("দেওয়া", 9200),
    ("দেখা", 9100),
    ("দেখছি", 8900),
    ("দেখব", 8900),
    ("দেখবো", 9200),
    ("শোনা", 8900),
    ("শুনব", 9400),
    ("জানা", 9000),
    ("জানি", 9100),
    ("জানেন", 8900),
    ("বোঝা", 8800),
    ("বুঝতে", 8900),
    ("থাকা", 9100),
    ("আছি", 9300),
    ("আছো", 9200),
    ("আছেন", 9200),
    ("থাকব", 8900),
    ("রাখা", 8800),
    ("চাওয়া", 8900),
    ("চাই", 9200),
    ("চাও", 8900),
    ("চান", 8900),
    ("পারা", 9100),
    ("পারি", 9000),
    ("পারব", 8900),
    ("পারবেন", 8900),
    ("লাগা", 8800),
    ("লাগে", 9000),
    ("লাগল", 8800),
    ("চলা", 8700),
    ("লেখা", 8900),
    ("লিখছি", 8800),
    ("লিখব", 8800),
    ("শেখা", 8700),
    ("পাঠানো", 8600),
    ("পাঠিয়েছি", 8600),
    ("জানানো", 8500),
    ("বানানো", 8500),
    ("ভালোবাসা", 9200),
    ("ভালোবাসি", 9300),
    ("ভালোবাসব", 9000),
    ("গান", 9300),
    ("গাই", 9100),
    ("পড়া", 9300),
    ("পড়ছি", 9100),
    ("পড়ব", 9100),
    ("পরা", 9100),
    ("পরছি", 9000),
    ("পরব", 9000),
    // Common Nouns
    ("আম্মু", 9600),
    ("আব্বু", 9600),
    ("স্বাগতম", 9500),
    ("ডাল", 9300),
    ("বাংলাদেশ", 9800),
    ("ঢাকা", 9500),
    ("বাংলা", 9600),
    ("মানুষ", 9700),
    ("মানুষের", 9600),
    ("মানুষকে", 9500),
    ("মানুষেরা", 9400),
    ("মানুষজন", 9200),
    ("দেশ", 9600),
    ("দেশে", 9600),
    ("দেশের", 9600),
    ("দেশবাসী", 9000),
    ("ভাষা", 9200),
    ("কথা", 9400),
    ("কাজ", 9300),
    ("সময়", 9300),
    ("দিন", 9400),
    ("দিনে", 9600),
    ("দিনের", 9400),
    ("রাত", 9300),
    ("রাতে", 9600),
    ("রাতের", 9400),
    ("বছর", 9100),
    ("মাস", 8900),
    ("সপ্তাহ", 8700),
    ("সকাল", 9200),
    ("সকালে", 9400),
    ("দুপুর", 8700),
    ("সুন্দর", 9400),
    ("সুন্দরভাবে", 9300),
    ("ভাবে", 9500),
    ("ভালোভাবে", 9400),
    ("সবুজ", 9000),
    ("সুখ", 9100),
    ("সুখী", 9000),
    ("সুস্থ", 9100),
    ("অসুস্থ", 8900),
    ("সম্ভব", 9300),
    ("অসম্ভব", 9000),
    ("সম্ভাবনা", 9000),
    ("স্বার্থ", 9500),
    ("পরীক্ষা", 9600),
    ("পরীক্ষায়", 9500),
    ("পরীক্ষার", 9400),
    ("বিশ্বাস", 9600),
    ("বিশ্ব", 9600),
    ("দ্বিতীয়", 9400),
    ("তৃতীয়", 9400),
    ("শিক্ষক", 9500),
    ("গাড়ি", 9600),
    ("গাড়িতে", 9400),
    ("গাড়ির", 9400),
    ("গাড়িটা", 9300),
    ("বইটা", 9400),
    ("সার্থকতা", 8900),
    ("সাক্ষী", 9000),
    ("স্বাক্ষর", 9000),
    ("দৃষ্টি", 9200),
    ("দৃষ্টিকোণ", 8900),
    ("অন্যান্য", 9200),
    ("অন্যরকম", 9000),
    ("পরিবর্তন", 9300),
    ("সাথে", 9500),
    ("সংস্কৃতি", 9200),
    ("সংস্কার", 9000),
    ("সংস্থা", 9200),
    ("উৎসব", 9200),
    ("উৎসাহ", 9100),
    ("উৎপাদন", 9200),
    ("উৎকৃষ্ট", 8900),
    ("উৎসর্গ", 8900),
    ("উৎস", 9100),
    ("চিৎকার", 9000),
    ("বসন্ত", 9100),
    ("চোখ", 9200),
    ("চোখে", 9200),
    ("জুড়ানো", 9000),
    ("জোড়ানো", 8900),
    ("ফুল", 9200),
    ("ফুটে", 9000),
    ("শীতের", 9100),
    ("সকালে", 9200),
    ("কুয়াশা", 9000),
    ("ঘেরা", 9000),
    ("হাঁটতে", 9100),
    ("লিখতে", 9200),
    ("চাও", 9200),
    ("এখনই", 9300),
    ("অভ্র", 9300),
    ("ফোনেটিক", 9200),
    ("চেষ্টা", 9400),
    ("করো", 9200),
    ("এটি", 9400),
    ("সহজ", 9300),
    ("চমৎকার", 9300),
    ("একটি", 9600),
    ("মাধ্যম", 9200),
    ("যুক্তাক্ষর", 9200),
    ("গেলেও", 9100),
    ("কোনো", 9400),
    ("ঝামেলা", 9100),
    ("হয়", 9600),
    ("শুধু", 9400),
    ("পরপর", 9000),
    ("বর্ণ", 9200),
    ("গুলো", 9500),
    ("টিপে", 9000),
    ("গেলেই", 9200),
    ("হলো", 9500),
    ("যেমন", 9300),
    ("কষ্ট", 9300),
    ("টাইপিং", 9200),
    ("সাহায্য", 9300),
    ("বিকেল", 8800),
    ("সন্ধ্যা", 8800),
    ("বাড়ি", 9200),
    ("ঘর", 8900),
    ("রাস্তা", 8800),
    ("গাড়ি", 9000),
    ("বই", 9300),
    ("শার্ট", 8600),
    ("জামা", 8500),
    ("কাপড়", 8600),
    ("কলম", 8700),
    ("খাতা", 8600),
    ("কাগজ", 8500),
    ("পানি", 9200),
    ("জল", 8900),
    ("ভাত", 9100),
    ("রুটি", 8700),
    ("চা", 9200),
    ("কফি", 8600),
    ("দুধ", 8700),
    ("চিনি", 8600),
    ("মিষ্টি", 8800),
    ("ফল", 8800),
    ("মাছ", 9000),
    ("মাংস", 8800),
    ("ডিম", 8900),
    ("টাকা", 9300),
    ("পয়সা", 8400),
    ("ব্যাংক", 8800),
    ("অফিস", 9000),
    ("স্কুল", 9100),
    ("কলেজ", 8900),
    ("বিশ্ববিদ্যালয়", 9000),
    ("হাসপাতাল", 8800),
    ("ডাক্তার", 9000),
    ("শিক্ষক", 8900),
    ("বন্ধু", 9200),
    ("ভাই", 9100),
    ("বোন", 9000),
    ("মা", 9500),
    ("বাবা", 9400),
    ("ছেলে", 9200),
    ("মেয়ে", 9100),
    ("সন্তান", 8700),
    ("পরিবার", 9100),
    ("সমাজ", 8800),
    ("সরকার", 9000),
    ("পৃথিবী", 8900),
    ("আকাশ", 9000),
    ("বাতাস", 8800),
    ("নদী", 9000),
    ("সাগর", 8800),
    ("বৃষ্টি", 9000),
    ("রোদ", 8700),
    ("আলো", 8900),
    ("ফুল", 9000),
    ("গাছ", 8900),
    ("বিড়াল", 8700),
    ("কুকুর", 8600),
    ("পাখি", 8900),
    // Adjectives, Adverbs, Connectives & Particles
    ("ভালো", 9600),
    ("সুন্দর", 9400),
    ("বড়", 9300),
    ("ছোট", 9200),
    ("নতুন", 9100),
    ("পুরনো", 8700),
    ("খারাপ", 9000),
    ("সহজ", 9000),
    ("কঠিন", 8800),
    ("অনেক", 9400),
    ("অল্প", 8800),
    ("বেশি", 9300),
    ("কম", 9000),
    ("খুব", 9400),
    ("দারুণ", 8900),
    ("চমৎকার", 8800),
    ("প্রিয়", 8900),
    ("সব", 9300),
    ("সবাই", 9200),
    ("সবকিছু", 9100),
    ("কিছু", 9200),
    ("কোনো", 9100),
    ("একটু", 9200),
    ("একদম", 9000),
    ("অবশ্যই", 9100),
    ("সত্যি", 9100),
    ("ঠিক", 9300),
    ("ভুল", 9000),
    ("সাথে", 9400),
    ("সঙ্গে", 9100),
    ("ছাড়া", 9000),
    ("মতো", 9200),
    ("জন্য", 9500),
    ("কারণ", 9200),
    ("কিন্তু", 9400),
    ("এবং", 9400),
    ("অথবা", 9000),
    ("তবে", 9100),
    ("আর", 9500),
    ("তাই", 9300),
    ("যদি", 9200),
    ("ধন্যবাদ", 9200),
    ("স্বাগতম", 8900),
    ("শুভেচ্ছা", 9000),
    ("অভিনন্দন", 8800),
    // High-Frequency Conjuncts (যুক্তবর্ণ)
    ("কষ্ট", 9500),
    ("নষ্ট", 9300),
    ("বিজ্ঞান", 9400),
    ("বিজ্ঞানী", 9300),
    ("সৃষ্টি", 9400),
    ("বৃষ্টি", 9400),
    ("দৃষ্টি", 9300),
    ("মিষ্টি", 9400),
    ("দুষ্টু", 9100),
    ("অনুষ্ঠান", 9300),
    ("ব্যবস্থা", 9400),
    ("অবস্থা", 9400),
    ("স্পষ্ট", 9200),
    ("শ্রেষ্ঠ", 9200),
    ("সন্তুষ্ট", 9100),
    ("সত্য", 9500),
    ("সত্যি", 9500),
    ("মিথ্যা", 9400),
    ("তথ্য", 9400),
    ("পদ্ধতি", 9300),
    ("বুদ্ধি", 9300),
    ("শুদ্ধ", 9200),
    ("ইচ্ছা", 9500),
    ("শিক্ষা", 9500),
    ("পরীক্ষা", 9400),
    ("অক্ষর", 9200),
    ("দক্ষ", 9200),
    ("দক্ষতা", 9300),
    ("লক্ষ্য", 9400),
    ("লক্ষ্মী", 9200),
    ("ক্ষমা", 9300),
    ("ক্ষতি", 9300),
    ("স্মৃতি", 9300),
    ("স্মরণীয়", 9200),
    ("চিহ্ন", 9200),
    ("কৃষ্ণ", 9200),
    ("তৃষ্ণা", 9100),
    ("স্বাস্থ্য", 9400),
    ("স্বাধীনতা", 9400),
    ("স্বাধীন", 9300),
    ("বিশ্বাস", 9500),
    ("উজ্জ্বল", 9200),
    ("লজ্জা", 9200),
    ("শত্রু", 9200),
    ("প্রশ্ন", 9400),
    ("শ্রদ্ধা", 9300),
    ("শান্তি", 9400),
    ("আনন্দ", 9500),
    ("শব্দ", 9400),
    ("শব", 8500),
    ("স্বপ্ন", 9400),
    ("সম্পর্ক", 9500),
    ("সম্পূর্ণ", 9400),
    ("জ্ঞান", 9500),
    ("জ্ঞানী", 9300),
    ("অজ্ঞান", 9100),
    ("বিজ্ঞাপন", 9300),
    ("জিজ্ঞাসা", 9300),
    ("পরিষ্কার", 9400),
    ("পুরস্কার", 9400),
    ("আবিষ্কার", 9300),
    // Chandrabindu Words (ঁ)
    ("চাঁদ", 9400),
    ("দাঁত", 9300),
    ("ফাঁকা", 9100),
    ("বাঁধ", 9100),
    ("হাঁস", 9000),
    ("বাঁশ", 9000),
    ("পাঁচ", 9300),
    ("ঠোঁট", 9100),
    ("খুঁজি", 9100),
    ("ঝাঁঝ", 8900),
    ("গাঁজা", 8900),
    ("কাঁচ", 9000),
    // Khanda-Ta & Hasanta (ৎ)
    ("হঠাৎ", 9400),
    ("উৎসব", 9300),
    ("উৎসাহ", 9200),
    ("উৎপন্ন", 9100),
    ("উৎপাদন", 9200),
    ("উৎকৃষ্ট", 9100),
    ("বিখ্যাত", 9200),
    ("সৎ", 9100),
    ("তৎপর", 9000),
    // Bengali Glide & Frequent Verb Endings
    ("খাওয়া", 9400),
    ("দেওয়া", 9400),
    ("নেওয়া", 9300),
    ("যাওয়া", 9400),
    ("হাওয়া", 9200),
    ("পাওয়া", 9400),
    ("চাওয়া", 9200),
    ("হওয়া", 9500),
    ("শোনা", 9300),
    ("বোঝা", 9200),
    ("শোওয়া", 9000),
    ("প্লিজ", 9200),
    ("ভাই", 9500),
    ("আপু", 9300),
    ("ভাবি", 9100),
    ("শুভ", 9400),
    // Reph & Motion Verbs
    ("বর্তমান", 9500),
    ("অর্থনৈতিক", 9400),
    ("কার্যক্রম", 9300),
    ("প্রদর্শিত", 9200),
    ("দুর্নীতি", 9400),
    ("পরিবর্তন", 9400),
    ("পরিবর্তিত", 9300),
    ("সূর্য", 9300),
    ("আশীর্বাদ", 9200),
    ("আশীর্বাদে", 9200),
    ("কর্ম", 9300),
    ("ধর্ম", 9400),
    ("তর্ক", 9100),
    ("সতর্ক", 9200),
    ("যাব", 9500),
    ("যাচ্ছি", 9400),
    ("যাচ্ছ", 9300),
    ("যাচ্ছেন", 9400),
    ("যাচ্ছে", 9400),
    ("যেতে", 9400),
    ("করছেন", 9500),
    ("করছে", 9500),
    ("করছো", 9400),
    ("করছ", 9300),
    ("বলছেন", 9400),
    ("বলছে", 9400),
    ("বলছো", 9300),
    ("দেখছেন", 9300),
    ("দেখছে", 9300),
    ("নিচ্ছেন", 9400),
    ("নিচ্ছে", 9400),
    ("দিচ্ছেন", 9400),
    ("দিচ্ছে", 9400),
    ("যুদ্ধ", 9500),
    ("যুদ্ধের", 9400),
    ("মুক্তিযুদ্ধ", 9500),
    ("মুক্তিযুদ্ধের", 9500),
    ("যন্ত্র", 9300),
    ("যোগাযোগ", 9400),
    ("প্রযুক্তি", 9500),
    ("প্রযুক্তির", 9400),
    ("অনুযায়ী", 9400),
    ("অনুযায়ী", 9400),
    ("যোগ্য", 9300),
    // Geminates & Ja-fala
    ("বিদ্যালয়", 9400),
    ("বিদ্যালয়", 9400),
    ("বিদ্যালয়ে", 9300),
    ("বিদ্যালয়ে", 9300),
    ("বিদ্বান", 9200),
    ("বিদ্যুৎ", 9400),
    ("তত্ত্ব", 9300),
    ("জন্য", 9600),
    ("জন্যে", 9500),
    ("ক্ষেত্র", 9400),
    // Science, Environment & Law
    ("কৃত্রিম", 9300),
    ("মাতৃভূমি", 9300),
    ("প্রাকৃতিক", 9300),
    ("বৃদ্ধি", 9400),
    ("বুদ্ধিজীবী", 9200),
    ("দূষণ", 9300),
    ("বায়ুমণ্ডলীয়", 9200),
    ("বায়ুমণ্ডলীয়", 9200),
    ("বায়ুমণ্ডল", 9200),
    ("পরিবেশ", 9400),
    ("ঘটছে", 9300),
    ("ঘটনা", 9400),
    ("একটি", 9600),
    ("একটা", 9600),
    ("উঠে", 9400),
    ("উঠেছে", 9300),
    ("উঠব", 9400),
    ("কঠিন", 9300),
    ("ছোট", 9400),
    ("ছোট্ট", 9300),
    ("ছোটটা", 9200),
    ("ভর্তা", 9200),
    ("উল্টো", 9200),
    ("ঘণ্টা", 9300),
    ("ঘন্টা", 9300),
    // Sibilant Standard (Bangla Academy প্রমিত স)
    ("সরকার", 9600),
    ("সরকারি", 9500),
    ("সরকারী", 9300),
    ("সবাই", 9600),
    ("সবাইকে", 9400),
    ("সংবিধান", 9400),
    ("সংবিধানের", 9400),
    ("সংখ্যাগরিষ্ঠ", 9300),
    ("সদস্য", 9400),
    ("সদস্যদের", 9300),
    ("সিদ্ধান্ত", 9400),
    ("প্রশাসন", 9400),
    ("প্রশাসনিক", 9300),
    ("সচেতনতা", 9300),
    ("সচেতন", 9300),
    ("সাশ্রয়", 9200),
    ("সাশ্রয়", 9200),
    ("সাশ্রয়ী", 9200),
    ("সাশ্রয়ী", 9200),
    ("সাংবাদিক", 9300),
    ("সাধারণ", 9500),
    ("সন্ধ্যা", 9300),
    ("শান্ত", 9300),
    ("শান্তিতে", 9300),
    ("আত্মত্যাগ", 9300),
    ("শহীদ", 9400),
    ("শহীদের", 9300),
    ("শহীদদের", 9300),
    ("অনুরোধ", 9400),
    ("মনোযোগ", 9300),
    ("অবলোকন", 9100),
    ("বিশেষজ্ঞ", 9300),
    ("বিশেষজ্ঞরা", 9300),
    // Suffix-inflected forms
    ("বইটা", 9300),
    ("বইটি", 9300),
    ("কাজটা", 9400),
    ("গাছটা", 9300),
    ("মানুষগুলো", 9400),
    ("মানুষজন", 9400),
    ("বইগুলো", 9300),
    ("দেশটা", 9300),
    ("কথাটা", 9400),
    ("সবগুলো", 9400),
    // Conversational 2nd-person Verbs & Modals
    ("দেখো", 9500),
    ("এসো", 9500),
    ("চলো", 9500),
    ("পারো", 9500),
    ("বলো", 9500),
    ("শোনো", 9400),
    ("জানো", 9400),
    ("বোঝো", 9300),
    ("থাকো", 9400),
    ("রাখো", 9300),
    ("লেখো", 9300),
    ("শেখো", 9300),
    ("দাও", 9500),
    ("নাও", 9500),
    ("হও", 9500),
    ("খাও", 9500),
    ("যাও", 9600),
    // Formal / Sanskrit Conjuncts & Special Compounds
    ("আহ্বান", 9400),
    ("চিহ্ন", 9400),
    ("অপরাহ্ন", 9400),
    ("মধ্যাহ্ন", 9400),
    ("সায়াহ্ন", 9400),
    ("হৃৎপিণ্ড", 9400),
    ("উচ্ছ্বাস", 9400),
    ("উচ্ছৃঙ্খল", 9400),
    ("প্রতিধ্বনি", 9400),
    ("ছাত্রছাত্রীদেরকেও", 9400),
    ("সমাজকর্মীদেরও", 9400),
    ("চিকিৎসক", 9500),
    ("চিকিৎসকদের", 9400),
    ("চিকিৎসকদেরকে", 9400),
    ("আড়াই", 9400),
    ("সোয়া", 9400),
    ("সাড়ে", 9400),
    ("সবচেয়ে", 9500),
    ("সবচেয়ে", 9500),
    ("আবিष्कार", 9500),
    ("পরিষ্কার", 9500),
    ("পুরস্কার", 9500),
    ("নমস্কার", 9500),
    ("সোনা", 9200),
    ("সোনার", 9400),
    ("খাটা", 9200),
    ("খোঁড়া", 9000),
    ("ঘোরা", 8800),
    ("প্রশ্ন", 9800),
    ("প্রশ্নগুলো", 9500),
    ("প্রশ্নের", 9600),
    ("সূক্ষ্ম", 9600),
    ("সূক্ষ্মতা", 9200),
    ("উষ্ণ", 9500),
    ("উষ্ণতা", 9300),
    ("ব্রহ্মপুত্র", 9500),
    ("আত্মীয়", 9600),
    ("আত্মীয়", 9600),
    ("আত্মীয়স্বজন", 9400),
    ("আত্মীয়স্বজন", 9400),
    ("আততায়ী", 9500),
    ("আততায়ী", 9500),
    ("তত্ত্ব", 9600),
    ("তত্ত্বাবধায়ক", 9400),
    ("তত্ত্বাবধায়ক", 9400),
    ("হৃদয়", 9700),
    ("হৃদয়", 9700),
    ("আকাঙ্ক্ষা", 9700),
    ("আকাঙ্ক্ষিত", 9400),
    ("দ্বিতীয়", 9700),
    ("দ্বিতীয়", 9700),
    ("তৃতীয়", 9700),
    ("তৃতীয়", 9700),
    ("শ্রেষ্ঠ", 9700),
    ("ক্ষমতা", 9800),
    ("তৎকালীন", 9600),
    ("দুর্ঘটনা", 9700),
    ("আশ্চর্য", 9600),
    ("সুশ্রূষা", 9500),
    ("শুশ্রূষা", 9500),
    ("সিংহাসন", 9600),
    ("বিশ্ববিদ্যালয়", 9800),
    ("বিশ্ববিদ্যালয়", 9800),
    ("বিদ্যালয়", 9700),
    ("বিদ্যালয়", 9700),
    ("সোমবার", 9700),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_autocorrect_loading() {
        let mut db = PhoneticDatabase::new();
        let ac_candidates = ["../../data", "data", "../data"];
        for dir in ac_candidates {
            let p = std::path::Path::new(dir).join("dictionaries");
            if p.exists() {
                let _ = db.load_from_dir(&p);
                break;
            }
        }

        if let Some(res) = db.get_autocorrect_raw("account") {
            assert_eq!(res, "অ্যাকাউন্ট");
        }
        if let Some(res) = db.get_autocorrect_raw("birthday") {
            assert_eq!(res, "বার্থডে");
        }
    }

    #[test]
    fn test_learned_word_frequency_promotion() {
        let db = PhoneticDatabase::new();
        let test_word = "একটিঅনন্যনতুনশব্দ৯৯৯";

        // Baseline: completely unknown word has 0 frequency
        assert_eq!(db.get_frequency(test_word), 0);
        assert!(!db.is_exact_dictionary_word(test_word));

        // Learn the word
        db.learn_word(test_word);

        // Word should now have 9500 frequency and be recognized as exact dictionary word
        assert_eq!(db.get_frequency(test_word), 9500);
        assert!(db.is_exact_dictionary_word(test_word));
    }

    #[test]
    fn test_lookup_override_inflected() {
        let mut db = PhoneticDatabase::new();
        // Load bundled static overrides
        let mut ov_map = std::collections::HashMap::new();
        ov_map.insert("daktar".to_string(), vec![("ডাক্তার".to_string(), 1.0)]);
        ov_map.insert("manush".to_string(), vec![("মানুষ".to_string(), 1.0)]);
        db.overrides = crate::phonetic::ZeroCopyOverrides::from_map(&ov_map);

        // 1. Direct uninflected match
        let direct = db.lookup_override_inflected("daktar");
        assert!(direct.is_some());
        assert_eq!(direct.unwrap()[0].0, "ডাক্তার");

        // 2. Suffix peeling: daktarke -> ডাক্তারকে
        let inflected_ke = db.lookup_override_inflected("daktarke");
        assert!(inflected_ke.is_some());
        assert_eq!(inflected_ke.unwrap()[0].0, "ডাক্তারকে");

        // 3. Suffix peeling with Sandhi E-kar: daktarer -> ডাক্তারের
        let inflected_er = db.lookup_override_inflected("daktarer");
        assert!(inflected_er.is_some());
        assert_eq!(inflected_er.unwrap()[0].0, "ডাক্তারের");

        // 4. Plural marker peeling: manushgulo -> মানুষগুলো
        let inflected_gulo = db.lookup_override_inflected("manushgulo");
        assert!(inflected_gulo.is_some());
        assert_eq!(inflected_gulo.unwrap()[0].0, "মানুষগুলো");

        // 5. Unknown word returns None
        assert!(db.lookup_override_inflected("unknownwordxyz").is_none());
    }

    #[test]
    fn test_suggest_phonetic_equivalences() {
        let db = PhoneticDatabase::new();
        let convert = |k: &str| match k {
            "Daktar" => "ডাক্তার".to_string(),
            "daktar" => "দাক্তার".to_string(),
            "Thik" => "ঠিক".to_string(),
            _ => String::new(),
        };

        let equivs = db.suggest_phonetic_equivalences("daktar", convert, 5);
        assert!(equivs.contains(&"ডাক্তার".to_string()));
    }
}
