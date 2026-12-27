//! High-Performance Frequency-Weighted Compact Prefix Store & Dictionary Engine
//!
//! Uses a contiguous buffer and compact 12-byte entries for ultra-low memory
//! footprint and cache-locality friendly binary search lookups.

use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Zero-copy `memmap2::Mmap` backing for an immutable `LDI3` v1 binary dictionary.
/// Keeps the entire word buffer and entry table in clean OS-shared mmap pages
/// (0 bytes of heap / Private Dirty RAM).
#[derive(Debug)]
pub struct MmapTrieBacking {
    mmap: memmap2::Mmap,
    entry_count: usize,
    buf_offset: usize,
}

impl MmapTrieBacking {
    const HEADER_LEN: usize = 16;
    const ENTRY_LEN: usize = 10;

    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    fn entry_at(&self, idx: usize) -> TrieEntry {
        let off = Self::HEADER_LEN + idx * Self::ENTRY_LEN;
        let d = &self.mmap[off..off + Self::ENTRY_LEN];
        TrieEntry {
            offset: u32::from_le_bytes(d[0..4].try_into().unwrap()),
            len: u16::from_le_bytes(d[4..6].try_into().unwrap()),
            freq: u32::from_le_bytes(d[6..10].try_into().unwrap()),
        }
    }

    #[inline]
    fn word_at(&self, entry: &TrieEntry) -> &str {
        let Some(start) = self.buf_offset.checked_add(entry.offset as usize) else {
            return "";
        };
        let Some(end) = start.checked_add(entry.len as usize) else {
            return "";
        };
        let Some(slice) = self.mmap.get(start..end) else {
            return "";
        };
        std::str::from_utf8(slice).unwrap_or("")
    }

    #[inline]
    fn word_at_index(&self, idx: usize) -> &str {
        if idx >= self.entry_count {
            return "";
        }
        let e = self.entry_at(idx);
        self.word_at(&e)
    }

    #[inline]
    fn binary_search_key(&self, key: &str) -> Result<usize, usize> {
        let mut lo = 0usize;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let w = self.word_at_index(mid);
            match w.cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    fn from_file<P: AsRef<std::path::Path>>(path: P) -> Result<Self, std::io::Error> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        if mmap.len() < Self::HEADER_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Binary data too short for header",
            ));
        }
        if &mmap[0..4] != PrefixTrie::BINARY_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid binary dictionary magic header",
            ));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != PrefixTrie::BINARY_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported binary dictionary version: {}", version),
            ));
        }
        let entry_count = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let buf_len = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let entries_bytes = entry_count.checked_mul(Self::ENTRY_LEN).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "entry_count overflow")
        })?;
        let buf_offset = Self::HEADER_LEN + entries_bytes;
        let expected_size = buf_offset.checked_add(buf_len).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "Trie file size overflow")
        })?;
        if mmap.len() < expected_size {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Binary data truncated",
            ));
        }
        // Validate UTF-8 buffer once up front.
        let buf_str =
            std::str::from_utf8(&mmap[buf_offset..buf_offset + buf_len]).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Invalid UTF-8 in trie buffer: {}", e),
                )
            })?;
        // Bounds-check and UTF-8 char-boundary-check every entry once so `word_at` never panics.
        for i in 0..entry_count {
            let off = Self::HEADER_LEN + i * Self::ENTRY_LEN;
            let d = &mmap[off..off + Self::ENTRY_LEN];
            let offset = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
            let len = u16::from_le_bytes(d[4..6].try_into().unwrap()) as usize;
            let end = offset.checked_add(len).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Trie entry offset overflow",
                )
            })?;
            if end > buf_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Trie entry offset out of bounds",
                ));
            }
            if !buf_str.is_char_boundary(offset) || !buf_str.is_char_boundary(end) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Trie entry splits a multi-byte UTF-8 character",
                ));
            }
        }
        Ok(Self {
            mmap,
            entry_count,
            buf_offset,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrieEntry {
    pub offset: u32,
    pub len: u16,
    pub freq: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefixTrie {
    buffer: String,
    entries: Vec<TrieEntry>,
    is_sorted: bool,
    /// Optional zero-copy `memmap2::Mmap` read-only base. When present, `buffer`/`entries`
    /// act purely as a tiny mutable overlay for core frequency boosts and user-learned words.
    #[serde(skip)]
    mmap_base: Option<Arc<MmapTrieBacking>>,
}

impl PrefixTrie {
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
            entries: Vec::new(),
            is_sorted: true,
            mmap_base: None,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buffer: String::with_capacity(capacity * 12),
            entries: Vec::with_capacity(capacity),
            is_sorted: true,
            mmap_base: None,
        }
    }

    pub fn with_capacities(entries_capacity: usize, buffer_capacity: usize) -> Self {
        Self {
            buffer: String::with_capacity(buffer_capacity),
            entries: Vec::with_capacity(entries_capacity),
            is_sorted: true,
            mmap_base: None,
        }
    }

    /// Memory-maps an `LDI3` v1 dictionary file directly with zero heap copies.
    pub fn load_mmap<P: AsRef<std::path::Path>>(path: P) -> Result<Self, std::io::Error> {
        let backing = MmapTrieBacking::from_file(path)?;
        Ok(Self {
            buffer: String::new(),
            entries: Vec::new(),
            is_sorted: true,
            mmap_base: Some(Arc::new(backing)),
        })
    }

    /// Returns the raw mmap bytes when backed by a zero-copy file (for SHA-256 hashing without copying).
    #[inline]
    pub fn mmap_raw_bytes(&self) -> Option<&[u8]> {
        self.mmap_base.as_ref().map(|b| b.raw_bytes())
    }

    #[inline]
    pub fn word_at(&self, entry: &TrieEntry) -> &str {
        let start = entry.offset as usize;
        let end = start + entry.len as usize;
        self.buffer.get(start..end).unwrap_or("")
    }

    /// Returns the word at the given entry index (checking `mmap_base` first so
    /// `skeleton_index.bin` indices stay 100% stable).
    #[inline]
    pub fn word_at_index(&self, idx: usize) -> &str {
        if let Some(ref base) = self.mmap_base {
            if idx < base.entry_count {
                return base.word_at_index(idx);
            }
            let ov_idx = idx - base.entry_count;
            return self
                .entries
                .get(ov_idx)
                .map(|e| self.word_at(e))
                .unwrap_or("");
        }
        self.entries.get(idx).map(|e| self.word_at(e)).unwrap_or("")
    }

    /// Shrinks internal `buffer` and `entries` allocations to fit exact length.
    /// Reclaims doubling overhead after injecting core frequency weights.
    pub fn shrink_to_fit(&mut self) {
        self.buffer.shrink_to_fit();
        self.entries.shrink_to_fit();
    }

    /// Iterate all `(word, freq)` pairs in the trie (`mmap_base` followed by overlay).
    #[inline]
    pub fn iter_entries(&self) -> impl Iterator<Item = (&str, u32)> + '_ {
        let base_iter = self.mmap_base.as_ref().into_iter().flat_map(|base| {
            (0..base.entry_count).map(move |i| {
                let e = base.entry_at(i);
                (base.word_at(&e), e.freq)
            })
        });
        let ov_iter = self.entries.iter().map(|e| (self.word_at(e), e.freq));
        base_iter.chain(ov_iter)
    }

    /// Total heap memory footprint of raw dictionary data in bytes (`mmap` pages excluded).
    pub fn memory_usage(&self) -> usize {
        self.buffer.capacity() + (self.entries.capacity() * std::mem::size_of::<TrieEntry>())
    }

    /// Insert a word with default frequency weight (100)
    pub fn insert(&mut self, _key: &str, candidate: String) {
        self.insert_weighted(candidate, 100);
    }

    /// Insert a word with an explicit frequency weight maintaining sorted order
    pub fn insert_weighted(&mut self, candidate: String, frequency: u32) {
        if candidate.is_empty() {
            return;
        }
        if !self.is_sorted {
            self.ensure_sorted();
        }
        match self
            .entries
            .binary_search_by(|e| self.word_at(e).cmp(candidate.as_str()))
        {
            Ok(idx) => {
                if frequency > self.entries[idx].freq {
                    self.entries[idx].freq = frequency;
                }
            }
            Err(idx) => {
                let offset = self.buffer.len() as u32;
                let len = candidate.len() as u16;
                self.buffer.push_str(&candidate);
                self.entries.insert(
                    idx,
                    TrieEntry {
                        offset,
                        len,
                        freq: frequency,
                    },
                );
            }
        }
    }

    /// Bulk insert words with default frequencies
    pub fn insert_bulk(&mut self, new_words: Vec<String>) {
        let weighted: Vec<(String, u32)> = new_words.into_iter().map(|w| (w, 100)).collect();
        self.insert_bulk_weighted(weighted);
    }

    /// Bulk insert words with specific frequency weights
    pub fn insert_bulk_weighted(&mut self, new_entries: Vec<(String, u32)>) {
        self.entries.reserve(new_entries.len());
        let total_add_bytes: usize = new_entries.iter().map(|(s, _)| s.len()).sum();
        self.buffer.reserve(total_add_bytes);

        for (cand, freq) in new_entries {
            if cand.is_empty() {
                continue;
            }
            let offset = self.buffer.len() as u32;
            let len = cand.len() as u16;
            self.buffer.push_str(&cand);
            self.entries.push(TrieEntry { offset, len, freq });
        }
        self.is_sorted = false;
        self.ensure_sorted();
    }

    /// Compact the string buffer to remove unused/deduplicated string segments
    pub fn compact(&mut self) {
        if self.entries.is_empty() {
            self.buffer.clear();
            return;
        }
        let total_len: usize = self.entries.iter().map(|e| e.len as usize).sum();
        let mut new_buf = String::with_capacity(total_len);
        let old_buf = &self.buffer;
        for entry in &mut self.entries {
            let start = entry.offset as usize;
            let end = start + entry.len as usize;
            let word = &old_buf[start..end];
            let new_offset = new_buf.len() as u32;
            new_buf.push_str(word);
            entry.offset = new_offset;
        }
        self.buffer = new_buf;
    }

    /// Ensure internal word list is sorted and deduplicated (keeping highest frequency)
    pub fn ensure_sorted(&mut self) {
        if !self.is_sorted {
            let buf = &self.buffer;
            self.entries.sort_unstable_by(|a, b| {
                let str_a = &buf[a.offset as usize..(a.offset as usize + a.len as usize)];
                let str_b = &buf[b.offset as usize..(b.offset as usize + b.len as usize)];
                str_a.cmp(str_b).then_with(|| b.freq.cmp(&a.freq))
            });
            self.entries.dedup_by(|a, b| {
                let str_a = &buf[a.offset as usize..(a.offset as usize + a.len as usize)];
                let str_b = &buf[b.offset as usize..(b.offset as usize + b.len as usize)];
                str_a == str_b
            });
            self.compact();
            self.is_sorted = true;
        }
    }

    /// Exact lookup for a key returning borrowed reference and frequency
    pub fn get_exact(&self, key: &str) -> Option<(&str, u32)> {
        if let Some(hit) = self.get_exact_raw(key) {
            return Some(hit);
        }
        if let Some(nfd) = to_nfd_nukta(key) {
            return self.get_exact_raw(&nfd);
        }
        None
    }

    fn get_exact_raw(&self, key: &str) -> Option<(&str, u32)> {
        let ov_hit = self
            .entries
            .binary_search_by(|e| self.word_at(e).cmp(key))
            .ok()
            .map(|idx| {
                let entry = &self.entries[idx];
                (self.word_at(entry), entry.freq)
            });
        let base_hit = self.mmap_base.as_ref().and_then(|base| {
            base.binary_search_key(key).ok().map(|idx| {
                let e = base.entry_at(idx);
                (base.word_at(&e), e.freq)
            })
        });
        match (ov_hit, base_hit) {
            (Some(a), Some(b)) => {
                if a.1 >= b.1 {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Get frequency weight of a word (returns 0 if unindexed)
    pub fn get_frequency(&self, key: &str) -> u32 {
        self.get_exact(key).map(|(_, freq)| freq).unwrap_or(0)
    }

    /// Check if dictionary contains exact word
    pub fn contains_exact(&self, key: &str) -> bool {
        self.get_exact(key).is_some()
    }

    /// Check if any word in dictionary starts with prefix in O(log N)
    #[inline]
    pub fn has_prefix(&self, prefix: &str) -> bool {
        if prefix.is_empty() {
            return true;
        }
        if self.has_prefix_raw(prefix) {
            return true;
        }
        if let Some(nfd) = to_nfd_nukta(prefix) {
            return self.has_prefix_raw(&nfd);
        }
        false
    }

    #[inline]
    fn has_prefix_raw(&self, prefix: &str) -> bool {
        if let Some(ref base) = self.mmap_base {
            let base_ok = match base.binary_search_key(prefix) {
                Ok(_) => true,
                Err(idx) => idx < base.entry_count && base.word_at_index(idx).starts_with(prefix),
            };
            if base_ok {
                return true;
            }
        }
        let start_idx = match self
            .entries
            .binary_search_by(|e| self.word_at(e).cmp(prefix))
        {
            Ok(_) => return true,
            Err(idx) => idx,
        };
        if let Some(entry) = self.entries.get(start_idx) {
            self.word_at(entry).starts_with(prefix)
        } else {
            false
        }
    }

    /// Return all distinct immediate next characters following the given prefix in the trie.
    /// Operates in O(log N + K) time using binary search on the sorted entries.
    pub fn get_next_chars(&self, prefix: &str) -> Vec<char> {
        if self.is_empty() {
            return Vec::new();
        }
        let prefix_len = prefix.len();
        let mut next_chars = Vec::new();

        if let Some(ref base) = self.mmap_base {
            let start_idx = match base.binary_search_key(prefix) {
                Ok(idx) => idx,
                Err(idx) => idx,
            };
            let mut idx = start_idx;
            while idx < base.entry_count {
                let word = base.word_at_index(idx);
                if !word.starts_with(prefix) {
                    break;
                }
                if let Some(ch) = word[prefix_len..].chars().next() {
                    next_chars.push(ch);
                    let next_byte_end = prefix_len + ch.len_utf8();
                    let target = &word[..next_byte_end];
                    let mut lo = idx + 1;
                    let mut hi = base.entry_count;
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if base.word_at_index(mid).starts_with(target) {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    idx = lo;
                } else {
                    idx += 1;
                }
            }
        }

        let start_idx = match self
            .entries
            .binary_search_by(|e| self.word_at(e).cmp(prefix))
        {
            Ok(idx) => idx,
            Err(idx) => idx,
        };
        let mut idx = start_idx;
        while idx < self.entries.len() {
            let word = self.word_at(&self.entries[idx]);
            if !word.starts_with(prefix) {
                break;
            }
            if let Some(ch) = word[prefix_len..].chars().next() {
                if !next_chars.contains(&ch) {
                    next_chars.push(ch);
                }
                let next_byte_end = prefix_len + ch.len_utf8();
                let target = &word[..next_byte_end];
                let rel = self.entries[idx + 1..]
                    .partition_point(|e| self.word_at(e).starts_with(target));
                idx += 1 + rel;
            } else {
                idx += 1;
            }
        }
        next_chars
    }

    /// Zero-allocation lookup returning borrowed string slices and frequency weights
    pub fn find_prefix_entries<'a>(&'a self, prefix: &str, limit: usize) -> Vec<(&'a str, u32)> {
        if prefix.is_empty() || self.is_empty() {
            return Vec::new();
        }

        let mut matched: Vec<(&'a str, u32)> = Vec::with_capacity((limit * 3).max(8));
        self.collect_prefix_entries_raw(prefix, limit, &mut matched);
        if matched.is_empty() {
            if let Some(nfd) = to_nfd_nukta(prefix) {
                self.collect_prefix_entries_raw(&nfd, limit, &mut matched);
            }
        }

        // Sort matches: High frequency first -> Shorter length -> Alphabetical
        matched.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.len().cmp(&b.0.len()))
                .then_with(|| a.0.cmp(b.0))
        });

        matched.into_iter().take(limit).collect()
    }

    fn collect_prefix_entries_raw<'a>(
        &'a self,
        prefix: &str,
        limit: usize,
        matched: &mut Vec<(&'a str, u32)>,
    ) {
        let cap = (limit * 4).max(16);
        if let Some(ref base) = self.mmap_base {
            let start_idx = match base.binary_search_key(prefix) {
                Ok(idx) => idx,
                Err(idx) => idx,
            };
            for idx in start_idx..base.entry_count {
                let e = base.entry_at(idx);
                let word = base.word_at(&e);
                if word.starts_with(prefix) {
                    matched.push((word, e.freq));
                    if matched.len() >= cap {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        let start_idx = match self
            .entries
            .binary_search_by(|e| self.word_at(e).cmp(prefix))
        {
            Ok(idx) => idx,
            Err(idx) => idx,
        };

        for entry in &self.entries[start_idx..] {
            let word = self.word_at(entry);
            if word.starts_with(prefix) {
                if let Some(existing) = matched.iter_mut().find(|(w, _)| *w == word) {
                    if entry.freq > existing.1 {
                        existing.1 = entry.freq;
                    }
                } else {
                    matched.push((word, entry.freq));
                }
                if matched.len() >= cap * 2 {
                    break;
                }
            } else {
                break;
            }
        }
    }

    /// Zero-allocation lookup returning borrowed string slices
    pub fn find_prefix_matches_ref<'a>(&'a self, prefix: &str, limit: usize) -> Vec<&'a str> {
        self.find_prefix_entries(prefix, limit)
            .into_iter()
            .map(|(w, _)| w)
            .collect()
    }

    /// Find all candidates whose key starts with the given prefix, prioritized by frequency and length
    pub fn find_prefix_matches(&self, prefix: &str, limit: usize) -> Vec<String> {
        self.find_prefix_entries(prefix, limit)
            .into_iter()
            .map(|(w, _)| w.to_string())
            .collect()
    }

    pub fn len(&self) -> usize {
        self.mmap_base.as_ref().map_or(0, |b| b.entry_count) + self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate over all words and frequencies
    pub fn iter(&self) -> impl Iterator<Item = (&str, u32)> {
        self.iter_entries()
    }

    const BINARY_MAGIC: &'static [u8; 4] = b"LDI3";
    const BINARY_VERSION: u32 = 1;

    /// Serialize trie to a compact binary format for ultra-fast loading
    pub fn to_binary(&self) -> Vec<u8> {
        let entry_count = self.entries.len() as u32;
        let buffer_len = self.buffer.len() as u32;
        let total_size = 16 + (self.entries.len() * 10) + self.buffer.len();
        let mut out = Vec::with_capacity(total_size);

        out.extend_from_slice(Self::BINARY_MAGIC);
        out.extend_from_slice(&Self::BINARY_VERSION.to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());
        out.extend_from_slice(&buffer_len.to_le_bytes());

        for entry in &self.entries {
            out.extend_from_slice(&entry.offset.to_le_bytes());
            out.extend_from_slice(&entry.len.to_le_bytes());
            out.extend_from_slice(&entry.freq.to_le_bytes());
        }

        out.extend_from_slice(self.buffer.as_bytes());
        out
    }

    /// Save trie to a binary file
    pub fn save_binary<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        let bytes = self.to_binary();
        std::fs::write(path, bytes)
    }

    /// Load trie from compact binary slice in milliseconds
    pub fn from_binary(data: &[u8]) -> Result<Self, std::io::Error> {
        if data.len() < 16 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Binary data too short for header",
            ));
        }

        if &data[0..4] != Self::BINARY_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid binary dictionary magic header",
            ));
        }

        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != Self::BINARY_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported binary dictionary version: {}", version),
            ));
        }

        let entry_count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let buffer_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let entries_bytes = entry_count.checked_mul(10).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "entry_count overflow")
        })?;
        let expected_size = 16usize
            .checked_add(entries_bytes)
            .and_then(|s| s.checked_add(buffer_len))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "Trie file size overflow")
            })?;

        if data.len() < expected_size {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Binary data truncated",
            ));
        }

        let mut cursor = 16;

        let buffer_bytes = &data[cursor + entries_bytes..cursor + entries_bytes + buffer_len];
        let buffer_str = std::str::from_utf8(buffer_bytes).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Invalid UTF-8 in trie buffer: {}", e),
            )
        })?;

        let mut entries = Vec::with_capacity(entry_count);
        let make_parse_err = |i: usize, field: &str| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Entry {} {field} slice length mismatch", i),
            )
        };
        for i in 0..entry_count {
            let offset = u32::from_le_bytes(
                data[cursor..cursor + 4]
                    .try_into()
                    .map_err(|_| make_parse_err(i, "offset"))?,
            );
            let len = u16::from_le_bytes(
                data[cursor + 4..cursor + 6]
                    .try_into()
                    .map_err(|_| make_parse_err(i, "len"))?,
            );
            let freq = u32::from_le_bytes(
                data[cursor + 6..cursor + 10]
                    .try_into()
                    .map_err(|_| make_parse_err(i, "freq"))?,
            );

            let start = offset as usize;
            let end = start.checked_add(len as usize).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Entry {} offset overflow", i),
                )
            })?;
            if end > buffer_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Entry {} extends past buffer bounds ({} > {})",
                        i, end, buffer_len
                    ),
                ));
            }
            if !buffer_str.is_char_boundary(start) || !buffer_str.is_char_boundary(end) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Entry {} splits a multi-byte UTF-8 character", i),
                ));
            }

            entries.push(TrieEntry { offset, len, freq });
            cursor += 10;
        }

        let buffer = buffer_str.to_string();

        Ok(Self {
            buffer,
            entries,
            is_sorted: true,
            mmap_base: None,
        })
    }

    /// Load trie directly from a binary file
    pub fn load_binary<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_binary(&bytes)
    }

    /// Merge entries from another trie into self
    pub fn merge(&mut self, other: &PrefixTrie) {
        let mut new_entries = Vec::with_capacity(other.len());
        for (w, freq) in other.iter() {
            new_entries.push((w.to_string(), freq));
        }
        self.insert_bulk_weighted(new_entries);
    }
}

#[inline]
fn to_nfd_nukta(key: &str) -> Option<String> {
    if !key.contains(['\u{09DC}', '\u{09DD}', '\u{09DF}']) {
        return None;
    }
    let mut out = String::with_capacity(key.len() + 6);
    for ch in key.chars() {
        match ch {
            '\u{09DC}' => out.push_str("\u{09A1}\u{09BC}"),
            '\u{09DD}' => out.push_str("\u{09A2}\u{09BC}"),
            '\u{09DF}' => out.push_str("\u{09AF}\u{09BC}"),
            _ => out.push(ch),
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prefix_trie() {
        let mut trie = PrefixTrie::new();
        trie.insert_weighted("বাংলা".to_string(), 9000);
        trie.insert_weighted("বাংলাদেশ".to_string(), 9500);
        trie.insert_weighted("বাংলাদেশী".to_string(), 2000);
        trie.insert_weighted("বাংলানিউজ".to_string(), 500);
        trie.insert_weighted("বই".to_string(), 8000);
        trie.ensure_sorted();

        assert!(trie.get_exact("বাংলা").is_some());
        assert_eq!(trie.get_exact("unknown"), None);
        assert_eq!(trie.get_frequency("বাংলাদেশ"), 9500);

        let matches = trie.find_prefix_matches("বাং", 10);
        assert_eq!(matches.len(), 4);
        // "বাংলাদেশ" has highest frequency (9500), then "বাংলা" (9000)
        assert_eq!(matches[0], "বাংলাদেশ");
        assert_eq!(matches[1], "বাংলা");

        // Zero-allocation slice references
        let matches_ref = trie.find_prefix_matches_ref("বাং", 2);
        assert_eq!(matches_ref, vec!["বাংলাদেশ", "বাংলা"]);

        // Memory usage and iteration
        assert!(trie.memory_usage() > 0);
        let items: Vec<(&str, u32)> = trie.iter().collect();
        assert_eq!(items.len(), 5);

        // Serialization roundtrip (JSON)
        let json = serde_json::to_string(&trie).unwrap();
        let deserialized: PrefixTrie = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.get_frequency("বাংলাদেশ"), 9500);
        assert_eq!(
            deserialized.find_prefix_matches("বাং", 2),
            vec!["বাংলাদেশ", "বাংলা"]
        );

        // Binary serialization and ultra-fast loading
        let bin = trie.to_binary();
        assert!(bin.starts_with(b"LDI3"));
        let bin_loaded = PrefixTrie::from_binary(&bin).expect("Binary trie should deserialize");
        assert_eq!(bin_loaded.len(), trie.len());
        assert_eq!(bin_loaded.get_frequency("বাংলাদেশ"), 9500);
        assert_eq!(
            bin_loaded.find_prefix_matches("বাং", 2),
            vec!["বাংলাদেশ", "বাংলা"]
        );
    }

    #[test]
    fn test_malformed_binary_trie_rejected() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LDI3");
        buf.extend_from_slice(&1u32.to_le_bytes()); // version = 1
        buf.extend_from_slice(&1u32.to_le_bytes()); // entry_count = 1
        buf.extend_from_slice(&4u32.to_le_bytes()); // buffer_len = 4

        // Entry with offset 2, len 5 (extends past buffer_len 4)
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&5u16.to_le_bytes());
        buf.extend_from_slice(&100u32.to_le_bytes());

        // Buffer bytes
        buf.extend_from_slice(b"test");

        let res = PrefixTrie::from_binary(&buf);
        assert!(
            res.is_err(),
            "PrefixTrie must reject entry extending past buffer bounds"
        );
    }

    #[test]
    fn test_get_next_chars() {
        let mut trie = PrefixTrie::new();
        trie.insert_weighted("বাংলা".to_string(), 100);
        trie.insert_weighted("বাংলাদেশ".to_string(), 100);
        trie.insert_weighted("বাংলানিউজ".to_string(), 100);
        trie.insert_weighted("বই".to_string(), 100);
        trie.ensure_sorted();

        let next = trie.get_next_chars("বাংলা");
        assert!(next.contains(&'দ')); // from বাংলাদেশ
        assert!(next.contains(&'ন')); // from বাংলানিউজ
        assert!(!next.contains(&'ব'));
    }
}
