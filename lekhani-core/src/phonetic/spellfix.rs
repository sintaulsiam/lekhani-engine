//! Zero-Copy Bengali Spelling Suggestion Table (`LKSF` v1)
//!
//! Stores curated Bengali `wrong_form -> correct_form` spelling pairs in a
//! sorted, contiguous binary layout for O(log N) binary-search lookup with
//! zero runtime heap allocations. Used strictly as a non-destructive
//! candidate suggestion boost (never silently overwrites Slot 0).

use hashbrown::HashMap;
use std::cmp::Ordering;
use std::sync::Arc;

pub const SPELLFIX_MAGIC: &[u8; 4] = b"LKSF";
pub const SPELLFIX_VERSION: u32 = 1;
const HEADER_LEN: usize = 16;
const ENTRY_LEN: usize = 12;

#[derive(Debug, Clone, Default)]
pub struct ZeroCopySpellfix {
    bytes: Option<Arc<[u8]>>,
    entry_count: usize,
    strings_offset: usize,
    strings_len: usize,
}

impl ZeroCopySpellfix {
    pub fn empty() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Parse and validate an `LKSF` v1 binary buffer.
    pub fn from_bytes(bytes: Arc<[u8]>) -> Result<Self, std::io::Error> {
        if bytes.len() < HEADER_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "LKSF header too short",
            ));
        }
        if &bytes[0..4] != SPELLFIX_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid LKSF magic",
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != SPELLFIX_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported LKSF version: {version}"),
            ));
        }
        let entry_count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let strings_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;

        let table_len = entry_count
            .checked_mul(ENTRY_LEN)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "LKSF overflow"))?;
        let strings_offset = HEADER_LEN
            .checked_add(table_len)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "LKSF overflow"))?;
        let total_len = strings_offset
            .checked_add(strings_len)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "LKSF overflow"))?;
        if bytes.len() < total_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "LKSF payload truncated",
            ));
        }

        // Validate entry bounds and UTF-8 once at load time so hot-path lookups stay infallible.
        let pool = &bytes[strings_offset..strings_offset + strings_len];
        for i in 0..entry_count {
            let off = HEADER_LEN + i * ENTRY_LEN;
            let w_off = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            let w_len = u16::from_le_bytes(bytes[off + 4..off + 6].try_into().unwrap()) as usize;
            let c_off = u32::from_le_bytes(bytes[off + 6..off + 10].try_into().unwrap()) as usize;
            let c_len = u16::from_le_bytes(bytes[off + 10..off + 12].try_into().unwrap()) as usize;

            let w_end = w_off.checked_add(w_len).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "LKSF wrong_form overflow")
            })?;
            let c_end = c_off.checked_add(c_len).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LKSF correct_form overflow",
                )
            })?;
            if w_end > pool.len() || c_end > pool.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LKSF string offset out of bounds",
                ));
            }
            std::str::from_utf8(&pool[w_off..w_end]).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LKSF wrong_form invalid UTF-8",
                )
            })?;
            std::str::from_utf8(&pool[c_off..c_end]).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "LKSF correct_form invalid UTF-8",
                )
            })?;
        }

        Ok(Self {
            bytes: Some(bytes),
            entry_count,
            strings_offset,
            strings_len,
        })
    }

    /// Build a zero-copy table in memory from a `wrong -> correct` map.
    pub fn from_map(map: &HashMap<String, String>) -> Self {
        let mut pairs: Vec<(&str, &str)> = map
            .iter()
            .filter(|(w, c)| !w.is_empty() && !c.is_empty() && *w != *c)
            .filter(|(w, c)| w.len() <= u16::MAX as usize && c.len() <= u16::MAX as usize)
            .map(|(w, c)| (w.as_str(), c.as_str()))
            .collect();
        if pairs.is_empty() {
            return Self::empty();
        }
        pairs.sort_unstable_by_key(|(w, _)| *w);
        pairs.dedup_by_key(|(w, _)| *w);

        let bytes = Self::encode_sorted_pairs(&pairs);
        Self::from_bytes(bytes.into()).unwrap_or_else(|_| Self::empty())
    }

    /// Encode sorted, deduplicated `(wrong, correct)` pairs into `LKSF` v1 bytes.
    pub fn encode_sorted_pairs(pairs: &[(&str, &str)]) -> Vec<u8> {
        let mut pool = Vec::with_capacity(pairs.len() * 44);
        let mut table = Vec::with_capacity(pairs.len() * ENTRY_LEN);

        for &(wrong, correct) in pairs {
            let w_off = pool.len() as u32;
            let w_len = wrong.len() as u16;
            pool.extend_from_slice(wrong.as_bytes());

            let c_off = pool.len() as u32;
            let c_len = correct.len() as u16;
            pool.extend_from_slice(correct.as_bytes());

            table.extend_from_slice(&w_off.to_le_bytes());
            table.extend_from_slice(&w_len.to_le_bytes());
            table.extend_from_slice(&c_off.to_le_bytes());
            table.extend_from_slice(&c_len.to_le_bytes());
        }

        let mut out = Vec::with_capacity(HEADER_LEN + table.len() + pool.len());
        out.extend_from_slice(SPELLFIX_MAGIC);
        out.extend_from_slice(&SPELLFIX_VERSION.to_le_bytes());
        out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(pool.len() as u32).to_le_bytes());
        out.extend_from_slice(&table);
        out.extend_from_slice(&pool);
        out
    }

    /// O(log N) lookup for a Bengali spelling correction.
    /// Zero-allocation on the fast path; falls back to atomic nukta folding
    /// when the input contains decomposed `ড+়` / `ঢ+়` / `য+়`.
    #[inline]
    pub fn get(&self, wrong: &str) -> Option<&str> {
        if let Some(hit) = self.get_exact(wrong) {
            return Some(hit);
        }
        if wrong.contains('\u{09BC}') {
            let folded = wrong
                .replace("\u{09A1}\u{09BC}", "\u{09DC}")
                .replace("\u{09A2}\u{09BC}", "\u{09DD}")
                .replace("\u{09AF}\u{09BC}", "\u{09DF}");
            return self.get_exact(&folded);
        }
        None
    }

    #[inline]
    fn get_exact(&self, wrong: &str) -> Option<&str> {
        let bytes = self.bytes.as_deref()?;
        if self.entry_count == 0 || wrong.is_empty() {
            return None;
        }
        let target = wrong.as_bytes();
        let pool = &bytes[self.strings_offset..self.strings_offset + self.strings_len];

        let mut lo = 0usize;
        let mut hi = self.entry_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = HEADER_LEN + mid * ENTRY_LEN;
            let w_off = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
            let w_len = u16::from_le_bytes(bytes[off + 4..off + 6].try_into().unwrap()) as usize;
            let entry_key = &pool[w_off..w_off + w_len];

            match entry_key.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    let c_off =
                        u32::from_le_bytes(bytes[off + 6..off + 10].try_into().unwrap()) as usize;
                    let c_len =
                        u16::from_le_bytes(bytes[off + 10..off + 12].try_into().unwrap()) as usize;
                    return std::str::from_utf8(&pool[c_off..c_off + c_len]).ok();
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_lookup() {
        let mut map = HashMap::new();
        map.insert("অংশগ্রহন".to_string(), "অংশগ্রহণ".to_string());
        map.insert("অকারনে".to_string(), "অকারণে".to_string());
        map.insert("অখন্ড".to_string(), "অখণ্ড".to_string());
        map.insert("identity".to_string(), "identity".to_string());

        let sf = ZeroCopySpellfix::from_map(&map);
        assert_eq!(sf.len(), 3);
        assert_eq!(sf.get("অংশগ্রহন"), Some("অংশগ্রহণ"));
        assert_eq!(sf.get("অকারনে"), Some("অকারণে"));
        assert_eq!(sf.get("অখন্ড"), Some("অখণ্ড"));
        assert_eq!(sf.get("identity"), None);
        assert_eq!(sf.get("অজানা"), None);

        // Verify raw binary reload
        let encoded = ZeroCopySpellfix::encode_sorted_pairs(&[
            ("অংশগ্রহন", "অংশগ্রহণ"),
            ("অকারনে", "অকারণে"),
        ]);
        let reloaded = ZeroCopySpellfix::from_bytes(encoded.into()).unwrap();
        assert_eq!(reloaded.get("অকারনে"), Some("অকারণে"));

        // Verify decomposed nukta lookup folds to atomic entry
        let mut nmap = HashMap::new();
        nmap.insert("উপায়".to_string(), "উপায়".to_string());
        let nsf = ZeroCopySpellfix::from_map(&nmap);
        assert_eq!(nsf.get("উপা\u{09AF}\u{09BC}"), Some("উপায়"));
    }

    #[test]
    fn rejects_invalid_header() {
        assert!(ZeroCopySpellfix::from_bytes(Arc::from(&b"BAD!"[..])).is_err());
    }
}
