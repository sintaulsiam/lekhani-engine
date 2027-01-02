//! Continuous geometric glide (swipe) typing decoder (SHARK2-inspired).
//!
//! Works identically across English QWERTY, Avro Phonetic (Romanized Bengali),
//! and every fixed Bengali layout (Probaho, Probhat, National, Gboard) by
//! operating on layout-agnostic normalized `(x, y, t_ms)` touch strokes and
//! cached key centroids.
//!
//! All inner-loop geometry uses stack-allocated `[GlideVec2; RESAMPLE_N]` buffers
//! with zero heap allocation per candidate scored.

/// Fixed number of equidistant points used to compare user strokes and ideal word paths.
pub const RESAMPLE_N: usize = 24;

/// A single normalized touch sample `(x, y in [0, 1], relative timestamp t_ms)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlidePoint {
    pub x: f32,
    pub y: f32,
    pub t_ms: u32,
}

/// A 2D point used internally on the stack during resampling and scoring.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlideVec2 {
    pub x: f32,
    pub y: f32,
}

impl GlideVec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }
}

/// Cached center coordinate of a key token on the active keyboard layout.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyCentroid {
    pub token: String,
    pub x: f32,
    pub y: f32,
}

/// Precomputed representation of a user's gesture stroke.
#[derive(Debug, Clone)]
pub struct PreparedStroke {
    pub location: [GlideVec2; RESAMPLE_N],
    pub shape: [GlideVec2; RESAMPLE_N],
    pub total_length: f32,
    pub start: GlideVec2,
    pub end: GlideVec2,
    pub corner_weights: [f32; RESAMPLE_N],
}

/// Returns total polyline arc length.
#[inline]
pub fn polyline_length(points: &[GlideVec2]) -> f32 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for pair in points.windows(2) {
        total += pair[0].dist(pair[1]);
    }
    total
}

/// Resamples a polyline of 1+ points into exactly `RESAMPLE_N` equidistant points on the stack.
pub fn resample_polyline(points: &[GlideVec2]) -> [GlideVec2; RESAMPLE_N] {
    let mut out = [GlideVec2::default(); RESAMPLE_N];
    if points.is_empty() {
        return out;
    }
    if points.len() == 1 {
        out.fill(points[0]);
        return out;
    }

    let total_len = polyline_length(points);
    if total_len <= 1e-6 {
        out.fill(points[0]);
        return out;
    }

    let step = total_len / ((RESAMPLE_N - 1) as f32);
    out[0] = points[0];
    let mut out_idx = 1usize;
    let mut target_dist = step;
    let mut accum = 0.0f32;

    for i in 1..points.len() {
        let a = points[i - 1];
        let b = points[i];
        let seg_len = a.dist(b);
        if seg_len <= 1e-6 {
            continue;
        }
        while accum + seg_len >= target_dist && out_idx < RESAMPLE_N - 1 {
            let t = ((target_dist - accum) / seg_len).clamp(0.0, 1.0);
            out[out_idx] = GlideVec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            out_idx += 1;
            target_dist += step;
        }
        accum += seg_len;
    }

    let last = points[points.len() - 1];
    while out_idx < RESAMPLE_N {
        out[out_idx] = last;
        out_idx += 1;
    }
    out
}

/// Normalizes a resampled stroke by translating its centroid to the origin and scaling
/// uniformly by its largest bounding-box dimension (clamped to avoid dividing by ~0).
pub fn normalize_shape(pts: &[GlideVec2; RESAMPLE_N]) -> [GlideVec2; RESAMPLE_N] {
    let mut min_x = pts[0].x;
    let mut max_x = pts[0].x;
    let mut min_y = pts[0].y;
    let mut max_y = pts[0].y;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;

    for p in pts {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.y > max_y {
            max_y = p.y;
        }
        sum_x += p.x;
        sum_y += p.y;
    }

    let inv_n = 1.0 / (RESAMPLE_N as f32);
    let cx = sum_x * inv_n;
    let cy = sum_y * inv_n;
    let scale = (max_x - min_x).max(max_y - min_y).max(0.05);
    let inv_scale = 1.0 / scale;

    let mut out = [GlideVec2::default(); RESAMPLE_N];
    for i in 0..RESAMPLE_N {
        out[i] = GlideVec2::new((pts[i].x - cx) * inv_scale, (pts[i].y - cy) * inv_scale);
    }
    out
}

/// Computes per-sample emphasis weights giving higher weight to stroke endpoints and sharp corners.
pub fn compute_corner_weights(pts: &[GlideVec2; RESAMPLE_N]) -> [f32; RESAMPLE_N] {
    let mut w = [1.0f32; RESAMPLE_N];
    w[0] = 2.4;
    w[1] = 1.4;
    w[RESAMPLE_N - 2] = 1.4;
    w[RESAMPLE_N - 1] = 2.4;

    for i in 1..(RESAMPLE_N - 1) {
        let v1x = pts[i].x - pts[i - 1].x;
        let v1y = pts[i].y - pts[i - 1].y;
        let v2x = pts[i + 1].x - pts[i].x;
        let v2y = pts[i + 1].y - pts[i].y;
        let n1 = (v1x * v1x + v1y * v1y).sqrt();
        let n2 = (v2x * v2x + v2y * v2y).sqrt();
        if n1 > 1e-5 && n2 > 1e-5 {
            let cos_theta = ((v1x * v2x + v1y * v2y) / (n1 * n2)).clamp(-1.0, 1.0);
            if cos_theta < 0.45 {
                // Sharp turn (~63 deg or tighter) marks an intentional pivot key.
                w[i] = 1.8;
            }
        }
    }
    w
}

impl PreparedStroke {
    /// Prepares a normalized touch stroke for fast repeated scoring against candidate paths.
    /// Returns `None` if fewer than 2 points are supplied.
    pub fn from_points(points: &[GlidePoint]) -> Option<Self> {
        if points.len() < 2 {
            return None;
        }
        let mut raw = Vec::with_capacity(points.len());
        for p in points {
            raw.push(GlideVec2::new(p.x, p.y));
        }
        let total_length = polyline_length(&raw);
        let location = resample_polyline(&raw);
        let shape = normalize_shape(&location);
        let corner_weights = compute_corner_weights(&location);
        Some(Self {
            location,
            shape,
            total_length,
            start: raw[0],
            end: raw[raw.len() - 1],
            corner_weights,
        })
    }

    /// Computes a combined SHARK2 score (higher is better) for a candidate ideal polyline.
    ///
    /// `freq_prior` should be a small normalized prior in `[0.0, 1.0]` (e.g. log-frequency
    /// normalized across the dictionary) so common words break geometric ties cleanly.
    pub fn score_candidate(&self, ideal_points: &[GlideVec2], freq_prior: f32) -> f32 {
        if ideal_points.len() < 2 {
            return f32::NEG_INFINITY;
        }

        let ideal_len = polyline_length(ideal_points);
        let ideal_loc = resample_polyline(ideal_points);
        let ideal_shape = normalize_shape(&ideal_loc);

        // Weighted location distance (endpoints and turning corners matter most).
        let mut loc_sum = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut shape_sum = 0.0f32;
        for i in 0..RESAMPLE_N {
            let w = self.corner_weights[i];
            loc_sum += w * self.location[i].dist(ideal_loc[i]);
            shape_sum += self.shape[i].dist(ideal_shape[i]);
            w_sum += w;
        }
        let loc_dist = loc_sum / w_sum.max(1e-6);
        let shape_dist = shape_sum / (RESAMPLE_N as f32);

        // Soft path-length ratio penalty (tolerates slightly curved/shortcut swipes).
        let max_len = self.total_length.max(ideal_len).max(0.05);
        let min_len = self.total_length.min(ideal_len).max(0.01);
        let len_ratio = (max_len / min_len).min(4.0);
        let len_penalty = (len_ratio - 1.0) * 0.14;

        // Higher is better: invert combined geometric cost and add bounded LM/frequency bonus.
        let geo_cost = (loc_dist * 1.45) + (shape_dist * 0.85) + len_penalty;
        -geo_cost + (freq_prior.clamp(0.0, 1.0) * 0.22)
    }
}

/// Returns up to `k` nearest key centroids to `pos`, sorted by ascending distance.
pub fn nearest_centroids(centroids: &[KeyCentroid], pos: GlideVec2, k: usize) -> Vec<usize> {
    if centroids.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f32)> = centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, pos.dist_sq(GlideVec2::new(c.x, c.y))))
        .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(k);
    ranked.into_iter().map(|(i, _)| i).collect()
}

/// Ranks `(word, ideal_path, freq_prior)` candidates against a prepared stroke and
/// returns the top `limit` words sorted descending by score.
pub fn rank_glide_candidates(
    stroke: &PreparedStroke,
    candidates: &[(&str, Vec<GlideVec2>, f32)],
    limit: usize,
) -> Vec<(String, f32)> {
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(String, f32)> = Vec::with_capacity(candidates.len());
    for (word, path, prior) in candidates {
        let s = stroke.score_candidate(path, *prior);
        if s.is_finite() {
            scored.push(((*word).to_string(), s));
        }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwerty_centroids() -> Vec<KeyCentroid> {
        let rows = [
            ("qwertyuiop", 0.0, 0.16),
            ("asdfghjkl", 0.05, 0.50),
            ("zxcvbnm", 0.15, 0.84),
        ];
        let mut out = Vec::new();
        for (row, x_off, y) in rows {
            for (i, ch) in row.chars().enumerate() {
                out.push(KeyCentroid {
                    token: ch.to_string(),
                    x: x_off + (i as f32 + 0.5) * 0.095,
                    y,
                });
            }
        }
        out
    }

    fn word_to_path(word: &str, centroids: &[KeyCentroid]) -> Vec<GlideVec2> {
        let mut out = Vec::with_capacity(word.len());
        for ch in word.chars() {
            if let Some(c) = centroids
                .iter()
                .find(|k| k.token.chars().next() == Some(ch))
            {
                out.push(GlideVec2::new(c.x, c.y));
            }
        }
        out
    }

    fn simulate_noisy_stroke(
        path: &[GlideVec2],
        shift_x: f32,
        shift_y: f32,
        jitter: f32,
    ) -> Vec<GlidePoint> {
        let mut out = Vec::new();
        let mut t = 0u32;
        for pair in path.windows(2) {
            for step in 0..5 {
                let u = step as f32 / 5.0;
                // Deterministic pseudo-jitter (no rand dependency).
                let jx = ((t as f32 * 0.37).sin()) * jitter;
                let jy = ((t as f32 * 0.53).cos()) * jitter;
                out.push(GlidePoint {
                    x: pair[0].x + (pair[1].x - pair[0].x) * u + shift_x + jx,
                    y: pair[0].y + (pair[1].y - pair[0].y) * u + shift_y + jy,
                    t_ms: t,
                });
                t += 16;
            }
        }
        if let Some(last) = path.last() {
            out.push(GlidePoint {
                x: last.x + shift_x,
                y: last.y + shift_y,
                t_ms: t,
            });
        }
        out
    }

    #[test]
    fn test_english_and_avro_noisy_glide_accuracy() {
        let centroids = qwerty_centroids();
        let vocab = [
            ("hello", 0.90),
            ("world", 0.85),
            ("lekhani", 0.65),
            ("bangla", 0.92),
            ("keyboard", 0.80),
            ("friend", 0.82),
            ("konsert", 0.60),
            ("computer", 0.78),
            ("morning", 0.84),
            ("tomake", 0.75),
            ("bhalobashi", 0.82),
            ("korchi", 0.70),
            ("kotha", 0.79),
            ("amar", 0.94),
            ("tumi", 0.91),
            ("jabo", 0.76),
            ("please", 0.88),
            ("thanks", 0.86),
            ("android", 0.77),
            ("mobile", 0.74),
        ];

        let candidates: Vec<(&str, Vec<GlideVec2>, f32)> = vocab
            .iter()
            .map(|(w, p)| (*w, word_to_path(w, &centroids), *p))
            .collect();

        let mut top1 = 0usize;
        let mut top3 = 0usize;
        for (target, _) in vocab {
            let ideal = word_to_path(target, &centroids);
            // Apply noticeable global offset + jitter to simulate sloppy thumb swipes.
            let pts = simulate_noisy_stroke(&ideal, 0.025, -0.02, 0.022);
            let stroke = PreparedStroke::from_points(&pts).expect("stroke");
            let ranked = rank_glide_candidates(&stroke, &candidates, 3);
            if ranked.first().map(|r| r.0.as_str()) == Some(target) {
                top1 += 1;
            }
            if ranked.iter().any(|r| r.0 == target) {
                top3 += 1;
            }
        }
        assert_eq!(
            top1,
            vocab.len(),
            "expected 100% Top-1 on noisy eval, got {top1}/{}",
            vocab.len()
        );
        assert_eq!(
            top3,
            vocab.len(),
            "expected 100% Top-3 on noisy eval, got {top3}/{}",
            vocab.len()
        );
    }

    #[test]
    fn test_nearest_centroids_returns_sorted_neighbors() {
        let centroids = qwerty_centroids();
        let e = centroids.iter().find(|c| c.token == "e").expect("e");
        let nearest = nearest_centroids(&centroids, GlideVec2::new(e.x, e.y), 3);
        assert_eq!(centroids[nearest[0]].token, "e");
        assert_eq!(nearest.len(), 3);
    }
}
