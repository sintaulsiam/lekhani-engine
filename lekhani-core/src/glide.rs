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
    /// True if an interior pause/dwell was detected (hints at intentional double letters).
    pub has_dwell: bool,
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
    w[0] = 3.0;
    w[1] = 1.6;
    w[RESAMPLE_N - 2] = 1.6;
    w[RESAMPLE_N - 1] = 3.0;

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
    /// Returns `None` if fewer than 2 points are supplied or the stroke is shorter than the
    /// accidental-drag threshold (`total_length < 0.08`).
    pub fn from_points(points: &[GlidePoint]) -> Option<Self> {
        if points.len() < 2 {
            return None;
        }
        let mut raw = Vec::with_capacity(points.len());
        for p in points {
            raw.push(GlideVec2::new(p.x, p.y));
        }
        let total_length = polyline_length(&raw);
        if total_length < 0.08 {
            return None;
        }
        // Detect an interior pause/dwell (long dt with small movement) as a double-letter hint.
        let mut has_dwell = false;
        if points.len() >= 5 {
            let mut sum_dt = 0u32;
            let mut count_dt = 0u32;
            for pair in points.windows(2) {
                let dt = pair[1].t_ms.saturating_sub(pair[0].t_ms);
                if dt > 0 {
                    sum_dt += dt;
                    count_dt += 1;
                }
            }
            if count_dt >= 3 {
                let avg_dt = (sum_dt as f32 / count_dt as f32).max(8.0);
                for i in 1..(points.len() - 1) {
                    let dt = points[i].t_ms.saturating_sub(points[i - 1].t_ms) as f32;
                    let d = raw[i].dist(raw[i - 1]);
                    if dt > avg_dt * 2.4 && d < 0.035 {
                        has_dwell = true;
                        break;
                    }
                }
            }
        }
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
            has_dwell,
        })
    }

    /// Scores a candidate path with an optional double-letter hint bonus when the stroke dwelled.
    pub fn score_candidate_with_double(
        &self,
        ideal_points: &[GlideVec2],
        freq_prior: f32,
        has_double_letter: bool,
    ) -> f32 {
        let base = self.score_candidate(ideal_points, freq_prior);
        if self.has_dwell && has_double_letter && base.is_finite() {
            base + 0.035
        } else {
            base
        }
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

        // Weighted location distance with bounded Sakoe–Chiba phase tolerance (i-1..=i+1)
        // so corner-cutting and sloppy acceleration don't push interior samples out of phase.
        let mut loc_sum = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut shape_sum = 0.0f32;
        for i in 0..RESAMPLE_N {
            let w = self.corner_weights[i];
            let mut best_loc = self.location[i].dist(ideal_loc[i]);
            let mut best_shape = self.shape[i].dist(ideal_shape[i]);
            if i > 0 && i < RESAMPLE_N - 1 {
                let l_prev = self.location[i].dist(ideal_loc[i - 1]) + 0.012;
                let l_next = self.location[i].dist(ideal_loc[i + 1]) + 0.012;
                if l_prev < best_loc {
                    best_loc = l_prev;
                }
                if l_next < best_loc {
                    best_loc = l_next;
                }
                let s_prev = self.shape[i].dist(ideal_shape[i - 1]) + 0.012;
                let s_next = self.shape[i].dist(ideal_shape[i + 1]) + 0.012;
                if s_prev < best_shape {
                    best_shape = s_prev;
                }
                if s_next < best_shape {
                    best_shape = s_next;
                }
            }
            loc_sum += w * best_loc;
            shape_sum += best_shape;
            w_sum += w;
        }
        let loc_dist = loc_sum / w_sum.max(1e-6);
        let shape_dist = shape_sum / (RESAMPLE_N as f32);

        // Soft path-length ratio penalty (prevents 2-letter words beating 3-letter words like tip->to).
        let max_len = self.total_length.max(ideal_len).max(0.05);
        let min_len = self.total_length.min(ideal_len).max(0.01);
        let len_ratio = (max_len / min_len).min(4.0);
        let len_penalty = (len_ratio - 1.0) * 0.16;

        // Explicit start/end anchor cost (balanced so compact scaled swipes stay accurate).
        let end_anchor =
            (self.start.dist(ideal_loc[0]) + self.end.dist(ideal_loc[RESAMPLE_N - 1])) * 0.25;

        // Higher is better: invert combined geometric cost and add bounded LM/frequency bonus.
        let geo_cost = (loc_dist * 1.50) + (shape_dist * 0.85) + len_penalty + end_anchor;
        -geo_cost + (freq_prior.clamp(0.0, 1.0) * 0.12)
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

    fn simulate_advanced_stroke(
        path: &[GlideVec2],
        shift_x: f32,
        shift_y: f32,
        jitter: f32,
        scale: f32,
        end_offset: f32,
        corner_cut: f32,
        seed: u32,
    ) -> Vec<GlidePoint> {
        if path.is_empty() {
            return Vec::new();
        }
        // Compute centroid for scaling.
        let (mut sx, mut sy) = (0.0f32, 0.0f32);
        for p in path {
            sx += p.x;
            sy += p.y;
        }
        let cx = sx / path.len() as f32;
        let cy = sy / path.len() as f32;

        // Apply optional corner-cutting (moving interior vertices toward neighbors' midpoint).
        let mut smoothed: Vec<GlideVec2> = path.to_vec();
        if corner_cut > 0.0 && smoothed.len() >= 3 {
            for i in 1..(smoothed.len() - 1) {
                let mx = (path[i - 1].x + path[i + 1].x) * 0.5;
                let my = (path[i - 1].y + path[i + 1].y) * 0.5;
                smoothed[i] = GlideVec2::new(
                    path[i].x + (mx - path[i].x) * corner_cut,
                    path[i].y + (my - path[i].y) * corner_cut,
                );
            }
        }
        // Scale around centroid + shift + optional endpoint drift.
        for (i, p) in smoothed.iter_mut().enumerate() {
            p.x = cx + (p.x - cx) * scale + shift_x;
            p.y = cy + (p.y - cy) * scale + shift_y;
            if i == 0 {
                p.x -= end_offset;
            } else if i + 1 == path.len() {
                p.x += end_offset;
            }
        }

        let mut out = Vec::new();
        let mut t = 0u32;
        for (seg_i, pair) in smoothed.windows(2).enumerate() {
            for step in 0..5 {
                let u = step as f32 / 5.0;
                let phase = (seed as f32 * 1.73) + (seg_i as f32 * 2.11) + (step as f32 * 0.89);
                let jx = phase.sin() * jitter;
                let jy = (phase * 1.31).cos() * jitter;
                out.push(GlidePoint {
                    x: pair[0].x + (pair[1].x - pair[0].x) * u + jx,
                    y: pair[0].y + (pair[1].y - pair[0].y) * u + jy,
                    t_ms: t,
                });
                t += 16;
            }
        }
        if let Some(last) = smoothed.last() {
            out.push(GlidePoint {
                x: last.x,
                y: last.y,
                t_ms: t,
            });
        }
        out
    }

    #[test]
    fn test_large_scale_glide_simulation_report() {
        let centroids = qwerty_centroids();
        let vocab: &[(&str, f32)] = &[
            // Common English
            ("hello", 0.90),
            ("world", 0.86),
            ("about", 0.88),
            ("above", 0.72),
            ("after", 0.87),
            ("again", 0.86),
            ("always", 0.84),
            ("animal", 0.65),
            ("answer", 0.80),
            ("apple", 0.78),
            ("around", 0.83),
            ("because", 0.89),
            ("before", 0.85),
            ("better", 0.86),
            ("between", 0.82),
            ("black", 0.79),
            ("bring", 0.76),
            ("build", 0.74),
            ("change", 0.82),
            ("check", 0.81),
            ("clean", 0.77),
            ("clear", 0.78),
            ("close", 0.80),
            ("coffee", 0.75),
            ("color", 0.73),
            ("come", 0.88),
            ("could", 0.87),
            ("count", 0.70),
            ("dance", 0.66),
            ("different", 0.81),
            ("drink", 0.72),
            ("early", 0.77),
            ("earth", 0.73),
            ("email", 0.84),
            ("every", 0.88),
            ("family", 0.83),
            ("first", 0.89),
            ("follow", 0.78),
            ("found", 0.80),
            ("friend", 0.84),
            ("funny", 0.71),
            ("games", 0.75),
            ("given", 0.74),
            ("going", 0.87),
            ("great", 0.88),
            ("green", 0.76),
            ("group", 0.79),
            ("happy", 0.84),
            ("heart", 0.78),
            ("house", 0.83),
            ("human", 0.76),
            ("important", 0.82),
            ("keyboard", 0.78),
            ("know", 0.91),
            ("large", 0.77),
            ("later", 0.82),
            ("laugh", 0.70),
            ("learn", 0.80),
            ("leave", 0.80),
            ("letter", 0.76),
            ("light", 0.82),
            ("little", 0.84),
            ("local", 0.73),
            ("longer", 0.72),
            ("looking", 0.82),
            ("lunch", 0.71),
            ("making", 0.79),
            ("maybe", 0.83),
            ("message", 0.82),
            ("mobile", 0.76),
            ("money", 0.83),
            ("month", 0.78),
            ("morning", 0.85),
            ("mother", 0.79),
            ("music", 0.80),
            ("never", 0.87),
            ("night", 0.85),
            ("nothing", 0.82),
            ("number", 0.80),
            ("office", 0.80),
            ("often", 0.77),
            ("online", 0.81),
            ("other", 0.86),
            ("paper", 0.76),
            ("party", 0.77),
            ("people", 0.89),
            ("phone", 0.84),
            ("photo", 0.78),
            ("place", 0.84),
            ("please", 0.88),
            ("point", 0.80),
            ("power", 0.79),
            ("pretty", 0.78),
            ("problem", 0.83),
            ("quick", 0.76),
            ("quite", 0.77),
            ("ready", 0.82),
            ("really", 0.88),
            ("reason", 0.79),
            ("right", 0.89),
            ("school", 0.82),
            ("second", 0.81),
            ("should", 0.87),
            ("simple", 0.78),
            ("since", 0.81),
            ("sleep", 0.80),
            ("small", 0.82),
            ("smile", 0.76),
            ("sorry", 0.86),
            ("sound", 0.79),
            ("space", 0.78),
            ("speak", 0.77),
            ("start", 0.84),
            ("still", 0.85),
            ("story", 0.78),
            ("study", 0.79),
            ("super", 0.77),
            ("sweet", 0.76),
            ("system", 0.81),
            ("table", 0.76),
            ("thank", 0.84),
            ("thanks", 0.87),
            ("their", 0.88),
            ("there", 0.90),
            ("these", 0.83),
            ("thing", 0.84),
            ("think", 0.88),
            ("those", 0.81),
            ("three", 0.80),
            ("today", 0.87),
            ("together", 0.83),
            ("tomorrow", 0.84),
            ("trust", 0.74),
            ("under", 0.80),
            ("until", 0.81),
            ("using", 0.79),
            ("video", 0.81),
            ("voice", 0.82),
            ("water", 0.83),
            ("weekend", 0.78),
            ("welcome", 0.81),
            ("where", 0.88),
            ("which", 0.87),
            ("while", 0.84),
            ("white", 0.79),
            ("woman", 0.76),
            ("working", 0.82),
            ("would", 0.89),
            ("write", 0.80),
            ("wrong", 0.79),
            ("years", 0.84),
            ("young", 0.77),
            ("computer", 0.80),
            ("android", 0.79),
            ("internet", 0.80),
            ("beautiful", 0.78),
            ("understand", 0.80),
            ("international", 0.72),
            // Short & confusable English pairs
            ("is", 0.95),
            ("it", 0.96),
            ("in", 0.95),
            ("on", 0.93),
            ("ok", 0.90),
            ("no", 0.93),
            ("so", 0.92),
            ("to", 0.97),
            ("do", 0.93),
            ("go", 0.92),
            ("up", 0.87),
            ("me", 0.93),
            ("we", 0.93),
            ("he", 0.91),
            ("my", 0.93),
            ("cat", 0.78),
            ("cut", 0.76),
            ("cot", 0.55),
            ("pin", 0.68),
            ("pan", 0.65),
            ("pen", 0.74),
            ("bad", 0.79),
            ("bed", 0.78),
            ("bid", 0.60),
            ("tap", 0.72),
            ("tip", 0.71),
            ("top", 0.78),
            ("far", 0.80),
            ("for", 0.95),
            ("fur", 0.52),
            ("hot", 0.81),
            ("hat", 0.71),
            ("hit", 0.76),
            ("win", 0.77),
            ("won", 0.76),
            ("live", 0.84),
            ("love", 0.89),
            ("form", 0.79),
            ("from", 0.92),
            ("here", 0.89),
            ("hear", 0.80),
            ("book", 0.83),
            ("good", 0.91),
            ("look", 0.86),
            ("soon", 0.84),
            // Romanized Bengali (Avro)
            ("ami", 0.95),
            ("amra", 0.89),
            ("tumi", 0.93),
            ("tomar", 0.90),
            ("tomake", 0.84),
            ("apni", 0.88),
            ("apnar", 0.84),
            ("kotha", 0.86),
            ("kothai", 0.82),
            ("kemon", 0.88),
            ("acho", 0.87),
            ("achen", 0.82),
            ("bhalo", 0.90),
            ("bhalobashi", 0.85),
            ("bangla", 0.92),
            ("bangladesh", 0.88),
            ("korbo", 0.83),
            ("korchi", 0.82),
            ("korte", 0.84),
            ("jabo", 0.82),
            ("asbo", 0.78),
            ("khub", 0.86),
            ("sundor", 0.84),
            ("dhonnobad", 0.80),
            ("lekhani", 0.75),
            ("konsert", 0.68),
            ("shokal", 0.78),
            ("raat", 0.76),
            ("bari", 0.81),
            ("bondhu", 0.82),
            ("shomoy", 0.81),
            ("karon", 0.80),
            ("ektu", 0.85),
            ("onek", 0.88),
            ("sob", 0.85),
            ("kichu", 0.86),
            ("tahole", 0.84),
            ("jodi", 0.84),
            ("kintu", 0.85),
            ("emon", 0.82),
            ("parbo", 0.79),
            ("bolbo", 0.78),
            ("dekha", 0.82),
            ("hobe", 0.88),
            ("thakbo", 0.77),
        ];

        let candidates: Vec<(&str, Vec<GlideVec2>, f32)> = vocab
            .iter()
            .map(|(w, p)| (*w, word_to_path(w, &centroids), *p))
            .collect();

        // (name, shift_x, shift_y, jitter, scale, end_offset, corner_cut)
        let regimes: &[(&str, f32, f32, f32, f32, f32, f32)] = &[
            ("1_clean_jitter_0.008", 0.0, 0.0, 0.008, 1.0, 0.0, 0.0),
            ("2_thumb_offset_0.045", 0.045, -0.035, 0.015, 1.0, 0.0, 0.0),
            (
                "3_heavy_slop_cornercut",
                0.015,
                -0.015,
                0.040,
                1.0,
                0.0,
                0.30,
            ),
            ("4_missed_endpoints_0.06", 0.0, 0.0, 0.018, 1.0, 0.06, 0.0),
            ("5_compact_scaled_0.78x", 0.0, 0.0, 0.012, 0.78, 0.0, 0.15),
            ("6_extreme_combo", 0.035, -0.025, 0.032, 0.85, 0.045, 0.25),
        ];

        println!(
            "\n=== GLIDE SIMULATION: {} words x {} regimes = {} strokes ===",
            vocab.len(),
            regimes.len(),
            vocab.len() * regimes.len()
        );
        for (name, sx, sy, jit, scale, end_off, cut) in regimes {
            let mut top1 = 0usize;
            let mut top3 = 0usize;
            let mut misses: Vec<String> = Vec::new();
            for (i, (target, _)) in vocab.iter().enumerate() {
                let ideal = word_to_path(target, &centroids);
                let pts = simulate_advanced_stroke(
                    &ideal, *sx, *sy, *jit, *scale, *end_off, *cut, i as u32,
                );
                let stroke = PreparedStroke::from_points(&pts).expect("stroke");
                let ranked = rank_glide_candidates(&stroke, &candidates, 3);
                if ranked.first().map(|r| r.0.as_str()) == Some(*target) {
                    top1 += 1;
                } else if misses.len() < 8 {
                    let got = ranked.first().map(|r| r.0.as_str()).unwrap_or("-");
                    misses.push(format!("{target}->{got}"));
                }
                if ranked.iter().any(|r| r.0 == *target) {
                    top3 += 1;
                }
            }
            let p1 = (top1 as f32 / vocab.len() as f32) * 100.0;
            let p3 = (top3 as f32 / vocab.len() as f32) * 100.0;
            println!(
                "  {:<24} Top-1: {:>3}/{} ({:>5.1}%)  Top-3: {:>3}/{} ({:>5.1}%)  sample_misses: {:?}",
                name, top1, vocab.len(), p1, top3, vocab.len(), p3, misses
            );
        }
    }
}
