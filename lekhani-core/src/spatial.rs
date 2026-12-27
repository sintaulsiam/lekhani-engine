//! Spatial Bivariate Gaussian Touch Model
//!
//! Provides fat-finger touch error correction on touchscreen keyboards.
//! Each key is modeled as a 2D Gaussian distribution over `(x, y)` coordinates:
//!
//! `P(key = k | x, y) = 1 / (2π |Σ_k|^{1/2}) * exp(-0.5 * (p - μ_k)^T * Σ_k^{-1} * (p - μ_k))`
//!
//! Inverse covariance matrices and normalization constants are pre-computed
//! when keyboard geometry changes, guaranteeing zero heap allocations in the
//! touch-loop hot path.

use std::collections::HashMap;
use std::f32::consts::PI;

/// Key geometry input for building or updating a [`SpatialTouchModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct KeyGeometry {
    pub label: String,
    pub center_x: f32,
    pub center_y: f32,
    pub width: f32,
    pub height: f32,
}

/// Pre-computed 2D Gaussian distribution parameters for a single key.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialKey {
    pub label: String,
    pub center_x: f32,
    pub center_y: f32,
    pub visual_center_x: f32,
    pub visual_center_y: f32,
    pub width: f32,
    pub height: f32,
    pub inv_sigma_xx: f32,
    pub inv_sigma_yy: f32,
    pub inv_sigma_xy: f32,
    pub log_norm: f32,
}

impl SpatialKey {
    /// Creates a new pre-computed spatial key model.
    ///
    /// Standard deviations `sigma_x` and `sigma_y` are derived from key dimensions:
    /// - `sigma_x = width / 2.8`
    /// - `sigma_y = height / 2.4`
    /// - Vertical touch bias offset: users typically touch slightly below the visual
    ///   center by ~`0.08 * height`.
    pub fn new(label: String, center_x: f32, center_y: f32, width: f32, height: f32) -> Self {
        let safe_width = width.max(1.0);
        let safe_height = height.max(1.0);

        let sigma_x = safe_width / 2.8;
        let sigma_y = safe_height / 2.4;

        let effective_center_y = center_y + 0.08 * safe_height;

        let inv_sigma_xx = 1.0 / (sigma_x * sigma_x);
        let inv_sigma_yy = 1.0 / (sigma_y * sigma_y);
        let inv_sigma_xy = 0.0;

        let log_norm = -(2.0 * PI * sigma_x * sigma_y).ln();

        Self {
            label,
            center_x,
            center_y: effective_center_y,
            visual_center_x: center_x,
            visual_center_y: effective_center_y,
            width: safe_width,
            height: safe_height,
            inv_sigma_xx,
            inv_sigma_yy,
            inv_sigma_xy,
            log_norm,
        }
    }

    /// Dynamically calibrates personal touch center using an exponential moving average.
    /// Clamped to at most ±20% of key dimension to prevent drifting into neighboring keys.
    pub fn calibrate_touch(&mut self, touch_x: f32, touch_y: f32) {
        const LEARNING_RATE: f32 = 0.05;
        let max_drift_x = self.width * 0.20;
        let max_drift_y = self.height * 0.20;

        let new_cx = self.center_x + LEARNING_RATE * (touch_x - self.center_x);
        let new_cy = self.center_y + LEARNING_RATE * (touch_y - self.center_y);

        self.center_x = new_cx.clamp(
            self.visual_center_x - max_drift_x,
            self.visual_center_x + max_drift_x,
        );
        self.center_y = new_cy.clamp(
            self.visual_center_y - max_drift_y,
            self.visual_center_y + max_drift_y,
        );
    }

    /// Returns learned relative offset ratios `(dx_ratio, dy_ratio)` normalized to key dimensions.
    #[inline]
    pub fn get_relative_offsets(&self) -> (f32, f32) {
        let dx_ratio = (self.center_x - self.visual_center_x) / self.width;
        let dy_ratio = (self.center_y - self.visual_center_y) / self.height;
        (dx_ratio, dy_ratio)
    }

    /// Applies previously calibrated relative offset ratios to this key geometry.
    #[inline]
    pub fn apply_relative_offsets(&mut self, dx_ratio: f32, dy_ratio: f32) {
        let max_drift_x = self.width * 0.20;
        let max_drift_y = self.height * 0.20;
        let target_cx = self.visual_center_x + dx_ratio * self.width;
        let target_cy = self.visual_center_y + dy_ratio * self.height;
        self.center_x = target_cx.clamp(
            self.visual_center_x - max_drift_x,
            self.visual_center_x + max_drift_x,
        );
        self.center_y = target_cy.clamp(
            self.visual_center_y - max_drift_y,
            self.visual_center_y + max_drift_y,
        );
    }

    /// Computes the spatial log-probability `ln P(key | x, y)`.
    /// Zero heap allocations.
    #[inline]
    pub fn log_probability(&self, x: f32, y: f32) -> f32 {
        let dx = x - self.center_x;
        let dy = y - self.center_y;

        let quad_form = dx * dx * self.inv_sigma_xx
            + dy * dy * self.inv_sigma_yy
            + 2.0 * dx * dy * self.inv_sigma_xy;

        let exponent = -0.5 * quad_form;
        (self.log_norm + exponent).max(-30.0)
    }
}

/// Candidate key alternative ranked by spatial probability.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialKeyCandidate {
    pub key: String,
    pub log_prob: f32,
    pub distance_squared: f32,
}

/// Pre-allocated spatial layout model covering all keys on the active keyboard.
///
/// Calibration offsets are isolated per profile key (e.g. `"avro_portrait"`,
/// `"probaho_landscape"`) so switching layouts, orientations, or keyboard modes
/// never cross-contaminates learned thumb offsets.
#[derive(Debug, Clone)]
pub struct SpatialTouchModel {
    keys: Vec<SpatialKey>,
    active_profile: String,
    profiles: HashMap<String, HashMap<String, (f32, f32)>>,
}

impl Default for SpatialTouchModel {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialTouchModel {
    pub const DEFAULT_PROFILE: &'static str = "default";

    pub fn new() -> Self {
        let mut profiles = HashMap::with_capacity(8);
        profiles.insert(
            Self::DEFAULT_PROFILE.to_string(),
            HashMap::with_capacity(40),
        );
        Self {
            keys: Vec::with_capacity(40),
            active_profile: Self::DEFAULT_PROFILE.to_string(),
            profiles,
        }
    }

    /// Switches the active calibration profile (e.g. `"avro_portrait"`, `"probaho_landscape"`).
    /// Harvests current key offsets into the previous profile before applying the new one.
    pub fn set_profile(&mut self, profile: impl Into<String>) {
        let next = profile.into();
        let next = if next.is_empty() {
            Self::DEFAULT_PROFILE.to_string()
        } else {
            next
        };
        if next == self.active_profile {
            return;
        }
        self.harvest_active_offsets();
        self.active_profile = next;
        // Drop previous layout's key geometries immediately so subsequent
        // update_geometry() calls never harvest stale keys into the new profile.
        self.keys.clear();
        self.profiles
            .entry(self.active_profile.clone())
            .or_insert_with(|| HashMap::with_capacity(40));
    }

    /// Returns the active calibration profile key.
    pub fn active_profile(&self) -> &str {
        &self.active_profile
    }

    fn harvest_active_offsets(&mut self) {
        let offsets = self
            .profiles
            .entry(self.active_profile.clone())
            .or_insert_with(|| HashMap::with_capacity(40));
        for key in &self.keys {
            let (dx, dy) = key.get_relative_offsets();
            if dx.abs() > 1e-6 || dy.abs() > 1e-6 {
                offsets.insert(key.label.clone(), (dx, dy));
            }
        }
    }

    fn apply_active_offsets(&mut self) {
        let offsets = self.profiles.get(&self.active_profile);
        for key in &mut self.keys {
            if let Some(&(dx, dy)) = offsets.and_then(|m| m.get(&key.label)) {
                key.apply_relative_offsets(dx, dy);
            } else {
                key.apply_relative_offsets(0.0, 0.0);
            }
        }
    }

    /// Updates pre-computed key geometries on keyboard dimension/layout change,
    /// while preserving personal touch calibration offsets for the active profile.
    pub fn update_geometry(&mut self, configs: Vec<KeyGeometry>) {
        // NOTE: Do NOT call harvest_active_offsets() here — record_touch_sample()
        // writes directly into self.profiles[active_profile], and harvesting here
        // would leak keys from the previous layout into the newly selected profile.
        self.keys.clear();
        self.keys.reserve(configs.len());
        let offsets = self.profiles.get(&self.active_profile);
        for cfg in configs {
            let mut key = SpatialKey::new(
                cfg.label.clone(),
                cfg.center_x,
                cfg.center_y,
                cfg.width,
                cfg.height,
            );
            if let Some(&(dx, dy)) = offsets.and_then(|m| m.get(&cfg.label)) {
                key.apply_relative_offsets(dx, dy);
            }
            self.keys.push(key);
        }
    }

    /// Exports all learned profile-keyed calibration offsets to a compact JSON string.
    /// Zero-offset keys and empty profiles are omitted so an uncalibrated model exports `"{}"`.
    pub fn export_calibration_json(&self) -> String {
        let non_empty: HashMap<&String, HashMap<&String, (f32, f32)>> = self
            .profiles
            .iter()
            .filter_map(|(profile, offsets)| {
                let filtered: HashMap<&String, (f32, f32)> = offsets
                    .iter()
                    .filter(|(_, &(dx, dy))| dx.abs() > 1e-6 || dy.abs() > 1e-6)
                    .map(|(k, &v)| (k, v))
                    .collect();
                if filtered.is_empty() {
                    None
                } else {
                    Some((profile, filtered))
                }
            })
            .collect();
        serde_json::to_string(&non_empty).unwrap_or_else(|_| "{}".to_string())
    }

    /// Imports calibration offsets from JSON and updates active keys.
    /// Accepts both profile-keyed JSON (`{ "avro_portrait": { "a": [dx, dy] } }`)
    /// and legacy flat JSON (`{ "a": [dx, dy] }`, loaded into the active profile).
    /// Passing an empty object (`"{}"`) clears all learned calibration profiles.
    pub fn import_calibration_json(&mut self, json_str: &str) -> bool {
        if let Ok(nested) =
            serde_json::from_str::<HashMap<String, HashMap<String, (f32, f32)>>>(json_str)
        {
            if nested.is_empty() {
                self.profiles.clear();
                self.apply_active_offsets();
                return true;
            }
            for (profile, map) in nested {
                let target = self
                    .profiles
                    .entry(profile)
                    .or_insert_with(|| HashMap::with_capacity(map.len()));
                for (label, (dx, dy)) in map {
                    target.insert(label, (dx, dy));
                }
            }
            self.apply_active_offsets();
            return true;
        }
        if let Ok(flat) = serde_json::from_str::<HashMap<String, (f32, f32)>>(json_str) {
            let target = self
                .profiles
                .entry(self.active_profile.clone())
                .or_insert_with(|| HashMap::with_capacity(flat.len()));
            for (label, (dx, dy)) in flat {
                target.insert(label, (dx, dy));
            }
            self.apply_active_offsets();
            return true;
        }
        false
    }

    /// Gets spatial log-probability for a specific key label given touch `(x, y)`.
    /// Returns `-20.0` if key label is unknown. Zero allocations.
    #[inline]
    pub fn log_prob_for_key(&self, label: &str, x: f32, y: f32) -> f32 {
        for key in &self.keys {
            if key.label == label {
                return key.log_probability(x, y);
            }
        }
        -20.0
    }

    /// Records a confirmed physical touch sample to dynamically calibrate personal touch centers.
    pub fn record_touch_sample(&mut self, label: &str, touch_x: f32, touch_y: f32) {
        let offsets = self
            .profiles
            .entry(self.active_profile.clone())
            .or_insert_with(|| HashMap::with_capacity(40));
        for key in &mut self.keys {
            if key.label == label {
                key.calibrate_touch(touch_x, touch_y);
                offsets.insert(label.to_string(), key.get_relative_offsets());
                break;
            }
        }
    }

    /// Ranks candidate keys by descending spatial probability given a touch point `(x, y)`.
    pub fn rank_keys_at(&self, x: f32, y: f32, top_k: usize) -> Vec<SpatialKeyCandidate> {
        let mut candidates: Vec<SpatialKeyCandidate> = self
            .keys
            .iter()
            .map(|k| {
                let dx = x - k.center_x;
                let dy = y - k.center_y;
                SpatialKeyCandidate {
                    key: k.label.clone(),
                    log_prob: k.log_probability(x, y),
                    distance_squared: dx * dx + dy * dy,
                }
            })
            .collect();

        candidates.sort_by(|a, b| {
            b.log_prob
                .partial_cmp(&a.log_prob)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if candidates.len() > top_k {
            candidates.truncate(top_k);
        }
        candidates
    }

    /// Returns true if no key geometries have been loaded.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Total number of mapped keys.
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spatial_key_probability_decreases_with_distance() {
        let key = SpatialKey::new("k".to_string(), 100.0, 200.0, 40.0, 50.0);
        let p_center = key.log_probability(100.0, key.center_y);
        let p_near = key.log_probability(105.0, key.center_y + 2.0);
        let p_far = key.log_probability(140.0, key.center_y + 30.0);
        assert!(p_center > p_near);
        assert!(p_near > p_far);
    }

    #[test]
    fn test_spatial_touch_model_ranking_and_calibration() {
        let mut model = SpatialTouchModel::new();
        model.update_geometry(vec![
            KeyGeometry {
                label: "a".to_string(),
                center_x: 50.0,
                center_y: 100.0,
                width: 40.0,
                height: 50.0,
            },
            KeyGeometry {
                label: "s".to_string(),
                center_x: 90.0,
                center_y: 100.0,
                width: 40.0,
                height: 50.0,
            },
        ]);

        let ranked = model.rank_keys_at(88.0, 104.0, 2);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].key, "s");
        assert_eq!(ranked[1].key, "a");

        model.record_touch_sample("a", 58.0, 104.0);
        let json = model.export_calibration_json();
        let mut restored = SpatialTouchModel::new();
        restored.update_geometry(vec![KeyGeometry {
            label: "a".to_string(),
            center_x: 50.0,
            center_y: 100.0,
            width: 40.0,
            height: 50.0,
        }]);
        assert!(restored.import_calibration_json(&json));
        assert!(restored.log_prob_for_key("a", 58.0, 104.0) > -20.0);
        assert_eq!(restored.log_prob_for_key("unknown", 0.0, 0.0), -20.0);
        assert!(restored.import_calibration_json("{}"));
        assert_eq!(restored.export_calibration_json(), "{}");

        // Switching profiles + updating geometry must never leak previous layout keys
        let mut isolated = SpatialTouchModel::new();
        isolated.set_profile("Probhat_port");
        isolated.update_geometry(vec![KeyGeometry {
            label: "ক".to_string(),
            center_x: 50.0,
            center_y: 100.0,
            width: 40.0,
            height: 50.0,
        }]);
        isolated.record_touch_sample("ক", 56.0, 96.0);
        isolated.set_profile("English_port");
        isolated.update_geometry(vec![KeyGeometry {
            label: "a".to_string(),
            center_x: 50.0,
            center_y: 100.0,
            width: 40.0,
            height: 50.0,
        }]);
        let exported = isolated.export_calibration_json();
        assert!(exported.contains("Probhat_port"));
        assert!(!exported.contains("English_port"));
    }
}
