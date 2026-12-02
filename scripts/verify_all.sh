#!/usr/bin/env bash
set -euo pipefail

# Automates cross-repo verification across lekhani-engine, lekhani, and lekhani-android
# using Cargo `--config` overrides locally so Cargo.toml never needs manual path edits.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENGINE_DIR="$ROOT_DIR/lekhani-engine"
DESKTOP_DIR="$ROOT_DIR/lekhani"
ANDROID_DIR="$ROOT_DIR/lekhani-android"
REPO_URL="https://github.com/sintaulsiam/lekhani-engine"

ENGINE_PATCH_ARGS=(
  --config "patch.\"$REPO_URL\".lekhani-parser.path=\"$ENGINE_DIR/lekhani-parser\""
  --config "patch.\"$REPO_URL\".lekhani-core.path=\"$ENGINE_DIR/lekhani-core\""
  --config "patch.\"$REPO_URL\".lekhani-ai.path=\"$ENGINE_DIR/lekhani-ai\""
  --config "patch.\"$REPO_URL\".lekhani-neural.path=\"$ENGINE_DIR/lekhani-neural\""
)

DESKTOP_PATCH_ARGS=(
  --config "patch.\"$REPO_URL\".lekhani-parser.path=\"$ENGINE_DIR/lekhani-parser\""
  --config "patch.\"$REPO_URL\".lekhani-core.path=\"$ENGINE_DIR/lekhani-core\""
  --config "patch.\"$REPO_URL\".lekhani-ai.path=\"$ENGINE_DIR/lekhani-ai\""
)

check_no_local_paths() {
  local repo_dir="$1"
  for f in "$repo_dir/Cargo.toml" "$repo_dir/.cargo/config.toml"; do
    if [[ -f "$f" ]] && grep -Eq '^[[:space:]]*[^#].*path[[:space:]]*=.*lekhani-engine' "$f"; then
      echo "ERROR: Uncommented local path override found in $f"
      echo "Keep local paths commented out; use --config or scripts/verify_all.sh."
      exit 1
    fi
  done
}

echo "=== 1/3 Verifying lekhani-engine ==="
(
  cd "$ENGINE_DIR"
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test -p lekhani-core --lib
)

if [[ -d "$DESKTOP_DIR" ]]; then
  echo "=== 2/3 Verifying lekhani (desktop) ==="
  check_no_local_paths "$DESKTOP_DIR"
  (
    cd "$DESKTOP_DIR"
    cargo fmt --all -- --check
    cargo clippy "${DESKTOP_PATCH_ARGS[@]}" --target x86_64-pc-windows-gnu -p lekhani-tsf -p lekhani-gui -p lekhani-settings -- -D warnings
    cargo test "${DESKTOP_PATCH_ARGS[@]}" -p lekhani-settings
  )
fi

if [[ -d "$ANDROID_DIR" ]]; then
  echo "=== 3/3 Verifying lekhani-android ==="
  check_no_local_paths "$ANDROID_DIR"
  (
    cd "$ANDROID_DIR"
    ./scripts/audit_permissions.sh
    cargo fmt --all -- --check
    cargo clippy "${ENGINE_PATCH_ARGS[@]}" --all-targets --all-features -- -D warnings
    cargo test "${ENGINE_PATCH_ARGS[@]}" --all-targets --all-features
  )
fi

echo "All cross-repo checks passed! Push order: lekhani-engine -> lekhani & lekhani-android."
