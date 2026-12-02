#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "Installing Cherie: Autonomous Software Engineering Agent"
echo "=========================================================="

# 1. Verify Python 3
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 is not installed. Please install Python 3.10+ first."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REQ_FILE="$SCRIPT_DIR/requirements.txt"

echo "[1/4] Installing Python dependencies (rich, prompt_toolkit, ddgs, pillow, mcp)..."
PIP_FLAGS=()
if [ -z "${VIRTUAL_ENV:-}" ]; then
    if python3 -c "import sysconfig, pathlib; raise SystemExit(0 if (pathlib.Path(sysconfig.get_path('stdlib')) / 'EXTERNALLY-MANAGED').exists() else 1)" 2>/dev/null; then
        PIP_FLAGS+=(--user --break-system-packages)
    fi
fi

if command -v pip3 >/dev/null 2>&1; then
    pip3 install "${PIP_FLAGS[@]}" -r "$REQ_FILE"
elif command -v pip >/dev/null 2>&1; then
    pip install "${PIP_FLAGS[@]}" -r "$REQ_FILE"
else
    python3 -m pip install "${PIP_FLAGS[@]}" -r "$REQ_FILE"
fi

# 2. Install executable into ~/.local/bin
echo "[2/4] Installing executable into ~/.local/bin..."
INSTALL_DIR="$HOME/.local/bin"
mkdir -p "$INSTALL_DIR"
ln -sf "$SCRIPT_DIR/cherie" "$INSTALL_DIR/cherie"
chmod +x "$SCRIPT_DIR/cherie"

# 3. Create convenience alias
ln -sf "$INSTALL_DIR/cherie" "$INSTALL_DIR/cherie-code"

# 4. Ensure ~/.local/bin is in PATH
echo "[3/4] Checking system PATH configuration..."
PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'
SHELL_RC=""
if [ -n "$ZSH_VERSION" ] || [ -f "$HOME/.zshrc" ]; then
    SHELL_RC="$HOME/.zshrc"
elif [ -f "$HOME/.bashrc" ]; then
    SHELL_RC="$HOME/.bashrc"
fi

if [ -n "$SHELL_RC" ]; then
    if ! grep -q ".local/bin" "$SHELL_RC" 2>/dev/null; then
        echo "" >> "$SHELL_RC"
        echo "# Cherie agent PATH" >> "$SHELL_RC"
        echo "$PATH_LINE" >> "$SHELL_RC"
        echo "Added ~/.local/bin to $SHELL_RC"
    fi
fi

# 5. Optional API key setup
CONFIG_DIR="$HOME/.config/cherie"
mkdir -p "$CONFIG_DIR"
CONFIG_FILE="$CONFIG_DIR/config.json"

echo "[4/4] Verifying configuration..."
if [ -n "$1" ]; then
    # Key provided via parameter
    cat <<EOF > "$CONFIG_FILE"
{
  "api_key": "$1",
  "model": "nvidia/nemotron-3-ultra-550b-a55b",
  "base_url": "https://integrate.api.nvidia.com/v1"
}
EOF
    echo "NVIDIA API Key configured from argument."
elif [ ! -f "$CONFIG_FILE" ]; then
    cat <<EOF > "$CONFIG_FILE"
{
  "api_key": "",
  "model": "nvidia/nemotron-3-ultra-550b-a55b",
  "base_url": "https://integrate.api.nvidia.com/v1"
}
EOF
fi

echo ""
echo "=========================================================="
echo "[SUCCESS] Cherie is installed and ready!"
echo "=========================================================="
echo "To start Cherie:"
echo "  1. Reload your shell or run: source $SHELL_RC (or export PATH=\"\$HOME/.local/bin:\$PATH\")"
echo "  2. Go to any project folder: cd /path/to/project"
echo "  3. Launch Cherie: cherie"
echo "=========================================================="
