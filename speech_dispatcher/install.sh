#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
SPD_DIR="${XDG_CONFIG_HOME}/speech-dispatcher"
SPD_MODULES_DIR="${SPD_DIR}/modules"
SPD_MODULE_BIN_DIR="${HOME}/.local/libexec/speech-dispatcher-modules"
IRODORI_SPD_DIR="${XDG_CONFIG_HOME}/irodori-tts-spd"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME}/systemd/user"

INSTALL_SYSTEMD=0
UPDATE_VOICES=0
RESET=0
UNINSTALL=0
PURGE=0
for arg in "$@"; do
  case "$arg" in
    --systemd)
      INSTALL_SYSTEMD=1
      ;;
    --update-voices)
      UPDATE_VOICES=1
      ;;
    --reset)
      RESET=1
      ;;
    --uninstall)
      UNINSTALL=1
      ;;
    --purge)
      PURGE=1
      ;;
    -h|--help)
      cat <<EOF
Usage: $(basename "$0") [--systemd] [--update-voices] [--reset]
       $(basename "$0") --uninstall [--purge]

Install the Irodori-TTS Speech Dispatcher output module:
  - ${SPD_MODULE_BIN_DIR}/sd_irodori (launcher for speech_dispatcher/sd_irodori.py)
  - ${SPD_MODULES_DIR}/irodori.conf
  - AddModule entry in ${SPD_DIR}/speechd.conf (created from /etc if missing)
  - ${IRODORI_SPD_DIR}/config.json (created only if missing)
  - ${IRODORI_SPD_DIR}/voices/*.wav (copied only if missing)
  - With --systemd: ${SYSTEMD_USER_DIR}/irodori-tts-spd.service

Options:
  --systemd         Also write the systemd --user service unit.
  --update-voices   Overwrite existing reference WAVs in the config directory.
  --reset           Restore config.json and all reference WAVs to bundled defaults.
  --uninstall       Remove the installed module files, speechd.conf entries, and systemd unit.
  --purge           With --uninstall, also remove ${IRODORI_SPD_DIR}
                    (config, voices, and saved reader settings).

Override the Python interpreter with PYTHON_BIN=/path/to/python.
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$PURGE" -eq 1 && "$UNINSTALL" -ne 1 ]]; then
  echo "--purge requires --uninstall." >&2
  exit 1
fi
if [[ "$UNINSTALL" -eq 1 ]] && [[ "$INSTALL_SYSTEMD" -eq 1 || "$UPDATE_VOICES" -eq 1 || "$RESET" -eq 1 ]]; then
  echo "--uninstall cannot be combined with --systemd, --update-voices, or --reset." >&2
  exit 1
fi

if [[ "$UNINSTALL" -eq 1 ]]; then
  for module_file in "${SPD_MODULES_DIR}/irodori.conf" "${SPD_MODULE_BIN_DIR}/sd_irodori"; do
    if [[ -e "$module_file" ]]; then
      rm -f -- "$module_file"
      echo "Removed ${module_file}"
    else
      echo "Not installed: ${module_file}"
    fi
  done

  unit_file="${SYSTEMD_USER_DIR}/irodori-tts-spd.service"
  unit_removed=0
  if [[ -e "$unit_file" ]]; then
    rm -f -- "$unit_file"
    unit_removed=1
    echo "Removed ${unit_file}"
  else
    echo "Not installed: ${unit_file}"
  fi

  SPEECHD_CONF="${SPD_DIR}/speechd.conf"
  UNINSTALL_PYTHON="${PYTHON_BIN:-python3}"
  if command -v "${UNINSTALL_PYTHON}" >/dev/null 2>&1; then
    "${UNINSTALL_PYTHON}" "${SCRIPT_DIR}/speechd_config.py" remove-module \
      --config "${SPEECHD_CONF}"
  else
    echo "Warning: python interpreter not found (${UNINSTALL_PYTHON}); remove irodori entries from ${SPEECHD_CONF} manually." >&2
  fi

  if [[ "$PURGE" -eq 1 ]]; then
    if [[ -e "$IRODORI_SPD_DIR" ]]; then
      rm -rf -- "$IRODORI_SPD_DIR"
      echo "Removed ${IRODORI_SPD_DIR}"
    else
      echo "Not present: ${IRODORI_SPD_DIR}"
    fi
  else
    echo "Kept ${IRODORI_SPD_DIR} (use --purge to remove config, voices, and reader state)."
  fi

  cat <<EOF

Manual steps:
1. Restart Speech Dispatcher so it stops loading the module.
EOF
  if [[ "$unit_removed" -eq 1 ]]; then
    cat <<EOF
2. Run: systemctl --user daemon-reload
EOF
  fi
  exit 0
fi

REQUESTED_PYTHON="${PYTHON_BIN:-python3}"
if ! PYTHON_BIN="$(command -v "${REQUESTED_PYTHON}" 2>/dev/null)" || [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python interpreter not found or not executable: ${REQUESTED_PYTHON}" >&2
  exit 1
fi

escape_sed() {
  printf '%s' "$1" | sed -e 's/[&|\\]/\\&/g'
}

PYTHON_ESC="$(escape_sed "$PYTHON_BIN")"
REPO_ESC="$(escape_sed "$REPO_ROOT")"
CONFIG_PATH_ESC="$(escape_sed "${IRODORI_SPD_DIR}/config.json")"

shell_single_quote() {
  printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

PYTHON_SH="$(shell_single_quote "$PYTHON_BIN")"
MODULE_SH="$(shell_single_quote "${SCRIPT_DIR}/sd_irodori.py")"

mkdir -p "$SPD_MODULES_DIR" "$SPD_MODULE_BIN_DIR" "$IRODORI_SPD_DIR"

printf '%s\n' '#!/bin/sh' "exec ${PYTHON_SH} ${MODULE_SH} \"\$@\"" \
  > "${SPD_MODULE_BIN_DIR}/sd_irodori"
chmod +x "${SPD_MODULE_BIN_DIR}/sd_irodori"
echo "Wrote ${SPD_MODULE_BIN_DIR}/sd_irodori"

cp "${SCRIPT_DIR}/irodori.conf" "${SPD_MODULES_DIR}/irodori.conf"
echo "Wrote ${SPD_MODULES_DIR}/irodori.conf"

SPEECHD_CONF="${SPD_DIR}/speechd.conf"
"${PYTHON_BIN}" "${SCRIPT_DIR}/speechd_config.py" ensure-module \
  --config "${SPEECHD_CONF}" \
  --module-bin "${SPD_MODULE_BIN_DIR}/sd_irodori" \
  --module-conf "${SPD_MODULES_DIR}/irodori.conf"

if [[ "$RESET" -eq 1 ]]; then
  cp "${SCRIPT_DIR}/config.example.json" "${IRODORI_SPD_DIR}/config.json"
  echo "Reset ${IRODORI_SPD_DIR}/config.json to bundled defaults"
elif [[ ! -f "${IRODORI_SPD_DIR}/config.json" ]]; then
  cp "${SCRIPT_DIR}/config.example.json" "${IRODORI_SPD_DIR}/config.json"
  echo "Wrote ${IRODORI_SPD_DIR}/config.json"
else
  echo "Kept existing ${IRODORI_SPD_DIR}/config.json"
fi

if [[ -d "${SCRIPT_DIR}/voices" ]]; then
  mkdir -p "${IRODORI_SPD_DIR}/voices"
  copied_voices=0
  for wav in "${SCRIPT_DIR}/voices/"*.wav; do
    [[ -e "$wav" ]] || continue
    dest="${IRODORI_SPD_DIR}/voices/$(basename "$wav")"
    if [[ "$RESET" -eq 1 || "$UPDATE_VOICES" -eq 1 || ! -f "$dest" ]]; then
      cp "$wav" "$dest"
      copied_voices=$((copied_voices + 1))
    fi
  done
  if [[ "$RESET" -eq 1 ]]; then
    echo "Restored ${copied_voices} reference WAV(s) in ${IRODORI_SPD_DIR}/voices"
  elif [[ "$UPDATE_VOICES" -eq 1 ]]; then
    echo "Updated ${copied_voices} reference WAV(s) in ${IRODORI_SPD_DIR}/voices"
  else
    echo "Copied ${copied_voices} missing reference WAV(s) to ${IRODORI_SPD_DIR}/voices"
  fi
fi

if [[ "$INSTALL_SYSTEMD" -eq 1 ]]; then
  mkdir -p "$SYSTEMD_USER_DIR"
  sed \
    -e "s|__PYTHON__|${PYTHON_ESC}|g" \
    -e "s|__REPO_ROOT__|${REPO_ESC}|g" \
    -e "s|__CONFIG_PATH__|${CONFIG_PATH_ESC}|g" \
    "${SCRIPT_DIR}/irodori-tts-spd.service" > "${SYSTEMD_USER_DIR}/irodori-tts-spd.service"
  echo "Wrote ${SYSTEMD_USER_DIR}/irodori-tts-spd.service"
fi

cat <<EOF

Next steps:
1. AddModule was configured in ${SPD_DIR}/speechd.conf.
   To use Irodori-TTS by default, add one of:
     DefaultModule irodori
     LanguageDefaultModule "ja" "irodori"

2. Start the daemon:
   ${PYTHON_BIN} ${REPO_ROOT}/speech_dispatcher/server.py --config ${IRODORI_SPD_DIR}/config.json
EOF

if [[ "$INSTALL_SYSTEMD" -eq 1 ]]; then
  cat <<EOF
   (or via systemd: systemctl --user daemon-reload && systemctl --user enable --now irodori-tts-spd.service)
EOF
fi

cat <<EOF

3. Restart Speech Dispatcher and test:
   spd-say -r 0 -o irodori "こんにちは。Irodori-TTSをSpeech Dispatcherから使っています。"
   Restart Speech Dispatcher only for this initial setup or after changing the module
   configuration. Starting or restarting Irodori-TTS later does not require it.
EOF
