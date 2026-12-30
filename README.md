# Tesla P40 Tuner and LLM Runner

## Setup
- Python 3.9 or newer with tkinter. No pip packages are needed.
- NVIDIA driver (provides nvidia-smi).
- llama-server or ollama, on PATH or selected with Browse.

Run `python main.py`. Do not start it as Administrator: Windows asks for
permission only when you change a GPU setting.

## Behavior
- GPU changes apply only to a card named Tesla P40. The runner is pinned to it.
- Ollama: quit any running Ollama first. The app starts `ollama serve`, then
  loads the model tag. Pull the model beforehand with `ollama pull`.
- Restore resets clocks and power limit (and persistence on Linux), not ECC.
- Persistence mode is hidden on Windows.
- Settings are saved on exit in `%APPDATA%\P40Tuner\settings.json`. The API key
  is never saved.

## Limits
- Keep this folder where other users cannot edit it: the admin prompt runs
  main.py with elevated rights.
- While elevated by the prompt, nvidia-smi error text is not captured; the log
  shows OK or FAILED per change.

## Tests
`python -m unittest -v`
