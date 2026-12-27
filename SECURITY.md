# Security

## Report a problem

Privately, on GitHub: **Security → Report a vulnerability** of this repository. Say what you found, how to repeat it, and
the commit. Problems in llama.cpp or another part listed in [THIRD_PARTY.md](THIRD_PARTY.md) should go to its authors too.

## What is protected, and how

| Port | Who may use it |
| --- | --- |
| 8081, Veyra's engine | This computer. Others only with the API key; without one the server refuses to listen for them, unless you pass `--no-api-key` |
| 8081, llama.cpp on the PS5 | **Everyone in your network, without a key.** Kept as NexusAI had it, for its clients |
| 8082, control API on the PS5 | The console itself. Others only if `/data/veyra/control.lan` exists, or with Veyra Engine, which has no screen. Always with a token |

- `/health` answers without a key. It says that a model is loaded, how busy the server is and how fast.
- The PS5 makes a random key of its own at the first start and shows it under System > Connect when asked.
- `veyra connect` keeps the key in a file that only you can read, and sends it to that server only.
- The control API loads and unloads installed models, reads two logs, changes a few settings, downloads GGUF files that a
  Hugging Face repository lists, takes a Qwen4 apart, deletes models in Veyra's own folders, and ends Veyra. It takes no
  paths and runs nothing.
- The app itself talks to Hugging Face, when you search or download, and to its own website at the start and once a day for
  the number of the newest version, if you said yes to that. Veyra Engine and the program on a computer never look.
  Certificates are checked against Mozilla's list, and a finished file against the checksum that Hugging Face gives.
- Large files are written by a small program that the app hands to the console's ELF loader. It connects back to the app
  within the console, proves itself with a random secret, writes only below `/data` and `/mnt`, listens nowhere, and ends
  with the download.

## Know this before you use it

- **It is plain HTTP.** Keys and conversations can be read on the way. Use a home network you trust, or a VPN. Never
  forward 8081 or 8082 to the internet.
- **llama.cpp's file tools** are on by default for its browser chat: anyone in the network can read and write files
  through them, but only inside the scratch folder. Turn them off in Settings if you do not use them.
- **Anyone who reaches the console's FTP server** can read `/data/veyra`, the key and the conversations included. That
  server is not part of Veyra.
- **`veyra claude` runs an agent on your computer.** It starts with `--dangerously-skip-permissions`, so the model
  changes files and runs commands without asking, with your rights. A small model makes more mistakes: use a folder you
  can restore, or a virtual machine, and `veyra claude --ask` for everything else.
- **Model files are untrusted input.** The readers check sizes and types, but take models only from sources you trust.

## In this repository

No keys, models or real addresses. Secrets come from files or the environment, never from arguments, because those appear
in reports. `.gitignore` covers models and build output.
