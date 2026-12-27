/* The parts of the veyra program. Commands take the arguments behind their name, argv[0] is the name.
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef VEYRA_CLI_H
#define VEYRA_CLI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* In the engine: main() of its programs under another name. */
int veyra_run_main(int argc, char **argv);
int veyra_serve_main(int argc, char **argv);
int veyra_bench_main(int argc, char **argv);
int vy_engine_job(int argc, char **argv);

/* client.c: a running server, here or on another machine. */
int cmd_status(int argc, char **argv);
int cmd_connect(int argc, char **argv);
int cmd_claude(int argc, char **argv);
int cmd_ps5(int argc, char **argv);
int cmd_version(int argc, char **argv);

/* system.c: this computer. */
int cmd_models(int argc, char **argv);
int cmd_doctor(int argc, char **argv);

enum { PATH_ROOM = 1024 };

/* A file or folder below the user's Veyra folder for settings (VEYRA_HOME, else %APPDATA%\Veyra or ~/.config/veyra). */
void home_path(char out[PATH_ROOM], const char *name);
/* Folder i of those that hold models: VEYRA_MODELS, else models in the user's data folder. False behind the last one. */
bool models_folder(int i, char out[PATH_ROOM]);
/* Finds a model by path, file name or part of the name. False, with a message, if there is none or more than one. NULL: the only one. */
bool find_model(const char *name, char out[PATH_ROOM]);
/* Sets what the engine needs besides the model file, where the user has not: VEYRA_EXPERTS and Q36_QWEN4_ENGRAM. */
void use_companions(const char *path);
/* The folder with the GPU kernels: VEYRA_SHADER_ROOT, else beside the program or in ../share/veyra. False if they are missing. */
bool find_kernels(char out[PATH_ROOM]);

#endif
