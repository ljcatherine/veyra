// Starts the program that writes big files for the app (ps5/tools/writer.c, and why: engine/src/vy_files.h).
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>

namespace veyra {

// Sends bytes to an ELF loader on this console.
bool send_elf(const std::string & elf, int port);

// Sends the program to the ELF loader and returns the connection it makes, or -1. Says in the log how that went.
int start_writer(const char * path, int loader);

// The same with the program in this title, for vy_files_helper().
int start_writer();

}  // namespace veyra
