// Measurements of the console that a computer can ask for (ps5/tools/veyra_ps5.py fetch, bench-write and bench-log). The results go
// to app.log.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>

namespace veyra {

// "https://..." into fetch.out in the folder. "8 60 https://..." reads it over eight connections for a minute, and only
// counts the bytes.
void probe_fetch(std::string what, const std::string & folder);

// How the drive takes writes: "MODE MIB CHUNK_KIB [SYNC_MIB [THREADS [READ]]]". MODE is any of
//   s  the files get their size before anything is written, as a model's folder does
//   r  the chunks go to places in no order
//   d  past the console's cache of the drive
//   a  with the console's asynchronous writes
//   w  with the program that writes for the app (engine/src/vy_files.h)
//   f  only the first of the files is written, over and over, so that nothing new is laid out
// or - for none. The bytes go into files of 512 MiB. SYNC_MIB: fsync after so many MiB. READ: a file to read at the same
// time, as much as is written. While it runs a second thread makes and deletes a small file, and says how long that took.
void probe_write(std::string what, const std::string & folder);

// How the drive takes many small writes, like a log's: "EACH SECONDS BYTES ..." appends so many bytes so many times a second,
// for so long, and then does what the next three numbers say. With a minus before BYTES it writes in turns at two
// places, with one before SECONDS the file is open for appending.
void probe_log(const std::string & what, const std::string & folder);

}  // namespace veyra
