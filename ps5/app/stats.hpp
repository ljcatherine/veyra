// What the dashboard shows, and the thread that measures it.
//
// Veyra's own engine is asked directly (vy_status.h). llama-server reports its own work through /metrics and /slots, read here
// over loopback: tokens per second from the predicted-token counters, and
// how busy the GPU is from the seconds the server spent computing prompts
// and tokens (every layer runs on the GPU, so that time is GPU time). CPU
// use comes from getrusage, memory from the kernel's direct-memory pool and
// the platform heap.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct vy_status;

namespace veyra {

// A place models can live: internal storage, the M.2 slot, or a USB drive.
struct Drive {
    std::string name;    // "Internal storage", "M.2 drive", "USB drive"
    std::string models;  // where Veyra keeps models on it
    double      free = 0, total = 0;  // GiB; total 0 when unknown (no ps5-exporter)
};

enum class ServerState : uint8_t { loading, ready, generating, failed, no_model };

struct ModelRow {
    std::string file;   // path
    std::string label;  // file name without .gguf
    std::string arch;
    std::string plan;   // the planner's line ("64k context, q8_0 cache: 9.9 of 11.0 GiB")
    std::string preset;     // the preset that filled its sampling ("Qwen 3.8"), or empty
    double      size_gib = 0;
    double      speed    = 0;   // tokens a second to expect, 0 if that is not known
    uint64_t    file_bytes = 0; // measured whole-file size; 0 means unavailable
    std::optional<uint32_t> file_type; // GGUF general.file_type, not per-tensor precision
    bool        veyra    = false;  // a Veyra pack: runs on Veyra's own engine, any other GGUF on llama.cpp
    bool        fits     = false;
    bool        whole    = false;  // a Qwen4 in one file, which has to be taken apart first
    bool        paged    = false;  // reads its experts from the drive as it needs them
    bool        own      = false;  // in a folder of Veyra's, which may delete it
    bool        current  = false;
    std::string drive;  // the Drive's name it is on; every drive loads alike
};

struct Live {
    ServerState state = ServerState::loading;
    std::string address;     // "192.168.1.19:8081"

    // The model that runs.
    std::string model_label;
    std::string model_arch;
    std::string preset;      // "Qwen 3.8"
    double      model_gib = 0;
    uint32_t    ctx       = 0;
    std::string kv_type;
    double      kv_gib    = 0;
    std::string model_file;              // full path
    std::string plan;                    // the planner's line
    std::vector<std::string> args;       // llama-server's arguments

    // Speed.
    float gen_tps    = 0;    // over the last generation interval
    float prompt_tps = 0;    // last prompt
    float answer_tps = 0;    // the last answer as a whole; 0 when the server does not say
    // The prompt that is being read: its new tokens, those read, and the seconds left, below 0 while nobody can say. 0 of 0: none is.
    uint32_t reading = 0, reading_of = 0;
    float    reading_left = -1;
    std::string newer;   // a version that is newer than this one, "1.3.0"
    std::vector<float> gen_history;   // tok/s per second, oldest first (0 while idle)
    std::vector<float> gpu_history;   // GPU busy 0..1 per second
    std::vector<float> cpu_history;   // CPU use 0..1 per second

    // Load.
    float gpu_busy = 0;      // 0..1
    float cpu_use  = 0;      // 0..1 of the CPUs the app may use
    int   cpus     = 0;

    // The console. Temperatures in degrees C, below -100 when unread; power
    // in watts, 0 when unread; the CPU clock in GHz.
    float soc_temp = -1000;
    float cpu_temp = -1000;
    float soc_power_w = 0;
    float cpu_ghz = 0;
    float fan = -1;              // fan duty 0..1, below 0 when unread
    bool  sensors_from_exporter = false;  // read from ps5-exporter, not the kernel
    std::vector<float> temp_history;  // SoC degrees C per second
    std::vector<float> power_history; // SoC watts per second
    double energy_wh = 0;             // SoC energy since the app started
    std::vector<std::pair<std::string, float>> temps;  // every sensor that answered ("cpu", "soc0", ...)

    // Storage: internal first, then the M.2 slot and USB drives that are mounted.
    std::vector<Drive> drives;
    double scratch_gib = 0;  // the chat tools' scratch folder
    double texts_gib = 0;    // what the engine has kept of texts

    // Memory, GiB.
    double pool_gib = 0;     // the title's direct memory
    double free_gib = 0;
    double heap_gib = 0;     // CPU heap, part of the pool

    // Loading: how much of the model and its cache is on the GPU, 0..1, or -1.
    float load_progress = -1;
    double load_gib = 0;     // what will be in memory once it is loaded, as planned
    uint32_t kernels = 0, kernels_made = 0;  // while the GPU's programs are compiled, once after an update

    // Session.
    double   uptime_s  = 0;
    uint64_t tokens    = 0;  // generated since start
    uint64_t prompt_tokens = 0;
    uint64_t requests  = 0;
    uint32_t ctx_used  = 0;  // in the running slot

    // Veyra's own engine. Counters since the model was loaded; experts 0 with the other engine.
    std::string engine;            // "Veyra" or "llama.cpp", empty without a model
    uint64_t drafts_sent = 0, drafts_kept = 0;
    uint32_t experts = 0, experts_held = 0;   // of the whole model, and in memory
    uint64_t experts_asked = 0, experts_missed = 0;
    float    drive_mbps = 0;       // experts read from the drive, over the last second

    std::vector<ModelRow> models;
};

// The sampling thread. Fill the static parts (model, address) with set_*;
// snapshot() copies everything for the frame.
class StatsCollector {
  public:
    void start(int port);
    Live snapshot();
    void set_model(const Live & model_part);   // model_* , ctx, kv_*, preset
    void set_models(const std::vector<ModelRow> & rows);
    void set_state(ServerState s);
    void set_folders(double scratch_gib, double texts_gib);
    // Veyra's own engine runs in this process and is asked here instead of over HTTP.
    void set_engine(void (*ask)(vy_status *)) { ask_ = ask; }

  private:
    void run();
    std::mutex mutex_;
    Live       live_;
    double     load_base_ = -1;   // pool in use when the load began
    int        port_ = 8081;
    void (*ask_)(vy_status *) = nullptr;
};

// The console's address on the LAN, as the PC sees it ("192.168.1.19"), or
// empty. Asks the routing table through an unconnected UDP socket: nothing is sent.
// Sends a payload file to an ELF loader on this console; false if none listens.
// Internal storage, then each mounted M.2 or USB drive, with its space, from
// ps5-exporter's metrics (asked for here, or text already fetched).
std::vector<Drive> mounted_drives();
std::vector<Drive> drives_from_metrics(const std::string & text);
// The first drive: internal storage (its space is /user's), or the app's own
// space when /data is closed (its space is the download data image's, which
// ps5-exporter lists as /mnt/sandbox/download/<title>). Set once, before the
// collector starts.
void set_internal_drive(std::string name, std::string models, std::string mount);

// The kind of drive holding `path`: "Internal storage", "M.2 drive", "USB drive".
std::string drive_name(const std::string & path);

bool send_payload(const char * path, int port);
// Whether something on this console listens on a TCP port.
bool port_open(int port);

std::string local_address();

// A tiny HTTP GET over loopback; returns the body, or empty.
std::string http_get(int port, const char * path, int timeout_s = 1);

// One value from Prometheus text ("llamacpp:tokens_predicted_total 42").
double metric(const std::string & text, const char * name);

// One sample from Prometheus text by its full name and labels, or `missing`.
double sample(const std::string & text, const std::string & key, double missing);

}  // namespace veyra
