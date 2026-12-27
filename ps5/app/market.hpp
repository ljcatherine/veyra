// The model market: search Hugging Face for GGUF models, show which files fit this console and how fast they should
// write, and bring one into the models folder. A Qwen4 is taken apart on its way (engine/src/vy_pack.h), so it needs no
// computer. Network work runs on its own threads; the screen reads a snapshot.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace veyra {

class Https;

// What a file becomes on the drive. Its first bytes say so; until they were read it is unknown.
enum class Kind : uint8_t {
    unknown,
    file,   // the same file
    model,  // a Qwen4, taken apart: a folder with model.gguf and pieces of experts
    table,  // a Qwen4's n-grams: a folder with the file in pieces
};

struct MarketPart {              // of a model split into several files
    std::string name, sha256;
    uint64_t    bytes = 0;
};

struct MarketFile : MarketPart {  // name: "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
    std::vector<MarketPart> parts;  // the others, if it is the first of several
    std::string plan;            // the planner's line, once its header was read
    int         fits  = -1;      // 1 fits, 0 too big, -1 not planned yet, -2 could not tell
    bool        checking = false;  // its header is being read
    bool        best = false;    // the one to take if in doubt
    Kind        kind = Kind::unknown;
    double      speed = 0;       // tokens a second to expect, 0 if that is not known
    uint64_t    all_bytes() const;  // of what would be fetched, without the n-grams
    std::string title() const;   // "Qwen4-35B-A3B-UD-IQ3_XXS"
};

struct MarketRepo {
    std::string id;              // "unsloth/Qwen3.8-27B-GGUF"
    std::string arch;            // of its models, as Hugging Face read it: "qwen4exp"
    uint64_t    downloads = 0;
    bool        veyra = false;   // these run on Veyra's own engine
    uint64_t    weights = 0;     // how many it has, 0 if Hugging Face does not say
    bool        qwen4() const { return arch == "qwen4exp" && weights < 100000000000u; }  // not its big sister, the Flash
    std::vector<MarketFile> files;  // filled when the repository is opened
};

// One file to bring here.
struct MarketJob {
    std::string repo, file;      // no repo: a file on this console, by its path
    std::string sha256, dir;
    uint64_t    bytes = 0;
    Kind        kind = Kind::unknown;
    std::vector<MarketPart> parts;
    std::string as = {};         // its name on the drive, without an ending; empty: the file's own
};

enum class DownloadState : uint8_t { queued, running, retrying, paused, failed, done };

// A queued file. The queue is kept in downloads.json in the app's folder, and what has come stays on the drive, so a
// download carries on after a dropped connection, a pause or the app restarting.
struct Download : MarketJob {
    DownloadState state = DownloadState::queued;
    uint64_t    done = 0;        // bytes that have come
    uint64_t    resume = 0;      // bytes that a restart keeps
    double      mbps = 0;        // over the last seconds, while it runs
    int         attempt = 0;     // retries since the last progress
    std::string note;            // "Saved to …", the error, or why it waits
    std::string name() const;    // for people: "Qwen4-35B-A3B-UD-IQ3_XXS"
    std::string path() const;    // the file or folder it becomes
};

struct MarketView {
    std::string query;
    bool        busy = false;    // a search or listing is running
    std::string status;          // the last error or note, for the screen
    std::vector<MarketRepo> repos;
    int         open = -1;       // the repository whose files are listed
    uint64_t    table_bytes = 0; // of the n-grams that the first Qwen4 brings along; 0 once they are here or on their way
    std::vector<Download> downloads;  // the queue, oldest first
    int         saved = 0;       // downloads finished since the app started
    std::string note;            // the last download refused or finished, for the Get models page
};

// What the market has to know about the console.
struct MarketPlace {
    double      budget_gib = 0;  // GPU memory free before any model, for the fit column
    std::string queue_file;
    bool        muse_on_veyra = false;  // the setting, because Muse has another plan on Veyra's engine
    std::vector<std::string> model_dirs;  // where a table of n-grams may be already
    std::function<double(const std::string &)> room;  // GiB free on the drive of a folder, or -1 if unknown
};

class Market {
  public:
    void start(MarketPlace place);
    MarketView snapshot();

    // Ask Hugging Face and wait for the answer; `error` says why there is none.
    std::vector<MarketRepo> find(const std::string & query, std::string * error);
    std::vector<MarketFile> files_of(const std::string & repo, std::string * error, bool * qwen4 = nullptr);
    // The same, with what the headers of a Qwen4's files say: their size on the drive and their speed.
    std::vector<MarketFile> files_with_speed(const std::string & repo, std::string * error);

    void search(const std::string & query);
    void open_repo(int index);
    void plan_file(int repo, int file);  // reads its header, at most 64 MiB
    bool job(int repo, int file, const std::string & dir, MarketJob * out);

    // The queue. False, with the reason in the view's note, when it does not fit on the drive or is queued already.
    bool enqueue(const MarketJob & job);
    void pause(int index);    // stops it, keeping what has come
    void resume(int index);   // a paused or failed one goes back in the queue
    void remove(int index);   // cancels it and deletes what has come; a finished one only leaves the list
    void load_queue();        // at start: what was queued or running carries on
    void set_loaded(bool model) { loaded_ = model; }  // beside a model a download takes less of the console

  private:
    struct PlanJob { std::string repo; MarketFile file; std::shared_ptr<int> wanted = {}; };  // wanted: shared with who waits for it
    void run(std::atomic<bool> & flag, std::function<void()> job);
    void plan(PlanJob job);        // under mutex_: queues it
    void more_planners(int most);  // under mutex_: starts threads until there are so many
    void planner();
    bool known(const std::string & repo, MarketFile & f) const;  // under mutex_: its header was read before
    void judge(MarketFile & f, const std::string & start) const;  // from the start of the file
    std::string read_header(Https & https, const PlanJob & job, std::string * error);
    void worker();                 // the download thread: the queue in order, one at a time
    void work();                   // under mutex_: starts it if there is something to do
    void fetch(Download & d);      // one download to the end, retrying
    bool settle(Download & d);     // finds out what it becomes
    void add(const MarketJob & job);  // under mutex_
    bool choose_name(MarketJob & job) const;  // false if this model is on the drive already
    bool need_table() const;       // under mutex_: no n-grams on the drive or in the queue
    void save_queue();             // under mutex_
    std::mutex  mutex_;
    MarketView  view_;
    MarketPlace place_;
    std::atomic<bool> browsing_{ false };
    std::vector<PlanJob> plans_;   // fit checks asked for, newest last
    std::map<std::string, MarketFile> judged_;  // by repository, file and hash: what the headers said
    std::shared_ptr<const std::string> words_;  // the vocabulary of the last Qwen4
    int               planners_ = 0;      // their threads
    std::atomic<bool> loaded_{ false };
    bool              working_ = false;   // the worker thread runs
    std::atomic<int>  stop_{ 0 };         // 1 pause, 2 cancel the running download
};

}  // namespace veyra
