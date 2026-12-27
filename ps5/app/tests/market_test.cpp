// The market with a made-up Hugging Face: what it lists, what it says fits, and what a download becomes on the drive.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "fake_hub.hpp"
#include "market.hpp"
#include "model_plan.hpp"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace veyra;
namespace fs = std::filesystem;

static const std::string hub = "https://huggingface.co";
static fs::path place;

static std::string read(const fs::path & p) {
    std::ifstream in(p, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), {} };
}
static std::string sha256(const std::string & data) {
    std::ofstream(place / "hash-me", std::ios::binary) << data;
    std::string out(64, 0);
    FILE * f = popen(("sha256sum " + (place / "hash-me").string()).c_str(), "r");
    assert(f && std::fread(out.data(), 1, 64, f) == 64);
    pclose(f);
    fs::remove(place / "hash-me");
    return out;
}
// Waits until the condition holds.
template <typename F> static void until(F && done, const char * what) {
    for (int i = 0; i < 3000; i++) {
        if (done()) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::printf("FAIL: %s\n", what);
    std::exit(1);
}

static void a_repository(const std::string & repo, const std::vector<std::pair<std::string, std::string>> & files) {
    std::string tree = "[{\"path\":\"README.md\",\"size\":2}";
    for (const auto & [name, content] : files) {
        tree += ",{\"path\":\"" + name + "\",\"size\":5,\"lfs\":{\"oid\":\"" + sha256(content) + "\",\"size\":" + std::to_string(content.size()) + "}}";
        fake::pages[hub + "/" + repo + "/resolve/main/" + name] = content;
    }
    fake::pages[hub + "/api/models/" + repo + "/tree/main?recursive=true"] = tree + "]";
}

int main() {
    char folder[] = "/tmp/veyra-market-XXXXXX";
    assert(mkdtemp(folder));
    place = folder;
    const std::string models = (place / "models").string(), queue = (place / "downloads.json").string();
    const std::string list = "/api/models?filter=gguf&sort=downloads&direction=-1&limit=30&expand%5B%5D=gguf&expand%5B%5D=downloads";
    fake::pages[hub + list] = R"([{"id":"a/small","downloads":9,"gguf":{"architecture":"llama"}},{"id":"unsloth/Qwen4-35B-A3B-GGUF","downloads":7,"gguf":{"architecture":"qwen4exp","total":56376690560}},{"id":"a/odd","downloads":"many","gguf":{"architecture":null}},7,{"id":null}])";
    fake::pages[hub + list + "&search=free%20qwen%2F4"] = R"([{"id":"b/free","downloads":3,"gguf":{"architecture":"qwen4exp"}}])";
    fake::pages[hub + list + "&search=words"] = R"([{"id":"c/words","downloads":3,"gguf":{"architecture":"qwen4exp"}},{"id":"c/big-sister","gguf":{"architecture":"qwen4exp","total":176943899520}},{"id":"c/New-Qwen4-35B-A3B-GGUF","gguf":{"total":19105054720}}])";

    const std::string good = fake::gguf("qwen4exp", 3), other = fake::gguf("qwen4exp", 4), bad = fake::gguf("qwen4exp", 2, 192), plain = fake::gguf("llama", 2, 0);
    a_repository("b/free", { { "UD/Free-Q3-00001-of-00002.gguf", good }, { "UD/Free-Q3-00002-of-00002.gguf", fake::gguf("qwen4exp", 1, 0) }, { "Free-Q2.gguf", other },
                             { "Free-fewer.gguf", bad }, { "mmproj-F16.gguf", "x" }, { "engram/Free-ngram-Q8_0.gguf", "x" }, { "mtp-Free.gguf", "x" }, { "MTP/dflash-draft-Q8_0.gguf", "x" } });
    a_repository("a/small", { { "two-00001-of-00002.gguf", plain }, { "two-00002-of-00002.gguf", "the rest" }, { "wrong.gguf", plain }, { "one.gguf", plain } });
    fake::pages[hub + "/a/small/resolve/main/wrong.gguf"].back() ^= 1;

    double room = 100;
    // A queue somebody has been in: what makes no sense is left out.
    {
        std::ofstream(queue) << R"([7, {"file":5}, {"file":"/x/y.gguf","bytes":"12","done":-3,"state":7,"kind":null,"parts":[1,{"file":[]}],"dir":{}}])";
        Market broken;
        broken.start({ 11.4, queue, true, { models }, [](const std::string &) { return 1.0; } });
        broken.load_queue();
        until([&] { const auto d = broken.snapshot().downloads; return d.size() == 1 && d[0].state == DownloadState::failed; }, "a broken queue");
        broken.remove(0);
        fs::remove(queue);
    }
    const auto a_market = [&] {
        auto m = std::make_unique<Market>();
        m->start({ 11.4, queue, true, { models }, [&](const std::string & dir) { assert(dir == models); return room; } });
        return m;
    };
    auto market = a_market();

    // The first list: what to take if in doubt, then the popular ones, each once.
    std::string error;
    auto repos = market->find("", &error);
    assert(error.empty() && repos.size() == 4 && repos[0].id == "unsloth/Qwen4-35B-A3B-GGUF" && repos[0].downloads == 7 && repos[0].veyra);
    assert(repos[1].arch == "muse-glimmer" && repos[1].veyra && repos[2].id == "a/small" && !repos[2].veyra && repos[3].arch.empty());
    repos = market->find("free qwen/4", &error);
    assert(error.empty() && repos.size() == 1 && repos[0].veyra);
    assert(market->find("nothing", &error).empty() && error == "HTTP 404");
    error.clear();

    // The files of a repository, a split one once, and those that are no models not at all.
    auto files = market->files_of("a/small", &error);
    assert(error.empty() && files.size() == 3 && files[0].title() == "two" && files[0].parts.size() == 1 && files[0].all_bytes() == plain.size() + 8 && files[0].fits == -1);

    // On the screen the headers of a Qwen4 are read by themselves.
    market->search("free qwen/4");
    until([&] { return !market->snapshot().busy && market->snapshot().repos.size() == 1; }, "the search");
    market->open_repo(0);
    until([&] {
        const auto v = market->snapshot();
        return !v.busy && v.repos[0].files.size() == 3 && std::none_of(v.repos[0].files.begin(), v.repos[0].files.end(), [](const MarketFile & f) { return f.checking || f.fits == -1; });
    }, "the headers");
    auto view = market->snapshot();
    assert(view.table_bytes == 21760487616);
    const auto find = [&](const char * title) {
        for (size_t i = 0; i < view.repos[0].files.size(); i++) if (view.repos[0].files[i].title() == title) return (int) i;
        assert(!title);
        return -1;
    };
    const MarketFile & q3 = view.repos[0].files[(size_t) find("Free-Q3")], & fewer = view.repos[0].files[(size_t) find("Free-fewer")];
    assert(q3.fits == 1 && q3.kind == Kind::model && q3.all_bytes() == good.size() && q3.plan.find("context") != std::string::npos);
    assert(q3.speed > 0 && fewer.speed == 0 && fewer.fits == -2 && fewer.plan.find("192 experts") != std::string::npos);

    // The vocabulary comes once for all the files that have the same one, and what a header said is kept. The first file
    // is the fastest, and an adapter is none.
    {
        const uint32_t words = 90000;
        const std::string a = fake::gguf("qwen4exp", 2, 256, 18, words), b = fake::gguf("qwen4exp", 3, 256, 18, words),
                          c = fake::gguf("qwen4exp", 4, 256, 18, words, 80000);
        a_repository("c/words", { { "D.gguf", a }, { "C-IQ3_S.gguf", c }, { "A-Q2_K.gguf", a }, { "B-BF16.gguf", b }, { "A-LoRA-F16.gguf", std::string(1000, 'x') } });
        const uint64_t vocabulary = (uint64_t) words * (8 + 9 + 4);
        auto second = a_market();
        second->search("words");
        until([&] { return !second->snapshot().busy && second->snapshot().repos.size() == 3; }, "the search for words");
        assert(second->snapshot().repos[0].veyra && !second->snapshot().repos[1].veyra && second->snapshot().repos[2].veyra);
        const auto open = [&] {
            const uint64_t before = fake::sent;
            second->open_repo(0);
            until([&] {
                const auto v = second->snapshot();
                return !v.busy && v.repos[0].files.size() == 4 && std::all_of(v.repos[0].files.begin(), v.repos[0].files.end(), [](const MarketFile & f) { return f.fits == 1 && !f.checking; });
            }, "the headers with words");
            return fake::sent - before;
        };
        // A, B and D share one, C has another one, and what was wrong with the first guess for it is thrown away.
        const uint64_t first = open();
        std::string order;
        const auto listed = second->snapshot();
        for (const auto & f : listed.repos[0].files) order += f.title(), assert(f.kind == Kind::model && f.speed > 0);
        assert(order == "A-Q2_KB-BF16C-IQ3_SD");
        if (first >= 3 * vocabulary) printf("market: %llu bytes for the headers, the vocabulary has %llu\n", (unsigned long long) first, (unsigned long long) vocabulary);
        assert(first > 2 * vocabulary && first < 3 * vocabulary && open() < 5000);
        // A computer that asks for the list gets the same in one answer, from a console that knows nothing yet.
        fake::pages[hub + "/api/models/c/words?expand%5B%5D=gguf"] = R"({"id":"c/words","gguf":{"architecture":"qwen4exp"}})";
        auto third = a_market();
        const auto told = third->files_with_speed("c/words", &error);
        assert(error.empty() && told.size() == 4 && std::all_of(told.begin(), told.end(), [](const MarketFile & f) { return f.speed > 0 && f.fits == 1; }));
        assert(third->files_with_speed("a/small", &error).size() == 3 && error.empty());
        assert(third->files_with_speed("a/typo", &error).empty() && error.find("no public repository") != std::string::npos);
        error.clear();
    }

    // No room for the model and the n-grams it brings along: nothing starts.
    MarketJob job;
    assert(market->job(0, find("Free-Q3"), models, &job) && !market->job(0, 9, models, &job) && job.sha256.size() == 64);
    room = 20;
    assert(!market->enqueue(job) && market->snapshot().note.find("Not enough space") == 0 && market->snapshot().downloads.empty());
    room = 100;
    // A model and its n-grams. The table is not on this server, so its download fails, and says so.
    assert(market->enqueue(job) && !market->enqueue(job) && market->snapshot().note.find("in Downloads already") != std::string::npos);
    until([&] { const auto d = market->snapshot().downloads; return d.size() == 2 && d[1].state == DownloadState::failed; }, "the model and its table");
    view = market->snapshot();
    assert(view.downloads[0].state == DownloadState::done && view.saved == 1 && view.downloads[0].name() == "Free-Q3" && view.downloads[0].done == good.size());
    assert(view.downloads[1].kind == Kind::table && view.downloads[1].note.find("404") != std::string::npos);
    const std::string pack = models + "/Free-Q3/model.gguf";
    assert(is_pack(pack) && find_models({ models }) == std::vector<std::string>{ pack } && read_model_info(pack).ok);
    const std::string parts = read(models + "/Free-Q3/part-000");
    // The failed one tries again when asked, and leaves nothing when it is removed.
    market->resume(1);
    until([&] { return market->snapshot().downloads[1].state == DownloadState::failed; }, "the table again");
    market->remove(1);
    market->remove(0);
    assert(market->snapshot().downloads.empty() && is_pack(pack) && !fs::exists(models + "/Qwen4-35B-A3B-ngram-Q8_0"));

    // With a table on the drive only the model comes.
    fs::create_directories(models + "/Some-ngram");
    std::ofstream(models + "/Some-ngram/part-000") << "x";

    // Paused in the middle, by an app that closes, and carried on by the next one.
    fake::stall_at = other.size() * 2 / 3;
    assert(market->enqueue({ "b/free", "Free-Q2.gguf", sha256(other), models, other.size(), Kind::unknown, {} }));
    until([&] { return market->snapshot().downloads[0].state == DownloadState::retrying; }, "the lost connection");
    view = market->snapshot();
    assert(view.downloads.size() == 1 && view.downloads[0].note.find("the connection was lost") != std::string::npos && find_models({ models }).size() == 1);
    market->pause(0);
    until([&] { return market->snapshot().downloads[0].state == DownloadState::paused; }, "the pause");
    const uint64_t kept = market->snapshot().downloads[0].resume;
    assert(kept > other.size() / 2 && kept <= fake::stall_at);
    std::string saved = read(queue);
    saved.replace(saved.find("\"paused\""), 8, "\"running\"");  // as if the app had been closed while it ran
    std::ofstream(queue) << saved;
    fake::stall_at = UINT64_MAX;
    auto next = a_market();
    next->load_queue();
    until([&] { const auto d = next->snapshot().downloads; return d.size() == 1 && d[0].state == DownloadState::done; }, "the rest");
    assert(is_pack(models + "/Free-Q2/model.gguf") && next->snapshot().saved == 1);

    // Other makers call their variants like the original. The repository's words tell them apart, then the maker's name.
    const std::string changed = fake::gguf("qwen4exp", 4, 256, 16), again = fake::gguf("qwen4exp", 5);
    a_repository("c/Free-GGUF", { { "Free-Q3.gguf", changed } });
    a_repository("d/Free-Uncensored-GGUF", { { "Free-Q3.gguf", changed } });
    a_repository("e/free-uncensored", { { "Free-Q3.gguf", again }, { "Free-Uncensored-Q3.gguf", again } });
    const auto bring = [&](const char * repo, const char * file, const std::string & data) { return next->enqueue({ repo, file, sha256(data), models, data.size(), Kind::unknown, {} }); };
    assert(!bring("b/free", "Free-Q2.gguf", other) && next->snapshot().note == "Free-Q2 is in the library already");
    assert(bring("c/Free-GGUF", "Free-Q3.gguf", changed) && bring("d/Free-Uncensored-GGUF", "Free-Q3.gguf", changed) && bring("e/free-uncensored", "Free-Q3.gguf", again));
    until([&] { return next->snapshot().saved == 4; }, "three variants with one name");
    for (const char * name : { "Free-Q3-c", "Free-Q3-Uncensored", "Free-Q3-uncensored" }) assert(is_pack(models + "/" + name + "/model.gguf"));
    assert(read(models + "/Free-Q3-c/origin.txt") == "c/Free-GGUF/Free-Q3.gguf\n" + sha256(changed) + "\n");
    assert(!bring("c/Free-GGUF", "Free-Q3.gguf", changed) && !bring("d/Free-Uncensored-GGUF", "Free-Q3.gguf", changed));
    for (const char * name : { "Free-Q3-c", "Free-Q3-Uncensored", "Free-Q3-uncensored" }) fs::remove_all(models + "/" + name);

    // The same model from a file on the drive becomes the same pack.
    const std::string local = (place / "Free-Q3.gguf").string();
    fs::rename(models + "/Free-Q3", place / "first");
    std::ofstream(local, std::ios::binary) << good;
    assert(read_model_info(local).whole() && next->enqueue({ "", local, "", models, good.size(), Kind::unknown, {} }));
    until([&] { return next->snapshot().saved == 5; }, "taking a file apart");
    assert(read(models + "/Free-Q3/part-000") == parts && read(pack) == read(place / "first" / "model.gguf") && next->snapshot().note.find("not needed any more") != std::string::npos);
    std::ofstream(local, std::ios::binary) << plain;
    assert(next->enqueue({ "", local, "", (std::string) models, plain.size(), Kind::unknown, {} }));
    until([&] { return next->snapshot().downloads.back().state == DownloadState::failed; }, "a file that is no Qwen4");
    assert(next->snapshot().downloads.back().note.find("nothing to take apart") != std::string::npos);

    // An ordinary model in two parts, one with a wrong byte, and one that is cancelled.
    error.clear();
    files = next->files_of("a/small", &error);
    for (const auto & f : files) {
        assert(next->enqueue({ "a/small", f.name, f.sha256, models, f.bytes, f.kind, f.parts }));
    }
    until([&] { return next->snapshot().saved == 8; }, "ordinary files");
    until([&] { const auto v = next->snapshot(); return std::none_of(v.downloads.begin(), v.downloads.end(), [](const Download & d) { return d.state == DownloadState::queued || d.state == DownloadState::running; }); }, "the queue");
    assert(read(models + "/two-small-00001-of-00002.gguf") == plain && read(models + "/two-small-00002-of-00002.gguf") == "the rest" && read(models + "/one-small.gguf") == plain);
    assert(!fs::exists(models + "/wrong-small.gguf") && read_model_info(models + "/two-small-00001-of-00002.gguf").file_bytes == plain.size() + 8);
    view = next->snapshot();
    const auto wrong = std::find_if(view.downloads.begin(), view.downloads.end(), [](const Download & d) { return d.file == "wrong.gguf"; });
    assert(wrong != view.downloads.end() && wrong->state == DownloadState::failed && wrong->note.find("checksum") != std::string::npos && wrong->resume == 0);
    fs::remove(models + "/two-small-00002-of-00002.gguf");
    assert(!read_model_info(models + "/two-small-00001-of-00002.gguf").ok);
    fake::stall_at = 100;
    fs::remove(models + "/one-small.gguf");
    assert(next->enqueue({ "a/small", "one.gguf", "", models, plain.size(), Kind::file, {} }));
    const int last = (int) next->snapshot().downloads.size() - 1;
    until([&] { return next->snapshot().downloads.back().state == DownloadState::retrying; }, "a download that hangs");
    next->remove(last);
    until([&] { return (int) next->snapshot().downloads.size() == last; }, "the cancelled one");
    for (const auto & e : fs::directory_iterator(models)) {
        assert(e.path().string().find("one-small.gguf") == std::string::npos);
    }
    // Queues of 1.1 are understood, but what they had begun starts anew.
    std::ofstream(queue) << R"([{"repo":"a/small","file":"one.gguf","sha256":"","dir":")" + models + R"(","bytes":)" + std::to_string(plain.size()) + R"(,"state":"paused","note":"","resume":77}])";
    auto old = a_market();
    old->load_queue();
    view = old->snapshot();
    assert(view.downloads.size() == 1 && view.downloads[0].kind == Kind::unknown && view.downloads[0].resume == 0 && view.downloads[0].state == DownloadState::paused);

    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the threads are detached
    fs::remove_all(place);
    std::puts("market: OK");
}
