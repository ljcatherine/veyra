// Veyra on the PS5: the engine on the console's GPU, a server for the network, and the screen on the TV.
//
// A title gets the console's direct memory (12 GiB) where a payload gets none, and RADV turns it into Vulkan device
// memory. Veyra packs run on Veyra's own engine (engine/), any other GGUF on llama.cpp; both answer on port 8081, on a
// thread of this process. The main thread draws the screen, reads the controller and plays the sounds; everything slow
// at the start happens on a thread beside the first pictures.
//
// The title Veyra Engine is this same program with the file engine-only beside it. It opens no screen, sound or controller,
// so that their memory and time go to the engine; everything else is the same, and the control API does what the screen did.
//
// Everything lives in /data/veyra: models/, conversations/, settings.json, api-key, app.log (the app and its engine's
// output), engine.log (messages of the engine). app-args.txt, one argument per line, overrides the planner.
// NexusAI's and PS5LM Plus's models in /data/PS5LM/models are listed too, and never changed.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pthread.h>
#include <fcntl.h>
#include <dirent.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <vulkan/vulkan_core.h>

#include <GL/glcorearb.h>

#include "chat.hpp"
#include "control.hpp"
#include "fetch.hpp"
#include "manage.hpp"
#include "market.hpp"
#include "display.hpp"
#include "ggml-backend.h"
#include "model_plan.hpp"
#include "pc_requests.hpp"
#include "probes.hpp"
#include "random.hpp"
#include "screen/app_ui.hpp"
#include "settings.hpp"
#include "stats.hpp"
#include "updates.hpp"
#include "version.hpp"
#include "writer.hpp"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>

#include "audio/mixer.hpp"
#include "core/input.hpp"
#include "core/save_file.hpp"
#include "gfx/renderer.hpp"
#include "platform/ps5/audio_out.hpp"
#include "platform/ps5/pad.hpp"
#include "platform/ps5/system.hpp"
#include "ui/fonts.hpp"

#include "../../engine/src/vy_status.h"
extern "C" {
#include "../../engine/src/vy_files.h"
}

int  llama_server(int argc, char ** argv);
void llama_server_terminate();
extern "C" int vy_engine_job(int argc, char ** argv);  // Veyra's own engine, linked in as one object with only this and vy_status.h global
extern "C" [[noreturn]] void vy_exit(int code);        // where the engine's fatal errors end, on any of its threads

// ---- Vulkan without a loader ----------------------------------------------------
// RADV is linked in whole, and ggml-vulkan's dispatcher starts from
// vkGetInstanceProcAddr, which the ICD entry point answers for every command.
// The few commands ggml calls by name go to Mesa's common implementations,
// which dispatch through the object's own table.
extern "C" PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char * name);
extern "C" PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char * name) {
    return vk_icdGetInstanceProcAddr(instance, name);
}
extern "C" PFN_vkVoidFunction vk_common_GetDeviceProcAddr(VkDevice device, const char * name);
extern "C" void vk_common_GetPhysicalDeviceFeatures2(VkPhysicalDevice dev, VkPhysicalDeviceFeatures2 * features);
extern "C" void vk_common_CmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n,
                                        const VkBufferCopy * regions);
extern "C" PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice device, const char * name) {
    return vk_common_GetDeviceProcAddr(device, name);
}
extern "C" void vkGetPhysicalDeviceFeatures2(VkPhysicalDevice dev, VkPhysicalDeviceFeatures2 * features) {
    vk_common_GetPhysicalDeviceFeatures2(dev, features);
}
extern "C" void vkCmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n,
                                const VkBufferCopy * regions) {
    vk_common_CmdCopyBuffer(cmd, src, dst, n, regions);
}

extern "C" {
int sceSystemServiceHideSplashScreen(void);
int sceKernelSendNotificationRequest(uint32_t device, void * request, size_t size, int blocking);
int sceKernelUsleep(uint32_t microseconds);
int sceSystemServiceLoadExec(const char * path, const char * const * args);
}

namespace {

using namespace veyra;

// The file tools only: a title cannot start processes (no shell command).
constexpr const char * kTools       = "read_file,write_file,edit_file,file_glob_search,grep_search,get_info";
constexpr const char * kAssets      = "/app0/assets";
constexpr int          kPort        = 8081;

// The app's folder: /data/veyra once the HEN opens /data to the title, else
// its own /download0 (a 256 MiB image: room for the state, not for models).
std::string kDir, kLog, kArgs, kChoice, kLast, kSettings, kScratch, kEngineLog, kModels, kTexts;
std::vector<std::string> kModelDirs;
const std::string kStorageModels = "/download0/veyra/models";
// "app" once the user chose to go on without the HEN (the startup prompt).
constexpr const char * kStorageChoice = "/download0/veyra/storage.txt";
std::vector<std::string> read_lines(const char * path);

void set_dir(const std::string & dir) {
    kDir      = dir;
    kLog      = dir + "/app.log";
    kArgs     = dir + "/app-args.txt";
    kChoice   = dir + "/model.txt";
    kLast     = dir + "/last-model.txt";
    kSettings = dir + "/settings.json";
    kScratch  = dir + "/scratch";
    kTexts    = dir + "/texts";
    kEngineLog = dir + "/engine.log";
    kModels   = dir + "/models";
    // /app0/models is the title's own folder (/data/homebrew/<title>/models
    // over FTP): a sandboxed title reads it without any HEN.
    // The PS5LM folders are where NexusAI and PS5LM Plus keep theirs.
    kModelDirs = { kModels, "/app0/models" };
    for (const char * drive : { "/mnt/ext0", "/mnt/usb0", "/mnt/usb1" }) {
        for (const char * folder : { "/veyra/models", "/PS5LM/models" }) {
            kModelDirs.push_back(std::string(drive) + folder);
        }
    }
    kModelDirs.insert(kModelDirs.end(), { "/data/PS5LM/models", "/mnt/usb0", "/mnt/usb1" });
    if (kModels != kStorageModels) {
        kModelDirs.push_back(kStorageModels);  // downloaded there before the HEN opened /data
    }
}

// A field of /app0/sce_sys/param.json, crudely: the title's own file, one
// field a line.
std::string param_field(const std::string & key) {
    for (const auto & line : read_lines("/app0/sce_sys/param.json")) {
        const size_t at = line.find("\"" + key + "\"");
        if (at == std::string::npos) {
            continue;
        }
        std::string v = line.substr(line.find(':', at) + 1);
        std::erase_if(v, [](char c) { return c == ' ' || c == '"' || c == ','; });
        return v;
    }
    return {};
}

// The last lines of a log, up to about 64 KiB of it, oldest first.
std::vector<std::string> tail_lines(const char * path) {
    std::vector<std::string> lines;
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        return lines;
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    const long from = std::max(0L, size - 65536L);
    std::fseek(f, from, SEEK_SET);
    std::string text((size_t) (size - from), '\0');
    text.resize(std::fread(text.data(), 1, text.size(), f));
    std::fclose(f);
    size_t start = from > 0 ? text.find('\n') + 1 : 0;  // the first line is cut
    for (size_t end; start < text.size() && (end = text.find('\n', start)) != std::string::npos; start = end + 1) {
        lines.emplace_back(text, start, end - start);
    }
    return lines;
}

// Bytes under a folder, or 0.
uint64_t folder_bytes(const char * path) {
    std::error_code ec;
    uint64_t total = 0;
    for (auto it = std::filesystem::recursive_directory_iterator(path, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec)) {
            total += it->file_size(ec);
        }
    }
    return total;
}

// A system notification on the TV.
void notify(const char * text) {
    struct {
        uint8_t reserved[45];
        char    message[3075];
    } request = {};
    std::snprintf(request.message, sizeof(request.message), "%s", text);
    sceKernelSendNotificationRequest(0, &request, sizeof(request), 0);
}

// A title sees only its own /app0 and /download0; /data has to be opened to
// it. On the console this was built on (13.00), ShadowMountPlus
// v1.7-beta5fix1 mounts /data and /mnt/usb0 into the title's sandbox before
// it starts, HEN or not ("[FAKELIB] directory mounted" in its debug.log).
// OnionHEN opens it on request: {"PID":n} in /download0/etahen_jailbreak, for
// a title on its allowlist (#16); etaHEN's request allowlist is fixed,
// without Veyra. Every process asks, since the restart for a model
// (LoadExec) starts a new one, sandboxed again. Open means the models folder
// lists, which the scan needs: ShadowMountPlus can mount /data so that files
// open but folders do not list.
bool data_open() {
    mkdir("/data/veyra", 0777);
    mkdir("/data/veyra/models", 0777);
    DIR * d = opendir("/data/veyra/models");
    if (!d) {
        return false;
    }
    closedir(d);
    const int fd = open("/data/veyra/.probe", O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd < 0) {
        return false;
    }
    const bool ok = write(fd, "1", 1) == 1;
    close(fd);
    unlink("/data/veyra/.probe");
    return ok;
}

// The firmware, "13.00", from kern.sdk_version (0x13000000 there), or empty.
// sceKernelGetSystemSwVersion is no use for it: 13.590.001 on 13.00.
std::string firmware() {
    uint32_t v = 0;
    size_t   n = sizeof(v);
    if (sysctlbyname("kern.sdk_version", &v, &n, nullptr, 0) != 0 || v == 0) {
        return {};
    }
    char text[16];
    std::snprintf(text, sizeof(text), "%x.%02x", v >> 24, (v >> 16) & 0xff);
    return text;
}

// How /data ended up, for the log. A refusal is remembered in /download0:
// the next starts (one per model change) still ask, but wait 2 s, not 10.
std::string open_data() {
    constexpr const char * kRefused = "/download0/veyra/data-closed";
    if (access("/data/veyra/sandbox-test", F_OK) != 0 && data_open()) {
        unlink(kRefused);
        return "open";
    }
    const int err = errno;
    const bool again = access(kRefused, F_OK) == 0;
    // ponytail: a flag file to walk the sandboxed route on a console whose HEN opens /data
    const bool test = access("/data/veyra/sandbox-test", F_OK) == 0;
    std::ofstream("/download0/etahen_jailbreak.tmp") << "{\"PID\":" << getpid() << "}\n";
    rename("/download0/etahen_jailbreak.tmp", "/download0/etahen_jailbreak");
    for (int i = 1; i <= (again ? 8 : 40); i++) {  // OnionHEN answered in about 3 s (#16)
        sceKernelUsleep(250000);
        if (!test && data_open()) {
            unlink(kRefused);
            return "opened by the HEN after " + std::to_string(i / 4.0).substr(0, 4) + " s";
        }
    }
    mkdir("/download0/veyra", 0777);
    std::ofstream(kRefused) << "1\n";
    return std::string("closed (") + strerror(err) + "), the HEN did not open it";
}

// The last `bytes` of a file, from a line start, or empty.
std::string file_tail(const std::string & path, long bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return {};
    }
    const long size = (long) in.tellg();
    const long from = std::max(0L, size - bytes);
    in.seekg(from);
    std::string text((size_t) (size - from), '\0');
    in.read(text.data(), (std::streamsize) text.size());
    return from > 0 && text.find('\n') != std::string::npos ? text.substr(text.find('\n') + 1) : text;
}

// The kernel log for debug reports, while Settings allows it. klogsrv (port
// 3232) sends no backlog, only what comes after a client connects, and the
// same lines to every client (two PC captures beside the app matched line
// for line), so a thread keeps a connection from launch and holds the last
// 1 MiB. Its limits: 1.5 MiB of memory at most, one recv a second when
// quiet, a reconnect every 5 s when klogsrv is gone, and a failure stops it
// rather than the app.
// ponytail: 1 MiB holds a few hours of an idle console; raise it if crashes scroll off
struct KlogTail {
    std::atomic<bool> on{ false };
    std::atomic<int>  generation{ 0 };  // a thread left from an off-and-on again stops
    std::mutex        mutex;
    std::string       text;
    std::string       since;  // when collecting began

    void enable(bool want) {
        if (want && !on.exchange(true)) {
            const int g = ++generation;
            std::thread([this, g] { run(g); }).detach();
        } else if (!want) {
            on = false;
        }
    }

    std::pair<std::string, std::string> take() {
        std::lock_guard<std::mutex> lock(mutex);
        return { since, text };
    }

    void run(int g) {
        const auto live = [&] { return on && generation == g; };
        {
            char t[32];
            const time_t now = time(nullptr);
            std::strftime(t, sizeof(t), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
            std::lock_guard<std::mutex> lock(mutex);
            since = t;
        }
        while (live()) {
            const int fd = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in to = {};
            to.sin_len = sizeof(to);
            to.sin_family = AF_INET;
            to.sin_port = htons(3232);
            to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (fd >= 0 && connect(fd, (sockaddr *) &to, sizeof(to)) == 0) {
                timeval tv = { 1, 0 };
                setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                char buf[16384];
                while (live()) {
                    const ssize_t n = recv(fd, buf, sizeof(buf), 0);
                    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                        break;  // klogsrv went away: try again below
                    }
                    if (n > 0) {
                        std::lock_guard<std::mutex> lock(mutex);
                        try {
                            text.append(buf, (size_t) n);
                            // Trimmed at 1.5 MiB back to the last 1 MiB, from a line start.
                            if (text.size() > (3u << 19)) {
                                const size_t cut = text.size() - (1u << 20);
                                const size_t nl = text.find('\n', cut);
                                text.erase(0, nl == std::string::npos ? cut : nl + 1);
                            }
                        } catch (const std::exception &) {
                            text.clear();
                            on = false;  // out of memory: no kernel log rather than no app
                        }
                    }
                }
            }
            if (fd >= 0) {
                close(fd);
            }
            for (int i = 0; i < 10 && live(); i++) {
                sceKernelUsleep(500000);
            }
        }
    }
} g_klog;

// A debug report: one text file with what a bug report needs, in the app's
// folder under debug/, for attaching to an issue (Settings > App > Debug
// report, or a debug-report request file from the PC). Returns its path, or
// empty. The logs hold no prompts; settings and downloads hold no tokens.
std::string write_debug_report(const Live & live, const std::string & data, bool kernel_log) {
    char stamp[32];
    const time_t now = time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", std::localtime(&now));
    const std::string dir = kDir + "/debug";
    mkdir(dir.c_str(), 0777);
    const std::string path = dir + "/veyra-debug-" + stamp + ".txt";
    std::ofstream out(path);
    if (!out) {
        return {};
    }
    const auto section = [&](const char * name) { out << "\n===== " << name << " =====\n"; };
    out << "Veyra debug report, " << stamp << "\n"
        << "\nBefore sharing it: it holds the app's logs and settings, the models and drives it sees, the end of\n"
           "ShadowMountPlus's log (which lists the games and images it mounts), OnionHEN's app allowlist, and\n"
           "with Settings > App > Kernel log in reports on, the kernel log (other apps and services, and it\n"
           "can show network addresses and account IDs). No prompts or tokens. Read it, or ask an LLM to\n"
           "point out anything personal, and remove what you would rather not post.\n";
    section("app");
    out << "version " VEYRA_APP_VERSION "\ntitle " << param_field("titleId") << ", content " << param_field("contentId")
        << ", downloadDataSize " << param_field("downloadDataSize") << " MiB\n";
    {
        uint32_t sdk = 0;
        size_t   n = sizeof(sdk);
        sysctlbyname("kern.sdk_version", &sdk, &n, nullptr, 0);
        char raw[16];
        std::snprintf(raw, sizeof(raw), "0x%08x", sdk);
        out << "firmware " << firmware() << " (kern.sdk_version " << raw << ")\n";
    }
    const auto choice = read_lines(kStorageChoice);
    out << "/data " << data << "\napp folder " << kDir << ", storage choice "
        << (choice.empty() ? "none" : choice[0]) << ", sandbox-test " << (access("/data/veyra/sandbox-test", F_OK) == 0 ? "on" : "off")
        << "\n";
    {
        int64_t at = 0;
        size_t  avail = 0;
        const int64_t pool = sceKernelGetDirectMemorySize();
        sceKernelAvailableDirectMemorySize(0, pool, 2 * 1024 * 1024, &at, &avail);
        char m[96];
        std::snprintf(m, sizeof(m), "memory: pool %.2f GiB, free %.2f GiB\n", pool / 1073741824.0, avail / 1073741824.0);
        out << m;
    }
    section("payloads (listening on this console)");
    for (const auto & [port, name] : { std::pair{ 2121, "ftpsrv" }, { 3232, "klogsrv" }, { 9021, "elfldr" },
                                       { 9100, "ps5-exporter" }, { kPort, "the server" } }) {
        out << port << " " << name << ": " << (port_open(port) ? "open" : "closed") << "\n";
    }
    section("server");
    const char * states[] = { "loading", "ready", "generating", "failed", "no model" };
    out << "state " << states[(int) live.state] << ", model " << (live.model_label.empty() ? "none" : live.model_label)
        << ", engine " << (live.engine.empty() ? "none" : live.engine) << "\n";
    for (const auto & a : live.args) {
        out << "  " << a << "\n";
    }
    section("drives");
    for (const auto & d : live.drives) {
        char t[64];
        std::snprintf(t, sizeof(t), "%.1f of %.1f GiB free", d.free, d.total);
        out << d.name << ", " << d.models << ": " << (d.total > 0 ? t : "space unknown") << "\n";
    }
    section("models");
    for (const auto & m : live.models) {
        out << m.file << " (" << m.drive << "): " << (m.fits ? m.plan : "does not fit") << "\n";
    }
    const auto file = [&](const char * name, const std::string & p, long bytes) {
        section(name);
        const std::string text = file_tail(p, bytes);
        out << (text.empty() ? "(missing or unreadable)\n" : text);
    };
    file("settings.json", kSettings, 16384);
    file("downloads.json", kDir + "/downloads.json", 16384);
    file("app.log (the end)", kLog, 262144);
    file("engine.log (the end)", kEngineLog, 262144);
    // What opens /data on homebrew, when this title can read it.
    file("ShadowMountPlus debug.log (the end)", "/data/shadowmount/debug.log", 32768);
    section("kernel log (klogsrv)");
    if (!kernel_log) {
        out << "not included: Settings > App > Kernel log in reports is off\n";
    } else {
        const auto [since, text] = g_klog.take();
        out << "collected since " << since << (port_open(3232) ? "" : "; klogsrv is not running now (port 3232)")
            << "\n" << (text.empty() ? "(nothing came)\n" : text);
    }
    section("OnionHEN app_jailbreak");
    bool in = false;
    for (const auto & line : read_lines("/data/OnionHEN/config.ini")) {
        if (!line.empty() && line[0] == '[') {
            in = line == "[app_jailbreak]";
        } else if (in) {
            out << line << "\n";
        }
    }
    out.close();
    return out ? path : std::string();
}

// The screen as a 24-bit BMP (glReadPixels of the TV's framebuffer), for
// checking the screen from the PC.
bool save_screen(const char * path, int width, int height) {
    std::vector<unsigned char> pixels((size_t) width * height * 4);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    const uint32_t row = ((uint32_t) width * 3 + 3) & ~3u;
    const uint32_t size = 54 + row * (uint32_t) height;
    unsigned char header[54] = { 'B', 'M' };
    auto put = [&](int at, uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            header[at + i] = (unsigned char) (v >> (8 * i));
        }
    };
    put(2, size);
    put(10, 54);
    put(14, 40);
    put(18, (uint32_t) width);
    put(22, (uint32_t) height);
    header[26] = 1;
    header[28] = 24;
    put(34, size - 54);
    FILE * f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }
    bool ok = std::fwrite(header, 1, sizeof(header), f) == sizeof(header);
    std::vector<unsigned char> line(row);
    for (int y = 0; ok && y < height; ++y) {
        const unsigned char * in = pixels.data() + (size_t) y * width * 4;
        for (int x = 0; x < width; ++x) {
            line[(size_t) x * 3 + 0] = in[x * 4 + 2];
            line[(size_t) x * 3 + 1] = in[x * 4 + 1];
            line[(size_t) x * 3 + 2] = in[x * 4 + 0];
        }
        ok = std::fwrite(line.data(), 1, row, f) == row;
    }
    std::fclose(f);
    return ok;
}

// Where the memory is: the pool's free part, the CPU heap, and what ggml
// says about each device (its GPU figure wraps once the unified heap is
// over-committed; the raw numbers still show a change).
void log_memory(const char * when) {
    int64_t at = 0;
    size_t  avail = 0;
    const int64_t pool = sceKernelGetDirectMemorySize();
    sceKernelAvailableDirectMemorySize(0, pool, 2 * 1024 * 1024, &at, &avail);
    struct ps5_heap_stats heap = {};
    ps5_heap_stats(&heap);
    std::printf("veyra: memory %s: pool free %.2f GiB, cpu heap %.2f GiB (peak %.2f)", when, avail / 1073741824.0,
                heap.mapped_bytes / 1073741824.0, heap.peak_bytes / 1073741824.0);
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_dev_get(i), &free, &total);
        std::printf(", %s free %zu total %zu", ggml_backend_dev_name(ggml_backend_dev_get(i)), free, total);
    }
    std::printf("\n");
}

std::vector<std::string> read_lines(const char * path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty() && line[0] != '#') {
            out.push_back(line);
        }
    }
    return out;
}

// Free GiB on the drive whose models folder is `dir`, or -1 when unknown.
double free_gib(const std::string & dir) {
    for (const auto & d : mounted_drives()) {
        if (d.models == dir && d.total > 0) {
            return d.free;
        }
    }
    return -1;
}

// Whether a model lies in a folder that is Veyra's: only there it deletes one.
bool own_folder(const std::string & file) {
    const std::string folder = file.substr(0, file.find_last_of('/') + 1);
    return folder.rfind(kModels + "/", 0) == 0 || folder.rfind(kStorageModels + "/", 0) == 0 ||
           (folder.rfind("/mnt/", 0) == 0 && folder.find("/veyra/models/") != std::string::npos);
}

// Deletes a model's file or files, or the folder of one that was taken apart. False if it is not Veyra's to delete.
bool delete_model(const std::string & file) {
    if (!own_folder(file)) {
        return false;
    }
    std::error_code ec;
    if (is_pack(file)) {
        std::filesystem::remove_all(file.substr(0, file.find_last_of('/')), ec);
        return !ec;
    }
    bool ok = std::filesystem::remove(file, ec);
    if (const size_t at = file.rfind("-00001-of-"); at != std::string::npos) {
        const int parts = std::atoi(file.c_str() + at + 10);
        for (int i = 2; ok && i <= parts; i++) {
            char part[32];
            std::snprintf(part, sizeof(part), "-%05d-of-%05d.gguf", i, parts);
            std::filesystem::remove(file.substr(0, at) + part, ec);
        }
    }
    return ok;
}

// The key of the server, made on the first start: five groups of four, to be typed once on a computer. 100 random bits.
std::string server_key() {
    const std::string path = kDir + "/api-key";
    if (const auto known = read_lines(path.c_str()); !known.empty() && known[0].size() >= 16) {
        return known[0];
    }
    unsigned char random[20];
    if (!random_bytes(random, sizeof(random))) {
        std::printf("veyra: the processor gives no random numbers, so there is no key\n");
        return {};
    }
    std::string key;
    for (int i = 0; i < 20; i++) {
        if (i && i % 4 == 0) {
            key += '-';
        }
        key += "abcdefghjkmnpqrstuvwxyz23456789x"[random[i] & 31];
    }
    std::ofstream out(path);
    out << key << "\n";
    out.close();
    chmod(path.c_str(), 0600);
    std::printf("veyra: made a key for the server%s\n", out ? "" : ", but could not save it");
    return key;
}

// ---- the server thread ------------------------------------------------------------

std::atomic<int> g_server_rc{ -1 };   // the engine's exit code once it returns; -1 while it runs
std::atomic<bool> g_forgetting{ false };  // the kept texts are being deleted: the engine must not end now
std::vector<std::string> g_server_args;

// Veyra's own engine, on a thread of this process.
void * run_veyra(void *) {
    std::vector<char *> argv;
    argv.push_back(const_cast<char *>("veyrad"));
    for (auto & a : g_server_args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    const int rc = vy_engine_job((int) argv.size() - 1, argv.data());
    std::printf("veyra: the engine returned %d\n", rc);
    std::fflush(nullptr);
    g_server_rc = rc == 0 ? 0 : 1;
    return nullptr;
}

void * run_server(void *) {
    std::vector<char *> argv;
    argv.push_back(const_cast<char *>("llama-server"));
    for (auto & a : g_server_args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    int rc = 1;
    try {
        rc = llama_server((int) argv.size() - 1, argv.data());
    } catch (const std::exception & e) {
        std::printf("veyra: exception: %s\n", e.what());
    } catch (...) {
        std::printf("veyra: unknown exception\n");
    }
    std::printf("veyra: llama_server returned %d\n", rc);
    std::fflush(nullptr);
    g_server_rc = rc == 0 ? 0 : 1;
    return nullptr;
}

// ---- models -------------------------------------------------------------------------

struct Models {
    double                 budget_gib = 0;   // GPU memory free before any model
    std::vector<ModelRow>  rows;
    std::string            running;          // path of the model the engine has
    pthread_t              server{};
    bool                   server_started = false;
    bool                   server_own = false;  // it is Veyra's engine, not llama.cpp
    bool                   server_texts = false;  // which has the folder of kept texts open
    bool                   stopping = false;
    double                 stop_seen = 0;  // when it was asked to end, or last seen saving a text
    Settings               settings;

    // plan_rows() on its own thread, for a settings change: the screen shows it
    // working instead of freezing while every header is read.
    std::mutex             scan_mutex;
    std::vector<ModelRow>  scanned;
    std::atomic<int>       scan_state{ 0 };  // 0 idle, 1 running, 2 done
    bool                   scan_again = false;
    bool                   scan_shown = true;  // the screen says it is working

    void rescan(StatsCollector & stats, bool shown = true) {
        scan_shown = shown;
        if (scan_state != 0) {
            scan_again = true;  // the running one read the old settings
            return;
        }
        scan_state = 1;
        std::thread([this, s = settings, b = budget_gib, r = running] {
            std::vector<ModelRow> out = plan_rows(s, b, r);
            std::lock_guard<std::mutex> lock(scan_mutex);
            scanned = std::move(out);
            scan_state = 2;
        }).detach();
        (void) stats;
    }

    // Takes a finished rescan; true while one is still running.
    bool poll_rescan(StatsCollector & stats) {
        if (scan_state == 2) {
            {
                std::lock_guard<std::mutex> lock(scan_mutex);
                rows = std::move(scanned);
            }
            scan_state = 0;
            publish(stats);
            if (scan_again) {
                scan_again = false;
                rescan(stats);
            }
        }
        return scan_state != 0;
    }

    static Plan plan_for(const ModelInfo & m, const Settings & s, double budget_gib, const std::string & table) {
        const char * kv = s.kv_type == "auto" ? nullptr : s.kv_type.c_str();
        return m.pack                                ? plan_pack(m, budget_gib, s.ctx_cap, kv, s.drafts, table)
               : runs_on_veyra(m, s.muse_on_veyra)   ? plan_muse(m, budget_gib, s.ctx_cap, kv, s.drafts)
                                                     : plan_model(m, budget_gib, s.ctx_cap, kv);
    }

    static std::vector<ModelRow> plan_rows(const Settings & settings, double budget_gib, const std::string & running) {
        std::vector<ModelRow> rows;
        for (const auto & path : find_models(kModelDirs)) {
            const ModelInfo m = read_model_info(path);
            if (m.arch == "dflash") {
                continue;  // a drafter is not a model on its own
            }
            ModelRow row;
            row.file = path;
            row.label = model_name(path);
            row.drive = drive_name(path);
            row.file_bytes = m.file_bytes;
            row.file_type = m.file_type;
            row.veyra = m.whole() || runs_on_veyra(m, settings.muse_on_veyra);
            row.paged = m.pack || m.whole();
            row.own = own_folder(path);
            if (!m.ok) {
                row.plan = m.error;
                rows.push_back(row);
                continue;
            }
            Plan p;
            if (m.whole()) {
                row.whole = true;
                p.why = "Veyra has to take it apart first";
            } else {
                p = plan_for(m, settings, budget_gib, m.pack ? find_table(kModelDirs, path) : std::string());
            }
            const Preset * pre = find_preset(m);
            row.arch = m.arch;
            row.plan = p.why;
            row.fits = p.fits;
            row.speed = p.speed;
            row.size_gib = m.file_bytes / 1073741824.0;
            row.preset = pre ? pre->label : "";
            row.current = path == running;
            rows.push_back(row);
            std::printf("veyra: model %s (%s): %s\n", row.label.c_str(), m.arch.c_str(), p.why.c_str());
        }
        return rows;
    }

    void publish(StatsCollector & stats) {
        std::vector<ModelRow> out = rows;
        for (auto & r : out) {
            r.current = r.file == running;
        }
        stats.set_models(out);
    }

    // The arguments for a model: the planner's, or app-args.txt's verbatim.
    std::vector<std::string> args_for(const std::string & path, Live & model_part) {
        const ModelInfo m = read_model_info(path);
        const std::string table = m.pack ? find_table(kModelDirs, path) : std::string();
        const bool own = runs_on_veyra(m, settings.muse_on_veyra);
        Plan p = plan_for(m, settings, budget_gib, table);
        if (own && kDir == "/data/veyra") {  // the app's own folder in a sandbox is too small for this
            const std::vector<Drive> drives = mounted_drives();
            const uint32_t mib = kept_texts_mib(settings.kept_texts_gib, drives.empty() ? 0 : drives[0].free, folder_bytes(kTexts.c_str()) / 1073741824.0);
            if (mib) {
                p.args.insert(p.args.end(), { "--kv-disk-dir", kTexts, "--kv-disk-space-mb", std::to_string(mib) });
            }
        }
        if (m.pack) {
            setenv("VEYRA_EXPERTS", path.substr(0, path.find_last_of('/')).c_str(), 1);
            if (!table.empty()) {
                setenv("Q36_QWEN4_ENGRAM", table.c_str(), 1);
            }
        }
        model_part.engine      = own ? "Veyra" : "llama.cpp";
        model_part.load_gib    = own ? p.total_gib - p.reserve_gib : 0;
        const Preset * pre = find_preset(m);
        model_part.model_label = model_name(path);
        model_part.model_file  = path;
        model_part.plan        = p.why;
        model_part.args        = p.args;
        model_part.model_arch  = m.arch;
        model_part.preset      = pre ? pre->label : "";
        model_part.model_gib   = m.file_bytes / 1073741824.0;
        model_part.ctx         = p.ctx;
        model_part.kv_type     = p.kv_type;
        model_part.kv_gib      = p.kv_gib;
        return p.fits ? p.args : std::vector<std::string>{};
    }

    void start(const std::string & path, std::vector<std::string> args, StatsCollector & stats, const Live & model_part) {
        const bool own = server_own = model_part.engine == "Veyra";
        server_texts = own && std::find(args.begin(), args.end(), "--kv-disk-dir") != args.end();
        if (own) {
            if (model_part.model_arch == "muse-glimmer") {
                // The cache grows where it is, and a long text gets the drafter's memory: plan_muse counts on both.
                setenv("VEYRA_MUSE_CACHE", "pieces", 0);
                // Faster on the PS5 with any length of text, by docs/BENCHMARKS.md; no other machine was measured.
                setenv("VEYRA_MUSE_ATTN", "1", 0);
                setenv("VEYRA_MUSE_STORE", "1", 0);
                setenv("VEYRA_MUSE_MM", "4", 0);
            }
            // The key goes in a file, not among the arguments that debug reports show. Without one the engine refuses other computers.
            args.insert(args.end(), { "--api-key-file", kDir + "/api-key" });
            if (std::freopen(kEngineLog.c_str(), "w", stderr) != nullptr) {
                setvbuf(stderr, nullptr, _IOLBF, 0);
            }
            stats.set_engine(vy_server_status);
        } else {
        // llama.cpp's own log, written as it goes (it survives a crash), and
        // the metrics the screen reads.
        args.insert(args.begin(), { "--log-file", kEngineLog });
        if (std::find(args.begin(), args.end(), "--metrics") == args.end()) {
            args.push_back("--metrics");
        }
        // The browser chat's file tools, confined to the scratch folder by
        // patches/0003 (LLAMA_TOOLS_ROOT) and working there by default.
        if (settings.tools && std::find(args.begin(), args.end(), "--tools") == args.end()) {
            std::error_code ec;
            std::filesystem::create_directories(kScratch, ec);
            setenv("LLAMA_TOOLS_ROOT", kScratch.c_str(), 1);
            chdir(kScratch.c_str());
            args.insert(args.end(), { "--tools", kTools });
        }
        }
        for (const auto & a : args) {
            std::printf("veyra: arg %s\n", a.c_str());
        }
        g_server_args = args;
        g_server_rc = -1;
        running = path;
        std::ofstream(kLast) << path << "\n";
        stats.set_model(model_part);
        stats.set_state(ServerState::loading);
        publish(stats);
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, own ? 32u << 20 : 16u << 20);  // the console's default stack is small
        pthread_create(&server, &attr, own ? run_veyra : run_server, nullptr);
        server_started = true;
    }

    // Asks the engine to end, and says whether it has, once a frame: it may have a text to save first (vy_server_texts.inc),
    // and the screen says so. now is in seconds.
    bool stopped(double now, vy_status * status) {
        *status = {};
        if (!server_started) {
            return true;
        }
        if (g_forgetting) {
            return false;
        }
        if (!stopping) {
            stopping = true, stop_seen = now;
            if (server_own) {
                vy_server_stop();
            } else {
                llama_server_terminate();
            }
        }
        if (g_server_rc >= 0) {
            pthread_join(server, nullptr);
        } else {
            if (server_own) {
                vy_server_status(status);
            }
            if (status->texts == VY_STATUS_SAVING) {
                stop_seen = now;  // that has a limit of its own
            }
            // With a reply in flight llama-server can stay inside its HTTP thread
            // pool forever (unload during generation hung the app). We are about
            // to be replaced by LoadExec anyway, so wait 10 s at most.
            if (now - stop_seen < 10) {
                return false;
            }
            std::printf("veyra: the engine did not return in 10 s; going on without it\n");
        }
        server_started = stopping = false;
        running.clear();
        log_memory("after unloading");
        return true;
    }
};

bool load_font(hui::gfx::Renderer & renderer, const char * name, hui::gfx::Font * font, hui::ui::FontRef * ref) {
    std::string data;
    const std::string path = std::string(kAssets) + "/fonts/" + name;
    if (!hui::save::read_file(path, &data) || !font->load(data)) {
        std::printf("veyra: font %s failed\n", name);
        return false;
    }
    ref->font = font;
    ref->texture = renderer.batch().create_font_texture(*font);
    return true;
}

}  // namespace

// Deletes what the engine has kept of texts. While it runs, only it may: that waits for a text it is saving or loading, and
// for the model to be there.
namespace {
void forget_texts(bool engine_has_them) {
    if (g_forgetting.exchange(true)) {
        return;
    }
    std::thread([engine_has_them] {
        bool done = false;
        while (engine_has_them && g_server_rc < 0 && !(done = vy_server_forget() != 0)) {
            usleep(100 * 1000);
        }
        if (!done) {
            std::error_code ec;
            std::filesystem::remove_all(kTexts, ec);
        }
        std::printf("veyra: the kept texts were deleted\n");
        g_forgetting = false;
    }).detach();
}
}  // namespace

// The engine cannot go on, but the screen can: it shows what happened, and another model is a restart away.
extern "C" void vy_exit(int code) {
    std::fflush(nullptr);
    std::printf("veyra: the engine ended with %d\n", code);
    g_server_rc = 1;
    for (;;) {
        sceKernelUsleep(1000000);
    }
}

// What a frame costs. The console writes it to the log a few seconds after the start and when the file "pace" asks.
struct Pace {
    uint64_t frames = 0, late = 0;
    double   work = 0, work_most = 0, gap = 0, gap_most = 0;
    void add(double work_ms, double gap_ms) {
        frames++, work += work_ms, gap += gap_ms, late += gap_ms > 17.5;
        work_most = std::max(work_most, work_ms), gap_most = std::max(gap_most, gap_ms);
    }
    void report(const char * when) {
        if (frames) {
            std::printf("veyra: pace %s: %llu frames, %.1f a second, %llu late; %.2f ms of work each, %.2f at most; longest gap %.1f ms\n", when,
                        (unsigned long long) frames, 1000.0 * frames / gap, (unsigned long long) late, work / frames, work_most, gap_most);
        }
        *this = {};
    }
};

int main(int, char **) {
    const int64_t began = hui::sys::monotonic_us();
    const auto since = [began] { return (hui::sys::monotonic_us() - began) / 1000.0; };
    // /data first: the log, the settings and the model to load live there.
    const std::string data = open_data();
    set_dir(data.rfind("closed", 0) == 0 ? "/download0/veyra" : "/data/veyra");
    mkdir(kDir.c_str(), 0777);
    mkdir(kModels.c_str(), 0777);
    // stdout and stderr to a file the PC can fetch over FTP.
    if (std::freopen(kLog.c_str(), "w", stdout) != nullptr && std::freopen(kLog.c_str(), "a", stdout) != nullptr) {  // "a": two write to it
        setvbuf(stdout, nullptr, _IOLBF, 0);
    }
    if (std::freopen(kLog.c_str(), "a", stderr) != nullptr) {
        setvbuf(stderr, nullptr, _IONBF, 0);
    }
    std::printf("veyra: version " VEYRA_APP_VERSION "\n");
    {
        // What the title was given: param.json's kernel block sets the
        // flexible part.
        size_t flex_cfg = 0, flex_free = 0;
        sceKernelConfiguredFlexibleMemorySize(&flex_cfg);
        sceKernelAvailableFlexibleMemorySize(&flex_free);
        std::printf("veyra: direct memory %.2f GiB, flexible %.2f GiB configured, %.2f GiB free\n",
                    sceKernelGetDirectMemorySize() / 1073741824.0, flex_cfg / 1073741824.0, flex_free / 1073741824.0);
    }
    {
        ps5_kernel_sw_version sw = {};
        sw.size = sizeof(sw);
        uint32_t sdk = 0;
        size_t   n = sizeof(sdk);
        sysctlbyname("kern.sdk_version", &sdk, &n, nullptr, 0);
        std::printf("veyra: firmware %s (kern.sdk_version 0x%08x, system software %s)\n", firmware().c_str(), sdk,
                    sceKernelGetSystemSwVersion(&sw) == 0 ? sw.text : "?");
    }
    std::printf("veyra: /data %s; the app's folder is %s\n", data.c_str(), kDir.c_str());
    // One device-local heap over the whole pool (RADV splits an APU's 2/3 to
    // 1/3), and a HOME for llama.cpp, which throws without one.
    setenv("radv_enable_unified_heap_on_apu", "true", 1);
    setenv("HOME", kDir.c_str(), 0);
    setenv("TMPDIR", kDir.c_str(), 0);
    setenv("LLAMA_CACHE", (kDir + "/cache").c_str(), 0);
    setenv("MESA_SHADER_CACHE_DIR", (kDir + "/shader-cache").c_str(), 0);
    setenv("VEYRA_SHADER_ROOT", "/app0", 0);
    https_roots("/app0/certificates.pem");

    Models models;
    models.settings = load_settings(kSettings.c_str());
    const bool sandboxed = kDir != "/data/veyra";
    if (!sandboxed && access(kSettings.c_str(), F_OK) != 0 && access("/data/PS5LM/settings.json", F_OK) == 0) {
        // The first start after NexusAI or PS5LM Plus: their choices, but Veyra's own folder.
        models.settings = load_settings("/data/PS5LM/settings.json");
        if (const size_t at = models.settings.download_dir.find("/PS5LM/models"); at != std::string::npos) {
            models.settings.download_dir.replace(at, 13, "/veyra/models");
        }
        save_settings(kSettings.c_str(), models.settings);
        std::printf("veyra: took over the settings of /data/PS5LM\n");
    }

    // The screen first: it takes from the same memory as the model.
    const bool engine_only = access("/app0/engine-only", F_OK) == 0;
    Display display;
    if (engine_only) {
        sceSystemServiceHideSplashScreen();
        std::printf("veyra: engine only, without a screen\n");
    } else if (!display.open()) {
        std::printf("veyra: no display\n");
    }
    hui::gfx::Renderer renderer;
    hui::gfx::Font regular, semibold, headline, mono;
    hui::ui::Fonts fonts;
    const bool ui_ok = !engine_only && renderer.init() && load_font(renderer, "inter-regular.huifont", &regular, &fonts.regular) &&
                       load_font(renderer, "inter-semibold.huifont", &semibold, &fonts.semibold) &&
                       load_font(renderer, "montserrat-medium.huifont", &headline, &fonts.display) &&
                       load_font(renderer, "dejavu-sans-mono.huifont", &mono, &fonts.mono);
    fonts.pixel = fonts.mono;
    fonts.hand = fonts.regular;
    std::printf("veyra: screen %s after %.0f ms\n", ui_ok ? "ready" : engine_only ? "left out" : "failed", since());

    g_klog.enable(models.settings.kernel_log);
    if (sandboxed) {
        set_internal_drive("App storage", kModels, "/mnt/sandbox/download/" + param_field("titleId"));
        if (models.settings.download_dir.rfind("/data/", 0) == 0) {
            models.settings.download_dir = kModels;  // the only place a sandboxed title can write
        }
    }
    StatsCollector stats;
    stats.start(kPort);

    // Input and sound, as ps5-homebrew-ui's own app does.
    hui::ps5::Pad pad;
    hui::InputTracker tracker;
    hui::audio::Mixer mixer;
    hui::ps5::AudioOut audio_out;
    hui::audio::SoundBank sounds;
    if (!engine_only) {
        pad.open();
        audio_out.start(mixer);
        sounds.load(std::string(kAssets) + "/audio/sfx");
    }

    ui::Ui screen(fonts);
    screen.set_settings(models.settings);
    // A restart for another model is not a start: the choice it left says so.
    const bool restarted = access(kChoice.c_str(), F_OK) == 0;
    screen.start(ui_ok && models.settings.startup_animation && !restarted);
    if (sandboxed && engine_only) {
        notify("Veyra Engine cannot open /data, where the models are. Load the HEN, then start it again");
    } else if (sandboxed && read_lines(kStorageChoice).empty()) {
        const long mib = std::strtol(param_field("downloadDataSize").c_str(), nullptr, 10);
        screen.ask_storage(param_field("titleId"),
                           mib >= 1024 ? std::to_string(mib / 1024) + " GiB" : std::to_string(mib) + " MiB", firmware());
    } else if (!engine_only && !restarted && !models.settings.updates_asked) {
        screen.ask_updates();
    }

    // Everything slow happens beside the first pictures: the GPU's memory, the models' headers, the conversations.
    Updates updates;
    Market  market;
    Manage  manage(market);  // before control, whose thread asks it
    Control control;
    Chat    chat;
    std::string       api_key, first_path;
    Live              first_live;
    std::vector<std::string> first_args;
    std::atomic<bool> prepared{ false };
    std::thread([&] {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            std::printf("veyra: device %zu %s (%s): %.2f / %.2f GiB free\n", i, ggml_backend_dev_name(dev),
                        ggml_backend_dev_description(dev), free / 1073741824.0, total / 1073741824.0);
            // The PS5 is an APU: ggml calls its GPU integrated.
            const auto type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                models.budget_gib = free / 1073741824.0;
            }
        }
        api_key = server_key();
        chat.start(kDir + "/conversations", kPort);
        models.rows = Models::plan_rows(models.settings, models.budget_gib, "");
        // Which model: app-args.txt verbatim, else model.txt, which the library
        // writes just before restarting the app for a switch and which is used
        // once, else the default model when Settings asks for it at launch.
        first_args = read_lines(kArgs.c_str());
        if (!first_args.empty()) {
            const auto m = std::find(first_args.begin(), first_args.end(), "-m");
            first_path = m != first_args.end() && m + 1 != first_args.end() ? *(m + 1) : "";
            const ModelInfo info = read_model_info(first_path);
            first_live.model_label = model_name(first_path);
            first_live.model_arch = info.arch;
            first_live.model_gib = info.file_bytes / 1073741824.0;
            first_live.model_file = first_path;
            first_live.args = first_args;
            first_live.engine = runs_on_veyra(info, models.settings.muse_on_veyra) ? "Veyra" : "llama.cpp";
            std::printf("veyra: app-args.txt overrides the planner\n");
        } else {
            auto chosen = read_lines(kChoice.c_str());
            unlink(kChoice.c_str());
            if (chosen.empty() && models.settings.auto_load && !models.settings.default_model.empty()) {
                chosen = { models.settings.default_model };  // "none" after an unload keeps it from coming back
            }
            if (chosen.empty() && engine_only) {
                // Nobody can choose on the TV: the default, else the last one, else the largest that fits, Veyra's own first.
                const auto here = [&](const std::string & file) {
                    return std::any_of(models.rows.begin(), models.rows.end(), [&](const ModelRow & r) { return r.fits && r.file == file; });
                };
                const auto last = read_lines(kLast.c_str());
                const ModelRow * best = nullptr;
                for (const auto & r : models.rows) {
                    if (r.fits && (!best || std::pair(r.veyra, r.file_bytes) > std::pair(best->veyra, best->file_bytes))) {
                        best = &r;
                    }
                }
                if (here(models.settings.default_model)) {
                    chosen = { models.settings.default_model };
                } else if (!last.empty() && here(last[0])) {
                    chosen = last;
                } else if (best) {
                    chosen = { best->file };
                }
            }
            for (const auto & r : models.rows) {
                if (r.fits && !chosen.empty() && r.file == chosen[0]) {
                    first_path = r.file;
                }
            }
            if (!first_path.empty()) {
                first_args = models.args_for(first_path, first_live);
            } else if (!chosen.empty() && chosen[0] != "none") {
                std::printf("veyra: cannot load %s: it is not there or does not fit\n", chosen[0].c_str());
            }
        }
        std::error_code ec;
        std::filesystem::remove_all(kDir + "/saved-texts", ec);  // up to 1.2: nothing can read them any more
        if (!models.settings.kept_texts_gib) {
            std::filesystem::remove_all(kTexts, ec);
        }
        prepared = true;
    }).detach();

    int  saved_seen = 0;  // downloads finished, as last seen
    bool ready = false;   // the thread above is done and its results are taken over
    bool scratch_warned = false;
    static std::atomic<double> scratch_gib = 0, texts_gib = 0;
    unsigned chat_seen = 0;
    Pace pace;
    ui::Frame frame;
    hui::ui::Feedback feedback;
    hui::PadSample samples[64];
    int64_t last = hui::sys::monotonic_us();
    bool was_serving = false;
    bool rescanning = false;
    uint64_t restart_at = 0;  // the frame to stop the model and restart on, or 0
    int64_t stop_began = 0;
    const auto apply_settings = [&](const Settings & now) {
        // The planner's limits change every row's plan; the loaded model
        // keeps its settings until it is loaded again.
        // Only the context and cache limits change the plans; rescanning
        // reads every model's header, seconds with a USB drive.
        const Settings was = models.settings;
        models.settings = now;
        g_klog.enable(models.settings.kernel_log);
        save_settings(kSettings.c_str(), models.settings);
        if (was.ctx_cap != models.settings.ctx_cap || was.kv_type != models.settings.kv_type || was.drafts != models.settings.drafts) {
            models.rescan(stats);
        }
        std::printf("veyra: settings saved\n");
    };
    // What asks the drive something has its own thread: a drive that is written to can take seconds to answer.
    PcRequests pc;
    pc.start(kDir);
    if (kDir == "/data/veyra") {  // it does not see a sandbox
        vy_files_helper([] { return start_writer(); });
    }
    std::thread([] {
        for (;;) {
            scratch_gib = folder_bytes(kScratch.c_str()) / 1073741824.0;
            texts_gib = folder_bytes(kTexts.c_str()) / 1073741824.0;
            sleep(4);
        }
    }).detach();
    bool quit = false;
    std::string newer;  // a version that is out
    for (uint64_t n = 0;; ++n) {
        const int64_t now = hui::sys::monotonic_us();
        const float dt = n == 0 ? 1.0f / 60.0f : std::min(0.05f, (float) (now - last) / 1e6f);
        const double gap_ms = (now - last) / 1000.0;
        last = now;

        if (!ready && prepared) {
            ready = true;
            std::printf("veyra: prepared after %.0f ms\n", since());
            models.publish(stats);
            chat.set_key(api_key);
            // Management from another machine stays on this console unless the file control.lan is there. Its token is the
            // server's key, or the one whose SHA-256 is in control.token.
            control.set_log_files(kLog, kEngineLog);  // the only files the logs endpoint reads
            // The engine-only title answers them: it has no other way to be worked.
            const bool lan = engine_only || access((kDir + "/control.lan").c_str(), F_OK) == 0;
            market.start({ models.budget_gib, kDir + "/downloads.json", models.settings.muse_on_veyra, kModelDirs, free_gib });
            control.set_more([&manage](const std::string & method, const std::string & path, const std::string & query) {
                return manage.handle(method, path, query);
            });
            manage.publish(models.settings, models.rows);
            const std::string token = kDir + "/control.token";
            if (access(token.c_str(), F_OK) == 0 ? control.start(token, lan) : control.start_with_key(api_key, lan)) {
                std::printf("veyra: control API on %s:8082\n", lan ? "the network" : "this console only");
            }
            // Downloads left queued or running carry on, on their own page.
            market.set_loaded(!first_args.empty());
            market.load_queue();
            for (const auto & d : market.snapshot().downloads) {
                // Running already, maybe: the queue's thread starts it at once.
                if (restarted && (d.state == DownloadState::queued || d.state == DownloadState::running)) {
                    screen.go(ui::Page::downloads);
                    break;
                }
            }
            log_memory("before loading");
            if (!first_args.empty()) {
                models.start(first_path, first_args, stats, first_live);
            } else {
                stats.set_state(ServerState::no_model);
                if (engine_only) {
                    notify(models.rows.empty() ? "Veyra Engine: no models yet. Copy one to /data/veyra/models, or download one with: veyra ps5 download"
                                               : "Veyra Engine: no model is loaded. Choose one on the computer with: veyra ps5 load");
                }
            }
        }

        const size_t count = engine_only ? 0 : pad.read(samples);
        const hui::InputFrame input = tracker.update(std::span<const hui::PadSample>(samples, count), (uint64_t) now);
        Live live = stats.snapshot();
        live.newer = newer;
        if (ready && n % 30 == 0) {
            if (!engine_only) {
                updates.tick(models.settings.updates, now / 1e6);
                newer = updates.newer();
                if (!newer.empty() && newer != models.settings.updates_told) {  // once; the menu goes on showing it
                    notify(("Veyra " + newer + " is out. Get it at " + kSite).c_str());
                    models.settings.updates_told = newer;
                    save_settings(kSettings.c_str(), models.settings);
                    screen.set_settings(models.settings);
                }
            }
            control.publish(live, models.rows);
            manage.publish(models.settings, models.rows);
            models.publish(stats);
        }
        if (g_server_rc >= 0 && !models.stopping && live.state != ServerState::failed && live.state != ServerState::no_model) {
            stats.set_state(ServerState::failed);
            chat.stop();
            notify("Veyra: the engine stopped. Its log is under System");
        }
        const bool serving = live.state == ServerState::ready || live.state == ServerState::generating;
        if (serving && !was_serving) {
            std::printf("veyra: %s ready after %.0f ms\n", live.model_label.c_str(), since());
            log_memory("with the model");
            if (engine_only) {
                notify(("Veyra Engine: " + live.model_label + " is ready at " + live.address).c_str());
            }
        }
        was_serving = serving;
        screen.set_live(live);
        // With llama.cpp the server takes requests without a key, as it always has.
        screen.set_key(live.engine == "llama.cpp" ? std::string() : api_key);
        chat.set_context((int) live.ctx);
        if (chat.version() != chat_seen) {
            chat_seen = chat.version();
            screen.set_chat(chat.view());
        }
        feedback.clear();
        // A button pressed from the PC (ps5/tools/veyra_ps5.py press r1), for
        // testing the screens without a controller in hand.
        hui::InputFrame in = input;
        if (n % 20 == 10) {
            const std::string key = pc.take("press");
            const struct {
                const char *   name;
                hui::Action    action;
                hui::Direction nav;
            } keys[] = {
                { "up", hui::Action::up, hui::Direction::up },
                { "down", hui::Action::down, hui::Direction::down },
                { "left", hui::Action::left, hui::Direction::left },
                { "right", hui::Action::right, hui::Direction::right },
                { "cross", hui::Action::confirm, hui::Direction::none },
                { "circle", hui::Action::back, hui::Direction::none },
                { "triangle", hui::Action::north, hui::Direction::none },
                { "square", hui::Action::west, hui::Direction::none },
                { "l1", hui::Action::page_prev, hui::Direction::none },
                { "r1", hui::Action::page_next, hui::Direction::none },
                { "l2", hui::Action::jump_prev, hui::Direction::none },
                { "r2", hui::Action::jump_next, hui::Direction::none },
            };
            for (const auto & k : keys) {
                if (key == k.name) {
                    in.connected = true;
                    in.pressed |= hui::action_bit(k.action);
                    in.nav = k.nav;
                }
            }
        }
        const bool opening = screen.starting();
        if (!engine_only) {
            screen.update(in, dt, feedback);
        }
        for (const auto & cue : feedback.cues) {
            if (!models.settings.sounds && !opening) {
                break;  // the startup's own sound has its own setting
            }
            sounds.play(mixer, cue.set == hui::audio::SoundSet::count ? hui::audio::SoundSet::glass : cue.set, cue);
        }
        if (feedback.rumble_strength > 0.0f) {
            pad.rumble(feedback.rumble_strength, feedback.rumble_seconds);
        }
        if (!engine_only) {
            pad.tick(dt);
        }

        // The scratch folder: its size for the screen, and one warning each
        // time it grows past the limit.
        if (n % 60 == 10) {
            const double gib = scratch_gib;
            stats.set_folders(gib, texts_gib);
            const bool over = gib > models.settings.scratch_limit_gib;
            if (over && !scratch_warned) {
                char text[128];
                std::snprintf(text, sizeof(text), "Veyra: the scratch folder holds %.1f GiB; clear it in Settings", gib);
                notify(text);
                std::printf("veyra: %s\n", text + 7);
            }
            scratch_warned = over;
        }
        if (ready && n % 10 == 0) {
            market.set_loaded(!models.running.empty());
            MarketView mv = market.snapshot();
            // A finished download joins the library.
            if (mv.saved != saved_seen) {
                saved_seen = mv.saved;
                models.rescan(stats, false);
                notify(("Veyra: " + mv.note).c_str());
            }
            screen.set_market(std::move(mv));
        }
        if (screen.page() == ui::Page::log && n % 60 == 0) {
            screen.set_logs(tail_lines(kLog.c_str()), tail_lines(kEngineLog.c_str()));
        }

        // A settings rescan in the background: say so until it lands.
        if (models.poll_rescan(stats) && models.scan_shown) {
            char text[96];
            std::snprintf(text, sizeof(text), "Planning every model again for up to %uk tokens", models.settings.ctx_cap / 1024);
            screen.set_busy("Applying the new limits", text);
            rescanning = true;
        } else if (rescanning) {
            rescanning = false;
            screen.set_busy("");
        }
        // A restart asked for a few frames ago, once the busy screen is up.
        if (restart_at != 0 && n >= restart_at) {
            if (!stop_began) {
                std::fflush(nullptr);
                chat.stop();
                stop_began = now;
            }
            vy_status status;
            if (models.stopped(now / 1e6, &status)) {
                std::printf("veyra: the engine ended after %.1f s\n", (now - stop_began) / 1e6);
                std::fflush(nullptr);
                sceSystemServiceLoadExec(quit ? "exit" : "/app0/eboot.bin", nullptr);
                // On a successful LoadExec the process is replaced and never
                // returns. A failed restart must not leave the control API stuck
                // reporting `switching` and rejecting every subsequent request.
                control.mark_restart_failed();
                restart_at = 0, stop_began = 0;
                screen.set_busy("");
                stats.set_state(ServerState::failed);
            } else if (status.texts == VY_STATUS_SAVING && now - stop_began > 1000000) {
                char text[128];
                std::snprintf(text, sizeof(text), "%.1f of %.1f GiB are on the drive. It need not be read again then", status.texts_done / 1073741824.0,
                              std::max(status.texts_done, status.texts_size) / 1073741824.0);
                screen.set_busy("Saving the last text", text);
            }
        }

        ui::Request req;
        if (ready) {  // before that a request waits in the screen
            req = screen.take_request();
        }
        if (ready && req.kind == ui::Request::none) {
            if (auto remote_model = control.take_request()) {
                req.kind = *remote_model == "none" ? ui::Request::unload : ui::Request::load;
                req.path = *remote_model == "none" ? "" : *remote_model;
            } else if (const std::string file = manage.take_delete(); !file.empty()) {
                req.kind = ui::Request::delete_model, req.path = file;
            }
        }
        // The same requests from the PC (ps5/tools/veyra_ps5.py).
        if (ready && n % 60 == 30 && req.kind == ui::Request::none) {
            const auto asked = [&](const char * name) { return pc.take(name); };
            if (std::string p = asked("load"); !p.empty()) {
                req.kind = ui::Request::load, req.path = p;
            } else if (!asked("unload").empty()) {
                req.kind = ui::Request::unload;
            } else if (!asked("debug-report").empty()) {
                req.kind = ui::Request::debug_report;
            } else if (std::string s = asked("say"); !s.empty()) {
                req.kind = ui::Request::chat_send, req.path = s;
            } else if (std::string u = asked("fetch"); !u.empty()) {
                std::thread(probe_fetch, u, kDir).detach();
            } else if (std::string w = asked("bench-write"); !w.empty()) {
                std::thread(probe_write, w, kDir).detach();
            } else if (std::string l = asked("bench-log"); !l.empty()) {
                std::thread(probe_log, l, kDir).detach();
            } else if (std::string q = asked("search"); !q.empty()) {
                market.search(q == "-" ? std::string() : q);  // a query typed on the PC
            } else if (!asked("pace").empty()) {
                pace.report("so far");
            }
        }
        if (req.kind == ui::Request::settings) {
            apply_settings(screen.settings());
        }
        if (ready) {
            if (const auto wanted = manage.take_settings()) {
                apply_settings(*wanted);
                screen.set_settings(models.settings);
            }
            if (manage.take_rescan()) {
                models.rescan(stats, false);
            }
            if (manage.take_quit()) {
                std::printf("veyra: asked to close by the control API\n");
                quit = true;
            }
        }
        switch (req.kind) {
            case ui::Request::chat_send: chat.send(req.path, models.settings.thinking); break;
            case ui::Request::chat_stop: chat.stop(); break;
            case ui::Request::chat_new: chat.fresh(); break;
            case ui::Request::chat_open: chat.open(req.path); break;
            case ui::Request::chat_delete: chat.remove(req.path); break;
            case ui::Request::market_search: market.search(req.path); break;
            case ui::Request::market_open: market.open_repo(req.repo); break;
            case ui::Request::market_plan: market.plan_file(req.repo, req.file); break;
            case ui::Request::market_download: {
                MarketJob job;
                if (market.job(req.repo, req.file, req.path.empty() ? models.settings.download_dir : req.path, &job)) {
                    market.enqueue(job);
                }
                break;
            }
            case ui::Request::take_apart: {
                // A Qwen4 that was copied here in one file.
                const auto row = std::find_if(models.rows.begin(), models.rows.end(), [&](const ModelRow & r) { return r.whole && r.file == req.path; });
                if (row != models.rows.end() && market.enqueue({ "", row->file, "", models.settings.download_dir, row->file_bytes, Kind::unknown, {} })) {
                    screen.go(ui::Page::downloads);
                }
                break;
            }
            case ui::Request::delete_model:
                if (req.path != models.running && std::any_of(models.rows.begin(), models.rows.end(), [&](const ModelRow & r) { return r.own && r.file == req.path; })) {
                    const std::string name = model_name(req.path);
                    const bool gone = delete_model(req.path);
                    std::printf("veyra: %s %s\n", gone ? "deleted" : "could not delete", req.path.c_str());
                    notify(("Veyra: " + name + (gone ? " was deleted" : " could not be deleted")).c_str());
                    models.rescan(stats, false);
                }
                break;
            case ui::Request::download_pause: market.pause(req.repo); break;
            case ui::Request::download_resume: market.resume(req.repo); break;
            case ui::Request::download_remove: market.remove(req.repo); break;
            case ui::Request::market_download_unload: {
                // Unload by restarting (as the library does); the queue,
                // saved to disk, starts the download in the new process.
                MarketJob job;
                if (market.job(req.repo, req.file, req.path.empty() ? models.settings.download_dir : req.path, &job) &&
                    market.enqueue(job)) {
                    std::ofstream(kChoice) << "none\n";
                    std::printf("veyra: restarting to download %s/%s without a model\n", job.repo.c_str(), job.file.c_str());
                    screen.set_busy("Unloading " + model_name(models.running), "The app restarts without it, then the download starts");
                    restart_at = n + 3;
                }
                break;
            }
            default: break;
        }
        if (req.kind == ui::Request::clear_texts || (ready && manage.take_forget())) {
            forget_texts(models.server_started && models.server_texts);
            notify("Veyra: the kept texts are being deleted");
        }
        if (req.kind == ui::Request::clear_scratch) {
            std::error_code ec;
            for (const auto & e : std::filesystem::directory_iterator(kScratch, ec)) {
                std::filesystem::remove_all(e.path(), ec);
            }
            stats.set_folders(folder_bytes(kScratch.c_str()) / 1073741824.0, texts_gib);
            notify("Veyra: scratch folder cleared");
            std::printf("veyra: scratch folder cleared\n");
        }
        if (req.kind == ui::Request::debug_report) {
            if (screen.settings().debug_report_seen && !models.settings.debug_report_seen) {
                models.settings.debug_report_seen = true;  // the popup was confirmed: not again
                save_settings(kSettings.c_str(), models.settings);
            }
            const std::string p = write_debug_report(live, data, models.settings.kernel_log);
            // Over FTP the app's own space is under its sandbox.
            const std::string ftp = p.rfind("/download0/", 0) == 0
                                        ? "/mnt/sandbox/" + param_field("titleId") + "_000" + p
                                        : p;
            screen.set_debug_note(p.empty() ? "Could not save it" : "Saved " + p.substr(p.find_last_of('/') + 1));
            const bool klog = models.settings.kernel_log;
            notify(p.empty() ? "Veyra: the debug report could not be saved"
                             : ("Veyra: debug report saved" + std::string(klog ? ", with the kernel log" : "") +
                                ". Over FTP: " + ftp).c_str());
            std::printf("veyra: debug report %s\n", p.empty() ? "failed" : ftp.c_str());
        }
        if (req.kind == ui::Request::storage_app) {
            std::ofstream(kStorageChoice) << "app\n";
        } else if (req.kind == ui::Request::storage_hen) {
            // Closed, for the HEN to be set up; the next start asks again.
            std::fflush(nullptr);
            sceSystemServiceLoadExec("exit", nullptr);
        }
        if (req.kind == ui::Request::unload || req.kind == ui::Request::load) {
            // Unloading in place leaves part of the model's GPU memory held
            // (about 5 GiB of a 6.8 GiB model, measured), so a model change
            // restarts the app: the system replaces the process (LoadExec on
            // our own eboot.bin, "Kill for LoadExec" in the log) and the new
            // one starts from the whole pool, with model.txt saying what to load.
            const bool load = req.kind == ui::Request::load;
            std::ofstream(kChoice) << (load ? req.path : std::string("none")) << "\n";
            if (load) {
                unlink(kArgs.c_str());  // the library's choice replaces a manual override
            }
            std::printf("veyra: restarting for %s\n", load ? req.path.c_str() : "no model");
            const bool loaded = !models.running.empty();
            if (load) {
                screen.set_busy(loaded ? "Switching models" : "Loading " + model_name(req.path),
                                loaded ? "Unloading " + model_name(models.running) + ", then the app restarts with " + model_name(req.path)
                                       : "The app restarts to give the model the whole memory");
            } else {
                screen.set_busy("Unloading " + model_name(models.running), "The app restarts without a model");
            }
            restart_at = n + 3;  // three frames with the busy screen on the TV first
        }

        if (ui_ok) {
            frame.backdrop = {};
            frame.scene.clear();
            frame.overlay.clear();
            frame.glass = false;
            frame.glass_texture = renderer.glass_texture();
            screen.draw(frame);
            renderer.begin();
            renderer.backdrop(frame.backdrop);
            renderer.draw(frame.scene);
            if (frame.glass) {
                renderer.glass();
            }
            renderer.draw(frame.overlay);
            display.present(renderer);
            if (n % 20 == 15 && !pc.take("screenshot").empty()) {
                const bool ok = save_screen((kDir + "/screen.bmp").c_str(), display.width(), display.height());
                std::printf("veyra: screenshot %s\n", ok ? "saved" : "failed");
            }
        }
        const double work_ms = (hui::sys::monotonic_us() - now) / 1000.0;
        if (engine_only) {
            sceKernelUsleep(50000);  // twenty looks a second for something to do
        } else {
            display.swap();
        }
        if (engine_only) {
            // no pictures to count
        } else if (n == 0) {
            sceSystemServiceHideSplashScreen();  // the first picture is up
            std::printf("veyra: first picture after %.0f ms\n", since());
        } else {
            pace.add(work_ms, gap_ms);
        }
        if (n == 240) {
            pace.report("of the start");
        }
        // The app ends itself the way the system expects: killing a title that is drawing has been followed by lost consoles
        // (ps5-homebrew-ui's AGENTS.md).
        if (!pc.take("quit").empty()) {
            quit = true;
        }
        if (quit && !restart_at) {
            std::printf("veyra: quit requested\n");
            screen.set_busy("Closing Veyra");
            restart_at = n + 3;
        }
    }
}
