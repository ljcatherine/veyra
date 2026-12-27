// The app's screens on a computer: the same drawing code as the console,
// rendered off-screen through Mesa's surfaceless EGL to PNG files, with
// sample data shaped like a real run. Nothing here is a measurement.
//
//   ps5/app/preview.sh            writes build/app-preview/*.png
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "screen/app_ui.hpp"

#include "core/save_file.hpp"
#include "gfx/gl_program.hpp"
#include "gfx/renderer.hpp"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

bool open_context() {
    auto get_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    EGLDisplay display = get_display ? get_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr)
                                     : eglGetDisplay(EGL_DEFAULT_DISPLAY);
    EGLint major = 0, minor = 0;
    if (display == EGL_NO_DISPLAY || !eglInitialize(display, &major, &minor) || !eglBindAPI(EGL_OPENGL_API)) {
        return false;
    }
    const EGLint attrs[] = { EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 5,
                             EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE };
    EGLContext context = eglCreateContext(display, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attrs);
    return context != EGL_NO_CONTEXT && eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context);
}

bool load_font(hui::gfx::Renderer & r, const std::string & path, hui::gfx::Font * font, hui::ui::FontRef * ref) {
    std::string data;
    if (!hui::save::read_file(path, &data) || !font->load(data)) {
        std::fprintf(stderr, "cannot load font %s\n", path.c_str());
        return false;
    }
    ref->font    = font;
    ref->texture = r.batch().create_font_texture(*font);
    return true;
}

// A run as the console measured it: Qwen3.8-27B UD-Q2_K_XL, 64k, q4_0 cache.
bool  g_veyra = true;
uint32_t g_kernels = 0;  // > 0: and the GPU's programs are being made
float g_loading = -1;  // >= 0: draw the loading state at this progress
uint32_t g_used = 187432;  // tokens of the context
std::string g_newer;       // a version that is out
float g_reading = -1;  // >= 0: a long prompt is read this far

veyra::Live sample(float seconds, bool generating) {
    veyra::Live L;
    L.state       = generating ? veyra::ServerState::generating : veyra::ServerState::ready;
    L.address     = "192.168.1.19:8081";
    L.model_label = "Qwen3.8-27B-UD-Q2_K_XL";
    L.model_arch  = "qwen35";
    L.preset      = "Qwen 3.8";
    L.model_gib   = 9.15;
    L.load_gib    = 9.9;
    L.ctx         = 65536;
    L.kv_type     = "q4_0";
    L.texts_gib   = 3.4;
    L.kv_gib      = 1.13;
    L.model_file  = "/data/veyra/models/Qwen3.8-27B-UD-Q2_K_XL.gguf";
    L.plan        = "64k context, q4_0 cache: 11.3 of 11.4 GiB";
    L.args = { "-m", L.model_file, "-ngl", "999", "-fit", "off", "-lm", "none", "-c", "65536", "-fa", "on",
               "-ctk", "q4_0", "-ctv", "q4_0", "-b", "256", "-ub", "64", "-np", "1", "-ctxcp", "1", "-cram", "0",
               "--host", "0.0.0.0", "--port", "8081", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
               "--min-p", "0", "--metrics" };
    L.soc_temp    = 61;
    L.cpu_temp    = 54;
    L.soc_power_w = 86;
    L.energy_wh   = 0.42;
    L.fan         = 0.23f;
    L.temps = { { "cpu", 54 }, { "soc0", 61 }, { "soc1", 60 }, { "soc2", 59 }, { "soc3", 62 }, { "soc4", 61 },
                { "soc5", 60 }, { "soc6", 58 } };
    L.cpu_ghz     = 3.5f;
    L.drives = { { "Internal storage", "/data/veyra/models", 8, 825 }, { "M.2 drive", "/mnt/ext0/veyra/models", 1520, 1863 }, { "USB drive", "/mnt/usb0/veyra/models", 455, 477 } };
    L.pool_gib    = 11.44;
    L.free_gib    = 0.31;
    L.heap_gib    = 0.76;
    L.cpus        = 13;
    L.uptime_s    = 754 + seconds;
    L.tokens      = 4182;
    L.prompt_tokens = 9120;
    L.requests    = 14;
    L.ctx_used    = 2318;
    L.prompt_tps  = 45.4f;
    for (int i = 0; i < 120; ++i) {
        const bool on = (i / 14) % 3 != 0 || i > 104;
        const float tps = on ? 20.4f + 0.6f * std::sin(i * 0.7f) : 0.0f;
        L.gen_history.push_back(tps);
        L.gpu_history.push_back(on ? 0.92f + 0.05f * std::sin(i * 0.3f) : 0.03f);
        L.cpu_history.push_back(on ? 0.11f + 0.03f * std::sin(i * 0.5f) : 0.02f);
        L.temp_history.push_back(on ? 60.0f + 2.0f * std::sin(i * 0.2f) : 52.0f);
        L.power_history.push_back(on ? 85.0f + 1.5f * std::sin(i * 0.4f) : 23.0f);
    }
    L.gen_tps  = generating ? 20.7f : 0.0f;
    L.gpu_busy = generating ? 0.94f : 0.02f;
    L.cpu_use  = generating ? 0.12f : 0.02f;
    const char * files[] = { "Qwen3.8-27B-UD-IQ1_S", "Qwen3.8-27B-UD-IQ2_S", "Qwen3.8-27B-UD-IQ2_XXS",
                             "Qwen3.8-27B-UD-Q2_K_XL", "gpt-oss-20b-MXFP4" };
    const char * plans[] = { "64k context, q8_0 cache: 8.9 of 11.0 GiB", "64k context, q8_0 cache: 11.0 of 11.0 GiB",
                             "64k context, q8_0 cache: 9.9 of 11.0 GiB", "64k context, q4_0 cache: 11.3 of 11.4 GiB",
                             "needs 11.6 GiB with a 4k context; 11.0 GiB is free" };
    const double sizes[] = { 5.77, 7.80, 6.77, 9.15, 11.3 };
    for (int i = 0; i < 5; ++i) {
        veyra::ModelRow m;
        m.file = std::string("/data/veyra/models/") + files[i] + ".gguf";
        m.drive = "Internal storage";
        m.label = files[i];
        m.plan = plans[i];
        m.size_gib = sizes[i];
        m.fits = i < 4;
        m.current = i == 3;
        m.preset = i < 4 ? "Qwen 3.8" : "gpt-oss";
        L.models.push_back(m);
    }
    veyra::ModelRow usb;
    usb.file = "/mnt/usb0/veyra/models/Ornith-1.5-9B-Q4_K_M.gguf";
    usb.label = "Ornith-1.5-9B-Q4_K_M";
    usb.plan = "64k context, q8_0 cache: 8.6 of 11.0 GiB";
    usb.preset = "Ornith 1.5";
    usb.size_gib = 5.38;
    usb.fits = true;
    usb.drive = "USB drive";
    L.models.push_back(usb);
    usb.file = "/mnt/usb0/veyra/models/gemma-4-12b-it-Q3_K_M.gguf";
    usb.label = "gemma-4-12b-it-Q3_K_M";
    usb.plan = "64k context, q8_0 cache: 9.1 of 11.0 GiB";
    usb.preset = "Gemma 4";
    usb.size_gib = 5.30;
    L.models.push_back(usb);
    if (g_loading >= 0) {
        L.state = veyra::ServerState::loading;
        L.load_progress = g_loading;
        L.kernels = g_kernels, L.kernels_made = g_kernels / 3;
        L.free_gib = 11.03 - g_loading * (L.model_gib + L.kv_gib);
        L.gen_tps = 0;
        L.gpu_busy = 0;
    }
    if (g_veyra) {
        L.engine = "Veyra", L.model_label = "Qwen4-35B-A3B-UD-IQ3_XXS", L.preset = "Qwen 4", L.model_gib = 13.6, L.ctx = 524288, L.ctx_used = g_used, L.kv_type = "q8_0";
        L.gen_tps = generating ? 78.4f : 0, L.prompt_tps = 212;
        for (float & v : L.gen_history) v *= 3.8f;
        L.drafts_sent = 5210, L.drafts_kept = 3604, L.experts = 10240, L.experts_held = 7420, L.experts_asked = 1843200, L.experts_missed = 21400, L.drive_mbps = generating ? 611 : 0;
        veyra::ModelRow m = L.models[0];
        m.label = L.model_label, m.file = "/data/veyra/models/Qwen4-35B-A3B-UD-IQ3_XXS/model.gguf", m.size_gib = 13.6, m.fits = m.current = m.veyra = m.paged = true, m.speed = 59, m.plan = "Up to 512k context, q8_0 and q4_0 cache. The experts used most stay in memory, the others are read when needed.", m.preset = "Qwen 4";
        for (auto & r : L.models) r.current = false;
        L.models.insert(L.models.begin(), m);
    } else L.engine = "llama.cpp";
    L.newer = g_newer;
    if (g_reading >= 0) L.reading_of = 41250, L.reading = (uint32_t) (g_reading * 41250), L.reading_left = (1 - g_reading) * 41250 / 640, L.gen_tps = 0;
    return L;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <kit assets dir> <output dir>\n", argv[0]);
        return 2;
    }
    const std::string assets = argv[1], out = argv[2];
    const int W = 1920, H = 1080;
    if (!open_context()) {
        std::fprintf(stderr, "no surfaceless EGL OpenGL 4.5 context\n");
        return 1;
    }
    hui::gfx::set_glsl_prefix("#version 450 core\n");
    hui::gfx::Renderer renderer;
    hui::gfx::Font regular, semibold, display, mono, pixel, hand;
    hui::ui::Fonts fonts;
    if (!renderer.init() || !load_font(renderer, assets + "/fonts/inter-regular.huifont", &regular, &fonts.regular) ||
        !load_font(renderer, assets + "/fonts/inter-semibold.huifont", &semibold, &fonts.semibold) ||
        !load_font(renderer, assets + "/fonts/montserrat-medium.huifont", &display, &fonts.display) ||
        !load_font(renderer, assets + "/fonts/dejavu-sans-mono.huifont", &mono, &fonts.mono)) {
        return 1;
    }
    fonts.pixel = fonts.mono;
    fonts.hand  = fonts.regular;

    GLuint fb = 0, color = 0;
    glGenFramebuffers(1, &fb);
    glGenRenderbuffers(1, &color);
    glBindRenderbuffer(GL_RENDERBUFFER, color);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color);

    hui::save::ensure_directory(out);
    veyra::ui::Ui dash(fonts);
    veyra::Settings settings;
    settings.default_model = "/data/veyra/models/Qwen3.8-27B-UD-Q2_K_XL.gguf";
    dash.set_settings(settings);
    std::vector<std::string> app_log, llama_log;
    for (int i = 0; i < 60; ++i) {
        app_log.push_back("[ps5-present-perf] calls=2500 failures=0 warmup_frames=30 idle_ms=0.000898 flip_ms=0.000889");
        app_log.push_back("veyra-app: model Qwen3.8-27B-UD-IQ2_XXS.gguf (qwen35): 64k context, q8_0 cache: 9.9 of 11.0 GiB");
        llama_log.push_back("7.15.902.312 I slot print_timing: id  0 | task 646 | n_gen =    162, tg =  20.44 t/s");
    }
    app_log.push_back("veyra-app: accept failed, errno 53");
    app_log.push_back("W srv          stop: cancel task, id_task = 22182");
    dash.set_logs(app_log, llama_log);
    veyra::MarketView mv;
    const std::pair<const char *, const char *> ids[] = { { "unsloth/Qwen4-35B-A3B-GGUF", "qwen4exp" }, { "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF", "qwen4exp" },
        { "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "muse-glimmer" }, { "unsloth/Qwen3.8-27B-GGUF", "qwen35" },
        { "unsloth/gemma-4-E4B-it-GGUF", "gemma4" }, { "ggml-org/gpt-oss-20b-GGUF", "gpt-oss" } };
    for (int i = 0; i < 6; ++i) {
        veyra::MarketRepo r;
        r.id = ids[i].first, r.arch = ids[i].second, r.veyra = i < 3;
        r.downloads = 812000 / (i + 1);
        mv.repos.push_back(r);
    }
    mv.open = 0, mv.table_bytes = 21760487616;
    const struct { const char * name; double gib, speed; int fits; bool best; } files[] = {
        { "UD-IQ3_XXS", 15.8, 59, 1, true }, { "UD-IQ2_XXS", 12.9, 74, 1, false }, { "UD-Q3_K_XL", 18.3, 41, 1, false }, { "UD-Q8_K_XL", 44.1, 0, 0, false } };
    for (const auto & one : files) {
        veyra::MarketFile f;
        f.name = std::string("Qwen4-35B-A3B-") + one.name + ".gguf";
        f.bytes = (uint64_t) (one.gib * 1073741824.0);
        f.fits = one.fits, f.speed = one.speed, f.best = one.best, f.kind = veyra::Kind::model;
        f.plan = one.fits ? "Up to 512k context, q8_0 and q4_0 cache. The experts it needs most stay in memory, the others are read from the drive." : "Leaves 0.4 GiB for its experts; 12.0 GiB is free";
        mv.repos[0].files.push_back(f);
    }
    {
        veyra::Download d;
        d.repo = "unsloth/Qwen4-35B-A3B-GGUF";
        d.file = "Qwen4-35B-A3B-UD-IQ3_XXS.gguf";
        d.kind = veyra::Kind::model;
        d.dir = "/data/veyra/models";
        d.bytes = (uint64_t) (15.8 * 1073741824.0);
        d.done = (uint64_t) (6.5 * 1073741824.0);
        d.state = veyra::DownloadState::running;
        d.mbps = 61.5;
        mv.downloads.push_back(d);
        d.kind = veyra::Kind::file;
        d.file = "gemma-4-12b-it-Q4_K_M.gguf";
        d.repo = "unsloth/gemma-4-12b-it-GGUF";
        d.dir = "/mnt/usb0/veyra/models";
        d.bytes = (uint64_t) (7.1 * 1073741824.0);
        d.done = 0;
        d.mbps = 0;
        d.state = veyra::DownloadState::queued;
        mv.downloads.push_back(d);
        d.file = "Llama-3.2-3B-Instruct-Q4_K_M.gguf";
        d.repo = "bartowski/Llama-3.2-3B-Instruct-GGUF";
        d.bytes = 2019377696;
        d.done = 812000000;
        d.state = veyra::DownloadState::retrying;
        d.note = "Connection lost (sceHttp2ReadData 0x804101a3); trying again in 12 s, attempt 2";
        mv.downloads.push_back(d);
        d.file = "SmolLM2-135M-Instruct-F16.gguf";
        d.repo = "unsloth/SmolLM2-135M-Instruct-GGUF";
        d.dir = "/data/veyra/models";
        d.bytes = d.done = 270885952;
        d.state = veyra::DownloadState::done;
        d.note = "Saved to /data/veyra/models/SmolLM2-135M-Instruct-F16.gguf";
        mv.downloads.push_back(d);
    }
    dash.set_market(mv);
    std::vector<unsigned char> pixels((size_t) W * H * 4);
    stbi_flip_vertically_on_write(1);
    hui::ui::Feedback feedback;
    float t = 0;
    bool ok = true;

    const auto step = [&](int frames, hui::InputFrame input, bool generating) {
        for (int i = 0; i < frames; ++i) {
            dash.set_live(sample(t, generating));
            feedback.clear();
            dash.update(i == 0 ? input : hui::InputFrame{}, 1.0f / 60.0f, feedback);
            t += 1.0f / 60.0f;
        }
    };
    const auto shot = [&](const char * name) {
        veyra::ui::Frame frame;
        frame.glass_texture = renderer.glass_texture();
        dash.draw(frame);
        renderer.begin();
        renderer.backdrop(frame.backdrop);
        renderer.draw(frame.scene);
        if (frame.glass) {
            renderer.glass();
        }
        renderer.draw(frame.overlay);
        glBindFramebuffer(GL_FRAMEBUFFER, fb);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        renderer.present(fb, W, H);
        glBindFramebuffer(GL_FRAMEBUFFER, fb);
        glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        for (size_t i = 3; i < pixels.size(); i += 4) {
            pixels[i] = 255;
        }
        const std::string path = out + "/" + name + ".png";
        ok = stbi_write_png(path.c_str(), W, H, 4, pixels.data(), W * 4) != 0 && ok;
        std::fprintf(stderr, "wrote %s: %zu shapes, %zu draw calls, GL error 0x%x\n", path.c_str(),
                     renderer.last_instances(), renderer.last_draw_calls(), glGetError());
    };
    auto press = [](hui::Action a) {
        hui::InputFrame in;
        in.connected = true;
        in.pressed = hui::action_bit(a);
        return in;
    };
    auto nav = [](hui::Direction d) {
        hui::InputFrame in;
        in.connected = true;
        in.nav = d;
        return in;
    };

    veyra::ChatView chat;
    using hui::Action;
    using hui::Direction;
    using veyra::ui::Page;
    dash.set_key("9f3c1a7e5b2d4860c1e4f7a39b5d8e02c6a1f4837d9e0b52a8c4d6e1f3b70925");  // made up

    // The startup, at the moments of the storyboard.
    dash.start(true);
    float at = 0;
    for (float want : { 0.30f, 0.70f, 0.95f, 1.36f, 1.60f, 2.10f, 2.60f, 2.80f, 3.00f }) {
        while (at < want) step(1, {}, false), at += 1.0f / 60;
        char name[32];
        std::snprintf(name, sizeof(name), "00-startup-%.2f", want);
        shot(name);
    }
    step(40, {}, false);
    shot("01-home-empty");
    const char * titles[] = { "Why is the sky blue?", "A packing list for five days in the mountains", "Fix the off-by-one error in calc.py", "Explain mixture of experts" };
    for (int i = 0; i < 9; i++) chat.history.push_back({ "c" + std::to_string(i), titles[i % 4], 1790000000LL - i * 90000, 2 + i });
    dash.set_chat(chat);
    step(60, {}, true);
    shot("02-home");
    g_used = 441200, step(30, {}, true), shot("02-home-full"), g_used = 187432;
    for (int i = 0; i < 2; i++) step(12, nav(Direction::right), true);
    step(30, nav(Direction::down), true);
    shot("03-home-focus");
    g_loading = 0.45f, step(30, {}, false), shot("04-home-loading"), g_kernels = 477, step(30, {}, false), shot("04-home-preparing"), g_kernels = 0, g_loading = -1;
    g_reading = 0.45f, step(30, {}, true), shot("04-home-reading"), g_reading = -1;
    dash.go(Page::chat);
    step(40, {}, false), shot("05-chat-empty");
    chat.id = "c0", chat.title = titles[0];
    chat.messages = { { "user", "Why is the sky blue, and why are sunsets red? Keep it short, and show me the formula.", "", "", 0, 0, true },
        { "assistant", "## Rayleigh scattering\n\nAir molecules are much smaller than the wavelength of light, so they scatter **short wavelengths** far more than long ones.\n\n- Blue light reaches you from every part of the sky.\n- At sunset the light crosses much more air. The blue is gone by then, and red is left.\n\n```python\ndef scattering(wavelength_nm):\n    return (550 / wavelength_nm) ** 4\n\nprint(scattering(450) / scattering(650))  # about 4.4\n```\n\nSo violet scatters even more, but the sun sends less of it and our eyes see it badly.", "The user wants a short answer.", "", 164, 78.2f, true },
        { "user", "And on Mars?", "", "", 0, 0, true },
        { "assistant", "", "Mars has a thin atmosphere with fine iron oxide dust. The dust grains are about the size of visible wavelengths, so Mie scattering matters more than Rayleigh scattering. The daytime sky looks butterscotch, and near the sun at sunset it is blue.", "", 0, 0, false } };
    chat.busy = true;
    dash.set_chat(chat), step(40, {}, true), shot("06-chat");
    chat.messages.back() = { "assistant", "", "", "", 0, 0, false };
    g_reading = 0.45f, dash.set_chat(chat), step(40, {}, true), shot("06-chat-reading"), g_reading = -1;
    chat.messages.back() = { "assistant", "The other way round: a **butterscotch** sky by day, and a blue glow around the sun at sunset.", "x", "", 31, 81, true };
    chat.busy = chat.compacting = true, chat.summed_up = 2;
    dash.set_chat(chat), step(40, {}, true), shot("06-chat-summed-up");
    chat.busy = chat.compacting = false, chat.summed_up = 0;
    dash.set_chat(chat), step(40, {}, false);
    step(40, press(Action::confirm), false);
    for (Direction d : { Direction::right, Direction::right, Direction::down }) step(4, press(Action::confirm), false), step(4, nav(d), false);
    shot("07-keyboard");
    step(10, press(Action::back), false);
    dash.go(Page::history), step(30, nav(Direction::down), false), shot("08-history");
    step(30, press(Action::west), false), shot("09-history-delete"), step(10, press(Action::back), false);
    dash.go(Page::library), step(40, {}, false), shot("10-library");
    step(40, press(Action::jump_next), false), shot("11-discover");
    step(40, press(Action::confirm), false), step(30, nav(Direction::down), false), shot("12-files");
    dash.take_request(), dash.set_market(mv);
    step(30, press(Action::confirm), false), shot("13-files-question"), step(10, press(Action::back), false);
    step(40, press(Action::jump_next), false), shot("14-downloads");
    dash.go(Page::speed), step(40, {}, true), shot("15-speed");
    for (int i = 0; i < 3; i++) step(30, nav(Direction::down), true);
    shot("16-speed-end");
    dash.go(Page::console), step(40, {}, true), shot("17-console");
    dash.go(Page::connect), step(40, {}, true), step(10, nav(Direction::right), true), step(30, press(Action::confirm), true), shot("18-connect");
    dash.go(Page::log), step(40, {}, true), shot("19-log");
    dash.go(Page::settings), step(40, {}, true), shot("20-settings");
    for (int i = 0; i < 11; i++) step(12, nav(Direction::down), true);
    step(40, {}, true), shot("21-settings-more");
    step(40, press(Action::confirm), true), shot("21-settings-texts"), step(30, press(Action::back), true);
    g_newer = "9.9.9", dash.go(Page::about), step(40, {}, true), shot("22-about");
    step(30, press(Action::confirm), true), shot("27-star"), step(10, press(Action::back), true);
    step(30, press(Action::back), true), shot("23-rail");
    dash.set_busy("Switching models", "Unloading Qwen4-35B-A3B-UD-IQ3_XXS, then the app restarts with gpt-oss-20b-MXFP4"), step(30, {}, true), shot("24-busy"), dash.set_busy("");
    dash.ask_updates(), step(30, {}, true), shot("25-updates"), step(10, press(Action::back), true);
    dash.ask_storage("PPSA99748", "16 GiB", "14.40"), step(30, {}, true), shot("26-storage");
    return ok ? 0 : 1;
}
