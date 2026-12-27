// What the control API does besides models, status and logs: settings, downloads, the market, closing. It is all there is
// for the engine-only title, which has no screen. Control has checked the token before it asks here.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "market.hpp"
#include "settings.hpp"
#include "stats.hpp"

#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace veyra {

class Manage {
  public:
    using Reply = std::pair<int, std::string>;  // HTTP status and JSON
    explicit Manage(Market & market) : market_(market) {}

    // On the control API's thread. Nothing for a path it does not know. Searching and listing wait for Hugging Face,
    // and the next caller for them: there is one thread.
    std::optional<Reply> handle(const std::string & method, const std::string & path, const std::string & query);

    // On the main thread.
    void publish(const Settings & now, const std::vector<ModelRow> & rows);
    std::optional<Settings> take_settings();
    bool take_rescan();
    bool take_quit();
    bool take_forget();  // the kept texts are to be deleted
    std::string take_delete();  // the path of a model to delete, or empty

    static std::map<std::string, std::string> fields(const std::string & query);  // "a=b&c=d%2Fe"

  private:
    Reply change_settings(const std::map<std::string, std::string> & with);
    std::string settings_json() const;  // under mutex_

    Market &   market_;
    std::mutex mutex_;
    Settings   settings_;
    std::vector<ModelRow> rows_;
    std::optional<Settings> wanted_;
    bool rescan_ = false, quit_ = false, forget_ = false;
    std::string delete_;
};

}  // namespace veyra
