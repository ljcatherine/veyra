// The startup: dark, a streak of indigo, two blades that swing together into the logo, the name, and the dashboard.
// It only covers what happens anyway. The engine starts beside it, any button ends it, and it never waits for anything.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "screen/theme.hpp"

namespace veyra::ui {

class Startup {
  public:
    static constexpr float kAssemble = 0.55f, kJoined = 1.35f, kLeave = 2.45f, kEnd = 3.05f;

    void start(bool reduced) { time_ = 0, reduced_ = reduced, on_ = true; }
    void skip() { if (on_ && time_ < leave()) time_ = leave(); }
    // True in the frame the blades meet: the time for the sound.
    bool update(float dt);
    bool running() const { return on_; }
    // How much of the screen below shows: 0 nothing, 1 all of it.
    float reveal() const { return !on_ ? 1 : tween::smoothstep((time_ - leave()) / (end() - leave())); }
    float seconds() const { return time_; }
    void draw(DrawList & l, const Fonts & f) const;

  private:
    float leave() const { return reduced_ ? 0.7f : kLeave; }
    float end() const { return reduced_ ? 1.0f : kEnd; }
    float time_ = 0;
    bool  on_ = false, reduced_ = false;
};

}  // namespace veyra::ui
