# design/gui-mock — the approved GUI design reference

One file: `blaze-gui-mockup.html`, the browser mock the owner approved on 2026-08-24 as the design for `crates/blaze-gui`. Promoted here from session scratch the same day, when the first egui port carried the mock's data and geometry but visibly not its design — the owner's verdict on that port, near verbatim: "a lot of the actual designing seems like it didn't make it in… you need a total redesign of every page, the buttons, the components, everything."

**This file is the design authority for the app's look.** When an egui page and the mock disagree visually, the mock wins until the owner says otherwise. It covers the shell (hover nav rail), the ignition, the animation-first landing page, and the three-column race lane with its crossover-prediction chart; pages beyond those (guessed-right, guessed-wrong, matrix, designer) inherit its component language rather than having their own mock.

Open it beside a `--screenshot` capture of the corresponding app page; that side-by-side is the fidelity check. **Render it headlessly rather than opening a browser window** — see the next section, which is a standing constraint rather than a preference.

## Rendering the mock without a window

The owner's machine is in active personal use, and the standing constraint on this whole redesign effort is that **nothing may open a visible window, steal focus, or appear on screen**. That rules out opening this file in a browser, and it rules out the chrome-devtools MCP, which drives a visible Chrome.

Headless Chrome from the command line satisfies it and is what produced the reference captures:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --disable-gpu --hide-scrollbars --virtual-time-budget=3000 \
  --screenshot=out.png --window-size=1440,920 \
  "file:///Users/atacanercetinkaya/Code/Blaze/design/gui-mock/blaze-gui-mockup.html"
```

Two things about that command are not obvious and both were found by walking into them.

**The ignition overlay swallows every naive capture.** `#ignition` is fixed over the whole viewport and only clears when its own interval reaches 100%, which `--virtual-time-budget` does not reliably drive to completion. A capture taken as-is is a picture of the launch screen, whatever page you meant to photograph. The fix is to copy the file to scratch and neutralise the overlay before capturing — set `#ignition` to `display:none`, move the `page on` class onto the section you want, and force `.rev{opacity:1;transform:none}` so nothing is caught mid-reveal. The rail can be pinned open the same way, with `#rail{width:248px}` plus `opacity:1` on `.word`, `.lab` and `.provenance`.

**Capture at both sizes.** 1440x920 is the app's default window and 1080x720 is its enforced minimum. The mock holds roughly 34pt of side inset at *both*, which is the evidence behind the app's edge-inset law: breathing room is not something the design gives up when the window gets small.

The captures themselves are deliberately not committed. They are reproducible from this file in one command, so they are scratch artefacts rather than design sources, and a stale PNG beside a live mock is a second authority waiting to contradict the first. The working method (recorded in `design/CLAUDE.md`) is iterate-in-HTML-first, port-after-approval — this mock is the artefact that workflow produced, and the port's fidelity gap is why per-page redesign agents compare against it screenshot-by-screenshot.

## The map

```
design/gui-mock/
├─ CLAUDE.md             this file
└─ blaze-gui-mockup.html the approved mock: dark research-platform shell,
                         flame-ramp accents, hover nav rail, landing page,
                         three-column race lane with crossover chart
```

## Place in the whole

Feeds `crates/blaze-gui` (the design being ported). Sibling `design/flame/` owns the ignition flame's own approved engine — the flame in this mock is superseded by that folder's `flame-lab.html` v11, which the crate already ports cell-for-cell; use this mock for everything except the flame.
