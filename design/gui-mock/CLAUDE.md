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

## The type stack this mock authorises, and why the capture can lie about it

The mock declares three families and the weights it is entitled to use, in the stylesheet link on line 8 and the CSS variables just below it:

```
--disp   Space Grotesk    400 · 500 · 700    headings, clocks, result figures, buttons
--body   Inter            400 · 500 · 600    prose
--mono   JetBrains Mono   400 · 500 · 700    every number, log line and axis label
```

`crates/blaze-gui` bundles those families locally as of 2026-08-24 and its own `CLAUDE.md` owns the port's side of this — which faces, which licence, and the one weight it cannot serve (Inter 600, the mock's `.hero p b`, because the port ships Inter as a variable font instantiated at Regular). What belongs *here* is only what the design specifies; do not restate the bundling detail.

**The mock loads all three from Google Fonts over the network, and carries no `@font-face` of its own.** Its declared fallbacks are `-apple-system` and `Menlo`, so a capture taken with no network — or with the request blocked — renders in San Francisco and Menlo and still looks like a finished, plausible design. Nothing errors and no glyph is missing; it is simply the wrong typeface, which is the same failure shape as every other trap in this folder.

**Confirmed by measurement on 2026-08-24, rather than reasoned from the markup.** The same page was captured twice, differing only in whether the font requests resolved:

```
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu \
  --window-size=1440,920 --virtual-time-budget=6000 --screenshot=mock.png \
  [--host-resolver-rules="MAP fonts.googleapis.com 127.0.0.1,MAP fonts.gstatic.com 127.0.0.1"] \
  file://<this folder>/blaze-gui-mockup.html
```

The two PNGs differ. With the fonts resolving, the ignition wordmark is Space Grotesk — flat-apexed `A`, geometric `Z`. With them blocked it is the system sans, and **the blocked capture looks entirely finished**: the flame renders, the layout is correct, nothing is missing and nothing is flagged. Neither `Space Grotesk` nor `Inter` is installed on this machine, so there is no local copy to rescue the render.

**Why this matters more now than it did last week.** As of `d3b9eec` the Rust port bundles the real faces as crate assets, so *its* typography is local and always correct while the reference's depends on the network. That inverts the usual assumption: when a heading looks different between an app capture and a mock capture, the instinct is that the app has drifted, and the likelier explanation is now that the mock capture is the void artefact. Confirm the reference rendered in the right faces before treating any typographic difference as a defect in the port.

That matters more now than it did before the port bundled the real faces. The side-by-side this file exists to support compares mock against app, and the app's faces are local and always correct — so a mismatch in headings reads as *the app being wrong* when the defective artefact is the reference. Before trusting any side-by-side, check the capture's own headings are geometric Space Grotesk rather than San Francisco; if they are not, the capture is void and no conclusion about the app survives it.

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
