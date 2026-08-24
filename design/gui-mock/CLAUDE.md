# design/gui-mock — the approved GUI design reference

One file: `blaze-gui-mockup.html`, the browser mock the owner approved on 2026-08-24 as the design for `crates/blaze-gui`. Promoted here from session scratch the same day, when the first egui port carried the mock's data and geometry but visibly not its design — the owner's verdict on that port, near verbatim: "a lot of the actual designing seems like it didn't make it in… you need a total redesign of every page, the buttons, the components, everything."

**This file is the design authority for the app's look.** When an egui page and the mock disagree visually, the mock wins until the owner says otherwise. It covers the shell (hover nav rail), the ignition, the animation-first landing page, and the three-column race lane with its crossover-prediction chart; pages beyond those (guessed-right, guessed-wrong, matrix, designer) inherit its component language rather than having their own mock.

Open it directly in a browser beside a `--screenshot` capture of the corresponding app page; that side-by-side is the fidelity check. The working method (recorded in `design/CLAUDE.md`) is iterate-in-HTML-first, port-after-approval — this mock is the artefact that workflow produced, and the port's fidelity gap is why per-page redesign agents compare against it screenshot-by-screenshot.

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
