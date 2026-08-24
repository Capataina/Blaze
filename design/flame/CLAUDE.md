# design/flame — the ignition flame: references, corpus, and the approved engine

The GUI's ignition flame was designed by iterative taste-elicitation on 2026-08-24 — eleven versions in roughly an hour, most of them rejected. This folder preserves everything needed to continue without re-walking any of it: the reference animations, the extracted frame corpus, the final lab page containing the approved engine, and this record of what failed and why.

**The approved result is `flame-lab.html` (v11), "THE COMBINATION".** It is the spec for `crates/blaze-gui/src/draw_organic_ascii_flame.rs`, which must be ported to match it.

## The map

```
design/flame/
├─ CLAUDE.md            this file — the iteration record and the approved parameters
├─ flame-lab.html       v11, FINAL: the approved engine, runnable in any browser
│                       (open it beside flame-data.js; they load together)
├─ flame-data.js        the corpus: all 149 gif frames as 38-wide ASCII level
│                       grids, ~355 KB — the data the engine walks and learns from
├─ reference-gifs/      the four owner-supplied reference animations
│  ├─ torch.gif         stable base, waist, top shreds into fragments
│  ├─ pocket.gif        small, quick, frequent pinch-offs
│  ├─ anime.gif         whole-body squash & stretch (owner ranked this shape LOWEST)
│  └─ cel-campfire.gif  flat two-tone, swarm of red fragments
└─ extracted-frames/    every frame as PNG (149 files) plus four 3×3 contact
                        sheets (sheet-*.jpg) used to study the motion
```

Licence caveat: the reference gifs are third-party (Giphy/Tumblr sourced). The repo is private; before the app ships publicly, either confirm the licences or regenerate the corpus from self-made footage using the same converter (the pipeline in this folder makes that a one-command swap).

## The approved engine (v11), precisely

Three layers, each answering one of the owner's demands:

1. **Sequencing — the P1×P5×P14 combination.** A video-texture walk over the 149-frame corpus (Schödl-style): from frame *i*, go to its natural successor, or with p=0.32 jump to a frame that resembles that successor. Jumps are **similarity-thresholded** (target must be within 1.35× the median natural-successor distance) — rank-only neighbours caused visible teleporting. The config carries torch-weighting (~3:1) and an anime allowance (0.33), but **measured behaviour is stronger than the weights suggest: the walk never leaves the torch at all** — 6000 frames × 4 seeds gives source hits `[6000, 0, 0, 0]`, with ~305–326 genuine jumps all landing inside the torch, because the similarity threshold is tight enough that no torch frame has a non-torch candidate. The other three gifs contribute only through the eigenbasis, which is built over all 149 frames. The Rust port pins this with a test named after the finding; do not "fix" the walk into a source mix — the approved look *is* the torch-only walk. A six-component eigenflame field (PCA over the corpus via Gram-matrix power iteration, coefficients on slow value-noise walks, amplitude 0.45) is added to every frame, so no displayed frame is ever a raw corpus frame. Transitions crossfade over ~0.2 s with smoothstep easing.
2. **Rendering — depth-gradient ASCII.** Per frame: temporal-smoothed field (display chases target at 0.45/frame), one-glyph horizontal dilation, then a two-pass chamfer distance transform gives each cell its depth into the body. Colour = smooth five-stop gradient positioned **20/20/20/40**: deep red rim `#6E1A10` → `#C43A18` → `#F6821F` → `#FFC96B` → near-white `#FFF8E1` owning the top 40%. Glyphs by the same depth from `· : ; ! * c o x % & # @` — **no block glyphs anywhere**; `█` stacked into solid bars and was banned. New cells fade in through the rim colours (emergent, owner liked it).
3. **Volatility — two timescales.** The walk is only the slow envelope. A high-frequency turbulence field (`vnoise` at cell scale, time coefficient ~7.5) multiplies the display field every frame at 30 fps, boiling the rim and shimmering the interior. This is what separates "fire" from "observable slideshow": real flame's surface decorrelates far faster than its pose.

Everything is hash/value-noise driven: no RNG state, no loops, provably non-repeating.

## The iteration record — what failed, in order, and the owner's words

This is the section that saves the next session an hour. Every row was built, shown, and judged.

| v | Approach | Verdict |
|---|---|---|
| v1–v2 (in-app + first grid) | hand-built cellular/parametric flames | flame "flat", like "a jet engine"; wanted the emoji's layered look |
| v3 (16 grid) | parametric emoji teardrop + variants | shapes "too symmetrical, too proper"; motion sinusoidal = wrong; picked F7/F15 shapes, F1/F9/F16 animation, F10/F11 branch-dissolve |
| v4 | blob metaballs (round base, detaching floaters) | closer, but still not the gifs; owner sent 4 reference gifs |
| v5 | hand grammar from reading the gifs (pinch-off, chaos gradient) | proportions wrong: fat eggs vs slender 2.6–2.9 aspect |
| v6 | measured stats (width profile, spine amps) in a spine model | **"squiggly lines"** — unit error first (amps in frame units), then the deeper failure |
| v8 | 16 procedural generators on measured data | **"no way you believe these look like the animations"** — model-class error: spine-with-widths makes ribbons; the gifs are wide coherent masses |
| v7 | direct gif→ASCII conversion (the corpus is born) | **"a lot better"** — the LOOK approved; but "you didn't write an algorithm; it must be procedural, not a repeating animation" |
| v9 | corpus synthesis: video-texture walk + eigenflames | approved family; owner picked P1 × P5 × P14 |
| v10 | the combination | staggering → fixed with thresholded jumps, 5-frame eased blends, drift-free pacing |
| v11 | render rework | "too monotone, not ASCII characters, colour bands not smooth, still a morphing slideshow" → depth-gradient ASCII + 20/20/20/40 + two-timescale volatility. **Accepted for the app**; a dedicated session later to perfect |

## The five traps, so they are never re-entered

- **Hand-modelling loses to learning from data.** Three full 16-grids of parametric engines failed against one afternoon of corpus methods. If the target is "look like X", extract X's frames and synthesise from them; do not adjective-tune coefficients.
- **A spine-with-widths model renders ribbons, not flames.** However well-measured its parameters. The reference bodies are wide coherent masses whose outlines change by whole lobes.
- **Measured statistics have units.** The spine amplitudes were fractions of body width; applied as fractions of frame they produced 3× overshoot and the "yoga snakes".
- **Quantised crossfades read as slides.** Continuity needs a continuous field, temporal smoothing, and ≥30 fps — and even then it reads as "observable" until a fast second timescale is layered on. One timescale is the slideshow; two is fire.
- **Luminance-mapping the gifs makes monotone.** Their interiors are uniformly bright, so colour must come from *depth into the silhouette* (distance transform), not from source brightness.

## Status and next

Accepted as the app's ignition flame 2026-08-24, explicitly as a stop-gap-quality decision: "let's spare a session for this later and perfect it." The port target is `crates/blaze-gui/src/draw_organic_ascii_flame.rs`; the corpus ships in the crate's assets. Iterating happens against `flame-lab.html` first (browser, seconds per round), then ports — that workflow is itself a lesson from this hour.
