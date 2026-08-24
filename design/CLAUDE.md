# design — visual design artefacts and their iteration records

Design work for Blaze's user-facing surfaces: reference material, generated assets, browser-based labs used to iterate on a look before it is ported into the app, and the records of what was tried and rejected. Code lives in `crates/`; this folder holds the material code is built *from*.

The working method this folder exists to support, learned the expensive way: **iterate visuals in a self-contained HTML lab first** (seconds per round, judged directly in a browser), port into the app only after the look is approved, and record every rejection so no session re-walks it.

## The map

```
design/
├─ CLAUDE.md   this file
├─ gui-mock/   the approved GUI design reference: the browser mock the whole
│              app is being redesigned against — see its own CLAUDE.md
└─ flame/      the ignition flame: four reference gifs, the 149-frame ASCII
               corpus, the approved v11 engine (flame-lab.html), and the
               eleven-version iteration record — see its own CLAUDE.md
```

## Place in the whole

Feeds `crates/blaze-gui` (each lab's approved result is the spec for a rendering module there). The GUI's overall design record lives in the root `CLAUDE.md` decision record; this folder carries the per-artefact depth that record only points at.
