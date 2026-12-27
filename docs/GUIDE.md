# AURA 2: real-time GPU camera FX studio

AURA 2 has eight live effects, rendered on the GPU in HDR at 60 fps and controlled with your hands:

- Bend light with a black hole.
- Become a galaxy of 200,000 stars.
- Stir real fluid smoke.
- Summon rune circles and throw fireballs.
- Call lightning from a storm sky.
- Ripple the screen like water, or turn into liquid chrome.
- Charge an energy aura.
- Freeze time in bubbles.

```powershell
pip install -r requirements.txt
python main.py
```

The MediaPipe models (~12 MB) live in `models/` and download automatically on first run if they're missing. The original CPU version is still included: `python main.py --classic`.

## The effects

| # | Effect | What to do |
|---|--------|-----------|
| 1 | **Spirit Smoke** | A real-time GPU fluid simulation (stable fluids with vorticity). **Sweep your hands** to stir glowing smoke; **pinch** for a burst. Your body trails smoke as you move. `B` turns body smoke on/off, `V` puts the smoke in front of or behind you, `C` clears it. |
| 2 | **Event Horizon** | Hold up **both hands** and a black hole opens between them, gravitationally lensing the camera image, with a photon ring and an accretion disk. Hand distance sets its size. **Pinch** one hand for a pocket black hole. Let go and it collapses in a shockwave. `P` color. |
| 3 | **Power Surge** | An energy aura of flames rises off your silhouette. **Clench your fists** to charge it: the screen shakes and electricity crawls over your outline. **Open your hands** to release a shockwave. `Space` instant burst, `P` energy type (ion, solar, crimson, void, toxic). |
| 4 | **Stardust** | About 200,000 GPU-simulated stars fly in and form a pointillist image of you. **Sweep** to scatter them. Make a **fist** to pull the universe into a spinning galaxy, then **open your hand** for a supernova. `Space` big bang, `P` palette, `C` reset. |
| 5 | **Sorcerer** | **Open a palm** for a procedural rune circle. Raise **both palms** for a summoning circle with energy arcing between your hands. **Point** to draw glowing spell trails. **Pinch** to conjure a fireball and throw it by flicking your hand. `Space` nova, `P` element. |
| 6 | **Stormcaller** | Your room becomes a living storm sky with rain splashing off your head and shoulders. **Point** and lightning strikes your fingertip. **Both palms open** makes electricity arc between them. **Pinch** holds a plasma orb. `Space` smite, `W` weather, `P` color. |
| 7 | **Liquid Glass** | The frame is a water surface (wave equation). **Fingertips** and your **moving body** make ripples that refract, split light into colors and catch highlights. **Pinch** to splash. `V` turns *you* into liquid chrome (silver, gold or iridium), `D` toggles rain drops. |
| 8 | **Chrono** | A GPU ring buffer of the last ~1.6 s of video. **Echoes** gives rainbow after-images of your past self, **slit-scan** smears time down the frame, and **time ripple** spreads waves of time from your hand. **Pinch** to freeze a moment inside a floating bubble. `V` mode, `C` pops the bubbles. |

## Controls

**Hands only:** point at the **MENU** button (top right) and hold for a moment. The effect picker opens. Point and hold on a tile to switch.

| Key | Action |
|-----|--------|
| `1`–`8` | jump to an effect |
| `←` / `→` | previous / next effect |
| `M` or `Tab` | open/close the effect menu (you can also click tiles) |
| `S` | screenshot → `captures/` |
| `R` | start/stop video recording → `captures/*.mp4` |
| `F` / `F11` | fullscreen |
| `H` | hide/show the HUD |
| `Q` / `Esc` | quit |

Screenshots and recordings capture the clean effect without the HUD.

## Command-line options

```powershell
python main.py --mode stardust  # start in an effect: smoke, horizon, surge, stardust, sorcerer, storm, glass, chrono
python main.py --cam 0          # force a camera index (default: auto-detect, remembered in aura_settings.json)
python main.py --demo 12        # auto-tour: next effect every 12 seconds
python main.py --benchmark 40   # quit after 40 s and print the average FPS per effect
python main.py --selftest       # render every effect offscreen with a synthetic person (captures/aura2_*.png)
python main.py --classic        # the original CPU version (AURA 1, nine effects)
```

## Tips

- **Black screen with a red banner?** Your webcam is sending black frames. Open its privacy shutter, or press your laptop's camera key. The picture appears as soon as the camera does.
- **Light your face from the front.** Tracking and body segmentation get much better.
- Stand about 1–1.5 m back so your hands fit in frame.
- If a virtual camera (such as OBS) opens instead of your webcam, pass `--cam N`.

## How it works

AURA 2 is a small GPU engine (Python + moderngl/OpenGL 3.3 + GLFW). MediaPipe runs on worker threads while the GPU renders.

- `aura/glcore.py`: shader cache, fullscreen passes, render targets, ping-pong buffers, and a GLSL library (noise, fbm, color helpers).
- `aura/post.py`: an HDR pipeline with a 13-tap downsample / tent-upsample bloom chain, ACES tonemapping, chromatic aberration, vignette, film grain, flash, shake, and the glitch transition between effects.
- `aura/inputs.py`: camera capture plus MediaPipe (hands and selfie segmentation) on a background thread. Hands are interpolated to render rate. The camera image and body mask are uploaded as (mipmapped) textures.
- `aura/sprites.py`: instanced, motion-stretched HDR spark particles and glowing ribbons (lightning, spell trails).
- `aura/ui.py`: SDF UI (rounded rects, rings, glows, text textures), the HUD, and the hand-driven menu.
- `aura/effects/*.py`: one file per effect. Each one sets `needs`, implements `update()` / `render()` into the HDR scene, and adds an entry to `EFFECTS` in `aura/effects/__init__.py`.
- `aura/selftest.py`: drives every effect offscreen with scripted gestures, times the GPU and writes contact sheets.

The classic CPU version lives in `studio/` (OpenCV rendering), and AURA 2 reuses its camera and tracking modules.
