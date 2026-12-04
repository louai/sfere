# sfere guide

sfere follows a glowing contact-juggling ball with a webcam and draws visuals around it that react to the music. The camera is used only to find the ball: the output shows rendered graphics, never the room or the performer.

This guide covers setting up for a show, every part of the control window, touch screens, and adding your own shaders. The same text is in the **Help** tab of the control window.

## What you need

- A webcam that can see the whole performance area. A Logitech C920 at 720p and 30 fps works well.
- A ball with a light inside it, ideally a saturated color (red, green, blue or purple).
- A dim room. sfere works in a lit room too, but a dark stage gives the cleanest tracking.
- Music, from any of these:
  - another app on the same computer (a music player, a DJ app, a browser tab);
  - a microphone or line-in;
  - several of these mixed together.
- A projector or second display for the output. Without one, the output stays in a window.

## Starting sfere

Open **sfere** from the app drawer, or run it from a terminal:

```
.venv/bin/python -m sfere
```

Two windows open:

- **sfere — output**: the visuals. If an external display is connected, the output opens there in a window. Press F (or **Fullscreen**) to fill that display, and F or Esc to go back to a window on the same display.
- **sfere — control**: everything you adjust during setup and the show. It opens on the laptop's own screen.

sfere remembers your calibration, audio sources and output settings in `~/.config/sfere/settings.toml`, and your scenes in `~/.config/sfere/scenes.json`, and restores them at the next start.

## The control window

The top of the control window is always visible:

- **Status line**: frame rate, the current scene, whether the ball is found, and the tempo. The yellow bar flashes on every beat.
- **Output preview**: exactly what the output window shows.
- **Show buttons**: Fullscreen, Black out, Freeze, Pause rendering, Tap tempo and Mirror. **Freeze** holds the picture but keeps drawing it; **Pause rendering** stops drawing the output altogether (black out first if the wall should go dark). Each button lists its keyboard shortcut. A highlighted button means that mode is on.
- **Scene**: a dropdown of every scene. Pick one to crossfade to it. The number in front is its key.
- **Messages**: shader errors and other warnings, in orange.

Below that, eight tabs hold the settings: Camera, Projection, Audio, Music, Scenes, Output, Debug and Help.

## 1. Camera: calibrate the ball

**Webcam** at the top of the Camera tab picks the camera, among those connected; **Picture** picks its size and frame rate (a higher frame rate follows the ball more closely; a global-shutter camera at 90 fps is ideal). If the webcam in the settings isn't connected, sfere uses another that is and says so. Keep the exposure shorter than a frame (11 ms at 90 fps), or the camera sends fewer frames. After changing camera or picture, run the projection setup again.

The Camera tab shows the webcam image with the detected ball pixels painted green.

1. Hold the lit ball where the camera can see it.
2. Tap or click the ball in the camera image. sfere reads its color and sets the hue, saturation and brightness thresholds. The line under the image confirms the values, or says "Nothing bright there" if you missed.
3. If a lamp, sign or reflection also turns green, drag a box over it to add an **exclusion zone** (a right-drag works too). The ball is never tracked inside a zone. **Clear zones** removes them all.
4. Move the ball around the whole performance area and check that the green covers it everywhere.

The **Camera** section at the top of the tab holds everything that changes the camera's picture: exposure, gain, focus, the camera's own zoom, pan and tilt, mirror, digital zoom and crop.

Other settings:

- **Mirror**: flips the camera image left to right, so moving the ball to your right moves it right on screen.
- **Tracking profile**:
  - **dark** suits a dim stage;
  - **lit** suits a lit room: it also asks for the ball's bright white core, which rules out red clothes and furniture;
  - **auto** picks between them.
- **Ball hue, Hue tolerance, Min saturation, Min brightness**: the thresholds that calibration sets. Fine-tune them by hand if needed.
- **Zoom and crop**:
  - **Zoom** (1 to 4×) makes the tracker look at part of the picture, scaled up, so a small or distant ball gets more pixels. Move the zoomed area with **Zoom center**, or press **Center on the ball**. The Camera view shows what the tracker sees.
  - **Drag a crop on the view**, then drag a box: the ball only counts inside it (blue). **Clear the crop** removes it.
  - Neither changes the calibration, the exclusion zones or the projection setup.
  - **Camera zoom, pan and tilt** (for cameras that have them, like the C920) change what the camera itself sees, at its full resolution. Run the projection setup again after changing them.
- **Exposure and Gain**: the webcam's own settings, for cameras that allow it. A short exposure keeps the ball sharp when it moves fast. sfere puts the camera back the way it found it when it exits.

### Playing a video instead of the webcam

Open **Play a video instead of the webcam** in the Camera tab. It lists sfere's recordings, newest first, then the clips in `~/Videos/Camera`. Choose one and press **Play** (or double-click it); **Back to the webcam** returns to the live camera.

A camera recording made with **Separate videos** plays together with the music recorded alongside it, so the whole session replays: the ball, the beats and the visuals. Stacked recordings are listed too, but their top half is the visuals, so the ball isn't tracked well in them.

## 2. Audio: choose the music

- **Audio from other apps** lists the computer's outputs. Tick one to hear whatever plays through it. The default output is ticked at first start.
- **Inputs** lists microphones and line-ins.

You can tick several sources; they are mixed. Each one has a level meter and a **gain** slider. If a source stops working (unplugged, muted at the system level), its status appears next to it in orange and sfere carries on with the others.

The bars at the top show the energy in four bands: sub, bass, mid and high. Under them, the spectrum.

**Tempo** locks within a few seconds of steady music with a kick drum. If it can't lock (a track without drums, a live band), tap **Tap tempo** in time with the music, at least three taps.

**Latency offset** shifts the beat earlier or later. Use it when the visuals hit consistently before or after the music, for example with a microphone across a large room.

The **File player** plays an audio file through sfere for testing at home.

## 3. Scenes: pick and edit the look

A scene is a stack of effect layers plus post-processing. sfere comes with eighteen:

| Scene | Look |
|---|---|
| 1 Rave | Ribbon trail, sparkles on onsets, rings and shockwaves on beats |
| 2 Museum | The path drawn as a slow constellation of stars |
| 3 Cosmic | Satellites orbiting the ball, the spectrum as a halo, a kaleidoscope |
| 4 Ember Storm | A comet tail of embers that rises with the sub-bass |
| 5 Light Painting | Long-exposure trails that build up over time |
| 6 Neon Shaders | Downloaded-style shaders: hexagons, a plasma orb, a radial burst |
| 7 Ink Tunnel | A tunnel and multipass ink trails |
| 8 Slipstream | Four trails and a spray of sparks follow the ball's direction and speed; each glows with one part of the music: sub-bass (pink), bass (orange), mids (aqua), highs (blue) |
| Halo | Rings on the beat and three slow satellites around a golden glow |
| Comet | A long icy tail shedding embers that fall away |
| Calligraphy | Brush strokes that fade over a few seconds: thin when the ball moves slowly, broad when it's fast |
| Sparkler | Gold sparks thrown along the ball's path, a burst on every beat |
| Pulse | Thin rings on every beat and a glow that breathes with the sub-bass |
| Fireflies | Slow amber lights drifting off the ball, others circling far out |
| Silk | Four long ribbons, one per band of the music, fanning out as the ball speeds up |
| Meteor Shower | Bursts on the beat that fall as streaks, with a light rain of embers |
| Vortex | The path's echoes turn and spread out across the wall |
| Breadcrumbs | A dotted line of stars where the ball has been, and a ring when it stops |

The last ten are made for [front projection](#front-projection-the-camera-on-the-projector), and work as well on a screen.

Switch scenes with the **Scene** dropdown at the top, or the keys 1 to 9 for the first nine scenes. The Scenes tab edits the current scene. Every change is kept: switch away and back, or restart sfere, and the scene is as you left it.

### Cycling through scenes

sfere can change scenes by itself, for a long set or an installation. Turn it on with **Cycle scenes** at the top of the control window, the A key, or **Cycle through the scenes** in the Scenes tab. The button counts down to the next change.

- **Every**: how long each scene stays, from 5 seconds to 10 minutes.
- **Order**: the dropdown's order, or **Shuffle**, which picks a different scene each time.
- **Change on the beat**: when sfere has locked onto the tempo, a change waits for the next beat (at most two seconds), so it lands on the music.

Each change uses the crossfade. Picking a scene yourself starts the countdown again, so the cycle never cuts straight into a scene you just chose.

### Managing scenes

- **New**: a new scene with a simple backdrop and the orb, placed after the current one.
- **Duplicate**: a copy of the current scene, to try changes without losing the original.
- **Rename**: type a new name, then **Save name**. Names must be unique.
- **Move earlier, Move later**: change the order of the dropdown, and which number key picks the scene.
- **Reset to preset**: puts a built-in scene back the way sfere ships it. Duplicates and new scenes don't have it.
- **Delete**: removes the scene after you confirm. It can't be undone. The last scene can't be deleted.

### The look

- **Crossfade**: how long a change of scene takes.
- **Palette**: four colors the effects take their colors from. Tap a swatch to change it.
- **Post** settings control the whole image:
  - **decay**: how long trails linger;
  - **bloom**: glow around bright areas;
  - **exposure**: overall brightness;
  - **zoom, rotate**: make the feedback trails drift;
  - **kaleido**: kaleidoscope mirrors, folded around the ball.

### Layers

A scene is a stack of layers. The list shows the top layer first. Filter shaders, like blurs and color effects, process the layers below them. Open a layer to see its settings and tools:

- **On**: turn the layer off without removing it.
- **Up, Down**: move it in the stack.
- **Duplicate**: add a copy just above it.
- **Reset**: default settings and no bindings.
- **Remove**: delete the layer.

If a layer's shader file is missing, the layer says so and keeps its settings. It works again once the file is back.

**Add a layer** lists every built-in effect and shader (over 200). Type in **Search** to filter, then tap or click one to add it on top.

### Making settings follow the music

The **♪** button in front of a setting makes it follow the music or the ball's movement. Choose what drives it:

- **Sub-bass, Bass, Mids, Highs, Loudness**: the energy in the music;
- **Beat pulse**: a flash on every beat; **Beat phase**: a ramp through each beat;
- **Ball speed, Ball acceleration, Ball curve**: how the ball moves.

Then set the value **When quiet / still** and **When loud / fast**. sfere moves the setting between the two. **Smoothing** slows the changes down: 0 follows instantly, higher values glide. A highlighted ♪ means the setting is following something; choose **Nothing** to set it by hand again.

## DJ set from your movement

sfere can play the music too: it reads a tempo from the way you move the ball, finds dance tracks at that tempo on Audius, and mixes them like a DJ. Open the **Music** tab, choose a genre and press **Start set**, or press J.

- **Tempo from your movement.** sfere times how often your loops and arcs repeat, and counts each one as a beat. It moves that tempo into the genre's range by doubling or halving it (house is 118–128 BPM, for example). The bar beside it shows how steady your movement is. The target only changes once a new tempo has held for about six seconds, so a single fast flick doesn't change the music.
- **Genres.** sfere comes with eight:

  | Genre | BPM | Found by |
  |---|---|---|
  | House / tech house | 118–128 | Audius's House, Tech House and Deep House |
  | Techno | 125–140 | Audius's Techno |
  | Trance / progressive | 128–140 | Audius's Trance and Progressive House |
  | Drum & bass | 165–178 | Audius's Drum & Bass and Jungle |
  | SWANA house | 118–126 | Arabic, oriental, Persian and Turkish house: keywords, kept to house and electronic tracks |
  | SWANA dance | 95–135 | Dabke, shaabi, raï, mahraganat, khaleeji and Arabic dance: keywords |
  | Bhangra | 90–110 | Bhangra, dhol and Punjabi: keywords |
  | Desi club | 118–130 | Bollywood, Punjabi, Hindi and desi club music: keywords |

  Audius sorts music into its own genres, which have no place for SWANA (Southwest Asian and North African) or South Asian dance music, so those genres are found by keywords in the tracks' titles, tags and descriptions. Audius's catalog of them is smaller and more mixed than its house or techno: dabke, shaabi and mahraganat in particular are rare there.
- **Editing genres.** Open **Edit genres** in the Music tab to change the selected genre or make your own:
  - **Slowest BPM, Fastest BPM**: the range your movement's tempo is moved into, and where tracks are picked.
  - **Also use tracks tagged at half or double tempo**: bhangra and dabke are often tagged in half time; this counts them at the range's tempo.
  - **Keywords**: words a track's title, tags, description or artist must contain, as a whole word ("desi" doesn't match "desire"; accents don't matter, so rai finds raï).
  - **Leave out titles with**: words that rule a track out, such as "type beat" (instrumentals made for rappers).
  - **Only these Audius genres**: without keywords, the genres searched; with keywords, the genres kept.
  - **Never these Audius genres**: genres left out, such as metal or podcasts that happen to mention a keyword.
  - **Try the search** counts the tracks the genre finds near the current tempo, so you know whether there are enough for a set. **New genre**, **Duplicate**, **Delete** and **Reset to sfere's genres** manage the list. Changes apply to the next tracks picked, even during a set.
- **Picking tracks.** sfere searches Audius for tracks in the genre near the target tempo and picks ones in a key that blends with the track playing, never the same track twice and never the same artist twice in a row. The next three are listed under **The set**; **Audius** opens a track's page.
- **Mixing.** Each track is sped up or slowed down, without changing its pitch, to the set's tempo, so the beats of two tracks line up. sfere mixes into the next track on a bar near the end of the playing one: the two play together over the mix length (16 bars by default), and halfway through their basslines swap. **Skip to the next track** mixes in on the next bar, over 4 bars.
- **Following you.** When your movement speeds up or slows down, the playing track follows, up to 2 % every 8 bars, and the next tracks are picked at the new tempo. **Lock the tempo** holds it where it is; **Set it by hand** sets a tempo yourself. Turn off **Speed up or slow down the playing track to follow** to change tempo only between tracks.
- **What sfere listens to.** During a set the visuals follow the set itself, so other apps' sound is muted for sfere's ears (not for yours).

To keep a track you like, press **♡** beside it in **The set** (it turns into a red **♥**), or press **L** while it plays. **Shift+L**, or the ♡ on the row marked ◀, favorites the track that played before it, which is handy when you only notice you liked a track once the next one has mixed in. After a set stops, that row shows the last track it played. **Favorites** in the Music tab lists them, with links to Audius; they're saved in `~/Music/sfere/favorites.json` and `favorites.m3u`. A set in the genre a favorite was made in adds it to the tracks it picks from whenever it's near the tempo, and picks it a little more often (**Pick favorites more often** turns that off).

The music comes from Audius (audius.co), an open platform where artists share their tracks. Tracks are downloaded for the current set only and deleted when it stops; the set list (artists, titles, links) is saved to `~/Music/sfere` as an `.m3u` playlist and a `.json` file. Credit goes to the artists shown. Playing a set at a public or paid event may need a performance licence from the venue, as with any recorded music.

## 4. Output: the projector

- **Fullscreen on ...**: one button per display. **Back to a window** returns to a normal window.
- **Frame rate**: match the display, or a lower rate to save power and heat.
- **Open the output on an external display (at start and when one is plugged in)**: on by default. sfere always starts with the output in a window; press F to make it fullscreen. Turn this off to leave the output window wherever it opens.
- **Render scale**: renders at a fraction of the display's resolution. Lower it if the frame rate drops.
- **Aspect**: how the camera's view maps onto the output. **fit** keeps the whole view, **fill** crops it to fill the screen, **stretch** fills it without keeping the shape.
- **Flip horizontally**: for rear projection. **Flip vertically**: for a projector mounted upside down.
- **Black out**: fades the output to black. It fades back in when you turn it off.
- **Debug marker**: a green cross on the output where sfere places the ball, and a beat flash in the corner.
- **Control window**: touch-screen settings; see [Using a touch screen](#using-a-touch-screen).

### Recording

Press **Record** at the top of the control window, or the R key. The button turns red and counts the time; press it again to stop. A recording saves up to three files in `~/Videos/sfere`, named by the time it started:

- **...-output.mp4**: what the output shows, with the music.
- **...-camera.mp4**: what the camera saw, mirrored like the Camera tab.
- **...-audio.wav**: the music sfere listened to.

The camera file and the WAV file replay the whole session, with the tracking and the beats, so you can try other scenes on it later:

```
sfere --video sfere-...-camera.mp4 --audio-file sfere-...-audio.wav
```

In the Output tab, under **Recording**:

- choose what to record: the output, the camera, or both;
- **Files**: separate videos (the default), or **one video** with the output on top and the camera below it at the same width, with the music. The single video is made when you stop recording, so finishing takes longer: the video is encoded again. It replaces the separate files, so use separate videos if you want to replay the session later;
- **Output size** and **Output frame rate**: 1080p at 30 fps by default. **Full render** records every pixel sfere draws, which makes large files;
- **Folder**: where the files go. **Open folder** shows it.

Recording uses the graphics chip to encode video when it can, so the show doesn't slow down. If the computer can't keep up, a recording skips frames rather than slowing the output; the status line counts them. Finishing a recording takes a moment after you stop it, while the sound is added. This happens in the background: you can keep performing, or quit sfere straight away. If sfere has already quit when the files are ready, a desktop notification says where they are.

### Virtual camera

Tick **Send the output to other apps as a camera named “sfere”** in the Output tab. Other apps then see a camera called sfere: use it in OBS, a video call, or a browser. Choose its size under **Camera size** (1280×720 by default). sfere remembers the setting and starts the camera again next time.

There are two kinds of virtual camera, and sfere uses the best one it finds:

- **PipeWire camera** works without any setup. OBS 30 and later (Video Capture Device, PipeWire), Firefox and Chrome can use it, but some apps, like Zoom, can't.
- **v4l2loopback** works with every app, but needs a one-time install:

  ```
  sudo apt install v4l2loopback-dkms
  sudo modprobe v4l2loopback video_nr=10 card_label=sfere exclusive_caps=1
  ```

  With Secure Boot on, the install asks you to choose a password, and asks for it again on a blue screen at the next restart, to allow the new driver.

## Front projection: the camera on the projector

In this setup the projector lights a wall, you dance in front of it, and the webcam sits on top of the projector, seeing the whole projection. The projector's light falls on you and on the ball, and the camera sees the visuals on the wall. The **Projection** tab makes this work:

- the visuals land on the real ball, wherever it is on the wall;
- a dark disc follows the ball, so the projector never lights it. Lit by the projector, a glowing ball washes out and the camera loses it;
- colors the camera could mistake for the ball are kept out of the projection;
- the picture can be fitted to the wall with four corners, and masks keep light off things like a door or a table.

### Setting up

1. Put the webcam on the projector, pointing at the wall, so the Camera tab shows the whole projection with a little room around it. Keep the camera's lens near the projector's.
2. In the Camera tab, turn on **Fixed focus** and set it so the wall is sharp (0 is far).
3. Press **Black out** (B), hold the lit ball where you perform, and tap it in the Camera tab to calibrate its color. With the projector dark, the camera sees the ball's own light only.
4. In the Projection tab, press **Run the automatic setup**. sfere goes fullscreen on the projector and shows black, white, black-and-white markers and color patches for ten to fifteen seconds. Keep the camera and projector still. People and the ball can stay in front of the wall: they only hide a few markers.
5. When it's done, the tab says how many points it found, the error in projector pixels, and the delay from projector to camera. **Projection mapping** turns on.

Run the setup again whenever the camera or the projector moves, the projector's resolution changes, or you change the camera's exposure: the colors are measured at the exposure you perform with.

### Corners, columns and round objects

The setup also projects black-and-white stripes that measure where every small block of the projector lands, whatever the shape of what it lands on. If the surface isn't flat, for example a corner where two walls meet, a column or a round object, sfere follows those measurements instead of a single plane, so the ball's disc and the visuals still land in the right place. A camera sitting right on the projector sees a corner almost the way the projector does; then one plane may still fit within a pixel or two, and sfere keeps the plane, which is a little more precise.

The setup also finds the flat faces among what it measured: in a corner, the two walls. **Surfaces** in the Projection tab lists them (S1, S2…, outlined in blue in both views) with the share of the projection each takes, and chooses where light goes:

- **Light everywhere**;
- **Only where the camera saw the projection land**: keeps light off whatever the projection spills past, such as beyond the edge of a wall or through a doorway;
- **Only on these surfaces**: tick the faces to light, for example one wall of a corner.

### The camera away from the projector

The camera can stand somewhere else, for example on a tripod a meter from a projector on a desk. Seen from there, the ball sits in front of a different part of the wall than where the projector's light meets it, so sfere needs the camera, the projector and the wall in 3D. Tick **The camera stands away from the projector** in the Projection tab, enter the distance from the camera to the projector's lens (in meters, or pick **feet and inches**), then:

1. Put the camera right beside the projector's lens, looking where the projector looks, and press **Set up near the lens** (a few seconds of stripes). Do this again only if the projector moves.
2. Put the camera at its place, still seeing the projection, and run the automatic setup as usual. Do this again whenever the camera moves.
3. Hold the ball against the wall inside the projection and press **Measure it at the wall**: its size in the camera there gives its diameter, which also makes up for an error in the distance you entered.

Both setups need a surface that isn't flat: the corner of a room, or a box or chair in front of the wall while setting up. sfere works out the camera's field of view itself (or enter it), and reports where it found the camera and the angle of the corner (about 90° means it all fits). The ball's distance from the camera comes from its apparent size, so keep the camera's resolution and zoom the same for both setups and the show.

### The camera's lens

A webcam's lens bows straight lines a little, most toward the edges of its picture. The wall mapping doesn't mind, but working in 3D (the camera apart from the projector) and making the picture for the camera's eye need the camera's picture straightened. **The camera's lens** in the Projection tab:

- **Measured** (the default): the setup measures the lens on the wall's flat faces, where the projector's grid should land without bending. A lens that's straight as far as the setup can tell is left alone.
- **By hand**: how far the picture's corners move when straightened (positive for a lens that bows lines outward, most webcams).
- **Straight**: no correction.

**Show the camera's picture straightened** shows the camera's whole picture as sfere straightens it, with a grid: the room's straight edges, such as the corner, door frames and the ceiling's edge, should run straight.

### Point of view

On a corner or a curved surface a picture can only look undistorted from one place; from anywhere else its straight lines bend where the walls meet. **Point of view** in the Projection tab chooses that place:

- **Projector**: the picture as the projector shows it (as before);
- **Camera**: made for the camera's eye, using the setup's measurements alone;
- **A spot in the room**: made for any eye, such as where the audience sits. This needs the wall in 3D, so the camera must have been set up apart from the projector (above). Two small maps show the room from above and from the side: the measured wall in blue, the projector, the camera in green, the eye in yellow and the point it looks at in orange. Drag the eye and the point, or type their positions (right, up and ahead of the projector). **Eye at the camera** and **Look at the wall's middle** put them back.

**The eye follows the ball** (a spot in the room only) tracks the ball in two axes, from where the camera places it in the room:

- **It looks at the ball (pan and tilt)**: the eye stays where you put it and turns left-right and up-down to keep the ball in the middle of its view;
- **It moves with the ball (left-right and up-down)**: the eye moves sideways and up and down with the ball, staying at the distance ahead you set, so the picture looks undistorted from wherever the ball is across the room.

**Smoothing** sets how quickly it catches up with the ball (longer is calmer). While the ball isn't found the eye stays where it was, and until the ball is first found the eye and point you set are used. The maps show the eye and its sight line as the ball moves them in pink. **No** (the default) keeps the eye still.

The picture fills what the chosen eye sees of the projection, and the numbered corners then work as seen from there: a rectangle you pin looks like a rectangle from that eye.

### The picture on the wall

The tab shows two views: **the projector's picture**, exactly what goes to the projector, and **what the camera sees**, with the projection's outline drawn on it.

- **Corners**: drag a numbered corner in either view to fit the picture to the wall, for example to square it up when the projector points up at the wall. To nudge one, pick it under **Corner 1** to **4** and use the arrows (one pixel at a time, or ten with **10 px steps**). **Reset the corners** fills the whole projection again.
- **Masks**: press **Draw a mask** and click points in either view; **Finish the mask** closes it. No light goes inside a mask. Each mask can be deleted.
- **Test card**: a grid, a circle and numbered corners instead of the scene, to check the corners on the wall.
- **White**: plain white instead of the scene. The ball's disc and the masks show dark against it, so you can see at a glance whether any light falls on the ball.
- **Show the guides on the projection**: while the Projection tab is open, the picture's outline, the corners, the masks and the ball's disc are drawn on the wall too.

### The ball

- **Keep the projector's light off the ball**: the dark disc. **Disc size** is in ball radii; **Extra margin** and **Soft edge** add to it.
- **Delay**: the picture reaches the wall some time after the camera saw the ball (this projector and webcam take about 0.2 s). sfere places the disc, and the visuals, where the ball will be by then, from the curve of its recent path. If the disc trails behind a moving ball, raise **Adjust the delay**; if it runs ahead, lower it. **Stretch along the motion** lengthens the disc along the ball's path to cover small timing errors.
- **Disc offset**: the camera sees the ball from a few centimeters above the projector's lens, so near the wall and far from it the disc can sit a little off. Hold the ball still where you perform, look at it, and nudge the disc with the arrows until no light falls on it.
- **Draw the visuals where the ball will be**: on by default. Off, the visuals trail the ball by the delay.
- **Dim the projection while the ball is lost**: a lit ball is hard to find, so when the camera loses the ball the projection dims until it finds it again.

### The ball's color

The camera doesn't see projected colors as they are sent: the projector's colors, the wall and the camera's white balance all shift them. The setup measures how the camera sees about two hundred projected colors, and sfere works out which of them the tracker could mistake for the ball. Those hues are crossed out on the hue bar in the tab. Scene palettes move to the nearest allowed hue, and anything else in those hues (shaders, blended colors) is shifted on its way to the projector. Calibrating the ball again updates the crossed-out hues at once.

**Margin** widens the crossed-out hues. If the tab warns that projected white looks like the ball, lower the camera's exposure or calibrate the ball again.

### Scenes for front projection

Every light the projector puts on the wall also lands on you, and the camera has to keep seeing the ball through it. Scenes that work well:

- keep the wall dark, with light only where the ball goes: no backdrop, or a very faint one;
- frame the ball instead of covering it: rings, satellites and halos a little way out (the ball sits in its dark disc);
- keep glows moderate: bloom about 1 or less, exposure about 1, some vignette;
- leave the ball's color out of the palette (for a green ball, no greens); the color guard catches the rest;
- start trails a moment behind the ball: the **gap** setting of the trail and band trails effects keeps their brightest part off it.

The ten scenes from Halo to Breadcrumbs follow these rules. Full-screen shaders light the whole wall and the performer; if you use one, keep its **gain** low.

#### Illusions on the wall

Ten more scenes make the wall itself seem to change: **Breach** (a hole torn in it onto a starry depth), **Event Horizon** (a black hole with its accretion disc bent round it), **Maelstrom** (a violent vortex), **Pierced** (a ring of energy turning through the wall, scorching it where it passes through), **Wormhole** (a tunnel whose far end swings toward the ball), **Liquid Wall** (the wall turned to water), **Gateway** (a portal whose chevrons light with the beats), **Abyss** (a quiet well of steps going down), **Rift** (a glowing crack that follows the ball) and **Gravity Well** (the wall's grid sinking into a funnel). Most paint a faint, lit wall around the illusion, so its dark reads as depth; the deeper layers slide against the ball's movement. Each shader's **follow** setting chooses between staying put on the wall (0) and following the ball (1); **size** and **wall** (how brightly the wall around it is lit) are there too. On a corner, set a point of view where people watch from (Projection tab): the depth holds best from there.

A DLP projector shows its colors one after another, on a spinning color wheel. With an exposure shorter than a turn of the wheel, the camera sees projected light as rainbow stripes, and some stripes of almost any color look like a green or cyan ball. With **Steady the projector's colors for the camera** on (the default), the setup notices the stripes and lengthens the camera's exposure to a whole number of turns of the wheel, lowering the gain to keep the brightness, then reads the ball's color again if it is in view. On this projector that took the exposure from 2.4 to 4.2 ms, narrowed the crossed-out hues from most of the circle to the greens, and kept the ball tracked in every scene. The setup's summary says when it changed the exposure.

## Bouncing ball mode

**Bouncing ball (O)** in the toolbar replaces the tracked ball with one of sfere's own, moving through a harmonic shape: a Lissajous figure, a ball bouncing around the edges of the picture or along the floor, a rose, a spirograph or epicycloid, or a harmonograph. Each time the mode comes on, the shape is drawn at random (its family, ratios, phase and slow drift), and **Another shape** draws a new one. The scenes, the visuals' bindings and a DJ set's tempo follow this ball as they would a juggled one, which is handy for trying scenes, for a projection with nobody in front of it, or as a screensaver. **Speed** sets how fast it moves; with **With the music** on, once the music's tempo is known, the shape comes round in a whole number of bars. With projection mapping on there's no dark disc, since there's no ball in front of the wall.

## Using a touch screen

sfere notices a connected touch screen and switches the control window to touch mode:

- Every button, slider, checkbox and tab gets bigger and easier to hit, with a larger font.
- Drag a finger up or down anywhere in a tab to scroll it, including over buttons and sliders. The scroll bar moves with your finger, as if you were dragging it. A sideways drag moves the slider under your finger instead. If a scroll starts on a slider, that slider goes back to its previous value.
- The **Add a layer** list and the **Scene** dropdown scroll the same way; tap an item to pick it.
- The show controls have buttons at the top of the window, so you don't need the keyboard shortcuts. The debug marker is in the Output tab.
- In the Camera tab, tap the ball to calibrate, and drag a box to exclude a reflection.

To make touches reach its windows, sfere runs through XWayland when a touch screen is connected. GLFW, the library sfere uses for windows, ignores touches on native Wayland windows.

Change this in **Output → Control window → Touch-friendly controls**:

- **Automatic**: touch mode when a touch screen is connected (the default).
- **On**: the large controls even without a touch screen.
- **Off**: normal-size controls and native Wayland, even with a touch screen. Fingers then do nothing in sfere's windows.

A change of display backend takes effect the next time sfere starts. For one start, use `--touch on` or `--touch off` on the command line.

Text fields (the shader search, the file player) still need a keyboard. GNOME's on-screen keyboard doesn't open for XWayland windows by itself, so turn it on in **Settings → Accessibility → Typing** if you need it.

## Letting an AI agent help

sfere includes an MCP server, so an AI assistant such as Claude can work the control window for you: build a scene from a description, tune a layer, bind settings to the music, switch scenes, start a recording, or turn on the virtual camera. It can also take a screenshot of the output to check how a change looks, look through the camera, and run and adjust the projection setup.

Set it up once in Claude Code:

```
claude mcp add --scope user sfere -- ~/.local/bin/sfere mcp
```

The assistant can only reach sfere while sfere is open, and it changes things exactly as the buttons do: what it changes shows on the output at once, and edits are saved like your own. Deleting or resetting a scene needs its explicit confirmation.

## Keyboard shortcuts

Keys work when either sfere window has focus, unless you are typing in a text field.

| Key | Action |
|---|---|
| 1 to 9 | Switch scene, with a crossfade |
| F | Toggle fullscreen |
| Shift+F | Move fullscreen to the next display |
| Esc | Leave fullscreen |
| B | Black out |
| T | Tap tempo |
| R | Start or stop recording |
| A | Cycle through the scenes on or off |
| J | Start or stop a DJ set |
| L | Favorite the DJ set's playing track (again: unfavorite) |
| O | Bouncing ball mode on or off (a new shape each time) |
| Shift+L | Favorite the track before it |
| M | Mirror the camera |
| D | Debug marker on the output |
| C | Show the Camera tab |
| Space | Freeze the output |
| P | Pause rendering: nothing is drawn for the output, so the GPU rests and the projector keeps the last frame |
| Ctrl+Q | Quit |

## Adding shaders

Drop shader files into the `effects` folder and they load straight away. Saving a file reloads it, so you can edit a shader while sfere runs.

- `effects/shadertoy/name.glsl`: a Shadertoy shader's Image pass. Add `name.buffer_a.glsl` to `name.buffer_d.glsl` for Buffers A to D.
- `effects/isf/name.fs`: an ISF shader. sfere builds its controls from the JSON header.

Subfolders work too. New shaders appear in **Scenes → Add a layer**.

An optional `name.toml` next to a shader describes it and sets defaults:

```
title = "Plasma orb"
author = "you"
license = "CC BY-NC-SA 3.0"
source = "https://www.shadertoy.com/view/..."
gain = 0.7          # brightness of the layer
resolution = 0.5    # render at half resolution
```

It can also hold `[params]` and `[channels]` tables. A `pack.toml` in a folder sets defaults for every shader in that folder.

Every shader receives sfere's own uniforms:

| Uniform | Meaning |
|---|---|
| uBall | Ball position x, y and radius in output coordinates (0 to 1), and visibility |
| uBallVel | Ball velocity |
| uSub, uBass, uMid, uHigh, uLevel | Band energies and overall level, 0 to 1 |
| uBeat | 1 on a beat, fading to 0 |
| uBeatPhase | Position within the beat, 0 to 1 |
| uBpm | The tempo |
| uPrevFrame | The previous output frame |
| uPalette[4] | The scene's four palette colors (under front projection, already moved off the ball's color) |

Shadertoy's `iMouse` and ISF `point2D` inputs follow the ball, so most shaders react to it without changes. If a shader fails to compile, its error appears in the messages and the show keeps running.

Check each shader's license before a paid performance. Most Shadertoy shaders are non-commercial (CC BY-NC-SA). The license of every shader shows when you open its layer in the Scenes tab. The Vidvox shaders in `effects/isf/vidvox/` are MIT-licensed.

## Command line

| Option | Effect |
|---|---|
| --video FILE | Use a recording instead of the webcam (it loops) |
| --audio-file FILE | Play and analyse an audio file instead of live audio |
| --audio ID | Use this live audio source; repeat for several |
| --mute | Analyse --audio-file without playing it |
| --scene NAME | Start with this scene |
| --touch auto, on or off | Touch mode for this start only |
| --x11 | Run through XWayland |
| --no-save | Don't save settings on exit |
| --capture DIR | Save screenshots every few seconds (testing) |
| --duration S | Quit after this many seconds |

## Troubleshooting

- **The ball isn't found.** Calibrate again in the Camera tab. Make sure the green mask covers the ball in every part of the stage. In a lit room, choose the **lit** profile.
- **Something else is tracked.** Drag an exclusion zone over it, or lower **Hue tolerance**.
- **The tempo is wrong or never locks.** Check the meters in the Audio tab: the right source must be ticked and moving. Raise its gain if the music is quiet. Use **Tap tempo** for music without a steady kick.
- **A microphone shows "stuck" or no signal.** It is muted or misconfigured at the system level. Check it in GNOME Settings → Sound.
- **The output appears on the wrong display.** Press Shift+F, or use the Fullscreen buttons in the Output tab. sfere can only place windows itself through XWayland, which it uses with a touch screen or `--x11`; on native Wayland, GNOME opens windows where it chooses, so drag the output window to the projector.
- **The frame rate drops.** Lower **Render scale**, choose a lower **Frame rate**, or remove heavy shader layers.
- **Touches do nothing.** Check **Output → Control window**: it should show "Display: XWayland". If not, set Touch-friendly controls to Automatic or On and restart sfere.
- **A shader shows an error.** The message names the line. Fix the file and save it; sfere reloads it at once.
- **An app doesn't list the sfere camera.** The PipeWire camera only shows in apps that support PipeWire cameras. Install v4l2loopback (see [Virtual camera](#virtual-camera)) for the others, then turn the virtual camera off and on again.
- **A recording skips frames.** Choose a smaller **Output size** or a lower frame rate, or record only the output.
- **The projector or the camera was unplugged.** sfere keeps running: the output goes back to a window, and the camera reconnects by itself (with its exposure and focus set again) when it is plugged back in. Press F to go fullscreen again once the projector is back.
- **The projection setup finds few markers.** Check the camera's focus, that the camera sees the whole projection, and that the output is fullscreen on the projector. Dim the room lights.
- **The ball is lost whenever the projector lights it.** Turn on **Keep the projector's light off the ball**, and check the disc lands on the ball: nudge it with **Disc offset**, or raise **Disc size**.
- **The disc lags behind the moving ball, or runs ahead.** Change **Adjust the delay** in the Projection tab.
