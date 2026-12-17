# CLAUDE.md — Robot Photographer (CO4204 Mini Project, C3)

You are the coding agent for a 3-person university group building a **robot photographer** on a TurtleBot.
The robot finds a person, judges the framing, drives until the framing is good, takes the photo, and makes a
contact sheet. It must **stop safely when it loses the person**.

## Read this first
The complete, phase-by-phase plan is in **`docs/BUILD_GUIDE.md`**. Follow it in order. Do not skip phases.

## Non-negotiable working rules
1. **One phase at a time.** At the end of every phase, run the phase's checks, then follow the *Gate protocol*
   in `docs/BUILD_GUIDE.md` §0.3 and **STOP**. Do not start the next phase until a human replies "approved"
   (or similar) in the chat.
2. **Explain as you build.** The students are beginners and each must defend their own part in a viva. For
   every phase, append a section to `docs/LEARNING_NOTES.md` (format in §0.4 of the guide). Every tunable
   number goes in `config/default.yaml` with a one-line reason, and is also logged in `docs/DECISIONS.md`.
3. **Safety first.** The default velocity output is the dry-run `PrintSink`. Never send commands to the real
   robot unless the program was started with `--armed` **and** the human has confirmed in the chat that the
   robot is on the floor in a clear area (or on blocks for a sign test). Never remove, weaken or bypass the
   safety gate, the lost-person stop, the stale-frame stop or the e-stop key.
4. **Do not guess hardware facts.** TurtleBot model, ROS version, topic names and message types are unknown
   until Phase 8. Ask the human to run commands and paste the output; record facts in `docs/ROBOT_SETUP.md`.
5. **Keep it simple and explainable.** Python 3 + OpenCV + NumPy + MediaPipe + PyYAML (+ pytest, matplotlib).
   Any other dependency needs a reason in `docs/DECISIONS.md` and the human's OK.
6. **Cite borrowed code.** Any code adapted from tutorials, docs or repositories is listed in
   `docs/THIRD_PARTY.md` and marked with a comment block `# --- adapted from <source> ---` … `# --- end ---`.
   Plagiarism gives zero marks to everyone involved.
7. **`README.md` is for the marker**, not for you. It is written in Phase 13 and must let a marker run the code
   on a lab machine without asking anything. Do not put build notes there.
8. **Keep `docs/PROGRESS.md` current**: phase, status, what works, what does not, next step.

## Environment
- Development laptop: Windows, Ryzen 3, 8 GB RAM, integrated graphics only (no CUDA). Everything must run on CPU.
- Use `pathlib` for paths; avoid shell-specific commands in Python code.
- Robot side: Linux + ROS (version found in Phase 8).

## Team roles (for learning notes and viva)
- **A – Robot & integration:** ROS / bridge, robot frame source, velocity sink, state machine, safety.
- **B – Vision:** pose detection, measurements, framing score, overlay.
- **C – Calibration, testing & outputs:** calibration, distance estimate, capture + contact sheet, logging,
  test harness, plots.
