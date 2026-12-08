# Rakaah Counter

An Android prayer movement counter using the front camera and the bundled MediaPipe Pose Landmarker. Camera frames are processed on the device; they are not recorded or uploaded. Personalized landmark samples, when requested, are stored in the app's private local files.

## Phone placement

1. Prop the phone securely in front of the prayer area, with its screen facing you and the front camera looking toward your body. Keep it clear of the place where you prostrate.
2. Check the preview while standing, bowing, sitting and in sujud. Showing the full body helps automatic detection. Calibration can work with hidden knees and ankles, provided both shoulders and either the head or both hips remain visible. The preview fits the whole camera frame instead of cropping it.
3. Use even lighting, avoid strong backlighting, and keep the phone in the same position. Begin by standing still briefly so the counter can initialize and learn a standing reference.
4. For a front-facing setup, use **Calibrate front camera** and record all four poses as described below. If the camera cannot see enough of the movement, adjust the phone or use **Next (Manual)** to advance a missed movement.

This mode needs a visible person. A phone lying flat with its camera aimed at the ceiling, a covered lens, or a body outside the frame cannot provide enough evidence for a reliable count. Missing landmarks never count as sujud.

## Calibrate the four poses

1. Keep the phone and prayer area in their intended positions. Open **Calibrate front camera**.
2. Record **standing**, **ruku**, **sitting** and **sujud**. For each pose, tap **Record**, move into the selected position, and hold it still for the last two seconds of the eight-second countdown. The list scrolls so all four controls remain accessible.
3. The selected label teaches the app that posture even if automatic detection currently gives it the wrong name. A saved sample still needs observed upper-body landmarks and a stable recording; knees, ankles and a visible face are not mandatory when both shoulders and hips can be seen.
4. Return to counting and check **Camera sees** while moving through the poses. Record all four so the matcher can distinguish competing labels and correct confidently wrong automatic classifications. Re-record all four after moving or tilting the phone, changing your position relative to it, or switching to another person.

Calibration is specific to this camera view. It preserves image height and apparent body size because scaling a frontal bow and sujud to the same size can erase useful differences. A new recording replaces older templates for the same physical posture. Resetting a calibration also removes older labels for that posture.

## How counting works

The automatic sequence is standing → bowing → standing after bowing → first sujud → sitting between sujud → second sujud. Each new posture needs at least three positive observations and 400 ms of positive evidence. Brief unknown intervals of up to 250 ms pause evidence accumulation; they cannot confirm a pose. Longer uncertainty, conflicting postures, or camera gaps over 750 ms reset the pending hold. Sparse isolated detections cannot accumulate indefinitely.

- **Camera sees** shows the current posture classification, while **Confirmed prayer stage** shows the last accepted step. If ruku was missed, seeing sujud does not silently skip the missing steps; the guide explains what the sequence is waiting for.
- **Current rakaah** identifies the rakaah in progress, starting at 1.
- **Completed** counts movement sequences whose second sujud has been confirmed. This lets the final rakaah count without needing another standing movement.
- Standing after the second sujud starts the next rakaah exactly once. Sitting after the second sujud has its own state and does not become the sitting between two sujud.
- The app does not infer the end of prayer, identify salam, or skip a required movement that the camera missed. It preserves the count when tracking is unclear. Manual progression is an explicit correction; reset clears the sequence and requires fresh standing evidence.
- The screen stays awake while counting. The sequence is saved across activity recreation; no movement is inferred while the camera is paused.

## Detection and its limits

The geometric classifier uses estimated 3D hip and knee angles and body-relative directions. It uses either reliable body side, checks both visibility and presence, and rejects non-finite, out-of-frame, degenerate or contradictory evidence. After a stable standing reference, a second path can recognize a lowered or tilted torso with hidden knees, using shoulder and hip evidence relative to that reference. It still rejects contradictory visible legs and cannot initialize that reference without a reliable standing observation.

Personal calibration is resolved separately. A close, unambiguous match can correct a wrong geometric label when the competing class has also been calibrated. Ambiguous samples remain unknown. The person-detection threshold admits weaker proposals for bent-over poses, but observed-joint checks, temporal confirmation and the ordered counting sequence still apply.

This is a heuristic detector, not a validated accuracy guarantee. Unit tests use synthetic landmark geometry and timed posture sequences. Failure analysis with public prayer-pose still images reproduced a missed frontal bow and sujud mislabeled as bowing; model confidence alone does not establish a correct posture. Some images still produced no landmarks. Those still-image checks do not reproduce Android video tracking or establish a real-world accuracy percentage. Real-device testing is still needed for different camera heights, phone tilt, clothing, lighting, movement speeds and body shapes.

## Build and verification

Requires JDK 17 and Android SDK 34. The bundled Gradle wrapper is used for builds:

```sh
./gradlew testDebugUnitTest lintDebug assembleDebug bundleRelease
```

GitHub Actions runs the same checks for pull requests and pushes to `main`. Successful runs upload `app-debug-apk` and `app-release-aab`; verification reports are uploaded even when a check fails. The debug APK can be installed for device testing. The release AAB is unsigned and requires your release signing configuration for distribution.

Regression coverage includes two-, three- and four-rakaah sequences with final sitting, duplicate and out-of-order poses, missing I'tidal, reset/recreation, intermittent unknown frames, camera interruptions, standing-reference classification with hidden legs, front-view bowing versus sujud, fixed-camera calibration overrides, headless torso calibration, image scale/translation, legacy sample replacement, confidence checks and match ambiguity.

## References

- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [MediaPipe Android guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/android)
- [CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze)
- [Salat Postures Dataset sample images](https://github.com/riotu-lab/Salat-Postures-Dataset) used for illustrative failure analysis; images are not included in this app.
