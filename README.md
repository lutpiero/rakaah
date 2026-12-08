# Rakaah Counter

An Android prayer movement counter using the front camera and the bundled MediaPipe Pose Landmarker. Camera frames are processed on the device; they are not recorded or uploaded. Personalized landmark samples, when requested, are stored in the app's private local files.

## Phone placement

1. Prop the phone securely in front of the prayer area, with its screen facing you and the front camera looking toward your body. Keep it clear of the place where you prostrate.
2. Check the preview while standing, bowing, sitting and in sujud. Keep your head, hips and knees in the frame; showing both complete legs when possible gives the detector more evidence. The preview fits the whole camera frame instead of cropping it.
3. Use even lighting, avoid strong backlighting, and keep the phone in the same position. Begin by standing still briefly so the counter can initialize.
4. If your camera angle is difficult, record personalized poses from that same position. Only confident, stable body landmarks are accepted. If the camera cannot see enough of the movement, adjust the phone or use **Next (Manual)** to advance a missed movement.

This mode needs a visible person. A phone lying flat with its camera aimed at the ceiling, a covered lens, or a body outside the frame cannot provide enough evidence for a reliable count. Missing landmarks never count as sujud.

## How counting works

The automatic sequence is standing → bowing → standing after bowing → first sujud → sitting between sujud → second sujud. Each new posture must be observed in at least three consecutive frames across at least 400 ms. Unknown frames and camera gaps interrupt the hold.

- **Current rakaah** identifies the rakaah in progress, starting at 1.
- **Completed** counts movement sequences whose second sujud has been confirmed. This lets the final rakaah count without needing another standing movement.
- Standing after the second sujud starts the next rakaah exactly once. Sitting after the second sujud has its own state and does not become the sitting between two sujud.
- The app does not infer the end of prayer, identify salam, or skip a required movement that the camera missed. It preserves the count when tracking is unclear. Manual progression is an explicit correction; reset clears the sequence and requires fresh standing evidence.
- The screen stays awake while counting. The sequence is saved across activity recreation; no movement is inferred while the camera is paused.

## Detection and its limits

The geometric classifier uses estimated 3D hip and knee angles and body-relative directions, rather than fixed head positions in the camera image. It uses either reliable body side, checks both visibility and presence, and rejects non-finite, out-of-frame, degenerate or contradictory evidence. Selected postures can be recognized with hidden ankles when other body geometry is sufficiently distinctive. A confident geometric result takes precedence over personalized matching; custom samples are a fallback for uncertain geometry and require a clear match over competing physical classes.

This is a heuristic detector, not a validated accuracy guarantee. Unit tests use synthetic landmark geometry and timed posture sequences. Real-device testing is still needed for different camera heights, phone tilt, clothing, lighting, movement speeds and body shapes. No measured real-world accuracy percentage is claimed.

## Build and verification

Requires JDK 17 and Android SDK 34. The bundled Gradle wrapper is used for builds:

```sh
./gradlew testDebugUnitTest lintDebug assembleDebug bundleRelease
```

GitHub Actions runs the same checks for pull requests and pushes to `main`. Successful runs upload `app-debug-apk` and `app-release-aab`; verification reports are uploaded even when a check fails. The debug APK can be installed for device testing. The release AAB is unsigned and requires your release signing configuration for distribution.

Regression coverage includes two-, three- and four-rakaah sequences with final sitting, duplicate and out-of-order poses, missing I'tidal, reset/recreation, noisy detections, camera interruptions, front-view bowing versus sujud, image scale/translation, confidence and occlusion handling, and personalized match ambiguity.

## References

- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [MediaPipe Android guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/android)
- [CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze)
