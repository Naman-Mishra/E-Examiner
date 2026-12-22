# eExaminer — Examination Management & Monitoring (v3.0.0)

A Python desktop application for classroom examination sessions with a three-phase
workflow: **attendance → reading time → teacher-confirmed monitoring**.

It uses one teacher-table webcam and reuses **Attendify** (`../attendance`) read-only for
students, roll numbers, enrolled InsightFace face samples, and attendance. Monitoring uses
**YOLO Pose + ByteTrack**, per-student posture and visible-hand analysis, visible phone
detection, seat occupancy, short event clips, and Excel reports.

All processing stays on this computer. Events are **review indicators only**. The system never
produces an automatic cheating verdict. Labels are `Flagged for Review`,
`Requires Teacher Verification`, and `Normal`.

---

## 1. Three-phase examination workflow

| Phase | Started by | What runs | What does not run |
| --- | --- | --- | --- |
| 1. Attendance | **Start Attendance** on Examination Setup | Attendify roster, face recognition, automatic present marking on confident matches, teacher confirmation/correction | Misconduct monitoring, exam timer |
| 2. Reading time | **Start Examination** (teacher) | Separate reading countdown, attendance face recognition stays active | Misconduct monitoring, exam-duration countdown |
| 3. Waiting for confirmation | End of reading time | Prominent **Start Monitoring** button and notification; workflow waits | Monitoring until the teacher confirms |
| 3. Actual examination | **Start Monitoring** (teacher) | Posture, head movement, visible hands, visible phone, multiple people/seat, seat absence, visibility, identity conflicts, exam countdown, event clips | Nothing hidden under a desk can be detected |

The teacher can **Pause Monitoring / Resume Monitoring** and **End Examination** at any time.
The examination countdown is frozen while paused.

### Attendance rules (`monitoring/attendance_tracker.py`)

* Roster comes from Attendify and is keyed by student ID; duplicate rows are merged.
* A student is marked present automatically only after a confident face match
  (`confidence >= 0.80` and `distance <= 0.6 × threshold`) or after 2 consistent face-match
  passes (`ATTENDANCE_CONFIRM_FRAMES`). A single weak match marks the student
  `Unconfirmed` and never marks them present.
* The teacher can confirm a student as **Present** or mark them **Absent** from the live roster.
  Teacher decisions are not overwritten by later weak matches.
* No new face registration is created here. Enroll faces in Attendify (`enroll.py`).

---

## 2. Attendify integration (read-only)

Attendify is at `../attendance` relative to this project: `attendance.db` (SQLite),
`recognizer.py` (InsightFace `buffalo_l`), `enroll.py`.

* `integration/attendance.py` reads the Attendify SQLite database (`students`, `attendance`)
  with a read-only URI (`?mode=ro`). Excel/CSV attendance sheets are also supported.
  The source file is never modified.
* `integration/face_identity.py` imports Attendify's `recognizer.py` (`FaceEngine`,
  `match_embedding`) and reads enrolled embeddings from `face_samples` read-only.
* Face templates are never copied into reports, Excel files, or the GUI.
* If no face samples are enrolled, monitoring still runs, but events stay unidentified and
  need teacher confirmation in the Summary screen.

---

## 3. Screens

1. **Dashboard** — current examination or latest session: exam name and subject, registered
   students, present students, seat occupancy, camera status, monitoring state, exam time
   remaining, reviewable event count. System checks and quick actions are below.
2. **Examination Setup** — exam name, subject, date, duration, additional reading time,
   Attendify roster, consent. Starts the attendance phase. No seat assignment is needed.
3. **Camera & Class** — webcam/resolution preview and one class name field. The whole
   camera view is the classroom; no seat grid is drawn or used.
4. **Live Monitoring** — camera-first view with clean overlays, phase label, reading timer,
   exam timer, phase buttons, attendance roster with teacher confirmation, event notifications,
   status cards, and overlay checkboxes.
5. **Examination Summary** — event breakdown, review status, identity confirmation, clips, Excel export.
6. **Examination History** — saved sessions, export, folders, refresh.
7. **Settings** — detection, posture, face matching, recording, Attendify source, camera.

### Camera overlays

Overlays are intentionally minimal: no seat/grid overlay, thin outlines around detected people
only, skeletons optional, names/IDs shown only on a confident face match, no context-object
boxes. Checkboxes below the live feed toggle skeletons, person outlines, name labels, phone
boxes, and the status HUD live.

---

## 4. Excel report

`reports/excel_exporter.py` writes four sheets:

1. **Student Information** — exam, subject, date, reading time and start/end, monitoring start,
   session times, status, review note.
2. **Monitoring Events** — existing columns plus appended `Teacher Confirmed` (Yes when the
   teacher confirmed the identity or set the review status to Normal).
3. **Examination Summary** — totals, per-category counts, review counts.
4. **Student Roster** — student ID, name, attendance status, attendance source, seat, note.

---

## 5. Event categories and honest limitations

Classroom categories: `SUSTAINED_DOWNWARD_HEAD`, `REPEATED_SIDEWAYS_HEAD`,
`UNUSUAL_BODY_POSTURE`, `REPEATED_HAND_MOVEMENT`, `MULTIPLE_PEOPLE`, `MOBILE_PHONE_DETECTED`,
`OUTSIDE_MONITORING_REGION`, `INSUFFICIENT_CAMERA_VISIBILITY`, `UNCERTAIN_STUDENT_ASSOCIATION`.
Legacy single-student categories remain for old sessions/tests.

* **One webcam cannot see under desks, behind students, or inside bags.** Hidden hands or phones
  are not detectable. Low visibility produces an explicit visibility event, never a guess.
* **Identity is not a tracking ID.** A track ID is temporary. A name appears only after a face
  match is confirmed. Face/seat conflicts and changed matches stay unidentified and need a teacher.
* **Posture and movement are review signals**, never proof of misconduct.
* **20–25 students**: accuracy depends on camera placement, lighting, seating distance, and
  enrollment quality. Use `python scripts/diagnostics.py` on this computer to measure pipeline
  timing. A 4K webcam helps distant faces only with good optics, light, and a stable USB path;
  it raises memory and resize cost and does not fix occlusion. 1920x1080 wide-angle is a
  practical first choice.

---

## 6. Setup and run

```bash
python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/download_models.py
python main.py
```

Models: `models/yolo11n.pt` (objects/phones), `models/yolo11n-pose.pt` (multi-person pose).
InsightFace models come from the Attendify recognizer cache.

---

## 7. Checks

```bash
python -m pytest -q                                  # unit tests (workflow, tracker, DB, Excel, overlays)
python scripts/verify_system.py --camera-seconds 6   # real camera through all three phases + Excel
python scripts/smoke_test_gui.py                     # end-to-end GUI test (needs a webcam)
python scripts/diagnostics.py --seconds 3            # camera/performance/20-25 student suitability
```

Files written: `data/exam_monitor.db`, `data/settings.json`, `data/classroom_map.json`,
`recordings/` (event clips only), `generated_reports/` (Excel reports).
