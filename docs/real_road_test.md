# 500-Metre Real-Road Field Test Log

> **Safety Rules (Mandatory):**
> - Walk on the footpath or side of the road and watch traffic at all times.
> - If testing from a vehicle, be a passenger or mount the phone in a fixed holder — never hold or operate the phone while driving or riding.
> - Send reports **only** to your own dashboard; never submit test alerts to any government portal.

---

## Test Metadata

| Field | Value |
| :--- | :--- |
| **Date & Time** | *YYYY-MM-DD HH:MM* |
| **Tester Name** | *Your Name* |
| **Road / Street Location** | *Street name, City* |
| **Distance Walked** | *>= 500 metres (verify with GPS / Google Maps)* |
| **Phone & Browser** | *e.g., Android Chrome / iOS Safari* |
| **Deployment URL** | *e.g., https://your-space.hf.space* |
| **Trained Model Loaded?** | *Yes (`best.pt`) / No* |
| **Duplicate Thresholds Used** | `15.0 m` distance / `120 s` cooldown |

---

## Ground Truth vs. System Detections

| Metric | Potholes | Cracks | Total | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Actual Defects Passed (Manual Count)** | | | | |
| **Correct Detections (True Positives)** | | | | |
| **Missed Defects (False Negatives)** | | | | |
| **Wrong Alerts (False Positives)** | | | | |
| **Duplicate Pins Created for Same Defect** | | | | Should be `0` |

---

## Performance & GPS Observations

- **Observed Live Camera FPS:** *e.g., 6.2 FPS*
- **Dashboard Pin Appearance Latency:** *Target <= 3 seconds*
- **GPS / Network Issues Observed:** *Describe any GPS drift, shadows, or offline queue sync events*
- **Severity Breakdown Recorded:** Minor: `___` | Moderate: `___` | Severe: `___`

---

## Demo Video Checklist (3–5 Minutes)

- [ ] Side-by-side recording showing live phone camera view (with segmentation masks + FPS + GPS) AND live Streamlit/Leaflet dashboard updating with new pins.
- [ ] Demonstrate duplicate suppression (standing/walking past the same pothole creates only 1 pin).
- [ ] Show clicking a map pin to view the saved mask photo, damage type, severity, confidence, timestamp, and coordinates.
- [ ] Upload demo video (< 100 MB in repo under `docs/demo.mp4`, or add unlisted YouTube / Google Drive link in `README.md`).
