"""Streamlit + Folium Live Road Damage Dashboard.

Displays real-time pothole and crack reports on an interactive map with
3-second auto-refresh, KPI summary cards, damage/severity filters, road health
visualization, and an image-upload prediction tab connected to the FastAPI backend.
"""

from __future__ import annotations

import base64
import os
from datetime import datetime
from typing import Optional

import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

BACKEND_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000").rstrip("/")
CAMERA_WEB_URL = os.getenv("CAMERA_WEB_URL", BACKEND_URL)

st.set_page_config(
    page_title="BERAM Road Damage Dashboard",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main { background-color: #f4f9f6; }
      .hero-bar {
        background: linear-gradient(135deg, #0a2218 0%, #18523b 100%);
        color: #ffffff;
        padding: 1rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 1rem;
      }
      .hero-bar h1 { margin: 0; font-size: 1.45rem; }
      .hero-bar p { margin: 0.2rem 0 0; color: #cfe6da; font-size: 0.9rem; }
      .kpi-card {
        background: #ffffff;
        border: 1px solid #d5e3dc;
        border-left: 5px solid #18523b;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 2px 8px rgba(17, 60, 43, 0.06);
      }
      .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #556b61;
        font-weight: 700;
      }
      .kpi-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #113c2b;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_health() -> Optional[dict]:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def fetch_reports(damage_type: str, severity: str) -> dict:
    params = {"limit": 500}
    if damage_type != "All":
        params["damage_type"] = damage_type.lower()
    if severity != "All":
        params["severity"] = severity.lower()
    resp = requests.get(f"{BACKEND_URL}/reports", params=params, timeout=4)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_photo_data_uri(photo_url: str) -> Optional[str]:
    """Fetch report photo bytes and encode as data URI for reliable Folium popups."""
    try:
        resp = requests.get(f"{BACKEND_URL}{photo_url}", timeout=4)
        resp.raise_for_status()
        b64 = base64.b64encode(resp.content).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _kpi_card(col, label: str, value: int, border_color: str = "#18523b") -> None:
    col.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {border_color};">
          <div class="kpi-label">{label}</div>
          <div class="kpi-val">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_time(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ts


def build_map(reports: list[dict], show_road_health: bool) -> folium.Map:
    gps_reports = [
        r for r in reports if r.get("latitude") is not None and r.get("longitude") is not None
    ]
    if gps_reports:
        center_lat = sum(float(r["latitude"]) for r in gps_reports) / len(gps_reports)
        center_lon = sum(float(r["longitude"]) for r in gps_reports) / len(gps_reports)
        zoom = 16
    else:
        center_lat, center_lon, zoom = 18.5204, 73.8567, 13

    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles="OpenStreetMap")

    # Optional bonus: color-coded road health trace connecting consecutive reports
    if show_road_health and len(gps_reports) >= 2:
        ordered = sorted(gps_reports, key=lambda x: x["timestamp"])
        sev_weight = {"minor": 1, "moderate": 2, "severe": 3}
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            score = max(
                sev_weight.get(a["severity"], 1),
                sev_weight.get(b["severity"], 1),
            )
            seg_color = "#16a34a" if score == 1 else "#f59e0b" if score == 2 else "#dc2626"
            folium.PolyLine(
                locations=[
                    [float(a["latitude"]), float(a["longitude"])],
                    [float(b["latitude"]), float(b["longitude"])],
                ],
                color=seg_color,
                weight=6,
                opacity=0.65,
                tooltip=f"Road segment health: {['good','fair','poor'][score-1].upper()}",
            ).add_to(m)

    for r in gps_reports:
        is_pothole = r["damage_type"].lower() == "pothole"
        pin_color = "red" if is_pothole else "orange"
        sev = r["severity"].lower()
        sev_badge_color = (
            "#166534" if sev == "minor" else "#b45309" if sev == "moderate" else "#991b1b"
        )
        img_uri = fetch_photo_data_uri(r["photo_url"])
        img_html = (
            f'<img src="{img_uri}" style="width:220px;border-radius:6px;margin-top:6px;" />'
            if img_uri
            else "<em>Photo unavailable</em>"
        )
        popup_html = f"""
        <div style="font-family:sans-serif;width:230px;font-size:12px;">
          <div style="font-weight:700;font-size:13px;color:#113c2b;">
            #{r['id']} • {r['damage_type'].upper()}
          </div>
          <span style="display:inline-block;padding:2px 7px;border-radius:10px;
                       background:{sev_badge_color};color:#fff;font-weight:700;
                       font-size:10px;margin:3px 0;">
            {sev.upper()}
          </span>
          <div><strong>Confidence:</strong> {r['confidence']*100:.1f}%</div>
          <div><strong>Mask Area:</strong> {r.get('mask_area_ratio', 0)*100:.2f}%</div>
          <div><strong>Time:</strong> {_format_time(r['timestamp'])}</div>
          <div><strong>GPS:</strong> {float(r['latitude']):.5f}, {float(r['longitude']):.5f}</div>
          {img_html}
        </div>
        """
        folium.Marker(
            location=[float(r["latitude"]), float(r["longitude"])],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"#{r['id']} {r['damage_type'].upper()} ({sev})",
            icon=folium.Icon(
                color=pin_color,
                icon="exclamation-triangle" if is_pothole else "road",
                prefix="fa",
            ),
        ).add_to(m)

    return m


# -------------------- Header & Sidebar --------------------

st.markdown(
    """
    <div class="hero-bar">
      <h1>BERAM Pvt Ltd — Real-Time Pothole &amp; Crack Dashboard</h1>
      <p>Live GPS Map, Segmentation Verification, Severity Breakdown &amp; Image Testing</p>
    </div>
    """,
    unsafe_allow_html=True,
)

health = fetch_health()
if health is None:
    st.error(
        f"Cannot connect to FastAPI backend at `{BACKEND_URL}`. "
        "Start it with `uvicorn backend.main:app --host 0.0.0.0 --port 8000`."
    )
elif not health.get("trained_model_loaded"):
    st.warning(
        "Untrained Placeholder Mode Active: `best.pt` weights have not been placed yet. "
        "Train `training/train.ipynb` on Google Colab/Kaggle and save `best.pt` to "
        "`training/artifacts/best.pt`."
    )
else:
    st.success(
        f"Trained YOLOv8-seg model loaded (`{health.get('model_path')}`). "
        f"Classes: {', '.join(health.get('classes', []))}"
    )

with st.sidebar:
    st.header("Dashboard Controls")
    damage_filter = st.selectbox("Damage Type", ["All", "Pothole", "Crack"])
    severity_filter = st.selectbox("Severity", ["All", "Minor", "Moderate", "Severe"])
    auto_refresh = st.checkbox("Auto-refresh map (3s)", value=True)
    show_road_health = st.checkbox("Show Road Health Trace (Bonus)", value=True)
    st.markdown("---")
    st.markdown(f"**Live Phone Camera URL:** [{CAMERA_WEB_URL}]({CAMERA_WEB_URL})")
    if st.button("Clear All Saved Reports", type="secondary"):
        try:
            requests.delete(f"{BACKEND_URL}/reports", timeout=4)
            st.toast("All reports cleared.")
        except Exception as exc:
            st.error(f"Failed to clear reports: {exc}")

tab_map, tab_upload = st.tabs(["🗺️ Live Map & Reports", "🖼️ Image Upload Test"])


with tab_map:
    refresh_interval = 3 if auto_refresh else None

    @st.fragment(run_every=refresh_interval)
    def live_map_fragment() -> None:
        try:
            payload = fetch_reports(damage_filter, severity_filter)
        except Exception as exc:
            st.error(f"Failed to fetch reports: {exc}")
            return

        stats = payload.get("stats", {})
        reports = payload.get("reports", [])

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        _kpi_card(c1, "Total Reports", stats.get("total", 0), "#113c2b")
        _kpi_card(c2, "Potholes", stats.get("potholes", 0), "#ef4530")
        _kpi_card(c3, "Cracks", stats.get("cracks", 0), "#f59e0b")
        _kpi_card(c4, "Minor", stats.get("minor", 0), "#16a34a")
        _kpi_card(c5, "Moderate", stats.get("moderate", 0), "#f59e0b")
        _kpi_card(c6, "Severe", stats.get("severe", 0), "#dc2626")

        st.markdown("#### Interactive Damage Map (Red = Pothole, Orange = Crack)")
        fmap = build_map(reports, show_road_health=show_road_health)
        map_state = st_folium(fmap, width=None, height=480, key="damage_folium_map")

        # Show details card if a user clicked a pin or inspect latest report
        clicked_tooltip = (map_state or {}).get("last_object_clicked_tooltip")
        selected_report = None
        if clicked_tooltip and clicked_tooltip.startswith("#"):
            try:
                clicked_id = int(clicked_tooltip.split()[0].lstrip("#"))
                selected_report = next((r for r in reports if r["id"] == clicked_id), None)
            except ValueError:
                selected_report = None
        if selected_report is None and reports:
            selected_report = reports[0]

        if selected_report:
            st.markdown("#### Selected / Latest Report Detail")
            col_img, col_meta = st.columns([1, 1.3])
            with col_img:
                img_uri = fetch_photo_data_uri(selected_report["photo_url"])
                if img_uri:
                    st.image(img_uri, caption=f"Report #{selected_report['id']}", use_container_width=True)
            with col_meta:
                st.write(f"**Report ID:** #{selected_report['id']}")
                st.write(f"**Damage Type:** {selected_report['damage_type'].title()}")
                st.write(f"**Severity:** {selected_report['severity'].title()} (2D mask-area estimate)")
                st.write(f"**Confidence:** {selected_report['confidence']*100:.1f}%")
                st.write(f"**Timestamp:** {_format_time(selected_report['timestamp'])}")
                st.write(
                    f"**Coordinates:** {selected_report.get('latitude')}, {selected_report.get('longitude')}"
                )
                if selected_report.get("is_placeholder_model"):
                    st.caption("Flagged as generated under Untrained Placeholder Mode.")

        if reports:
            st.markdown("#### Recent Reports Table")
            df = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Type": r["damage_type"].title(),
                        "Severity": r["severity"].title(),
                        "Confidence": f"{r['confidence']*100:.1f}%",
                        "Mask %": f"{r.get('mask_area_ratio', 0)*100:.2f}%",
                        "Latitude": r.get("latitude"),
                        "Longitude": r.get("longitude"),
                        "Timestamp": _format_time(r["timestamp"]),
                    }
                    for r in reports
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "No reports match the current filters yet. Start the live camera or upload an image to test."
            )

    live_map_fragment()


with tab_upload:
    st.subheader("Test Segmentation Model on an Uploaded Road Photo")
    uploaded = st.file_uploader("Choose a road image (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
    col_lat, col_lon = st.columns(2)
    test_lat = col_lat.number_input("Optional Latitude", value=18.5204, format="%.6f")
    test_lon = col_lon.number_input("Optional Longitude", value=73.8567, format="%.6f")

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if st.button("Run Segmentation Inference", type="primary"):
            with st.spinner("Running segmentation model..."):
                resp = requests.post(
                    f"{BACKEND_URL}/predict",
                    files={"file": (uploaded.name, raw_bytes, uploaded.type or "image/jpeg")},
                    data={"latitude": str(test_lat), "longitude": str(test_lon)},
                    timeout=30,
                )
            if resp.ok:
                st.session_state["upload_pred_result"] = resp.json()
                st.session_state["upload_orig_bytes"] = raw_bytes
            else:
                st.error(f"Prediction failed: {resp.text}")

    pred = st.session_state.get("upload_pred_result")
    orig = st.session_state.get("upload_orig_bytes")
    if pred and orig:
        if pred.get("is_placeholder"):
            st.warning(pred.get("warning"))

        c_orig, c_ann = st.columns(2)
        c_orig.image(orig, caption="Original Image", use_container_width=True)
        c_ann.image(
            pred["annotated_image_base64"],
            caption=f"Segmented Mask Output ({pred['inference_time_ms']} ms)",
            use_container_width=True,
        )

        detections = pred.get("detections", [])
        if detections:
            st.table(
                [
                    {
                        "Damage Type": d["class_name"].title(),
                        "Confidence": f"{d['confidence']*100:.1f}%",
                        "Mask Area": f"{d['mask_area_ratio']*100:.2f}%",
                        "Severity (Estimate)": d["severity"].title(),
                    }
                    for d in detections
                ]
            )
            if st.button("Save Primary Detection to Live Map"):
                top = max(detections, key=lambda d: d["confidence"])
                save_resp = requests.post(
                    f"{BACKEND_URL}/reports",
                    data={
                        "annotated_image_base64": pred["annotated_image_base64"],
                        "damage_type": top["class_name"],
                        "severity": top["severity"],
                        "confidence": str(top["confidence"]),
                        "mask_area_ratio": str(top["mask_area_ratio"]),
                        "latitude": str(test_lat),
                        "longitude": str(test_lon),
                        "is_placeholder_model": str(pred.get("is_placeholder", False)),
                    },
                    timeout=10,
                )
                save_json = save_resp.json()
                if save_json.get("saved"):
                    st.success(f"Saved report #{save_json['report']['id']} to the live map!")
                elif save_json.get("duplicate"):
                    st.info(save_json.get("reason"))
        else:
            st.info("No potholes or cracks detected above the confidence threshold.")
