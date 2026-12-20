"""
Rüzgâr Türbini Hibrit Frenleme Kontrolü — Streamlit Arayüzü
Çalıştırmak için:
    pip install streamlit plotly numpy pandas
    streamlit run streamlit_app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulation_engine import SimulationConfig, TurbineParams, run_simulation
from turbine_3d_viewer import render_turbine_3d_html

# Sayfa yapılandırması (Geniş ekran, koyu tema uyumlu)
st.set_page_config(
    page_title="Rüzgâr Türbini Hibrit Frenleme Paneli",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #0E1117; color: #FAFAFA; }
        div[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 700; }
        div[data-testid="stMetricLabel"] { font-size: 0.85rem; color: #94A3B8; }
        hr { margin: 1.1rem 0; border-color: #262730; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_status(metrics: dict, params: TurbineParams) -> str:
    if metrics["max_rpm"] > params.rpm_emerg:
        return f"Aşırı Hız ({metrics['max_rpm']:.1f} RPM)"
    if not np.isnan(metrics["settling_time_s"]):
        return "Normal"
    return "Yavaşlıyor / Yerleşmedi"


def _format_ts(ts: float) -> str:
    return "Yerleşmedi" if np.isnan(ts) else f"{ts:.2f} s"


# --- BAŞLIK ---
st.title("⚡ Rüzgâr Türbini Hibrit Frenleme Kontrol Paneli")
st.caption(
    "2 MW Birleşik Model (Şebekeden Ayrılma Sonrası, Tₛ = 0) | "
    "Kanat Açısı (Pitch 0°–90° / Bayraklama) + Mekanik Disk Fren | PID + Anti-Windup (RK4)"
)

# --- SEKMELER ---
tab_sim, tab_comp, tab_info = st.tabs(
    ["🎛️ Canlı Simülasyon & Kontrol", "📊 3 Mod Karşılaştırması", "📐 Model Parametreleri & Sınırlar"]
)

# --- SEKME 1: CANLI SİMÜLASYON & KONTROL ---
with tab_sim:
    st.subheader("Canlı Parametre Simülasyonu (What-If Analizi)")

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        mode_map = {
            "Hibrit (Kanat Açısı + Mekanik Disk Fren)": "hybrid",
            "Sadece Aerodinamik (Kanat Açısı 0°–90°)": "aerodynamic",
            "Kontrolsüz (Kanat Açısı Sabit, Fren Yok)": "uncontrolled",
        }
        mode_label = st.selectbox("Frenleme Modu", list(mode_map.keys()), index=0)
        mode = mode_map[mode_label]

        inertia = st.slider("Atalet Momenti J (×10⁶ kg·m²)", 1.0, 15.0, 6.0, 0.5)
        gust_placeholder = st.empty()

    with col2:
        wind_speed = st.slider("Rüzgâr Hızı (m/s)", 5.0, 45.0, 25.0, 0.5)
        init_rpm = st.slider("Başlangıç Rotor Hızı (RPM)", 0.0, 25.0, 17.4, 0.2)
        target_rpm = st.slider("Hedef Rotor Hızı (RPM)", 0.0, 20.0, 0.0, 0.5)

    with col3:
        kp = st.slider("Kp (Oransal Kazanç)", 0.0, 150.0, 55.0, 1.0)
        ki = st.slider("Ki (İntegral Kazanç)", 0.0, 50.0, 12.0, 0.5)
        kd = st.slider("Kd (Türev Kazanç)", 0.0, 60.0, 15.0, 0.5)

    # Gelişmiş senaryo ayarları (varsayılan olarak kapalı — ana ekranı sade tutar)
    with st.expander("Gelişmiş Senaryo Ayarları", expanded=False):
        adv1, adv2, adv3, adv4 = st.columns(4, gap="medium")
        gust_start = adv1.slider("Fırtına Başlangıcı (s)", 0.0, 35.0, 1.0, 0.5)
        gust_duration = adv2.slider("Fırtına Süresi (s)", 1.0, 20.0, 4.0, 0.5)
        gust_amplitude = adv3.slider("Fırtına Genliği (m/s)", 1.0, 25.0, 10.0, 0.5)
        ramp_duration = adv4.slider("Rampa Süresi τₛₜ (s)", 2.0, 40.0, 16.0, 1.0)

    with gust_placeholder.container():
        apply_gust = st.toggle(
            f"Ani Fırtına (Wind Gust: +{gust_amplitude:.0f} m/s, t={gust_start:.0f}–{gust_start + gust_duration:.0f} s)",
            value=False,
        )

    # Simülasyonu çalıştır (RK4)
    params = TurbineParams(J=inertia * 1.0e6)
    cfg = SimulationConfig(
        wind_speed=wind_speed,
        initial_rpm=init_rpm,
        target_rpm=target_rpm,
        kp=kp,
        ki=ki,
        kd=kd,
        mode=mode,  # type: ignore[arg-type]
        apply_gust=apply_gust,
        gust_start=gust_start,
        gust_duration=gust_duration,
        gust_amplitude=gust_amplitude,
        ramp_duration=ramp_duration,
    )
    res = run_simulation(cfg, params)
    m = res["metrics"]

    st.divider()

    # --- ÜST METRİK ŞERİDİ ---
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Yerleşme Süresi (tₛ)", _format_ts(m["settling_time_s"]))
    m2.metric("Maksimum Aşım (%OS)", f"%{m['overshoot_pct']:.2f}")
    m3.metric("Kalıcı Durum Hatası", f"{m['steady_state_error_rpm']:.2f} RPM")
    m4.metric("Tepe Fren Torku", f"{m['peak_brake_torque_knm']:.1f} kN·m")
    m5.metric("Güvenlik Durumu", _format_status(m, params))

    st.divider()

    # --- GRAFİKLER & 3B HAREKETLİ MODEL ---
    st.subheader("Sistem Tepki Grafikleri & 3B Canlı Türbin Modeli")
    col_charts, col_3d = st.columns([1.15, 1.0], gap="medium")

    t = res["t"]

    # Grafik 1: Rotor Hızı
    fig_rpm = go.Figure()
    if apply_gust:
        fig_rpm.add_vrect(
            x0=cfg.gust_start,
            x1=cfg.gust_start + cfg.gust_duration,
            fillcolor="rgba(245, 158, 11, 0.16)",
            line_width=0,
            annotation_text="Fırtına",
            annotation_position="top left",
        )
    fig_rpm.add_trace(go.Scatter(x=t, y=res["rpm"], name="Rotor Hızı", line=dict(color="#60A5FA", width=2.5)))
    fig_rpm.add_trace(go.Scatter(x=t, y=res["rpm_ref"], name="Referans (Rampa)", line=dict(color="#94A3B8", width=1.5, dash="dash")))
    fig_rpm.add_hline(
        y=params.rpm_emerg,
        line_dash="dot",
        line_color="#F43F5E",
        annotation_text=f"Acil Sınır ({params.rpm_emerg:.2f} RPM)",
    )
    fig_rpm.update_layout(
        title=dict(text="Rotor Hızı (RPM) – Zaman", x=0.0, y=0.96),
        xaxis_title="Zaman (s)",
        yaxis_title="Rotor Hızı (RPM)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=288,
        margin=dict(l=20, r=20, t=64, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    col_charts.plotly_chart(fig_rpm, width="stretch")

    # Grafik 2: Kanat Açısı ve Mekanik Disk Fren Torku (Çift Y Ekseni — çakışmasız başlık/lejant)
    fig_act = make_subplots(specs=[[{"secondary_y": True}]])
    if apply_gust:
        fig_act.add_vrect(
            x0=cfg.gust_start,
            x1=cfg.gust_start + cfg.gust_duration,
            fillcolor="rgba(245, 158, 11, 0.16)",
            line_width=0,
        )
    fig_act.add_trace(
        go.Scatter(x=t, y=res["beta_deg"], name="Kanat Açısı β (°)", line=dict(color="#38BDF8", width=2.3)),
        secondary_y=False,
    )
    fig_act.add_trace(
        go.Scatter(x=t, y=res["t_brake_knm"], name="Mekanik Disk Fren (kN·m)", line=dict(color="#F43F5E", width=2.3)),
        secondary_y=True,
    )
    fig_act.update_layout(
        title=dict(text="Kanat Açısı (Pitch) ve Mekanik Disk Fren Torku – Zaman", x=0.0, y=0.96),
        xaxis_title="Zaman (s)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=288,
        margin=dict(l=20, r=20, t=64, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    fig_act.update_yaxes(title_text="Kanat Açısı β (°)", range=[0, 95], secondary_y=False)
    fig_act.update_yaxes(title_text="Fren Torku (kN·m)", range=[0, params.T_brake_max / 1000.0 * 1.08], secondary_y=True)
    col_charts.plotly_chart(fig_act, width="stretch")

    # Sağ Sütun: 3B Hareketli Rüzgâr Türbini Modeli
    with col_3d:
        components.html(
            render_turbine_3d_html(res, cfg, params, mode_label),
            height=595,
            scrolling=False,
        )

# --- SEKME 2: 3 MOD KARŞILAŞTIRMASI ---
with tab_comp:
    st.subheader("Kontrolsüz vs. Sadece Aerodinamik vs. Hibrit Karşılaştırması")
    gust_info = (
        f"Açık (+{gust_amplitude:.0f} m/s, t={gust_start:.0f}–{gust_start + gust_duration:.0f} s)"
        if apply_gust
        else "Kapalı"
    )
    st.caption(
        f"Aktif Parametreler: v = {wind_speed:.1f} m/s | Başlangıç = {init_rpm:.1f} RPM | Hedef = {target_rpm:.1f} RPM | "
        f"J = {inertia:.1f}×10⁶ kg·m² | Kp={kp:.1f}, Ki={ki:.1f}, Kd={kd:.1f} | Fırtına: {gust_info}"
    )

    res_unc = run_simulation(SimulationConfig(**{**cfg.__dict__, "mode": "uncontrolled"}), params)
    res_aero = run_simulation(SimulationConfig(**{**cfg.__dict__, "mode": "aerodynamic"}), params)
    res_hyb = run_simulation(SimulationConfig(**{**cfg.__dict__, "mode": "hybrid"}), params)

    fig_cmp = go.Figure()
    if apply_gust:
        fig_cmp.add_vrect(
            x0=cfg.gust_start,
            x1=cfg.gust_start + cfg.gust_duration,
            fillcolor="rgba(245, 158, 11, 0.14)",
            line_width=0,
            annotation_text="Fırtına",
            annotation_position="top left",
        )
    fig_cmp.add_trace(go.Scatter(x=t, y=res_unc["rpm"], name="Kontrolsüz", line=dict(color="#F43F5E", width=2.0, dash="dash")))
    fig_cmp.add_trace(go.Scatter(x=t, y=res_aero["rpm"], name="Sadece Aerodinamik", line=dict(color="#60A5FA", width=2.2, dash="dashdot")))
    fig_cmp.add_trace(go.Scatter(x=t, y=res_hyb["rpm"], name="Hibrit (Önerilen)", line=dict(color="#10B981", width=2.8)))
    fig_cmp.add_hline(
        y=params.rpm_emerg,
        line_dash="dot",
        line_color="#F59E0B",
        annotation_text=f"Acil Sınır ({params.rpm_emerg:.2f} RPM)",
    )
    fig_cmp.update_layout(
        title=dict(text="3 Frenleme Modunun Rotor Hızı (RPM) Karşılaştırması", x=0.0, y=0.96),
        xaxis_title="Zaman (s)",
        yaxis_title="Rotor Hızı (RPM)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=390,
        margin=dict(l=20, r=20, t=64, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    # Sayısal karşılaştırma tablosu
    st.markdown("#### Sayısal Performans Karşılaştırması")
    rows = []
    for label, r_obj in [
        ("Kontrolsüz", res_unc),
        ("Sadece Aerodinamik", res_aero),
        ("Hibrit (Önerilen)", res_hyb),
    ]:
        rm = r_obj["metrics"]
        t_br_txt = "Devreye Girmedi" if np.isnan(rm["brake_engage_time_s"]) else f"{rm['brake_engage_time_s']:.2f} s"
        rows.append(
            {
                "Frenleme Modu": label,
                "Yerleşme Süresi (tₛ)": _format_ts(rm["settling_time_s"]),
                "Maksimum Aşım (%OS)": f"%{rm['overshoot_pct']:.2f}",
                "Kalıcı Durum Hatası": f"{rm['steady_state_error_rpm']:.2f} RPM",
                "Maksimum Hız": f"{rm['max_rpm']:.2f} RPM",
                "Son Hız": f"{rm['final_rpm']:.2f} RPM",
                "Tepe Fren Torku": f"{rm['peak_brake_torque_knm']:.1f} kN·m",
                "Fren Devreye Giriş": t_br_txt,
                "Güvenlik Durumu": _format_status(rm, params),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Kanat açısı ve mekanik fren torku karşılaştırma grafikleri
    c_beta, c_brk = st.columns(2, gap="medium")

    fig_cmp_beta = go.Figure()
    if apply_gust:
        fig_cmp_beta.add_vrect(
            x0=cfg.gust_start,
            x1=cfg.gust_start + cfg.gust_duration,
            fillcolor="rgba(245, 158, 11, 0.14)",
            line_width=0,
        )
    fig_cmp_beta.add_trace(go.Scatter(x=t, y=res_unc["beta_deg"], name="Kontrolsüz", line=dict(color="#F43F5E", width=2.0, dash="dash")))
    fig_cmp_beta.add_trace(go.Scatter(x=t, y=res_aero["beta_deg"], name="Sadece Aerodinamik", line=dict(color="#60A5FA", width=2.2, dash="dashdot")))
    fig_cmp_beta.add_trace(go.Scatter(x=t, y=res_hyb["beta_deg"], name="Hibrit", line=dict(color="#10B981", width=2.6)))
    fig_cmp_beta.update_layout(
        title=dict(text="Kanat Açısı β (°) Karşılaştırması", x=0.0, y=0.96),
        xaxis_title="Zaman (s)",
        yaxis_title="Kanat Açısı β (°)",
        yaxis_range=[0, 95],
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=345,
        margin=dict(l=20, r=20, t=48, b=74),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    c_beta.plotly_chart(fig_cmp_beta, width="stretch")

    fig_cmp_brk = go.Figure()
    if apply_gust:
        fig_cmp_brk.add_vrect(
            x0=cfg.gust_start,
            x1=cfg.gust_start + cfg.gust_duration,
            fillcolor="rgba(245, 158, 11, 0.14)",
            line_width=0,
        )
    fig_cmp_brk.add_trace(go.Scatter(x=t, y=res_unc["t_brake_knm"], name="Kontrolsüz", line=dict(color="#F43F5E", width=2.0, dash="dash")))
    fig_cmp_brk.add_trace(go.Scatter(x=t, y=res_aero["t_brake_knm"], name="Sadece Aerodinamik", line=dict(color="#60A5FA", width=2.2, dash="dashdot")))
    fig_cmp_brk.add_trace(go.Scatter(x=t, y=res_hyb["t_brake_knm"], name="Hibrit", line=dict(color="#10B981", width=2.6)))
    fig_cmp_brk.update_layout(
        title=dict(text="Mekanik Disk Fren Torku (kN·m) Karşılaştırması", x=0.0, y=0.96),
        xaxis_title="Zaman (s)",
        yaxis_title="Fren Torku (kN·m)",
        yaxis_range=[0, params.T_brake_max / 1000.0 * 1.08],
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=345,
        margin=dict(l=20, r=20, t=48, b=74),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    c_brk.plotly_chart(fig_cmp_brk, width="stretch")

# --- SEKME 3: MODEL PARAMETRELERİ & SINIRLAR ---
with tab_info:
    st.subheader("2 MW Birleşik Model Sabitleri ve Fiziksel Sınırlar")
    st.markdown(
        "Bu simülasyon, şebekeden ayrılma sonrası durumu (jeneratör yük torku Tₛ = 0) esas alan tek kütleli "
        "rotor hareket denklemini (**J · dω/dt + B · ω = T_aero − T_fren**) 4. derece Runge–Kutta (RK4) "
        "yöntemiyle çözmektedir. Ana türbin parametreleri Cai vd. [8] çalışmasından, durdurma ve konum/hız "
        "doyumu duyarlı anti-windup kontrol çerçevesi Gambier [1], [9] çalışmalarından uyarlanmıştır."
    )

    param_rows = [
        {"Parametre": "Rotor Çapı / Yarıçapı (D / R)", "Değer": "82,76 m / 41,38 m", "Kaynak / Açıklama": "[8] Cai vd. (2020), Tablo 1"},
        {"Parametre": "Hava Yoğunluğu (ρ)", "Değer": "1,225 kg/m³", "Kaynak / Açıklama": "Standart deniz seviyesi koşulu"},
        {"Parametre": "Rotor Atalet Momenti (J)", "Değer": f"{inertia:.1f} × 10⁶ kg·m²", "Kaynak / Açıklama": "Mühendislik varsayımı (arayüzden ayarlanabilir)"},
        {"Parametre": "Viskoz Sönümleme Katsayısı (B)", "Değer": "15.000 N·m·s/rad", "Kaynak / Açıklama": "Mekanik sürtünme varsayımı"},
        {"Parametre": "Nominal / Acil Rotor Hızı", "Değer": "17,4 RPM / 20,35 RPM", "Kaynak / Açıklama": "[8] Cai vd. (2020), Tablo 1 ve Bölüm 6"},
        {"Parametre": "Kanat Açısı (Pitch) Sınırları", "Değer": "0° – 90° (Bayraklama)", "Kaynak / Açıklama": "[1] Gambier (2024), [9] Gambier (2024)"},
        {"Parametre": "Kanat Açısı Eyleyici Gecikmesi / Hız Sınırı", "Değer": "0,1 s / ±8,3 °/s", "Kaynak / Açıklama": "[8] Cai vd. (2020), Tablo 1"},
        {"Parametre": "Mekanik Disk Fren Gecikmesi / Üst Limiti", "Değer": "0,5 s / 1.200 kN·m", "Kaynak / Açıklama": "Hidrolik fren varsayımı (~1,1 × T_nom)"},
        {"Parametre": "Varsayılan Ani Fırtına Profili", "Değer": "+10 m/s, t = 1–5 s", "Kaynak / Açıklama": "Gelişmiş Senaryo Ayarlarından değiştirilebilir"},
        {"Parametre": "Anti-Windup Yapısı", "Değer": "Konum + Hız Doyumu (k_aw = 2,0)", "Kaynak / Açıklama": "[1], [9] geri hesaplama ve koşullu dondurma"},
        {"Parametre": "Sayısal Çözücü / Adım Aralığı", "Değer": "4. Derece Runge–Kutta (RK4), dt = 0,02 s", "Kaynak / Açıklama": "[8] Cai vd. (2020) örnekleme aralığı (20 ms)"},
        {"Parametre": "Ters Dönüş Koruması", "Değer": "ω(t) ≥ 0 rad/s", "Kaynak / Açıklama": "Fiziksel alt sınır kısıtı"},
    ]
    st.dataframe(pd.DataFrame(param_rows), width="stretch", hide_index=True)

    st.caption(
        "Kaynaklar: [1] A. Gambier, Machines, vol. 12, no. 10, art. no. 726, Oct. 2024. | "
        "[8] E. Cai vd., Energies, vol. 13, no. 13, art. no. 3344, Jun. 2020. | "
        "[9] A. Gambier, Actuators, vol. 13, no. 10, art. no. 416, Oct. 2024."
    )
