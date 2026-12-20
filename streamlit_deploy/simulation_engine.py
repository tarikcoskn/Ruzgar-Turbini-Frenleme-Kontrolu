"""
Rüzgâr Türbini Hibrit Frenleme Kontrolü — Simülasyon Motoru
Birleşik Model (şebekeden ayrılma sonrası, T_s = 0):
  - Ana Türbin & Dinamikler: [8] Cai vd., Energies 2020 (2 MW, D = 82,76 m)
  - Durdurma, Anti-Windup & Frenleme Mantığı: [1] Gambier, Machines 2024 (Bölge IV)
  - Eyleyici Hız/Konum Kısıtları ve Anti-Windup: [9] Gambier, Actuators 2024
"""

from dataclasses import dataclass
from typing import Dict, Literal
import numpy as np


RPM_TO_RAD = 2.0 * np.pi / 60.0
RAD_TO_RPM = 60.0 / (2.0 * np.pi)

BrakingMode = Literal["uncontrolled", "aerodynamic", "hybrid"]


@dataclass
class TurbineParams:
    """2 MW referans rüzgâr türbini fiziksel parametreleri."""
    R: float = 41.38                  # Rotor yarıçapı [m] ([8] Cai vd., Tablo 1: D = 82,76 m)
    rho: float = 1.225                # Hava yoğunluğu [kg/m³]
    J: float = 6.0e6                  # Rotor atalet momenti [kg·m²] (Mühendislik varsayımı)
    B: float = 15000.0                # Sönümleme/sürtünme katsayısı D_r [N·m·s/rad] (Varsayım)
    beta_min: float = 0.0             # Minimum kanat açısı (pitch) [derece]
    beta_max: float = 90.0            # Maksimum kanat açısı - bayraklama (feather) [derece] ([1], [9])
    pitch_rate_max: float = 8.3       # Maksimum kanat açısı hızı [°/s] ([8] Cai vd., Tablo 1)
    tau_c: float = 0.1                # Kanat açısı eyleyici zaman sabiti [s] ([8] Cai vd., Tablo 1: 100 ms)
    tau_b: float = 0.5                # Mekanik disk fren zaman sabiti [s] (Hidrolik gecikme varsayımı)
    T_brake_max: float = 1.2e6        # Maksimum mekanik disk fren torku [N·m] (Varsayım: ~1,1 × T_nom)
    rpm_rated: float = 17.4           # Nominal rotor hızı [RPM] ([8] Cai vd., Tablo 1)
    rpm_emerg: float = 20.35          # Acil aşırı hız eşiği [RPM] ([8] Cai vd., Bölüm 6)


@dataclass
class SimulationConfig:
    """Kullanıcı tarafından arayüzden değiştirilebilen senaryo ve PID ayarları."""
    wind_speed: float = 25.0          # Temel rüzgâr hızı [m/s] ([1] Gambier cut-out: 25 m/s)
    initial_rpm: float = 17.4         # Başlangıç rotor hızı [RPM]
    target_rpm: float = 0.0           # Hedef rotor hızı [RPM] (0 = tam duruş, >0 = güvenli hız)
    kp: float = 55.0                  # PID Oransal kazanç
    ki: float = 12.0                  # PID İntegral kazanç
    kd: float = 15.0                  # PID Türev kazanç
    mode: BrakingMode = "hybrid"      # "uncontrolled", "aerodynamic", "hybrid"
    apply_gust: bool = False          # Simülasyonda ani fırtına (wind gust) uygula
    gust_start: float = 1.0           # Ani fırtına başlangıç zamanı [s]
    gust_duration: float = 4.0        # Ani fırtına süresi [s] (varsayılan: t = 1–5 s)
    gust_amplitude: float = 10.0      # Ani fırtına artış genliği [m/s] (varsayılan: +10 m/s)
    use_ramp_ref: bool = True         # [1] Gambier, Bölüm 4 azalan rampa referansı kullan
    ramp_duration: float = 16.0       # Rampa geçiş süresi τ_st [s]
    t_end: float = 45.0               # Toplam simülasyon süresi [s]
    dt: float = 0.02                  # Adım aralığı [s] ([8] Cai vd. örnekleme: 20 ms)


def initial_operating_pitch(wind_speed: float) -> float:
    """
    [1] Gambier, Bölüm 5.4 mantığı: Bölge III (yüksek rüzgâr) çalışma noktasından
    durdurmaya geçerken başlangıç kanat açısı (ör. 25 m/s'de ~15,4°).
    """
    if wind_speed <= 11.0:
        return 0.0
    return float(np.clip((wind_speed - 11.0) * 1.1, 0.0, 20.0))


def aerodynamic_torque(omega: float, v_wind: float, beta_deg: float, params: TurbineParams) -> float:
    """
    [8] Cai vd., Bölüm 3.1, Denklem (2)–(4) tabanlı aerodinamik tork hesabı.
    Yüksek kanat açısında (bayraklama, β > 75°) rotor hızıyla sönümlenen gerçekçi
    negatif aerodinamik frenleme (C_p < 0) terimini fiziksel sınırlar içinde içerir.
    """
    if v_wind <= 0.1:
        return 0.0

    # Düşük hızlarda sıfıra bölünmeyi önlemek için minimum etkin açısal hız
    omega_eff = max(omega, 0.02)
    lam = (omega_eff * params.R) / v_wind

    # [8] Cai vd., Denklem (3): β = 1° tekilliğini önlemek için standart (β³ + 1) koruması
    denom = lam - 0.02 * beta_deg
    if denom <= 0.05:
        inv_lam_i = 1.0 / 0.05 - 0.003 / (beta_deg**3 + 1.0)
    else:
        inv_lam_i = 1.0 / denom - 0.003 / (beta_deg**3 + 1.0)

    # [8] Cai vd., Denklem (4): C_p(λ, β) tahrik bileşeni
    cp_drive = (
        0.73
        * (151.0 * inv_lam_i - 0.58 * beta_deg - 0.002 * (max(beta_deg, 0.0) ** 2.14) - 13.2)
        * np.exp(-18.4 * inv_lam_i)
    )
    cp_drive = float(np.clip(cp_drive, -0.04, 0.50))

    # Yüksek kanat açısında (75°–90° bayraklama) negatif aerodinamik frenleme bileşeni (C_p < 0).
    # Hızla orantılı sönümlenir; rotor durdukça doğal olarak sıfıra yaklaşır.
    omega_rated = max(params.rpm_rated * RPM_TO_RAD, 0.1)
    feather_factor = float(np.clip((beta_deg - 75.0) / 15.0, 0.0, 1.0))
    w_norm = min(1.5, max(0.0, omega) / omega_rated)
    cp_brake = -0.016 * (feather_factor ** 2) * (w_norm ** 1.8)

    cp = float(np.clip(cp_drive + cp_brake, -0.04, 0.50))

    # Tork katsayısı C_q = C_p / λ ([8] Cai vd., Denklem 2)
    cq = cp / max(lam, 0.35)

    # Yüksek rüzgârda (v > 25 m/s) kanatlar henüz bayraklanmamışken (β < 75°)
    # dinamik basınç kaynaklı ek aerodinamik yük (dTa/dv > 0; fırtına etkisini fiziksel yansıtır)
    if v_wind > 25.0 and beta_deg < 75.0 and omega > 0.02:
        cos_b = max(0.0, np.cos(np.deg2rad(beta_deg * (90.0 / 75.0))))
        gust_factor = float(np.clip((v_wind - 25.0) / 10.0, 0.0, 2.0))
        cq += 0.0075 * (cos_b ** 1.5) * min(1.3, w_norm) * gust_factor

    t_aero = 0.5 * params.rho * np.pi * (params.R ** 3) * cq * (v_wind ** 2)

    # 85°–90° tam bayraklama konumunda pozitif itici tork sıfıra iner
    if beta_deg >= 85.0 and t_aero > 0.0:
        t_aero *= max(0.0, (90.0 - beta_deg) / 5.0)

    return float(t_aero)


def wind_profile(t: float, cfg: SimulationConfig) -> float:
    """Sabit rüzgâr + isteğe bağlı sinüzoidal ani fırtına (wind gust) profili."""
    v = cfg.wind_speed
    if cfg.apply_gust and cfg.gust_start <= t <= (cfg.gust_start + cfg.gust_duration):
        phase = 2.0 * np.pi * (t - cfg.gust_start) / max(cfg.gust_duration, 1e-6)
        v += 0.5 * cfg.gust_amplitude * (1.0 - np.cos(phase))
    return v


def reference_speed_rad(t: float, cfg: SimulationConfig) -> float:
    """[1] Gambier, Bölüm 4 azalan rampa referansı veya sabit hedef hız."""
    w0 = cfg.initial_rpm * RPM_TO_RAD
    wt = cfg.target_rpm * RPM_TO_RAD
    if not cfg.use_ramp_ref or cfg.ramp_duration <= 0.0 or w0 <= wt:
        return wt
    frac = min(1.0, max(0.0, t / cfg.ramp_duration))
    return w0 + (wt - w0) * frac


def compute_metrics(
    t: np.ndarray,
    rpm: np.ndarray,
    t_brake: np.ndarray,
    cfg: SimulationConfig,
) -> Dict[str, float]:
    """
    Otomatik performans metrikleri:
      - Yerleşme süresi t_s [s]
      - Maksimum aşım %OS [%]
      - Kalıcı durum hatası e_ss [RPM]
      - Tepe fren torku T_brake_peak [kN·m]
    """
    target = cfg.target_rpm
    initial = cfg.initial_rpm

    tail_n = max(1, int(0.10 * len(rpm)))
    final_rpm = float(np.mean(rpm[-tail_n:]))
    e_ss = abs(final_rpm - target)

    band = max(0.02 * abs(initial - target), 0.35)
    outside = np.where(np.abs(rpm - target) > band)[0]
    if len(outside) == 0:
        t_s = 0.0
    elif outside[-1] == len(t) - 1:
        t_s = float("nan")
    else:
        t_s = float(t[outside[-1] + 1])

    step_mag = max(abs(initial - target), 1.0)
    if target > 0.0:
        undershoot = max(0.0, target - float(np.min(rpm)))
        overspeed = max(0.0, float(np.max(rpm)) - max(initial, target))
        os_pct = (max(undershoot, overspeed) / step_mag) * 100.0
    else:
        overspeed = max(0.0, float(np.max(rpm)) - initial)
        os_pct = (overspeed / max(initial, 1.0)) * 100.0

    t_brake_peak_knm = float(np.max(t_brake)) / 1000.0
    first_br = np.where(t_brake > 1000.0)[0]
    t_brake_on_s = float(t[first_br[0]]) if len(first_br) > 0 else float("nan")

    return {
        "settling_time_s": t_s,
        "overshoot_pct": os_pct,
        "steady_state_error_rpm": e_ss,
        "peak_brake_torque_knm": t_brake_peak_knm,
        "brake_engage_time_s": t_brake_on_s,
        "max_rpm": float(np.max(rpm)),
        "min_rpm": float(np.min(rpm)),
        "final_rpm": final_rpm,
    }


def run_simulation(cfg: SimulationConfig, params: TurbineParams | None = None) -> Dict[str, object]:
    """
    Tek kütleli rotor dinamiği (şebekeden ayrılma sonrası, T_s = 0),
    konum ve hız doyumu duyarlı PID + Anti-Windup ve Hibrit Frenleme simülasyonu.
    Sayısal integrasyon: 4. derece Runge–Kutta (RK4).
    """
    if params is None:
        params = TurbineParams()

    n_steps = int(round(cfg.t_end / cfg.dt)) + 1
    t = np.linspace(0.0, cfg.t_end, n_steps)
    dt = cfg.dt
    omega_rated = params.rpm_rated * RPM_TO_RAD

    # Durum dizileri
    omega = np.zeros(n_steps)
    omega_ref = np.zeros(n_steps)
    beta = np.zeros(n_steps)
    t_brake = np.zeros(n_steps)
    t_aero_arr = np.zeros(n_steps)
    v_wind_arr = np.zeros(n_steps)

    # Başlangıç koşulları (tüm modlar aynı çalışma noktasından başlar)
    beta0 = initial_operating_pitch(cfg.wind_speed)
    omega[0] = max(0.0, cfg.initial_rpm * RPM_TO_RAD)
    omega_ref[0] = reference_speed_rad(0.0, cfg)
    beta[0] = beta0
    t_brake[0] = 0.0

    # PID dahili durumları (Back-calculation + clamping Anti-Windup, ölçüm üzerinden filtreli türev)
    integral = (beta0 / cfg.ki) if cfg.ki > 1e-6 else 0.0
    prev_omega = omega[0]
    d_filt = 0.0
    tau_d = 0.15        # Türev gürültü filtresi zaman sabiti [s]
    k_aw = 2.0          # Konum + hız doyumu geri hesaplama kazancı ([1], [9])
    feathered_latch = False  # Durdurma modunda 90° bayraklama kilidi

    for k in range(n_steps):
        tk = t[k]
        vk = wind_profile(tk, cfg)
        v_wind_arr[k] = vk
        omega_ref[k] = reference_speed_rad(tk, cfg)

        # Aerodinamik tork kaydı
        ta = aerodynamic_torque(omega[k], vk, beta[k], params)
        t_aero_arr[k] = ta

        if k == n_steps - 1:
            break

        # Hata sinyali: e(t) = ω_r(t) − ω_ref(t) (pozitif hata -> frenleme gerekir)
        err = omega[k] - omega_ref[k]

        # Ölçüm üzerinden filtreli türev (+dω/dt: rampa bitişinde türev sıçramasını önler)
        raw_deriv = (omega[k] - prev_omega) / dt
        d_filt += (dt / (tau_d + dt)) * (raw_deriv - d_filt)
        prev_omega = omega[k]

        if cfg.mode == "uncontrolled":
            # Kontrolsüz: kanat açısı başlangıçta takılı kalır, fren yok ([8] arıza durumu)
            beta_cmd = beta0
            t_brake_ref = 0.0
        else:
            # PID ham çıkışı (derece cinsinden kanat açısı talebi)
            u_raw = cfg.kp * err + cfg.ki * integral + cfg.kd * d_filt
            beta_cmd = float(np.clip(u_raw, params.beta_min, params.beta_max))

            # Durdurma modunda (target_rpm = 0) bayraklamaya (90°) ulaşıldığında duruş bitene dek kilitle
            if cfg.target_rpm <= 0.1 and beta[k] >= params.beta_max - 0.5:
                feathered_latch = True
            if feathered_latch or (cfg.target_rpm <= 0.1 and omega[k] <= 1e-4):
                beta_cmd = params.beta_max

            # [1], [9] Konum (0°–90°) VE Hız (±8,3°/s) Doyumu Duyarlı Anti-Windup
            db_unclamped = (beta_cmd - beta[k]) / params.tau_c
            db_clamped = float(np.clip(db_unclamped, -params.pitch_rate_max, params.pitch_rate_max))
            u_eff = float(np.clip(beta[k] + db_clamped * params.tau_c, params.beta_min, params.beta_max))

            pos_sat_hi = (u_raw >= params.beta_max) or (beta[k] >= params.beta_max - 0.5)
            pos_sat_lo = (u_raw <= params.beta_min) or (beta[k] <= params.beta_min + 0.5)
            rate_sat_hi = db_unclamped > params.pitch_rate_max
            rate_sat_lo = db_unclamped < -params.pitch_rate_max

            if cfg.ki > 1e-9:
                d_int = err + (k_aw / cfg.ki) * (u_eff - u_raw)
                if (pos_sat_hi or rate_sat_hi) and d_int > 0.0:
                    d_int = 0.0
                if (pos_sat_lo or rate_sat_lo) and d_int < 0.0:
                    d_int = 0.0
                integral += d_int * dt
                integral = float(np.clip(integral, 0.0, params.beta_max / cfg.ki))

            if cfg.mode == "aerodynamic":
                t_brake_ref = 0.0
            else:
                # HİBRİT MOD (Tamamen Fiziksel Geri Beslemeli Fren Dağıtıcı — apply_gust bayrağı kullanılmaz)
                rpm_k = omega[k] * RAD_TO_RPM
                rate_sat_excess = max(0.0, abs(db_unclamped) - params.pitch_rate_max)

                if cfg.target_rpm > 0.1:
                    # Hız regülasyonu: normal çalışmada mekanik disk freni devreye GİRMEZ;
                    # yalnızca acil aşırı hız eşiği (> 20,35 RPM) aşılırsa devreye girer.
                    if rpm_k > params.rpm_emerg:
                        ov = float(np.clip((rpm_k - params.rpm_emerg) / 2.5, 0.0, 1.0))
                        t_brake_ref = ov * params.T_brake_max
                    else:
                        t_brake_ref = 0.0
                else:
                    # Durdurma modu (target_rpm = 0): birincil frenleme aerodinamik kanat açısıdır;
                    # t = 0 anında 17,4 RPM'de mekanik fren zorla devreye GİRMEZ.
                    # Mekanik fren yalnızca fiziksel hız, açısal ivme (dω/dt) veya eyleyici doyumuna göre devreye girer.
                    br_emerg = float(np.clip((rpm_k - 19.3) / 0.9, 0.0, 1.0)) if rpm_k > 19.3 else 0.0
                    br_accel = (
                        float(np.clip((d_filt - 0.075) / 0.10, 0.0, 0.85))
                        if (d_filt > 0.075 and rate_sat_excess > 0.5 and rpm_k > 18.8)
                        else 0.0
                    )
                    br_sat = (
                        float(np.clip((beta[k] - 78.0) / 12.0, 0.0, 1.0))
                        * float(np.clip(err / (0.65 * omega_rated), 0.0, 0.65))
                        if (beta[k] >= 78.0 and err > 0.0)
                        else 0.0
                    )
                    br_low = (
                        float(np.clip((9.0 - rpm_k) / 4.5, 0.0, 1.0)) * 0.58
                        if (rpm_k < 9.0 and beta[k] >= 65.0 and omega[k] > 1e-4)
                        else 0.0
                    )
                    brake_ratio = float(np.clip(max(br_emerg, br_accel, br_sat, br_low), 0.0, 1.0))
                    t_brake_ref = brake_ratio * params.T_brake_max if omega[k] > 1e-4 else 0.0

        # 4. Derece Runge–Kutta (RK4) durum türev fonksiyonu: y = [omega, beta, t_brake]
        # Birleşik hareket denklemi (T_s = 0): J · dω/dt + B · ω = T_aero − T_fren
        def deriv(t_local: float, y: np.ndarray) -> np.ndarray:
            w, b, br = y
            w_pos = max(0.0, float(w))
            b_pos = float(np.clip(b, params.beta_min, params.beta_max))
            ta_local = aerodynamic_torque(w_pos, wind_profile(t_local, cfg), b_pos, params)
            eff_br = min(float(br), max(0.0, ta_local)) if w_pos <= 1e-5 else float(br)
            dw_dt = (ta_local - eff_br - params.B * w_pos) / params.J

            db_dt = float(np.clip((beta_cmd - b_pos) / params.tau_c, -params.pitch_rate_max, params.pitch_rate_max))
            if (b_pos <= params.beta_min and db_dt < 0.0) or (b_pos >= params.beta_max and db_dt > 0.0):
                db_dt = 0.0

            dbr_dt = (t_brake_ref - float(br)) / params.tau_b
            return np.array([dw_dt, db_dt, dbr_dt], dtype=float)

        y0 = np.array([omega[k], beta[k], t_brake[k]], dtype=float)
        k1 = deriv(tk, y0)
        k2 = deriv(tk + 0.5 * dt, y0 + 0.5 * dt * k1)
        k3 = deriv(tk + 0.5 * dt, y0 + 0.5 * dt * k2)
        k4 = deriv(tk + dt, y0 + dt * k3)
        y_next = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        omega_next = float(y_next[0])
        beta_next = float(np.clip(y_next[1], params.beta_min, params.beta_max))
        t_brake_next = float(np.clip(y_next[2], 0.0, params.T_brake_max))

        # Fiziksel sınır: Rotor hızı asla negatif olamaz (ters dönüş koruması)
        if omega_next <= 0.0:
            omega_next = 0.0
            t_brake_next = 0.0

        omega[k + 1] = omega_next
        beta[k + 1] = beta_next
        t_brake[k + 1] = t_brake_next

    rpm = omega * RAD_TO_RPM
    rpm_ref = omega_ref * RAD_TO_RPM
    metrics = compute_metrics(t, rpm, t_brake, cfg)

    return {
        "t": t,
        "rpm": rpm,
        "rpm_ref": rpm_ref,
        "omega": omega,
        "beta_deg": beta,
        "t_brake_nm": t_brake,
        "t_brake_knm": t_brake / 1000.0,
        "t_aero_knm": t_aero_arr / 1000.0,
        "v_wind": v_wind_arr,
        "metrics": metrics,
    }
