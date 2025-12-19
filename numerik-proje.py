import numpy as np
import matplotlib.pyplot as plt

# --- ANA PROBLEM ---
# Kepler denklemi: E - e*sin(E) - M = 0
def kepler_denklemi(eksantrik_anomali_E, ortalama_anomali, eksantriklik):
    return eksantrik_anomali_E - eksantriklik * np.sin(eksantrik_anomali_E) - ortalama_anomali

# Kepler denkleminin türevi (Newton yöntemi için gerekli): 1 - e*cos(E)
def kepler_turevi(eksantrik_anomali_E, eksantriklik):
    return 1 - eksantriklik * np.cos(eksantrik_anomali_E)

# --- NÜMERİK YÖNTEMLER ---
# --- Yöntem 1: Bisection ---
def bisection(ortalama_anomali, eksantriklik, alt_sinir, ust_sinir, tolerans, max_iterasyon):
    gecmis = []
    adim_sayisi = 1

    # İşaret kontrolü (Kök bu aralıkta mı?)
    f_alt_sinir = kepler_denklemi(alt_sinir, ortalama_anomali, eksantriklik)
    f_ust_sinir = kepler_denklemi(ust_sinir, ortalama_anomali, eksantriklik)

    if f_alt_sinir * f_ust_sinir >= 0:
        return None, []

    kok = alt_sinir
    while adim_sayisi <= max_iterasyon:
        kok = (alt_sinir + ust_sinir) / 2.0
        gecmis.append(kok)

        hata = (ust_sinir - alt_sinir) / 2.0

        # Kök bulunduysa veya hata toleransın altına düştüyse döngüyü kır
        if kepler_denklemi(kok, ortalama_anomali, eksantriklik) == 0 or hata < tolerans:
            break

        if kepler_denklemi(kok, ortalama_anomali, eksantriklik) * f_alt_sinir < 0:
            ust_sinir = kok
        else:
            alt_sinir = kok
            f_alt_sinir = kepler_denklemi(kok, ortalama_anomali, eksantriklik)

        adim_sayisi += 1

    return kok, gecmis

# --- Yöntem 2: Regula Falsi ---
def regula_falsi(ortalama_anomali, eksantriklik, alt_sinir, ust_sinir, tolerans, max_iterasyon):
    gecmis = []
    adim_sayisi = 1

    f_alt_sinir = kepler_denklemi(alt_sinir, ortalama_anomali, eksantriklik)
    f_ust_sinir = kepler_denklemi(ust_sinir, ortalama_anomali, eksantriklik)

    if f_alt_sinir * f_ust_sinir >= 0:
        print("Zıt işaret olmadığından devam edilemez")
        return None, []

    c = alt_sinir
    while adim_sayisi <= max_iterasyon:
        # Regula Falsi Formülü: c = (a*f(b) - b*f(a)) / (f(b) - f(a))
        c = (alt_sinir * f_ust_sinir - ust_sinir * f_alt_sinir) / (f_ust_sinir - f_alt_sinir)

        f_c = kepler_denklemi(c, ortalama_anomali, eksantriklik)

        gecmis.append(c)

        # Tolerans kontrolü (f(c) 0'a yeterince yakın mı?)
        if abs(f_c) < tolerans:
            return c, gecmis

        # İşaret kontrolü ve sınır değiştirme
        if f_alt_sinir * f_c < 0:
            ust_sinir = c
            f_ust_sinir = f_c
        else:
            alt_sinir = c
            f_alt_sinir = f_c

        adim_sayisi += 1

    print("Maksimum iterasyona ulaşıldı")
    return c, gecmis

# --- Yöntem 3: Sabit Nokta İterasyonu ---
def sabit_nokta(ortalama_anomali, eksantriklik, ilk_tahmin, tolerans, max_iterasyon):
    gecmis = [ilk_tahmin]
    adim_sayisi = 1

    x_eski = ilk_tahmin

    while adim_sayisi <= max_iterasyon:
        x_yeni = ortalama_anomali + eksantriklik * np.sin(x_eski)
        gecmis.append(x_yeni)

        hata = abs(x_yeni - x_eski)

        if hata < tolerans:
            return x_yeni, gecmis

        x_eski = x_yeni
        adim_sayisi += 1

    print("Maksimum iterasyona ulaşıldı")
    return x_yeni, gecmis

# --- Yöntem 4: Newton-Raphson ---
def newton(ortalama_anomali, eksantriklik, ilk_tahmin, tolerans, max_iterasyon):
    gecmis = [ilk_tahmin]
    adim_sayisi = 1

    x_eski = ilk_tahmin

    while adim_sayisi <= max_iterasyon:
        f_degeri = kepler_denklemi(x_eski, ortalama_anomali, eksantriklik)
        turev_degeri = kepler_turevi(x_eski, eksantriklik)

        # Türev 0'a çok yaklaşırsa bölme hatasını önlemek için durdur
        if abs(turev_degeri) < 1e-12:
            break

        # Newton Formülü: x_yeni = x - f(x)/f'(x)
        x_yeni = x_eski - (f_degeri / turev_degeri)
        gecmis.append(x_yeni)

        if abs(x_yeni - x_eski) < tolerans:
            return x_yeni, gecmis

        x_eski = x_yeni
        adim_sayisi += 1

    return x_eski, gecmis

# --- Yöntem 5: Secant (Kiriş) ---
def secant(ortalama_anomali, eksantriklik, x0, x1, tolerans, max_iterasyon):
    gecmis = [x0, x1]
    adim_sayisi = 1

    while adim_sayisi <= max_iterasyon:
        f_x0 = kepler_denklemi(x0, ortalama_anomali, eksantriklik)
        f_x1 = kepler_denklemi(x1, ortalama_anomali, eksantriklik)

        # Payda kontrolü
        if abs(f_x1 - f_x0) < 1e-12:
            break

        # Secant Formülü
        x_yeni = x1 - (f_x1 * (x1 - x0)) / (f_x1 - f_x0)
        gecmis.append(x_yeni)

        if abs(x_yeni - x1) < tolerans:
            return x_yeni, gecmis

        x0 = x1
        x1 = x_yeni
        adim_sayisi += 1

    return x1, gecmis


# --- 3. ÇALIŞTIRMA VE GRAFİK ÇİZİMİ ---

ortalama_anomali_M = 1.5
eksantriklik_listesi = [0.1, 0.5, 0.99]

TOLERANS = 1e-6
MAX_ITER = 100

plt.figure(figsize=(16, 6))
plt.suptitle(f"Kepler Denklemi - 5 Yöntem Karşılaştırması (M = {ortalama_anomali_M})", fontsize=14, fontweight='bold')

for i in range(len(eksantriklik_listesi)):
    e = eksantriklik_listesi[i]
    print(f"--- e = {e} için hesaplanıyor ---")

    # 1. Bisection
    sonuc_bis, gecmis_bis = bisection(ortalama_anomali_M, e, 0, 2*np.pi, TOLERANS, MAX_ITER)
    hata_bis = [abs(gecmis_bis[j+1] - gecmis_bis[j]) for j in range(len(gecmis_bis)-1)] if len(gecmis_bis) > 1 else []

    # 2. Regula Falsi
    sonuc_reg, gecmis_reg = regula_falsi(ortalama_anomali_M, e, 0, 2*np.pi, TOLERANS, MAX_ITER)
    hata_reg = [abs(gecmis_reg[j+1] - gecmis_reg[j]) for j in range(len(gecmis_reg)-1)] if len(gecmis_reg) > 1 else []

    # 3. Sabit Nokta
    sonuc_sab, gecmis_sab = sabit_nokta(ortalama_anomali_M, e, ortalama_anomali_M, TOLERANS, MAX_ITER)
    hata_sab = [abs(gecmis_sab[j+1] - gecmis_sab[j]) for j in range(len(gecmis_sab)-1)] if len(gecmis_sab) > 1 else []

    # 4. Newton
    sonuc_new, gecmis_new = newton(ortalama_anomali_M, e, ortalama_anomali_M, TOLERANS, MAX_ITER)
    hata_new = [abs(gecmis_new[j+1] - gecmis_new[j]) for j in range(len(gecmis_new)-1)] if len(gecmis_new) > 1 else []

    # 5. Secant
    sonuc_sec, gecmis_sec = secant(ortalama_anomali_M, e, ortalama_anomali_M, ortalama_anomali_M + 0.5, TOLERANS, MAX_ITER)
    hata_sec = [abs(gecmis_sec[j+1] - gecmis_sec[j]) for j in range(len(gecmis_sec)-1)] if len(gecmis_sec) > 1 else []

    # Sonuçları Yazdır
    if sonuc_bis: print(f"Bisection   : {sonuc_bis:.6f} ({len(hata_bis)} adım)")
    if sonuc_reg: print(f"Regula Falsi: {sonuc_reg:.6f} ({len(hata_reg)} adım)")
    if sonuc_sab: print(f"Sabit Nokta : {sonuc_sab:.6f} ({len(hata_sab)} adım)")
    if sonuc_new: print(f"Newton      : {sonuc_new:.6f} ({len(hata_new)} adım)")
    if sonuc_sec: print(f"Secant      : {sonuc_sec:.6f} ({len(hata_sec)} adım)")
    print("-" * 34)

    # --- Grafik Çizimi ---
    plt.subplot(1, 3, i+1)

    # Her yöntem için farklı renk ve işaretçi - X ekseni 1'den başlasın
    if len(hata_bis) > 0: plt.semilogy(range(1, len(hata_bis)+1), hata_bis, 'o-', label='Bisection', color='#e74c3c', markersize=4, alpha=0.8)
    if len(hata_reg) > 0: plt.semilogy(range(1, len(hata_reg)+1), hata_reg, 'x--', label='Regula Falsi', color='#8e44ad', markersize=4)
    if len(hata_sab) > 0: plt.semilogy(range(1, len(hata_sab)+1), hata_sab, '*-', label='Sabit Nokta', color='#f39c12', markersize=6)
    if len(hata_new) > 0: plt.semilogy(range(1, len(hata_new)+1), hata_new, 's-', label='Newton', color='#3498db', markersize=4)
    if len(hata_sec) > 0: plt.semilogy(range(1, len(hata_sec)+1), hata_sec, '^-', label='Secant', color='#2ecc71', markersize=4)

    plt.title(f"Dış Merkezlik (e) = {e}", fontsize=12)
    plt.xlabel('Adım Sayısı', fontsize=10)
    plt.ylabel('Hata', fontsize=10)
    plt.grid(True, which="both", ls="-", alpha=0.4)
    plt.legend(fontsize='small', frameon=True, shadow=True)

# Grafikler daha güzel gözükmesi için stil ayarı
plt.style.use('seaborn-v0_8-whitegrid')
plt.tight_layout()
plt.show()