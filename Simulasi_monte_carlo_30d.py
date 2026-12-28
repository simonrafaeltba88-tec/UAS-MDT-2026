import numpy as np

# ==========================================
# PARAMETER SOAL 4
# ==========================================
# State cuaca: 0 = Cerah, 1 = Berawan, 2 = Hujan
NAMA_CUACA = ["Cerah", "Berawan", "Hujan"]
PV = np.array([400, 250, 100])  # Produksi PV (kWh/hari)
P = np.array([
    [0.7, 0.2, 0.1],  # dari Cerah
    [0.3, 0.4, 0.3],  # dari Berawan
    [0.2, 0.3, 0.5],  # dari Hujan
])

KEBUTUHAN = 350        # kWh/hari
KAPASITAS_BAT = 200    # kWh
STEP_BAT = 50          # kelipatan 50 kWh
TARIF_MALAM = 1000     # Rp/kWh
TARIF_SIANG = 1600     # Rp/kWh
T = 30                 # horizon 30 hari
STATES_S = np.arange(0, KAPASITAS_BAT + 1, STEP_BAT)  # [0, 50, 100, 150, 200]


# ==========================================
# 4a. RANTAI MARKOV & DISTRIBUSI STASIONER
# ==========================================
def analisis_markov():
    P2 = P @ P
    peluang_2hari_cerah = P2[2, 0]  # dari Hujan (2) ke Cerah (0)

    # Distribusi stasioner: pi @ P = pi dan sum(pi) = 1
    A = np.vstack([P.T - np.eye(3), np.ones((1, 3))])
    b = np.array([0, 0, 0, 1])
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    rata_pv = np.dot(pi, PV)

    print("=== 4a. ANALISIS RANTAI MARKOV ===")
    print(f"P(Cerah 2 hari lagi | Hujan hari ini) = {peluang_2hari_cerah:.4f}")
    print(f"Distribusi stasioner (Cerah, Berawan, Hujan) = {np.round(pi, 4)}")
    print(f"Rata-rata produksi PV jangka panjang = {rata_pv:.4f} kWh/hari\n")


# ==========================================
# 4b. DYNAMIC PROGRAMMING (PERSAMAAN BELLMAN)
# ==========================================
def solve_dp(T_horizon=T):
    n_s = len(STATES_S)
    n_w = len(PV)

    # V[t, idx_s, w] = biaya minimum dari hari t sampai T
    V = np.zeros((T_horizon + 1, n_s, n_w))
    # policy[t, idx_s, w] = aksi optimal u (kWh)
    policy = np.zeros((T_horizon, n_s, n_w), dtype=int)

    for t in range(T_horizon - 1, -1, -1):
        for i_s, s in enumerate(STATES_S):
            for w in range(n_w):
                best_cost = float("inf")
                best_u = 0
                # u kelipatan 50 dengan s + u <= 200
                for u in range(0, KAPASITAS_BAT - s + 1, STEP_BAT):
                    expected_cost = TARIF_MALAM * u
                    for w_next in range(n_w):
                        energi = s + u + PV[w_next]
                        defisit = max(0, KEBUTUHAN - energi)
                        s_next = min(KAPASITAS_BAT, max(0, energi - KEBUTUHAN))
                        i_s_next = s_next // STEP_BAT

                        biaya_siang = TARIF_SIANG * defisit
                        expected_cost += P[w, w_next] * (biaya_siang + V[t + 1, i_s_next, w_next])

                    if expected_cost < best_cost:
                        best_cost = expected_cost
                        best_u = u

                V[t, i_s, w] = best_cost
                policy[t, i_s, w] = best_u

    return V, policy


# ==========================================
# 4c. KEBIJAKAN ATURAN STAF
# ==========================================
def staf_policy(t, s, w):
    # "Isi baterai penuh hanya jika hari ini Hujan (w == 2)."
    if w == 2:
        return KAPASITAS_BAT - s
    return 0


# ==========================================
# 4d. SIMULASI MONTE CARLO 30 HARI
# ==========================================
def simulasi_30_hari(policy_func, s0=0, w0=0, T_horizon=T):
    s, w = s0, w0
    total_biaya = 0
    kwh_siang = 0
    kwh_buang = 0

    for t in range(T_horizon):
        u = policy_func(t, s, w)
        w_next = np.random.choice([0, 1, 2], p=P[w])

        energi = s + u + PV[w_next]
        defisit = max(0, KEBUTUHAN - energi)
        sisa = max(0, energi - KEBUTUHAN)

        kwh_buang += max(0, sisa - KAPASITAS_BAT)
        s = min(KAPASITAS_BAT, sisa)
        kwh_siang += defisit
        total_biaya += TARIF_MALAM * u + TARIF_SIANG * defisit
        w = w_next

    return total_biaya, kwh_siang, kwh_buang


def jalankan_monte_carlo(N=1000, seed=42):
    np.random.seed(seed)
    V, dp_pol_table = solve_dp(T)

    def dp_policy(t, s, w):
        return dp_pol_table[t, s // STEP_BAT, w]

    hasil_dp = np.array([simulasi_30_hari(dp_policy) for _ in range(N)])
    hasil_staf = np.array([simulasi_30_hari(staf_policy) for _ in range(N)])

    print(f"=== 4d. HASIL SIMULASI MONTE CARLO (N = {N} kali, T = {T} hari) ===")
    print("\n1. Kebijakan Optimal DP:")
    print(f"   - Rata-rata Total Biaya : Rp {np.mean(hasil_dp[:, 0]):,.0f}")
    print(f"   - Persentil-95 Biaya    : Rp {np.percentile(hasil_dp[:, 0], 95):,.0f}")
    print(f"   - Rata-rata kWh Siang   : {np.mean(hasil_dp[:, 1]):.2f} kWh")
    print(f"   - Rata-rata PV Terbuang : {np.mean(hasil_dp[:, 2]):.2f} kWh")

    print("\n2. Aturan Sederhana Staf:")
    print(f"   - Rata-rata Total Biaya : Rp {np.mean(hasil_staf[:, 0]):,.0f}")
    print(f"   - Persentil-95 Biaya    : Rp {np.percentile(hasil_staf[:, 0], 95):,.0f}")
    print(f"   - Rata-rata kWh Siang   : {np.mean(hasil_staf[:, 1]):.2f} kWh")
    print(f"   - Rata-rata PV Terbuang : {np.mean(hasil_staf[:, 2]):.2f} kWh")

    hemat = np.mean(hasil_staf[:, 0]) - np.mean(hasil_dp[:, 0])
    print(f"\nPenghematan rata-rata kebijakan DP vs Staf: Rp {hemat:,.0f} per 30 hari")


if __name__ == "__main__":
    analisis_markov()
    jalankan_monte_carlo(N=1000, seed=42)
