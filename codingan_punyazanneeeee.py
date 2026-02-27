import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ======================================================
# KONFIGURASI
# ======================================================
st.set_page_config(page_title="Dashboard Survei Pendidikan", layout="wide")
st.title("📊 Dashboard Analisis Survei Kepuasan Pendidikan")
st.markdown("Data simulasi otomatis – 100% siap dijalankan di Streamlit")

# ======================================================
# SIMULASI DATA (AMAN & STABIL)
# ======================================================
np.random.seed(123)

n = 150

data = pd.DataFrame({
    "Kualitas_Materi": np.random.randint(3, 6, n),
    "Metode_Mengajar": np.random.randint(2, 6, n),
    "Interaksi_Guru": np.random.randint(3, 6, n),
    "Fasilitas_Kelas": np.random.randint(2, 6, n),
    "Media_Pembelajaran": np.random.randint(2, 6, n),
    "Kedisiplinan": np.random.randint(3, 6, n),
})

# Kepuasan total dibuat lebih realistis (dipengaruhi variabel lain)
data["Kepuasan_Total"] = (
    0.25 * data["Kualitas_Materi"] +
    0.20 * data["Metode_Mengajar"] +
    0.20 * data["Interaksi_Guru"] +
    0.15 * data["Fasilitas_Kelas"] +
    0.10 * data["Media_Pembelajaran"] +
    0.10 * data["Kedisiplinan"]
).round(2)

st.success(f"Jumlah Responden: {n}")

# ======================================================
# 1️⃣ KPI UTAMA
# ======================================================
st.header("1️⃣ Indeks Kepuasan")

mean_score = data.mean()
ikm = (mean_score.mean() / 5) * 100

col1, col2, col3 = st.columns(3)
col1.metric("IKM", f"{ikm:.2f}%")
col2.metric("Rata-rata Kepuasan Total", f"{data['Kepuasan_Total'].mean():.2f}")
col3.metric("Responden", n)

# Grafik rata-rata
fig1, ax1 = plt.subplots()
mean_score.sort_values().plot(kind="barh", ax=ax1)
ax1.set_title("Rata-rata Skor per Variabel")
st.pyplot(fig1)

# ======================================================
# 2️⃣ DISTRIBUSI KEPUASAN
# ======================================================
st.header("2️⃣ Distribusi Kepuasan Total")

fig2, ax2 = plt.subplots()
ax2.hist(data["Kepuasan_Total"], bins=8)
ax2.set_title("Histogram Kepuasan Total")
st.pyplot(fig2)

# ======================================================
# 3️⃣ ANALISIS GAP
# ======================================================
st.header("3️⃣ Analisis GAP")

gap = 5 - mean_score
prioritas = gap.idxmax()

fig3, ax3 = plt.subplots()
gap.sort_values(ascending=False).plot(kind="bar", ax=ax3)
ax3.set_title("GAP terhadap Skor Maksimal (5)")
st.pyplot(fig3)

st.info(f"Prioritas Perbaikan: {prioritas}")

# ======================================================
# 4️⃣ KORELASI
# ======================================================
st.header("4️⃣ Korelasi Antar Variabel")

corr = data.corr()

fig4, ax4 = plt.subplots()
cax = ax4.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(cax)
ax4.set_xticks(range(len(corr.columns)))
ax4.set_yticks(range(len(corr.columns)))
ax4.set_xticklabels(corr.columns, rotation=45, ha="right")
ax4.set_yticklabels(corr.columns)

st.pyplot(fig4)

# ======================================================
# 5️⃣ REGRESI LINEAR
# ======================================================
st.header("5️⃣ Analisis Regresi")

X = sm.add_constant(data.drop(columns=["Kepuasan_Total"]))
y = data["Kepuasan_Total"]

model = sm.OLS(y, X).fit()
coef = model.params[1:]

fig5, ax5 = plt.subplots()
coef.plot(kind="barh", ax=ax5)
ax5.set_title("Koefisien Regresi")
st.pyplot(fig5)

st.write(f"Nilai R²: {model.rsquared:.3f}")
st.success(f"Faktor Paling Dominan: {coef.abs().idxmax()}")

# ======================================================
# 6️⃣ CLUSTERING
# ======================================================
st.header("6️⃣ Segmentasi Responden")

scaler = StandardScaler()
scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(scaled)

data["Cluster"] = cluster

cluster_mean = data.groupby("Cluster").mean()

fig6, ax6 = plt.subplots()
cluster_mean.T.plot(kind="bar", ax=ax6)
ax6.set_title("Rata-rata Setiap Cluster")
st.pyplot(fig6)

# ======================================================
# 7️⃣ RANKING
# ======================================================
st.header("7️⃣ Ranking Variabel Terbaik")

ranking = mean_score.sort_values(ascending=False)

fig7, ax7 = plt.subplots()
ranking.plot(kind="bar", ax=ax7)
ax7.set_title("Ranking Skor Tertinggi")
st.pyplot(fig7)

st.success("Dashboard selesai dijalankan dengan sukses 🚀")