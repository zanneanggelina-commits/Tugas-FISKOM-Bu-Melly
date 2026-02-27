import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Kepuasan Advanced", layout="wide")
st.title("📊 Dashboard Analisis Kepuasan (Simulasi Data Otomatis)")
st.markdown("Dashboard ini menggunakan data simulasi untuk analisis komprehensif")

# ==========================================================
# SIMULASI DATA
# ==========================================================
np.random.seed(42)

jumlah_responden = 120

data = pd.DataFrame({
    "Pelayanan": np.random.normal(4, 0.6, jumlah_responden),
    "Kecepatan": np.random.normal(3.8, 0.7, jumlah_responden),
    "Keramahan": np.random.normal(4.2, 0.5, jumlah_responden),
    "Profesionalisme": np.random.normal(3.9, 0.6, jumlah_responden),
    "Transparansi": np.random.normal(3.7, 0.8, jumlah_responden),
    "Fasilitas": np.random.normal(3.6, 0.7, jumlah_responden),
    "Responsivitas": np.random.normal(3.9, 0.6, jumlah_responden),
    "Kepuasan_Total": np.random.normal(4.0, 0.5, jumlah_responden),
})

data = data.clip(1,5)

st.success(f"Total Responden: {jumlah_responden}")

# ==========================================================
# 1️⃣ KPI KEPUASAN
# ==========================================================
st.header("1️⃣ KPI Kepuasan")

mean_scores = data.mean()
ikm = (mean_scores.mean() / 5) * 100

col1, col2 = st.columns(2)
col1.metric("Indeks Kepuasan (IKM)", f"{ikm:.2f}%")
col2.metric("Rata-rata Skor", f"{mean_scores.mean():.2f}")

# Bar Chart Mean
fig1, ax1 = plt.subplots()
mean_scores.sort_values().plot(kind="barh", ax=ax1)
ax1.set_title("Rata-rata Skor per Indikator")
st.pyplot(fig1)

# ==========================================================
# 2️⃣ DISTRIBUSI DATA
# ==========================================================
st.header("2️⃣ Distribusi Skor")

fig2, ax2 = plt.subplots(figsize=(8,4))
sns.histplot(data["Kepuasan_Total"], bins=10, kde=True, ax=ax2)
ax2.set_title("Distribusi Kepuasan Total")
st.pyplot(fig2)

# Boxplot Semua Variabel
fig3, ax3 = plt.subplots(figsize=(10,4))
sns.boxplot(data=data, ax=ax3)
plt.xticks(rotation=45)
st.pyplot(fig3)

# ==========================================================
# 3️⃣ ANALISIS GAP
# ==========================================================
st.header("3️⃣ Analisis GAP")

gap = 5 - mean_scores
prioritas = gap.idxmax()

fig4, ax4 = plt.subplots()
gap.sort_values().plot(kind="bar", ax=ax4, color="orange")
ax4.set_title("GAP per Indikator")
st.pyplot(fig4)

st.info(f"Prioritas perbaikan: **{prioritas}**")

# ==========================================================
# 4️⃣ HEATMAP KORELASI
# ==========================================================
st.header("4️⃣ Korelasi")

corr = data.corr()

fig5, ax5 = plt.subplots(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax5)
st.pyplot(fig5)

# ==========================================================
# 5️⃣ REGRESI
# ==========================================================
st.header("5️⃣ Regresi Linear")

X = sm.add_constant(data.drop(columns=["Kepuasan_Total"]))
y = data["Kepuasan_Total"]

model = sm.OLS(y, X).fit()
coef = model.params[1:]

fig6, ax6 = plt.subplots()
coef.sort_values().plot(kind="barh", ax=ax6)
ax6.set_title("Koefisien Regresi")
st.pyplot(fig6)

st.write(f"Nilai R²: {model.rsquared:.3f}")
st.success(f"Faktor dominan: {coef.abs().idxmax()}")

# ==========================================================
# 6️⃣ CLUSTERING
# ==========================================================
st.header("6️⃣ Segmentasi Responden")

scaler = StandardScaler()
scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(scaled)

data["Cluster"] = cluster

cluster_mean = data.groupby("Cluster").mean()

fig7, ax7 = plt.subplots(figsize=(8,5))
cluster_mean.T.plot(kind="bar", ax=ax7)
ax7.set_title("Rata-rata Tiap Cluster")
st.pyplot(fig7)

# ==========================================================
# 7️⃣ RADAR CHART
# ==========================================================
st.header("7️⃣ Radar Segmentasi")

labels = cluster_mean.columns.tolist()
angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]

fig8 = plt.figure(figsize=(6,6))
ax8 = plt.subplot(polar=True)

for i in cluster_mean.index:
    values = cluster_mean.loc[i].tolist()
    values += values[:1]
    ax8.plot(angles, values, label=f"Cluster {i}")
    ax8.fill(angles, values, alpha=0.2)

ax8.set_thetagrids(np.degrees(angles[:-1]), labels)
ax8.set_ylim(0,5)
plt.legend()
st.pyplot(fig8)

# ==========================================================
# 8️⃣ RANKING VISUAL
# ==========================================================
st.header("8️⃣ Ranking Indikator Terbaik")

ranking = mean_scores.sort_values(ascending=False)

fig9, ax9 = plt.subplots()
ranking.plot(kind="bar", ax=ax9)
ax9.set_title("Ranking Indikator")
st.pyplot(fig9)

st.success("Dashboard Analisis Lengkap Selesai 🚀")