
# ============================================================
# BAGIAN 1 — IMPORT LIBRARY
# ============================================================

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn import metrics
import matplotlib.pyplot as plt


# ============================================================
# BAGIAN 2 — MEMUAT DATASET IRIS
# ============================================================

# load_iris() mengambil dataset contoh yang sudah tersedia di scikit-learn.
iris = load_iris()

# X berisi features (fitur/karakteristik bunga).
# Setiap baris adalah satu bunga; setiap kolom adalah satu fitur.
X = iris.data

# y berisi target/label, yaitu kelas spesies bunga.
y = iris.target

print("=" * 60)
print("BAGIAN 2 — DATASET IRIS")
print("=" * 60)
print("Nama features:", iris.feature_names)
print("Nama kelas:", iris.target_names)
print("Bentuk X (jumlah baris, jumlah fitur):", X.shape)
print("Bentuk y (jumlah label):", y.shape)
print()


# ============================================================
# BAGIAN 3 — EVALUASI PROSEDUR 1:
# TRAIN DAN TEST MENGGUNAKAN DATA YANG SAMA
# ============================================================

print("=" * 60)
print("BAGIAN 3 — TRAINING ACCURACY (DATA YANG SAMA)")
print("=" * 60)

# Membuat objek model Logistic Regression.
# Menggunakan solver default (lbfgs) yang mendukung multiclass dengan max_iter=1000.
logreg = LogisticRegression(max_iter=1000)

# fit() melatih model menggunakan seluruh X dan y.
logreg.fit(X, y)

# predict() meminta model memprediksi kelas untuk setiap baris X.
y_pred_train_same = logreg.predict(X)

# accuracy_score() membandingkan label sebenarnya (y)
# dengan label hasil prediksi (y_pred_train_same).
training_accuracy = metrics.accuracy_score(y, y_pred_train_same)
print(f"Logistic Regression — training accuracy: {training_accuracy:.3f}")

# Membandingkan KNN dengan K=5 pada data yang sama.
knn_5_same = KNeighborsClassifier(n_neighbors=5)
knn_5_same.fit(X, y)
y_pred_knn_5_same = knn_5_same.predict(X)
accuracy_knn_5_same = metrics.accuracy_score(y, y_pred_knn_5_same)
print(f"KNN (K=5) — training accuracy: {accuracy_knn_5_same:.3f}")

# Membandingkan KNN dengan K=1 pada data yang sama.
knn_1_same = KNeighborsClassifier(n_neighbors=1)
knn_1_same.fit(X, y)
y_pred_knn_1_same = knn_1_same.predict(X)
accuracy_knn_1_same = metrics.accuracy_score(y, y_pred_knn_1_same)
print(f"KNN (K=1) — training accuracy: {accuracy_knn_1_same:.3f}")

print(
    "\nCatatan: angka di atas adalah training accuracy karena model "
    "dilatih dan dievaluasi menggunakan data yang sama."
)
print("Evaluasi ini dapat memberi gambaran terlalu optimistis.")
print()


# ============================================================
# BAGIAN 4 — EVALUASI PROSEDUR 2: TRAIN-TEST SPLIT
# ============================================================

print("=" * 60)
print("BAGIAN 4 — TRAIN-TEST SPLIT")
print("=" * 60)

# Dataset dibagi menjadi:
# X_train dan y_train: dipakai untuk melatih model.
# X_test dan y_test: dipakai untuk menguji model.
#
# test_size=0.4 berarti 40% data untuk testing dan 60% untuk training.
# random_state=4 membuat pembagian acak dapat diulang dengan hasil sama.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=4
)

print("Bentuk X_train:", X_train.shape)
print("Bentuk X_test :", X_test.shape)
print("Bentuk y_train:", y_train.shape)
print("Bentuk y_test :", y_test.shape)
print()


# ============================================================
# BAGIAN 5 — MELATIH DAN MENGEVALUASI LOGISTIC REGRESSION
# ============================================================

print("=" * 60)
print("BAGIAN 5 — TESTING ACCURACY LOGISTIC REGRESSION")
print("=" * 60)

logreg_split = LogisticRegression(max_iter=1000)

# Model hanya belajar dari training set.
logreg_split.fit(X_train, y_train)

# Model memprediksi kelas untuk features pada testing set.
y_pred_logreg = logreg_split.predict(X_test)

# Bandingkan prediksi dengan jawaban sebenarnya pada testing set.
accuracy_logreg = metrics.accuracy_score(y_test, y_pred_logreg)
print(f"Logistic Regression — testing accuracy: {accuracy_logreg:.3f}")
print()


# ============================================================
# BAGIAN 6 — MELATIH DAN MENGEVALUASI KNN (K=5)
# ============================================================

print("=" * 60)
print("BAGIAN 6 — TESTING ACCURACY KNN (K=5)")
print("=" * 60)

knn_5 = KNeighborsClassifier(n_neighbors=5)
knn_5.fit(X_train, y_train)
y_pred_knn_5 = knn_5.predict(X_test)

accuracy_knn_5 = metrics.accuracy_score(y_test, y_pred_knn_5)
print(f"KNN (K=5) — testing accuracy: {accuracy_knn_5:.3f}")
print()


# ============================================================
# BAGIAN 7 — MELATIH DAN MENGEVALUASI KNN (K=1)
# ============================================================

print("=" * 60)
print("BAGIAN 7 — TESTING ACCURACY KNN (K=1)")
print("=" * 60)

knn_1 = KNeighborsClassifier(n_neighbors=1)
knn_1.fit(X_train, y_train)
y_pred_knn_1 = knn_1.predict(X_test)

accuracy_knn_1 = metrics.accuracy_score(y_test, y_pred_knn_1)
print(f"KNN (K=1) — testing accuracy: {accuracy_knn_1:.3f}")
print()


# ============================================================
# BAGIAN 8 — MENCARI NILAI K TERBAIK UNTUK KNN
# ============================================================

print("=" * 60)
print("BAGIAN 8 — MENCARI NILAI K")
print("=" * 60)

# range(1, 26) menghasilkan angka 1 sampai 25.
k_range = list(range(1, 26))

# List kosong untuk menyimpan testing accuracy dari setiap nilai K.
scores = []

for k in k_range:
    # Membuat model KNN dengan nilai K saat ini.
    knn = KNeighborsClassifier(n_neighbors=k)

    # Melatih model dengan training set.
    knn.fit(X_train, y_train)

    # Memprediksi testing set.
    y_pred = knn.predict(X_test)

    # Menghitung dan menyimpan akurasi.
    scores.append(metrics.accuracy_score(y_test, y_pred))

# Menampilkan nilai K dengan testing accuracy tertinggi pada percobaan ini.
best_index = scores.index(max(scores))
best_k = k_range[best_index]
best_score = scores[best_index]

print(f"Nilai K dengan testing accuracy tertinggi: {best_k}")
print(f"Testing accuracy tertinggi: {best_score:.3f}")
print("Catatan: ini adalah hasil dari satu train-test split.")
print()

# Membuat grafik hubungan nilai K dan testing accuracy.
plt.figure(figsize=(9, 5))
plt.plot(k_range, scores, marker="o")
plt.xlabel("Value of K for KNN")
plt.ylabel("Testing Accuracy")
plt.title("KNN: Nilai K vs Testing Accuracy")
plt.xticks(k_range)
plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# BAGIAN 9 — OUT-OF-SAMPLE PREDICTION
# ============================================================

print("=" * 60)
print("BAGIAN 9 — PREDIKSI DATA BARU")
print("=" * 60)

# Mengikuti contoh notebook: KNN dengan K=11.
# Model akhir dilatih dengan seluruh dataset setelah proses evaluasi
# dan pemilihan parameter dilakukan.
knn_final = KNeighborsClassifier(n_neighbors=11)
knn_final.fit(X, y)

# Satu data baru dengan urutan fitur:
# sepal length, sepal width, petal length, petal width.
data_baru = [[3, 5, 4, 2]]

prediksi_kelas = knn_final.predict(data_baru)
nama_spesies = iris.target_names[prediksi_kelas[0]]

print("Data baru:", data_baru)
print("Prediksi kode kelas:", prediksi_kelas[0])
print("Prediksi nama spesies:", nama_spesies)
print()


# ============================================================
# BAGIAN 10 — TAMBAHAN: K-FOLD CROSS-VALIDATION
# ============================================================

print("=" * 60)
print("BAGIAN 10 — K-FOLD CROSS-VALIDATION (TAMBAHAN)")
print("=" * 60)

# Cross-validation menguji model melalui beberapa putaran.
# Pada setiap putaran, bagian data yang menjadi validasi berganti.
# cv=5 berarti data dibagi menjadi 5 fold.
#
# Kita gunakan seluruh X dan y untuk mengestimasi performa melalui
# 5 putaran. Setiap skor berasal dari fold validasi yang berbeda.
knn_cv = KNeighborsClassifier(n_neighbors=5)
cv_scores = cross_val_score(knn_cv, X, y, cv=5, scoring="accuracy")

print("Akurasi setiap fold:", cv_scores)
print(f"Rata-rata akurasi 5-fold: {cv_scores.mean():.3f}")
print(f"Standar deviasi skor: {cv_scores.std():.3f}")
print()


# ============================================================
# RINGKASAN
# ============================================================

print("=" * 60)
print("RINGKASAN PERBANDINGAN")
print("=" * 60)
print(f"Logistic Regression testing accuracy : {accuracy_logreg:.3f}")
print(f"KNN K=5 testing accuracy              : {accuracy_knn_5:.3f}")
print(f"KNN K=1 testing accuracy              : {accuracy_knn_1:.3f}")
print(f"KNN K terbaik pada rentang 1-25       : {best_k} ({best_score:.3f})")
print(f"KNN K=5 rata-rata 5-fold CV           : {cv_scores.mean():.3f}")
