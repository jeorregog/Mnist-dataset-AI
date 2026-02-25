import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.multiclass import OneVsRestClassifier

# ==================================
# CONFIGURACIÓN GENERAL
# ==================================
st.set_page_config(page_title="MNIST Classification App", layout="wide")
st.title("🧠 Clasificación MNIST con Streamlit")

st.sidebar.header("⚙️ Configuración")

# ==================================
# CARGA DEL DATASET
# ==================================
@st.cache_data
def load_data():
    mnist = fetch_openml('mnist_784', version=1)
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(int)
    return X, y

X, y = load_data()

# Reducir tamaño para que no sea pesado
sample_size = st.sidebar.slider("Tamaño de muestra", 1000, 10000, 5000, step=1000)
X = X[:sample_size]
y = y[:sample_size]

# ==================================
# SPLIT
# ==================================
test_size = st.sidebar.slider("Test size (%)", 10, 40, 20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=42
)

# ==================================
# ESCALADO
# ==================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==================================
# SELECCIÓN DE MODELO
# ==================================
modelo_nombre = st.sidebar.selectbox(
    "Selecciona el modelo:",
    ("Logistic Regression", "SVM", "KNN", "Decision Tree")
)

if modelo_nombre == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)

elif modelo_nombre == "SVM":
    c = st.sidebar.slider("Parámetro C", 0.1, 5.0, 1.0)
    model = SVC(C=c, probability=True)

elif modelo_nombre == "KNN":
    k = st.sidebar.slider("Número de vecinos (k)", 1, 15, 5)
    model = KNeighborsClassifier(n_neighbors=k)

elif modelo_nombre == "Decision Tree":
    depth = st.sidebar.slider("Max Depth", 1, 20, 10)
    model = DecisionTreeClassifier(max_depth=depth)

# ==================================
# ENTRENAMIENTO
# ==================================
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ==================================
# MÉTRICAS
# ==================================
st.subheader("📊 Métricas de desempeño")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{accuracy:.3f}")
col2.metric("Precision", f"{precision:.3f}")
col3.metric("Recall", f"{recall:.3f}")
col4.metric("F1 Score", f"{f1:.3f}")

# ==================================
# MATRIZ DE CONFUSIÓN
# ==================================
if st.checkbox("Mostrar Matriz de Confusión"):
    st.subheader("🧮 Matriz de Confusión")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(8,6))
    sns.heatmap(cm, cmap="Blues")
    st.pyplot(fig_cm)

# ==================================
# CURVAS ROC
# ==================================
if st.checkbox("Mostrar Curvas ROC"):
    st.subheader("📈 Curvas ROC")

    y_bin = label_binarize(y_test, classes=np.unique(y))
    classifier = OneVsRestClassifier(model)
    classifier.fit(X_train, label_binarize(y_train, classes=np.unique(y)))
    y_score = classifier.predict_proba(X_test)

    fig_roc, ax_roc = plt.subplots()

    for i in range(10):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, label=f"Clase {i} (AUC={roc_auc:.2f})")

    ax_roc.plot([0, 1], [0, 1], "k--")
    ax_roc.legend()
    st.pyplot(fig_roc)

# ==================================
# FRONTERA DE DECISIÓN (PCA 2D)
# ==================================
if st.checkbox("Mostrar Frontera de Decisión (PCA 2D)"):
    st.subheader("🗺️ Frontera de Decisión")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train)

    model_2d = model
    model_2d.fit(X_pca, y_train)

    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.5),
        np.arange(y_min, y_max, 0.5)
    )

    Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8,6))
    ax.contourf(xx, yy, Z, alpha=0.3)
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1],
                         c=y_train, s=10)
    st.pyplot(fig)

st.success("Aplicación ejecutada correctamente 🚀")
