# 🏦 Bank Transaction Classification System

Sistem klasifikasi transaksi bank berbasis Machine Learning dengan analisis customer clustering dan Streamlit dashboard.

## 📊 Overview

Aplikasi ini mengklasifikasikan transaksi bank ke dalam 4 kategori berdasarkan profil customer:

- **🟣 Category A - Retirees**: Transaksi konservatif via ATM, saldo stabil (~$3,411)
- **🔵 Category B - Engineers**: Transaksi profesional via cabang, saldo besar (~$7,254)
- **🟢 Category C - Students**: Transaksi digital via online, saldo rendah (~$2,612) - HIGH RISK
- **🟡 Category D - Doctors**: Transaksi premium via ATM, saldo sangat tinggi (~$7,305)

## 🚀 Quick Start

### Requirements

- Python 3.12+
- Streamlit 1.51.0
- scikit-learn 1.6.1
- pandas, numpy, matplotlib, seaborn

### Installation

```bash
pip install -r requirements.txt
```

### Run Application

```bash
# English version
streamlit run app.py

# Indonesian version
streamlit run app_id.py
```

## 📁 Project Structure

```
├── app.py                                    # Main app (English)
├── app_id.py                                 # Main app (Indonesian)
├── requirements.txt                          # Dependencies
├── data_clustering.csv                       # Training data
├── data_clustering_inverse.csv               # Original ranges
├── explore_random_forest_classification.h5   # Trained model
└── README.md                                 # This file
```

## 🎯 Features

### 📊 Single Prediction

- Input transaksi secara manual
- Hasil klasifikasi instant dengan confidence score
- Probabilitas untuk setiap kategori

### 📈 Batch Prediction

- Upload CSV dengan multiple transaksi
- Proses dalam batch dan download hasil
- Filter berdasarkan confidence dan kategori

### 📉 Data Analysis

- Statistik dataset lengkap
- Distribusi feature visualization
- Feature importance analysis

### 🎯 Model Performance

- Confusion matrix
- Per-class metrics (precision, recall, F1)
- Accuracy dan classification report

### 🔬 Cluster Analysis

- Detail profil setiap customer cluster
- Business strategy recommendations
- Risk assessment dan security measures

### 📋 Prediction History

- Track semua prediksi yang dibuat
- Export sebagai CSV/JSON
- Summary statistics

## 📈 Model Details

**Type**: Random Forest Classifier
**Features**: 7 input features

- TransactionAmount, TransactionType, Channel
- CustomerAge, CustomerOccupation
- TransactionDuration, AccountBalance

**Training Data**: 2,833 transactions
**Output Classes**: 4 categories

## ⚙️ Features Input Ranges

| Feature  | Min  | Max         |
| -------- | ---- | ----------- |
| Amount   | $1   | $10,000     |
| Age      | 20   | 75 years    |
| Duration | 10   | 300 seconds |
| Balance  | $100 | $15,000     |

## 🔒 Security Measures by Cluster

- **Retirees**: Enhanced ATM security, SMS verification
- **Engineers**: 2FA, unusual transfer monitoring
- **Students**: Real-time ML fraud detection, device fingerprinting, behavioral analytics
- **Doctors**: White-list management, dedicated investigation team

## 📝 Input Format (Batch Prediction)

CSV file dengan kolom:

```
TransactionAmount,TransactionType,Channel,CustomerAge,CustomerOccupation,TransactionDuration,AccountBalance
500,Transfer,Mobile,35,Engineer,45,5000
```

## 🌐 Languages

- ✅ English (app.py)
- ✅ Indonesian/Bahasa (app_id.py)

## 📧 Notes

- Model dilatih menggunakan data clustering dari 2,833 transaksi
- Untuk production, gunakan separate test set untuk evaluasi
- All balances display dalam format Dollar ($)

---

**Created**: December 2025
**Author**: Richal Fajril
**Status**: Production Ready ✓
