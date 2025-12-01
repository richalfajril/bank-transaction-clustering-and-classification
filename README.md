<div align="center">

# 🏦 BANK-TRANSACTION-CLUSTERING-AND-CLASSIFICATION

_Machine Learning Classification System for Bank Transaction Categorization & Customer Clustering_

[![Last Commit](https://img.shields.io/github/last-commit/richalfajril/bank-transaction-clustering-and-classification)](https://github.com/richalfajril/bank-transaction-clustering-and-classification/commits/main)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-FF4B4B?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

### 🚀 [Try the Live Demo](https://bank-transaction-clustering-and-classification.streamlit.app/)

Akses aplikasi Streamlit secara online tanpa perlu instalasi lokal

Built with the tools and technologies:

![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Random Forest](https://img.shields.io/badge/Random%20Forest-2E7D32?style=for-the-badge&logoColor=white)
![Gradient Boosting](https://img.shields.io/badge/Gradient%20Boosting-FF6B35?style=for-the-badge&logoColor=white)
![Decision Tree](https://img.shields.io/badge/Decision%20Tree-4A90E2?style=for-the-badge&logoColor=white)
![K-Means](https://img.shields.io/badge/K--Means-9B59B6?style=for-the-badge&logoColor=white)
![PCA](https://img.shields.io/badge/PCA-1ABC9C?style=for-the-badge&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-368DE4?style=for-the-badge&logo=matplotlib&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logoColor=white)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Customer Clusters](#customer-clusters)
- [Metodologi dan Pemodelan](#metodologi-dan-pemodelan)
- [Hasil dan Evaluasi](#hasil-dan-evaluasi)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Usage](#usage)
- [Struktur Proyek](#struktur-proyek)

---

## Overview

Sistem klasifikasi transaksi bank berbasis Machine Learning dengan analisis customer clustering dan Streamlit dashboard. Aplikasi ini mengklasifikasikan transaksi bank ke dalam 4 kategori berdasarkan profil customer dengan akurasi tinggi dan insight bisnis yang actionable.

**Tujuan Utama:**

- ✅ Klasifikasi transaksi ke 4 kategori customer
- ✅ Identifikasi fraud risk untuk setiap cluster
- ✅ Memberikan business strategy recommendations
- ✅ Real-time prediction dan batch processing
- ✅ Comprehensive analytics dan visualization

## Key Features

### 📊 Single Transaction Prediction

- Input transaksi secara manual
- Hasil klasifikasi instant dengan confidence score
- Probabilitas distribusi untuk setiap kategori
- Input validation dengan range checking

### 📈 Batch Prediction

- Upload CSV dengan multiple transaksi
- Proses dalam batch dan download hasil
- Filter berdasarkan confidence dan kategori
- Export ke CSV, JSON, atau Excel format

### 📉 Data Analysis

- Statistik dataset lengkap dan comprehensive
- Distribusi feature visualization
- Feature importance analysis dari Random Forest
- Categorical dan numerical feature breakdown

### 🎯 Model Performance

- Confusion matrix detailed
- Per-class metrics (precision, recall, F1)
- Overall accuracy dan classification report
- Training data evaluation

### 🔬 Cluster Analysis

- Detail profil setiap customer cluster
- Business strategy recommendations per cluster
- Risk assessment dan security measures
- Cluster comparison matrix
- Visualization cluster distribution

### 📋 Prediction History

- Track semua prediksi yang dibuat
- Summary statistics dan trending
- Export history sebagai CSV/JSON
- Clear history functionality

## Customer Clusters

| Cluster | Kategori  | Profesi   | Channel | Saldo Rata-rata | Risk Level  | Business Value  |
| ------- | --------- | --------- | ------- | --------------- | ----------- | --------------- |
| 🟣 0    | Retirees  | Pensiunan | ATM     | $3,411          | Low-Medium  | Medium          |
| 🔵 1    | Engineers | Engineer  | Branch  | $7,254          | Low         | High            |
| 🟢 2    | Students  | Student   | Online  | $2,612          | **HIGH** ⚠️ | Medium (Future) |
| 🟡 3    | Doctors   | Doctor    | ATM     | $7,305          | Medium      | Very High       |

## 🚀 Quick Start

### 🌐 Try Live Demo

Akses aplikasi langsung tanpa perlu install lokal:
👉 **https://bank-transaction-clustering-and-classification.streamlit.app/**

### Requirements (Untuk Local Setup)

- Python 3.12+
- Streamlit 1.51.0
- scikit-learn 1.6.1
- pandas, numpy, matplotlib, seaborn

### Installation (Local)

```bash
pip install -r requirements.txt
```

### Run Application (Local)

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
