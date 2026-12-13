# R7U
- Nama: Puspa Indah Novianti
- NPM: 202343501584

# Prediksi Performance Index Siswa
Aplikasi web (Streamlit) untuk memprediksi **Performance Index** siswa memakai model
Linear Regression (dataset Student Performance).

## Fitur input
Hours Studied, Previous Scores, Extracurricular Activities, Sleep Hours,
Sample Question Papers Practiced.

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

Model berada di `model_performance_terbaik.pth` (satu folder dengan `app.py`).

## Struktur
- `app.py` – antarmuka & prediksi
- `model_performance_terbaik.pth` – model hasil Colab
- `train_model.py` – melatih ulang model
- `requirements.txt`

