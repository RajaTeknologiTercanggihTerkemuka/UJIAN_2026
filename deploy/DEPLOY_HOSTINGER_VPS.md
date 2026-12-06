# Panduan Upgrade & Deploy Model V2.1 (ONNX) ke VPS Hostinger

Aplikasi berjalan di Docker (`ta_v2_face_web`, `ta_v2_face_db` pgvector/pg17, `ta_v2_mlflow`) pada port lokal `127.0.0.1:8010` di belakang Caddy HTTPS (`https://ujian.153.92.5.145.sslip.io` & `https://mlflow.153.92.5.145.sslip.io`).

> **PENTING:** File `*.onnx` sengaja diblokir dari GitHub. **Unggah `imsfd_facenet_v2_1_backbone.onnx` dan perbarui `.env` di VPS TERLEBIH DAHULU** sebelum melakukan merge Pull Request ke branch `main`!

---

## Langkah 1 — Upload Model ONNX V2.1 & `demo_seed.sql` ke VPS (dari PowerShell Laptop)

Buat folder tujuan di VPS (jika belum ada):
```powershell
ssh root@153.92.5.145 "mkdir -p '~/ta-v2-face/Face Recognition/artifacts/exported_models/imsfd_facenet_v2_1'"
```

Upload 2 file privat via `scp`:
```powershell
# 1) Model Produksi ONNX V2.1 (~89.6 MB)
scp "Face Recognition\artifacts\exported_models\imsfd_facenet_v2_1\imsfd_facenet_v2_1_backbone.onnx" root@153.92.5.145:"~/ta-v2-face/Face Recognition/artifacts/exported_models/imsfd_facenet_v2_1/"

# 2) Seed 10 Akun Demo V2.1 (04221001..04221010, non-destruktif & idempotent, ~118 KB)
scp "deploy\demo_seed.sql" root@153.92.5.145:"~/ta-v2-face/deploy/"
```

---

## Langkah 2 — Perbarui `.env` di VPS Hostinger

Login ke VPS (`ssh root@153.92.5.145` atau Hostinger Browser Terminal) dan ubah konfigurasi model pada `~/ta-v2-face/.env` (`nano ~/ta-v2-face/.env`):
```env
FACE_MODEL_PATH=Face Recognition/artifacts/exported_models/imsfd_facenet_v2_1/imsfd_facenet_v2_1_backbone.onnx
FACE_MODEL_VERSION=imsfd_facenet_v2_1
FACE_THRESHOLD=0.3657
FACE_DEDUP_THRESHOLD=0.48
FACE_THRESHOLD_VERSION=threshold_v2_1_val_eer
FACE_PREPROCESSING_VERSION=mtcnn_squarepad127_resize160_fixedstd_v2_1
FACE_MODEL_TRAIN_PREPROCESSING_VERSION=squarepad127_resize160_bilinear_fixedstd_v2_1
MLFLOW_PUBLIC_URL=https://mlflow.153.92.5.145.sslip.io
MLFLOW_EXPERIMENT_NAME=InceptionResNetV1_Partial_FineTuning_V2
MLFLOW_RUN_ID=a4262f4d009b49ac94f7f64f16fbd7c1
```
*(Biarkan `POSTGRES_*`, `ADMIN_API_KEY`, dan `PAD_*` tetap seperti sebelumnya).*

---

## Langkah 3 — Push Branch `feat/upgrade-model-v2-1` & Buka Pull Request (CI/CD)

Dari PowerShell laptop:
```powershell
git push -u origin feat/upgrade-model-v2-1
```
1. Buka repository GitHub (`UJIAN_2026`) → buat **Pull Request** dari `feat/upgrade-model-v2-1` ke `main`.
2. Tunggu **Job CI** (`CI — Syntax, Preprocessing & Metadata V2.1 Verification`) selesai **HIJAU**.
3. Klik **Merge Pull Request** ke `main`.
   - Jika GitHub Secrets (`VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY`) sudah terpasang, **Job CD** akan otomatis melakukan `git pull`, `docker compose up -d --build web`, dan verifikasi `/api/health`.
   - Jika belum memasang GitHub Secrets, jalankan manual di terminal VPS:
     ```bash
     cd ~/ta-v2-face
     git pull origin main
     docker compose up -d --build web
     ```

---

## Langkah 4 — Import 10 Akun Demo V2.1 (Non-Destruktif & Idempotent)

Di terminal VPS:
```bash
cd ~/ta-v2-face
docker compose exec -T db psql -U face_app_user -d face_registration < deploy/demo_seed.sql
```
*(Perintah ini menandai template V1 lama menjadi `is_active = FALSE` tanpa menghapus baris V1, memasukkan 10 akun demo V2.1, dan menyinkronkan kolom `embedding_vec` untuk indeks HNSW. Aman dijalankan lebih dari sekali.)*

Lalu klik **Reload Vector Index** di tab Admin (atau restart ringan `docker compose restart web`) dan verifikasi:
```bash
curl -s https://ujian.153.92.5.145.sslip.io/api/health
```
Pastikan muncul:
- `"model_ready": true`
- `"model_version": "imsfd_facenet_v2_1"`
- `"runtime_backend": "onnxruntime"`
- `"vector_backend": "pgvector_hnsw"`
- `"indexed_vectors": 10`

---

## Prosedur Rollback Cepat (V2.1 → V1) untuk Dokumentasi MLOps
Karena baris V1 di `face_templates` tetap tersimpan (`is_active = FALSE`) dan kode masih mendukung `.pth`:
1. Kembalikan `.env` ke `FACE_MODEL_PATH=.../imsfd_partial_ft_v1/inceptionresnetv1_imsfd_partial_finetuned.pth`, `FACE_MODEL_VERSION=imsfd_partial_ft_v1`, `FACE_PREPROCESSING_VERSION=mtcnn160_margin20_fixedstd_v1`, `FACE_THRESHOLD=0.3650529384613037`, `FACE_DEDUP_THRESHOLD=0.75`.
2. Aktifkan kembali baris V1 di PostgreSQL:
   ```sql
   UPDATE face_templates SET is_active = FALSE WHERE model_version = 'imsfd_facenet_v2_1';
   UPDATE face_templates SET is_active = TRUE WHERE model_version = 'imsfd_partial_ft_v1';
   ```
3. Mount kembali `.pth` V1 di `docker-compose.yml` dan jalankan `docker compose up -d web`.
