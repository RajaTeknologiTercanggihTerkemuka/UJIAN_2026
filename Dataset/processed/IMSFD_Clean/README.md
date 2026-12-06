# IMSFD_Clean Dataset (4.798 foto, 68 NIM)

Folder ini disiapkan untuk menyimpan dataset bersih **IMSFD_Clean** (4.798 foto wajah terverifikasi dari 68 identitas NIM).

- Seluruh file gambar di dalam folder ini diabaikan oleh `.gitignore` dan `.dockerignore` demi privasi biometrik & efisiensi repository.
- Setelah foto disalin ke folder ini, lacak versinya dengan DVC:
  ```powershell
  dvc add Dataset/processed/IMSFD_Clean
  dvc push
  ```
- Pointer `Dataset/processed/IMSFD_Clean.dvc` akan otomatis ter-track di Git dan terbaca oleh panel MLOps/DVC.
