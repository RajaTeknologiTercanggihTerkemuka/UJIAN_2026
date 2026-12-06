"""Fase 4: Non-destructive PostgreSQL migration to Model V2.1 (ONNX).

1. Marks older model templates (e.g. imsfd_partial_ft_v1) as is_active = FALSE
   WITHOUT deleting them, preserving full MLOps rollback capability (V2.1 -> V1).
2. Creates a partial pgvector HNSW index (WHERE is_active = TRUE) if pgvector is installed.
3. Re-embeds the 10 demo identities (04221001..04221010) using ONNX V2.1 + SquarePad(127)
   and syncs the vector index.
"""
from __future__ import annotations
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "Face Recognition" / "src"))

from app.database import Base, SessionLocal, engine
from app.models import FaceTemplate, User
from app.services.vector_search import VectorSearchIndex
from faceid.config import FaceConfig
from faceid.engine import FaceEngine

DEMO_ACCOUNTS = [
    ("04221001", "Fauzi"),
    ("04221002", "Siti"),
    ("04221003", "Raka"),
    ("04221004", "Nadia"),
    ("04221005", "Dimas"),
    ("04221006", "Putri"),
    ("04221007", "Bagas"),
    ("04221008", "Aulia"),
    ("04221009", "Ilham"),
    ("04221010", "Zahra"),
]
MANIFEST_PATH = Path(__file__).resolve().parent / "demo_identities_manifest.json"
PARTIAL_HNSW_SQL = BACKEND_DIR / "sql" / "migrations" / "004_v2_1_partial_hnsw.sql"


def main() -> int:
    Base.metadata.create_all(bind=engine)
    cfg = FaceConfig.from_env()
    face_engine = FaceEngine(cfg)
    assert face_engine.runtime_backend == "onnxruntime", (
        f"Expected onnxruntime backend for V2.1 migration, got {face_engine.runtime_backend}"
    )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Demo manifest tidak ditemukan: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    source_entries = manifest.get("identities", [])
    if len(source_entries) < len(DEMO_ACCOUNTS):
        raise RuntimeError(f"Manifest hanya memiliki {len(source_entries)} identitas, butuh {len(DEMO_ACCOUNTS)}.")

    vector_index = VectorSearchIndex(cfg.model_version, cfg.preprocessing_version)

    with SessionLocal() as db:
        # 1. Non-destructive deactivation of legacy model versions (keep V1 rows for rollback!)
        deactivated = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.is_active.is_(True),
                (FaceTemplate.model_version != cfg.model_version)
                | (FaceTemplate.preprocessing_version != cfg.preprocessing_version),
            )
            .update({FaceTemplate.is_active: False}, synchronize_session=False)
        )
        db.commit()
        print(
            f"[OK] Non-destructive archival: {deactivated} template lama (V1) ditandai is_active=FALSE "
            f"(baris V1 TETAP disimpan untuk rollback)."
        )

        # 2. Ensure partial HNSW index if pgvector is enabled on this PostgreSQL server
        has_vec = False
        if db.get_bind().dialect.name == "postgresql":
            has_vec = bool(
                db.execute(
                    text(
                        "SELECT 1 FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'face_templates' AND column_name = 'embedding_vec'"
                    )
                ).scalar()
            )
            if has_vec and PARTIAL_HNSW_SQL.exists():
                for stmt in [
                    s.strip()
                    for s in "\n".join(
                        ln for ln in PARTIAL_HNSW_SQL.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("--")
                    ).split(";")
                    if s.strip()
                ]:
                    db.execute(text(stmt))
                db.commit()
                print("[OK] Partial HNSW index (WHERE is_active = TRUE) dipastikan aktif.")

        vector_index.load_from_db(db)

        # 3. Re-embed 10 demo identities with V2.1 ONNX
        updated_manifest_entries = []
        for idx, (nim, full_name) in enumerate(DEMO_ACCOUNTS):
            src_item = source_entries[idx]
            img_rel = src_item["enrolled_image"]
            probe_rel = src_item["probe_test_image"]
            img_path = PROJECT_ROOT / img_rel
            if not img_path.exists():
                raise FileNotFoundError(f"Foto sumber demo tidak ditemukan: {img_path}")

            embed_res = face_engine.embed_image_bytes(img_path.read_bytes())

            user = db.query(User).filter(User.nim == nim).first()
            if user is None:
                user = User(nim=nim, full_name=full_name, exam_year=2026, status="active")
                db.add(user)
                db.flush()
            else:
                user.full_name = full_name
                user.exam_year = 2026
                user.status = "active"
                user.updated_at = datetime.now(timezone.utc)

            # Deactivate any prior V2.1 template for this user before inserting fresh V2.1 template
            (
                db.query(FaceTemplate)
                .filter(
                    FaceTemplate.user_id == user.id,
                    FaceTemplate.model_version == cfg.model_version,
                    FaceTemplate.preprocessing_version == cfg.preprocessing_version,
                    FaceTemplate.is_active.is_(True),
                )
                .update({FaceTemplate.is_active: False}, synchronize_session=False)
            )

            tpl = FaceTemplate(
                user_id=user.id,
                embedding=embed_res["embedding"].astype(float).tolist(),
                model_version=cfg.model_version,
                preprocessing_version=cfg.preprocessing_version,
                source_type="demo_seed_reference",
                is_active=True,
            )
            db.add(tpl)
            db.commit()
            db.refresh(tpl)

            vector_index.sync_new_template(
                db, tpl.id, user.id, user.nim, user.full_name, user.status, embed_res["embedding"]
            )

            updated_manifest_entries.append(
                {
                    "demo_nim": nim,
                    "demo_name": full_name,
                    "exam_year": 2026,
                    "enrolled_image": img_rel,
                    "probe_test_image": probe_rel,
                    "detection_confidence": round(float(embed_res["detection_confidence"]), 4),
                }
            )
            print(
                f"[V2.1 DEMO {idx + 1:02d}/10] {nim} ({full_name}) -> OK "
                f"(conf={embed_res['detection_confidence']:.4f}, emb_ms={embed_res['embedding_latency_ms']:.1f})"
            )

        # Summary verification counts
        active_v2_1 = (
            db.query(FaceTemplate)
            .filter(
                FaceTemplate.model_version == cfg.model_version,
                FaceTemplate.preprocessing_version == cfg.preprocessing_version,
                FaceTemplate.is_active.is_(True),
            )
            .count()
        )
        archived_v1 = (
            db.query(FaceTemplate)
            .filter(FaceTemplate.model_version == "imsfd_partial_ft_v1", FaceTemplate.is_active.is_(False))
            .count()
        )
        print(
            f"\n[DONE] Migrasi lokal selesai! Template aktif V2.1: {active_v2_1} | "
            f"Template arsip V1 (is_active=FALSE, siap rollback): {archived_v1}"
        )

    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "model_version": cfg.model_version,
                "preprocessing_version": cfg.preprocessing_version,
                "identities": updated_manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] Manifest demo diperbarui: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
