-- ============================================================================
-- YKS ÖĞRENCİ ANALİZ RAG SİSTEMİ - POSTGRESQL (PGVECTOR + FULL-TEXT) ŞEMASI
-- ============================================================================

-- 1. Vektör eklentisini aktif et
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================================
-- A) BASELINE TABLOSU (Ödev 1. Madde: Klasik Chunking + Sadece Dense Search)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_chunks_baseline (
    id BIGSERIAL PRIMARY KEY,
    chunk_id TEXT UNIQUE NOT NULL,          -- Örn: "ogrenci_01_chunk_1"
    document TEXT NOT NULL,                 -- Örn: "Ogrenci_01.pdf"
    page INT NOT NULL,                      -- Kaynak sayfa no (1..11)
    content TEXT NOT NULL,                  -- Ham / klasik bölünmüş metin
    metadata JSONB DEFAULT '{}'::jsonb,     -- Ek bilgiler
    embedding vector(1536) NOT NULL,        -- qwen3-embedding-8b (MRL 1536 boyut, L2 normalize)
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Baseline HNSW Vektör İndeksi (Cosine Similarity için vector_cosine_ops)
-- Hiperparametreler:
--   m = 16              -> Her düğümün komşu bağlantı sayısı (bellek/doğruluk dengesi)
--   ef_construction = 64 -> İndeks kurulurken taranan aday genişliği
CREATE INDEX IF NOT EXISTS idx_baseline_embedding_hnsw
ON yks_chunks_baseline
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);


-- ============================================================================
-- B) PROFESYONEL TABLO (Ödev 2. Madde + Üretim Katmanları: Hybrid + Metadata)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_chunks_pro (
    id BIGSERIAL PRIMARY KEY,
    chunk_id TEXT UNIQUE NOT NULL,          -- Örn: "ogrenci_01_konu_fizik"
    file_id TEXT,                           -- Google Drive file_id (güncelleme/silme için)
    document TEXT NOT NULL,                 -- Kaynak PDF adı
    student_name TEXT NOT NULL,             -- Normalize öğrenci adı (küçük harf duyarsız filtre için)
    student_key TEXT NOT NULL,              -- Slug/anahtar: "ogrenci_01" (Yetki/RBAC & filtre)
    section_type TEXT NOT NULL,             -- 'genel_ozet' | 'denemeler' | 'oncelikli_konular' | 'konu_grubu' | 'ders_konu_analizi'
    lesson TEXT,                            -- 'Matematik', 'Fizik', 'Türkçe' vb. (varsa)
    page INT NOT NULL,                      -- Başlangıç sayfa numarası
    content TEXT NOT NULL,                  -- Öğrenci bağlamı eklenmiş temiz metin
    metadata JSONB DEFAULT '{}'::jsonb,     -- Tüm zengin metadata (sınıf, alan, diploma notu vb.)
    embedding vector(1536) NOT NULL,        -- qwen3-embedding-8b (MRL 1536 boyut, L2 normalize)
    fts tsvector GENERATED ALWAYS AS (      -- Otomatik Türkçe Full-Text Search (BM25/Lexical karşılığı)
        to_tsvector('turkish', coalesce(student_name, '') || ' ' || coalesce(lesson, '') || ' ' || coalesce(content, ''))
    ) STORED,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 1) HNSW Dense Vektör İndeksi (Cosine Similarity)
CREATE INDEX IF NOT EXISTS idx_pro_embedding_hnsw
ON yks_chunks_pro
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 2) GIN Full-Text İndeksi (Hybrid Search kelime/isim/kod araması için)
CREATE INDEX IF NOT EXISTS idx_pro_fts_gin
ON yks_chunks_pro
USING gin (fts);

-- 3) Metadata / Öğrenci & Ders Hızlı Filtre İndeksleri
CREATE INDEX IF NOT EXISTS idx_pro_student_key ON yks_chunks_pro (student_key);
CREATE INDEX IF NOT EXISTS idx_pro_lesson ON yks_chunks_pro (lesson);
CREATE INDEX IF NOT EXISTS idx_pro_file_id ON yks_chunks_pro (file_id);


-- ============================================================================
-- C) CONVERSATIONAL MEMORY & ÖZET TABLOSU (Hibrit Hafıza: Summary + Son Mesajlar)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_chat_sessions (
    session_id TEXT PRIMARY KEY,
    scope_key TEXT DEFAULT 'admin',         -- Yetki izolasyonu ('admin' veya sadece 'ogrenci_01')
    summary TEXT DEFAULT '',                -- Uzun konuşmanın 5 cümlelik özeti
    recent_messages JSONB DEFAULT '[]'::jsonb, -- Son 6 mesaj [{role, content}]
    updated_at TIMESTAMPTZ DEFAULT NOW()
);


-- ============================================================================
-- D) SEMANTIC CACHE TABLOSU (Hız & Sıfır LLM Maliyeti Katmanı)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_semantic_cache (
    id BIGSERIAL PRIMARY KEY,
    scope_key TEXT NOT NULL DEFAULT 'admin', -- Kullanıcı/öğrenci yetki sınırı
    query_text TEXT NOT NULL,
    query_embedding vector(1536) NOT NULL,
    answer_text TEXT NOT NULL,
    sources JSONB DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cache_embedding_hnsw
ON yks_semantic_cache
USING hnsw (query_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_cache_scope ON yks_semantic_cache (scope_key);


-- ============================================================================
-- E) GÜVENLİK VE DENETİM LOG TABLOSU (KVKK & Performans İzleme)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_audit_logs (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT,
    scope_key TEXT,
    raw_query TEXT,
    rewritten_query TEXT,
    route TEXT,                             -- 'greeting' | 'analytics' | 'blocked_guard' | 'cache_hit' | 'rag_answer' | 'no_source'
    guard_reason TEXT,
    top_chunks JSONB DEFAULT '[]'::jsonb,
    latency_ms INT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);


-- ============================================================================
-- F) YAPISAL ÖĞRENCİ İSTATİSTİK TABLOSU (SQL Analitik, Ortalama & Kıyaslama)
-- ============================================================================
CREATE TABLE IF NOT EXISTS yks_student_stats (
    student_key TEXT PRIMARY KEY,
    student_name TEXT NOT NULL,
    sinif TEXT,
    alan TEXT,
    diploma_notu NUMERIC(5,2),
    deneme_sayisi INT,
    t_net NUMERIC(6,2),
    trk_net NUMERIC(5,2),
    sos_net NUMERIC(5,2),
    mat_net NUMERIC(5,2),
    fen_net NUMERIC(5,2),
    fzk_net NUMERIC(5,2),
    kmy_net NUMERIC(5,2),
    bio_net NUMERIC(5,2),
    ham_puan NUMERIC(6,2),
    ham_sira INT,
    yerlestirme_puan NUMERIC(6,2),
    yerlestirme_sira INT,
    analiz_tarihi TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_stats_sinif ON yks_student_stats (sinif);
CREATE INDEX IF NOT EXISTS idx_stats_t_net ON yks_student_stats (t_net DESC);
