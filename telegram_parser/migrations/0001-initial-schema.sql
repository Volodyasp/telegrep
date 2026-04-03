CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS vector;

-- Raw messages from Telegram (one row per message)
CREATE TABLE IF NOT EXISTS telegram_messages (
    id              BIGSERIAL       PRIMARY KEY,
    group_id        BIGINT          NOT NULL,
    group_name      TEXT            NOT NULL,
    message_id      BIGINT          NOT NULL,
    date            TIMESTAMPTZ     NOT NULL,
    author_id       BIGINT,
    author_username TEXT,
    author_name     TEXT,
    text            TEXT            NOT NULL,
    reply_to_msg_id BIGINT,
    views           INTEGER,
    forwards        INTEGER,
    content_hash    TEXT            NOT NULL,
    chunk_type      TEXT            NOT NULL DEFAULT 'single',
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    text_vector     tsvector        GENERATED ALWAYS AS (to_tsvector('simple', COALESCE(text, ''))) STORED,
    UNIQUE (group_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_tg_messages_group_id ON telegram_messages (group_id);
CREATE INDEX IF NOT EXISTS idx_tg_messages_date ON telegram_messages (date DESC);
CREATE INDEX IF NOT EXISTS idx_tg_messages_content_hash ON telegram_messages (content_hash);
CREATE INDEX IF NOT EXISTS idx_tg_messages_text_vector ON telegram_messages USING gin(text_vector);

-- Grouped message chunks for embedding search
CREATE TABLE IF NOT EXISTS message_chunks (
    id               BIGSERIAL       PRIMARY KEY,
    group_id         BIGINT          NOT NULL,
    group_name       TEXT            NOT NULL,
    first_message_id BIGINT          NOT NULL,
    last_message_id  BIGINT          NOT NULL,
    message_ids      BIGINT[]        NOT NULL DEFAULT '{}',
    message_count    INT             NOT NULL,
    date_from        TIMESTAMPTZ     NOT NULL,
    date_to          TIMESTAMPTZ     NOT NULL,
    text             TEXT            NOT NULL,
    content_hash     TEXT            NOT NULL,
    token_count      INT             NOT NULL,
    embedding        vector(1024),
    embedding_model  TEXT,
    created_at       TIMESTAMPTZ     DEFAULT NOW(),
    text_vector      tsvector        GENERATED ALWAYS AS (to_tsvector('simple', COALESCE(text, ''))) STORED,
    UNIQUE (group_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_chunks_group_id ON message_chunks (group_id);
CREATE INDEX IF NOT EXISTS idx_chunks_date_range ON message_chunks (date_from, date_to);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON message_chunks (content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_text_vector ON message_chunks USING gin(text_vector);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON message_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Sync progress tracking (is_deleted = group removed from GROUPS env; data kept, hidden from search)
CREATE TABLE IF NOT EXISTS ingestion_cursors (
    group_id        BIGINT          PRIMARY KEY,
    group_name      TEXT            NOT NULL,
    last_message_id BIGINT          NOT NULL DEFAULT 0,
    last_synced_at  TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    total_messages  BIGINT          NOT NULL DEFAULT 0,
    is_deleted      BOOLEAN         NOT NULL DEFAULT FALSE
);
