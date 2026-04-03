-- depends: 0001-initial-schema

-- For databases created before message_ids existed on message_chunks.
ALTER TABLE message_chunks
    ADD COLUMN IF NOT EXISTS message_ids BIGINT[] NOT NULL DEFAULT '{}';
