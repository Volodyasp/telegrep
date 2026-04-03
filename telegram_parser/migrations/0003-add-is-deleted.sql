-- depends: 0002-add-chunk-message-ids

-- Existing deployments: add soft-delete flag for groups no longer in GROUPS
ALTER TABLE ingestion_cursors
    ADD COLUMN IF NOT EXISTS is_deleted BOOLEAN NOT NULL DEFAULT FALSE;
