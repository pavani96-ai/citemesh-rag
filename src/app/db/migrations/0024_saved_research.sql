-- Saved QueryMesh conversations (owner, 2026-12-12). Research turns share the chat tables:
-- `kind` keeps the two lists apart, and `messages.research` holds what the research view shows
-- beside the answer text (sources, steps, suggested papers).
ALTER TABLE conversations
    ADD COLUMN kind TEXT NOT NULL DEFAULT 'chat' CHECK (kind IN ('chat', 'research'));
ALTER TABLE messages ADD COLUMN research JSONB;
