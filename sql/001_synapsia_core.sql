-- SynapsIA core schema for PostgreSQL (version 0.1).
--
-- Everything lives in its own schema, "synapsia", so it can share a database
-- with an operator's own tables without touching them. Operators send events
-- in; the core never reads their tables.
--
-- The event log is append-only: UPDATE, DELETE and TRUNCATE are rejected by
-- triggers and revoked from ordinary roles. Each row stores the exact
-- canonical text that was hashed ("body"), the hash of the previous row and a
-- signature from its source, all computed by the application
-- (see synapsia.events). Verification is done from "body", never from the
-- jsonb copy, because jsonb may re-encode numbers.
--
-- What the database cannot promise on its own: the owner of a table (or a
-- superuser) can disable triggers. Run the writer as a role that does NOT own
-- the schema (see the end of this file), and publish or sign the log head
-- (length and last hash) somewhere the database owner cannot rewrite. That
-- head is what makes truncation and rewriting detectable.

CREATE SCHEMA IF NOT EXISTS synapsia;

CREATE TABLE IF NOT EXISTS synapsia.sources (
    source      text PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    description text
    -- keys are never stored here; they live in the operator's secret store
);

CREATE TABLE IF NOT EXISTS synapsia.events (
    seq     bigint PRIMARY KEY,
    t       double precision NOT NULL,
    kind    text NOT NULL,
    node    text NOT NULL,
    data    jsonb NOT NULL,        -- for queries only
    source  text NOT NULL REFERENCES synapsia.sources(source),
    prev    char(64) NOT NULL,
    body    text NOT NULL,         -- the exact text that was hashed
    hash    char(64) NOT NULL UNIQUE,
    sig     char(64) NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT events_seq_nonneg CHECK (seq >= 0),
    CONSTRAINT events_t_finite CHECK (t <> 'NaN' AND t <> 'Infinity' AND t <> '-Infinity'),
    CONSTRAINT events_hash_of_body CHECK (hash = encode(sha256(convert_to(body, 'UTF8')), 'hex'))
);

CREATE INDEX IF NOT EXISTS events_node_t ON synapsia.events (node, t);
CREATE INDEX IF NOT EXISTS events_kind_t ON synapsia.events (kind, t);

-- The chain must be continuous: each new row points at the last one.
CREATE OR REPLACE FUNCTION synapsia.check_chain() RETURNS trigger AS $$
DECLARE
    last_seq  bigint;
    last_hash char(64);
    last_t    double precision;
BEGIN
    SELECT seq, hash, t INTO last_seq, last_hash, last_t
    FROM synapsia.events ORDER BY seq DESC LIMIT 1;
    IF last_seq IS NULL THEN
        IF NEW.seq <> 0 OR NEW.prev <> repeat('0', 64) THEN
            RAISE EXCEPTION 'the first event must have seq 0 and the genesis prev';
        END IF;
    ELSE
        IF NEW.seq <> last_seq + 1 THEN
            RAISE EXCEPTION 'sequence gap: expected %, got %', last_seq + 1, NEW.seq;
        END IF;
        IF NEW.prev <> last_hash THEN
            RAISE EXCEPTION 'chain broken at seq %', NEW.seq;
        END IF;
        IF NEW.t < last_t THEN
            RAISE EXCEPTION 'events must be appended in time order';
        END IF;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Concurrent writers must take this lock before appending, so two of them
-- cannot read the same last row.
CREATE OR REPLACE FUNCTION synapsia.lock_log() RETURNS void AS $$
    SELECT pg_advisory_xact_lock(hashtext('synapsia.events'));
$$ LANGUAGE sql;

DROP TRIGGER IF EXISTS events_chain ON synapsia.events;
CREATE TRIGGER events_chain BEFORE INSERT ON synapsia.events
    FOR EACH ROW EXECUTE FUNCTION synapsia.check_chain();

CREATE OR REPLACE FUNCTION synapsia.reject_change() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'synapsia.events is append-only: % is not allowed', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS events_no_update ON synapsia.events;
CREATE TRIGGER events_no_update BEFORE UPDATE OR DELETE ON synapsia.events
    FOR EACH ROW EXECUTE FUNCTION synapsia.reject_change();

DROP TRIGGER IF EXISTS events_no_truncate ON synapsia.events;
CREATE TRIGGER events_no_truncate BEFORE TRUNCATE ON synapsia.events
    FOR EACH STATEMENT EXECUTE FUNCTION synapsia.reject_change();

-- Laws are a projection of the "law_confirmed" events in the log; the
-- assignments and results of every experiment round are logged too.
CREATE TABLE IF NOT EXISTS synapsia.laws (
    id          text PRIMARY KEY,
    says        text NOT NULL,
    hypothesis  text NOT NULL,
    action      text NOT NULL,
    params      jsonb NOT NULL DEFAULT '{}'::jsonb,
    metric      text NOT NULL,
    condition   text NOT NULL,
    effect      double precision NOT NULL,
    low         double precision NOT NULL,
    high        double precision NOT NULL,
    rounds      integer NOT NULL,
    units       integer NOT NULL,
    status      text NOT NULL CHECK (status IN ('hypothesis', 'testing', 'confirmed', 'discarded')),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT laws_interval CHECK (low <= effect AND effect <= high)
);

-- Permissions. Ordinary roles may only read and append.
REVOKE UPDATE, DELETE, TRUNCATE ON synapsia.events FROM PUBLIC;

-- Recommended setup (run as the schema owner, adapting the names):
--   CREATE ROLE synapsia_writer LOGIN PASSWORD '...';
--   GRANT USAGE ON SCHEMA synapsia TO synapsia_writer;
--   GRANT SELECT, INSERT ON synapsia.events, synapsia.sources TO synapsia_writer;
--   GRANT EXECUTE ON FUNCTION synapsia.lock_log() TO synapsia_writer;
-- The writer then cannot update, delete, truncate or disable triggers.
