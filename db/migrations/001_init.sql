-- Three-cloud CNN image classifier: runs, predictions, image_metadata.
-- Privacy rule: no raw image bytes are ever stored. Only SHA-256 hashes,
-- dimensions, and labels.

create extension if not exists "pgcrypto";

-- One row per training run: hyperparameters, train/val/test metrics,
-- and a pointer to the weights file (repo path + commit).
create table if not exists runs (
    id uuid primary key default gen_random_uuid(),
    model_name text not null,                 -- 'baseline' | 'improved'
    dataset text not null default 'CIFAR-10',
    epochs integer not null check (epochs > 0),
    lr double precision not null check (lr > 0),
    batch_size integer not null check (batch_size > 0),
    optimizer text not null,
    techniques jsonb not null default '[]',   -- augmentation, batchnorm, ...
    train_metrics jsonb not null default '{}',-- per-epoch loss/acc curves
    val_metrics jsonb not null default '{}',
    test_metrics jsonb not null default '{}', -- top1_acc, confusion_matrix,
                                              -- per_class_precision/recall
    weights_pointer text not null,            -- repo path @ git sha
    created_at timestamptz not null default now()
);

-- One row per image ever classified. Hash only, never pixels.
create table if not exists image_metadata (
    hash text primary key,                    -- SHA-256 of the uploaded bytes
    width integer not null check (width > 0),
    height integer not null check (height > 0),
    label text                                -- predicted label (anonymized)
);

-- One row per served prediction, linked to the run that produced it.
create table if not exists predictions (
    id uuid primary key default gen_random_uuid(),
    image_hash text not null references image_metadata(hash),
    predicted_label text not null,
    top5 jsonb not null,                      -- [{label, prob} x5]
    served_by_run_id uuid not null references runs(id) on delete cascade,
    created_at timestamptz not null default now()
);

create index if not exists idx_predictions_created_at
    on predictions (created_at desc);
create index if not exists idx_predictions_run
    on predictions (served_by_run_id);
create index if not exists idx_runs_created_at
    on runs (created_at desc);

-- RLS: the Streamlit anon key may only read. All writes go through the
-- FastAPI tier with the service-role key, which bypasses RLS.
alter table runs enable row level security;
alter table predictions enable row level security;
alter table image_metadata enable row level security;

create policy anon_read_runs on runs
    for select to anon using (true);
create policy anon_read_predictions on predictions
    for select to anon using (true);
create policy anon_read_image_metadata on image_metadata
    for select to anon using (true);
