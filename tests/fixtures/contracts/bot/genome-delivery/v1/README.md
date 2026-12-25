# Genome Delivery Contract Pack (`v1`)

Versioned, manifest-locked consumer contract pack for `genome-delivery`
(`1.0.0`, generation `1`).

## Source of Truth

- `delivery.json` mirrors `docs/contracts/genome-execution/delivery.json` byte
  for byte and defines negotiation headers, required consumer capabilities,
  six independent verdict axes, independent control actions, forbidden private
  fields, and the seven canonical acceptance cases.
- `fixtures/*.json` are generated directly from
  `mcp_server_phytomni.contracts.genome_delivery.project(view, actor)` wire
  outputs (`to_wire_dict()`) plus a dual-cutoff replay fixture
  (`fixtures/dual_cutoff_replay.json`).
- `MANIFEST.sha256` locks every file in this pack for offline verification and
  downstream vendoring (for example in `Phytomni-Manuscript`).

## Wire Negotiation

- `X-Phyto-Delivery-Contract`: `"1.0.0"` for v2 or `"0"` for legacy read-only.
  Unsupported values fail closed with HTTP `406`
  (`unsupported_delivery_contract`) before admission, execution, action,
  cancellation, or retry.
- `X-Phyto-Delivery-Confirmed`: `"true"` when the consumer has confirmed
  compatibility.
- `X-Phyto-Delivery-Capabilities`: comma-separated capability tokens requiring
  all four of `supports_separated_groups`, `supports_independent_axes`,
  `supports_late_delivery_link`, and `supports_correction_invalidation`.
- On `/v2/executions/*`, omitting `X-Phyto-Delivery-Contract` preserves the
  strict legacy projection envelope without emitting `delivery_view`.

## Non-Conflation Invariants

1. `formal_groups` and `formal_files` stay strictly separate from
   `supplements`.
1. `bot_ready=true` without `web_owner_readable=true` never maps to Web
   success or `complete=true`.
1. Post-delivery key-evidence correction preserves `historical_service` while
   setting `current_goal_met=false`, `reusable=false`, `axes.goal="unmet"`,
   and `axes.reuse="invalidated"`.
1. Pre-isolation `legacy_record=true` entries remain readable with
   `reusable=false` and `axes.reuse="historical_only"`.
1. None of the 25 `forbidden_public_schema_fields` may appear anywhere in a
   public payload.
1. Late supplements linked after an evaluation cutoff never mutate frozen
   pre-cutoff primary statistics.
