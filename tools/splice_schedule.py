"""Build an isolated Lane134 revision. One independent switch per experiment."""
import argparse
from pathlib import Path
import sm86_controls

RATE = """
            // Compare the actual lane allocation to the original plan, including padding.
            const int planned = window_plan.total_rows;
            const int proposed = used;
            const int before_bucket = window_plan.verify_bucket_rows;
            const int after_bucket = models::pick_verify_bucket_rows(std::max(used, bucket_slots));
            const auto rate = [&](const auto& ds, int rows) {
                double tokens = active_decode_count;
                for (int i=0; i<active_decode_count; ++i) {
                    double p = 1.0;
                    for (int k=0; k<ds[i]; ++k) {
                        p *= std::clamp(candidates[i].step_probs[k], 0.0f, 1.0f);
                        tokens += p;
                    }
                }
                return tokens / batch_draft_policy_.cost_ms(rows);
            };
            const bool veto = !adaptive && used >= planned && depths != original &&
                              rate(depths, after_bucket) < rate(original, before_bucket);
            std::fprintf(stderr, "splice slots=%d plan=%d proposed=%d before=%d after=%d veto=%d shifts=%d\\n",
                         active_decode_count, planned, proposed, before_bucket, after_bucket,
                         int(veto), shifts);
            if (veto || used < window_plan.total_rows) {"""

ADAPT = """const float history_weight = adaptive && ar.slot_accept_trials >= 5.0f ?
                        (k == 0 ? 0.70f : 0.25f) : 0.50f;
                    const float gain = score[i] * (confidence * (1.0f-history_weight) +
                                                   ar.slot_accept_rate() * history_weight);"""

UPDATE = """const auto& chosen = *active_[decode_indices[pick]];
                const bool enough = adaptive && chosen.slot_accept_trials >= 5.0f;
                const float weight = enough ? (depths[pick] == 1 ? 0.70f : 0.25f) : 0.50f;
                shifts += int(enough);
                score[pick] *= (1.0f-weight) * next + weight * chosen.slot_accept_rate();"""


def modify(src):
    for a,b in [
        ('const auto original = depths;', '''const auto original = depths;
            static const bool adaptive = std::getenv("SPLICE_HISTORY") != nullptr;
            int shifts = 0;'''),
        ('const float gain = score[i] * (confidence + ar.slot_accept_rate()) * 0.5f;', ADAPT),
        ('score[pick] *= 0.5f * (next + active_[decode_indices[pick]]->slot_accept_rate());', UPDATE),
        ('            if (used < window_plan.total_rows) {', RATE)]:
        if src.count(a)!=1:
            raise ValueError(a)
        src=src.replace(a,b)
    return src


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('root','names','pool','out'):
        parser.add_argument(key,type=Path)
    sm86_controls.modify=modify
    sm86_controls.build(*(p.resolve() for p in vars(parser.parse_args()).values()))
