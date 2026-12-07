# Vendored from projects/disclosure/disclosure_v10/guardrail.py (sha256 c9c04a583fc4dbf7b1777d632b98d0517c0ead634c20608b4cdc9660476630f2).
# Only CATCH_ALL, selected_codes and guarded_ranked.
import numpy as np
from .retrieval import metadata_matches

CATCH_ALL = ('JBNU-9-1-1-7', 'JBNU-9-1-6-6')


def selected_codes(scores, thresholds):
    return [code for code in range(1, 9) if thresholds.get(str(code)) is not None
            and np.isfinite(scores[code-1]) and scores[code-1] >= thresholds[str(code)]]


def guarded_ranked(retriever, query, lexical, scores, thresholds):
    codes = set(selected_codes(scores, thresholds))
    probs = np.array([scores[c['reason_code']-1] for c in retriever.criteria])
    ranking = np.asarray(lexical) * (.5 + .5*np.nan_to_num(probs, nan=0.))
    positions = [int(i) for i in np.argsort(-ranking, kind='stable')
                 if retriever.criteria[i]['reason_code'] in codes
                 and retriever.criteria[i]['criterion_id'] not in CATCH_ALL
                 and lexical[i] >= .12 and metadata_matches(query, retriever.criteria[i])]
    positions = retriever._independent(positions)[:3]
    return [{'index': i, 'criterion_id': retriever.criteria[i]['criterion_id'],
             'reason_code': retriever.criteria[i]['reason_code'], 'score': float(ranking[i]),
             'lexical_score': float(lexical[i]), 'metadata_matches': metadata_matches(query, retriever.criteria[i])}
            for i in positions]
