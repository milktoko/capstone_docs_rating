"""Text recipes of the accepted disclosure models (byte-identical to the research inputs).

Only four fields enter the models: folder_title, title, department, electronic_status.
"""
import re
import unicodedata

FIELDS = ('folder_title', 'title', 'department', 'electronic_status')
YEAR = re.compile(r'(?<![A-Za-z0-9])(?:19|20)[0-9]{2}(?![A-Za-z0-9])')
LEXICAL_LABELS = {'folder_title': '기록물철', 'title': '제목', 'department': '생산부서', 'electronic_status': '전자여부'}
ROBERTA_LABELS = {'folder_title': '철명', 'title': '제목', 'department': '부서', 'electronic_status': '전자여부'}


def clean(value):
    return ' '.join(unicodedata.normalize('NFC', value or '').split())


def norm(field, value):
    value = clean(value)
    return YEAR.sub('<YEAR>', value) if field in ('title', 'folder_title') else value


def lexical_text(m):
    """TF-IDF and BGE-M3 input (= research cpu_models.normalized_texts / embedding cache text)."""
    return '\n'.join(f'{LEXICAL_LABELS[f]}: {clean(norm(f, m[f]))}' for f in FIELDS)


def roberta_text(m):
    """Fine-tuned RoBERTa input (= research neural_models.metadata_text)."""
    return '\n'.join(f'{ROBERTA_LABELS[f]}: {norm(f, m[f])}' for f in FIELDS)


def categories(ms):
    return [[m[f].strip() or '<missing>' for f in ('department', 'electronic_status')] for m in ms]


def model_metadata(m):
    """The exact dict the models see: four cleaned strings (production_date is never a feature)."""
    return {f: clean(m.get(f, '')) for f in FIELDS}
