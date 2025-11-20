import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'

def load_student_csv(path):
    # UCI file uses ';' delimiter
    return pd.read_csv(path, sep=';')

def load_all(raw_dir=None):
    raw_dir = Path(raw_dir) if raw_dir else DATA_DIR / 'raw'
    mat = load_student_csv(raw_dir / 'student-mat.csv')
    por = load_student_csv(raw_dir / 'student-por.csv')
    mat['subject'] = 'math'
    por['subject'] = 'por'
    df = pd.concat([mat, por], ignore_index=True)
    return df
